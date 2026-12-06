"""On-disk store: Parquet files deduped with idempotency + DuckDB engine for reads

Writes are tmp+rename atomic, a reader sees old or new, never torn.
"""


import json
import os
import warnings
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

MANIFEST_ROWS = pa.schema(
    [
        ("manifest_hash", pa.string()),
        ("row_id", pa.string()),
        ("benchmark", pa.string()),
        ("messages", pa.string()),  # JSON
        ("gold", pa.string()),
        ("grader_id", pa.string()),
        ("source_ids", pa.string()),  # JSON
    ]
)

SAMPLES = pa.schema(
    [
        ("run_id", pa.string()),
        ("row_id", pa.string()),
        ("sample_idx", pa.int32()),
        ("text", pa.string()),
        ("prompt_tokens", pa.int32()),
        ("gen_tokens", pa.int32()),
        ("stop_reason", pa.string()),
        ("verdict", pa.float64()),  # null on error
        ("extracted", pa.string()),
        ("failure_kind", pa.string()),  # null|truncation|empty|parse|failed|wrong_answer|error
        ("grade_note", pa.string()),
        ("error", pa.string()),
        ("est_cost_usd", pa.float64()),
        ("token_ids", pa.list_(pa.int32())),
        ("token_logprobs", pa.list_(pa.float32())),
    ]
)

DIVERGENCE = pa.schema(
    [
        ("base_run_id", pa.string()),
        ("ckpt_run_id", pa.string()),
        ("row_id", pa.string()),
        ("sample_idx", pa.int32()),
        ("prompt_len", pa.int32()),
        ("n", pa.int32()),
        ("lp_base", pa.list_(pa.float32())),
        ("lp_ckpt", pa.list_(pa.float32())),
        ("delta", pa.list_(pa.float32())),
        ("sum_nats", pa.float64()),
        ("mean_nats", pa.float64()),
        ("divergence_pos", pa.int32()),  # null if the -tau cumsum never crossed
        ("win_argmin", pa.int32()),  # argmin of windowed mean
        ("p_skip_base", pa.float64()),
        ("p_skip_ckpt", pa.float64()),
        ("cost_usd", pa.float64()),
    ]
)

EFFORT = pa.schema(
    [
        ("run_id", pa.string()),
        ("row_id", pa.string()),
        ("sample_idx", pa.int32()),
        ("e_low", pa.float64()),
        ("e_high", pa.float64()),
        ("lp_low_sum", pa.float64()),
        ("lp_high_sum", pa.float64()),
        ("gap_nats", pa.float64()),
        ("n", pa.int32()),
        ("cost_usd", pa.float64()),
    ]
)

TRAINING_METRICS = pa.schema(
    [
        ("study", pa.string()),
        ("step", pa.int64()),
        ("key", pa.string()),
        ("value", pa.float64()),
    ]
)

ROLLOUTS = pa.schema(
    [
        ("study", pa.string()),
        ("split", pa.string()),
        ("iteration", pa.int32()),
        ("policy_step", pa.int32()),
        ("group_idx", pa.int32()),
        ("traj_idx", pa.int32()),
        ("step_idx", pa.int32()),
        ("n_steps", pa.int32()),
        ("total_reward", pa.float64()),
        ("final_reward", pa.float64()),
        ("step_reward", pa.float64()),
        ("ob_len", pa.int32()),
        ("ac_len", pa.int32()),
        ("episode_done", pa.bool_()),
        ("metrics", pa.string()),
        ("trajectory_metrics", pa.string()),
    ]
)

ROLLOUT_TEXTS = pa.schema(
    [
        ("study", pa.string()),
        ("split", pa.string()),
        ("iteration", pa.int32()),
        ("group_pos", pa.int32()),
        ("traj_pos", pa.int32()),
        ("prompt", pa.string()),
        ("response", pa.string()),
        ("thinking", pa.string()),
        ("answer", pa.string()),
        ("reward_fields", pa.string()),
    ]
)


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _dir(self, name: str) -> Path:
        d = self.path / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def put_manifest(self, doc: dict, rows: list[dict]) -> None:
        h = doc["manifest_hash"]
        if (self.path / "manifests" / f"{h}.json").exists():
            return  # same hash = same manifest
        _write_json(doc, self._dir("manifests") / f"{h}.json")
        tbl = pa.Table.from_pylist(
            [
                {
                    **r,
                    "manifest_hash": h,
                    "messages": json.dumps(r["messages"]),
                    "source_ids": json.dumps(r["source_ids"]),
                }
                for r in rows
            ],
            schema=MANIFEST_ROWS,
        )
        _write_parquet(tbl, self._dir("manifest_rows") / f"{h}.parquet")

    def manifests(self) -> list[dict]:
        return [json.loads(f.read_text())
                for f in sorted((self.path / "manifests").glob("*.json"))]

    def manifest_doc(self, name_or_hash: str) -> dict | None:
        for f in sorted((self.path / "manifests").glob("*.json")):
            doc = json.loads(f.read_text())
            if (
                doc["name"] == name_or_hash
                or doc["manifest_hash"] == name_or_hash
                or doc["manifest_hash"].startswith(name_or_hash)
            ):
                return doc
        return None

    def manifest_rows(self, manifest_hash: str) -> list[dict]:
        f = self.path / "manifest_rows" / f"{manifest_hash}.parquet"
        rows = pq.read_table(f).to_pylist()
        for r in rows:
            r["messages"] = json.loads(r["messages"])
            r["source_ids"] = json.loads(r["source_ids"])
            del r["manifest_hash"]  # keep rows row-shaped for re-freezing
        return rows

    def put_run(self, run: dict) -> None:
        label, study = run.get("label"), run.get("study")
        if label:
            clashes = [
                r["run_id"]
                for r in self.runs(study)
                if r.get("label") == label and r["run_id"] != run["run_id"]
            ]
            if clashes:
                warnings.warn(
                    f"study {study!r} already has label {label!r} on {clashes}; "
                    f"address runs by study/label or run id instead",
                    stacklevel=2,
                )
        _write_json(run, self._dir("runs") / f"{run['run_id']}.json")

    def runs(self, study: str | None = None) -> list[dict]:
        runs = [
            json.loads(f.read_text()) for f in sorted((self.path / "runs").glob("*.json"))
        ]
        return [r for r in runs if study is None or r.get("study") == study]

    def study_runs(self, study: str) -> list[dict]:
        """In-study runs plus their referenced baselines: a baseline eval is
        a fact about model+manifest, so several studies may share one."""
        runs = self.runs(study)
        have = {r["run_id"] for r in runs}
        for r in runs:
            rid = (r.get("provenance") or {}).get("baseline_run_id")
            if rid and rid not in have:
                f = self.path / "runs" / f"{rid}.json"
                if f.exists():
                    runs.append(json.loads(f.read_text()))
                    have.add(rid)
        return runs

    def resolve_run(self, ref: str) -> dict:
        """Address a run by id, unique id prefix, 'study/label', or unique label.

        The id is a config fingerprint (content-addressed, reproducible); labels
        are the human handle. Resolution order keeps the unambiguous forms
        first so only a bare colliding label can be ambiguous.
        """
        runs = self.runs()
        if (hit := next((r for r in runs if r["run_id"] == ref), None)) is not None:
            return hit
        if "/" in ref:
            study, _, label = ref.partition("/")
            hits = [r for r in runs if r.get("study") == study and r.get("label") == label]
            if len(hits) == 1:
                return hits[0]
            if hits:
                raise LookupError(self._ambiguous(ref, hits))
        if len(ref) >= 4:
            hits = [r for r in runs if r["run_id"].startswith(ref)]
            if len(hits) == 1:
                return hits[0]
            if len(hits) > 1:
                raise LookupError(self._ambiguous(ref, hits))
        hits = [r for r in runs if r.get("label") == ref]
        if len(hits) == 1:
            return hits[0]
        if hits:
            raise LookupError(self._ambiguous(ref, hits))
        refs = sorted(f"{r['study']}/{r['label']}" if r.get("study") and r.get("label")
                      else r["run_id"] for r in runs)
        more = f" ... (+{len(refs) - 8})" if len(refs) > 8 else ""
        raise LookupError(
            f"no run matches {ref!r}" + (f" - runs: {', '.join(refs[:8])}{more}" if refs else "")
        )

    def resolve_row(self, manifest_hash: str, ref: str) -> dict:
        """Address a manifest row by row_id or unique prefix (of the id or
        its hash suffix after the benchmark colon)."""
        rows = self.manifest_rows(manifest_hash)
        hits = [
            r
            for r in rows
            if r["row_id"] == ref
            or r["row_id"].startswith(ref)
            or r["row_id"].rsplit(":", 1)[-1].startswith(ref)
        ]
        if len(hits) == 1:
            return hits[0]
        if hits:
            raise LookupError(
                f"ambiguous row ref {ref!r}: " + ", ".join(r["row_id"] for r in hits)
            )
        raise LookupError(f"no row matches {ref!r}")

    @staticmethod
    def _ambiguous(ref: str, hits: list[dict]) -> str:
        cand = ", ".join(
            f"{h['run_id']} ({h.get('study') or '-'}/{h.get('label') or '-'})" for h in hits
        )
        return f"ambiguous run ref {ref!r}: {cand}"

    def put_samples(self, run_id: str, rows: list[dict]) -> None:
        _merge_write(self._dir("samples") / f"{run_id}.parquet", SAMPLES, rows, ("row_id", "sample_idx"))

    def samples(self, run_id: str) -> pa.Table:
        f = self.path / "samples" / f"{run_id}.parquet"
        return pq.read_table(f) if f.exists() else SAMPLES.empty_table()

    def put_divergence(self, base_run_id: str, ckpt_run_id: str, rows: list[dict]) -> None:
        f = self._dir("divergence") / f"{base_run_id}__{ckpt_run_id}.parquet"
        _merge_write(f, DIVERGENCE, rows, ("row_id", "sample_idx"))

    def divergence(self, base_run_id: str, ckpt_run_id: str) -> pa.Table:
        f = self.path / "divergence" / f"{base_run_id}__{ckpt_run_id}.parquet"
        return pq.read_table(f) if f.exists() else DIVERGENCE.empty_table()

    def put_effort(self, run_id: str, e_low: float, e_high: float, rows: list[dict]) -> None:
        f = self._dir("effort") / f"{run_id}__{e_low}_{e_high}.parquet"
        _merge_write(f, EFFORT, rows, ("row_id", "sample_idx"))

    def effort(self, run_id: str, e_low: float, e_high: float) -> pa.Table:
        f = self.path / "effort" / f"{run_id}__{e_low}_{e_high}.parquet"
        return pq.read_table(f) if f.exists() else EFFORT.empty_table()

    def put_training_metrics(self, study: str, records: list[dict]) -> None:
        _merge_write(
            self._dir("training_metrics") / f"{study}.parquet",
            TRAINING_METRICS, records, ("step", "key"),
        )

    def training_metrics(self, study: str) -> pa.Table:
        f = self.path / "training_metrics" / f"{study}.parquet"
        return pq.read_table(f) if f.exists() else TRAINING_METRICS.empty_table()

    def put_rollouts(self, study: str, records: list[dict]) -> None:
        _merge_write(
            self._dir("rollouts") / f"{study}.parquet",
            ROLLOUTS, records, ("split", "iteration", "group_idx", "traj_idx", "step_idx"),
        )

    def rollouts(self, study: str) -> pa.Table:
        f = self.path / "rollouts" / f"{study}.parquet"
        return pq.read_table(f) if f.exists() else ROLLOUTS.empty_table()

    def put_rollout_texts(self, study: str, records: list[dict]) -> None:
        _merge_write(
            self._dir("rollout_texts") / f"{study}.parquet",
            ROLLOUT_TEXTS, records, ("split", "iteration", "group_pos", "traj_pos"),
        )

    def rollout_texts(self, study: str) -> pa.Table:
        f = self.path / "rollout_texts" / f"{study}.parquet"
        return pq.read_table(f) if f.exists() else ROLLOUT_TEXTS.empty_table()

    def has(self, run_id: str, row_id: str, sample_idx: int) -> bool:
        f = self.path / "samples" / f"{run_id}.parquet"
        if not f.exists():
            return False
        t = self.query(
            "select 1 from read_parquet($f) where row_id = $rid and sample_idx = $s limit 1",
            f=str(f), rid=row_id, s=sample_idx,
        )
        return t.num_rows > 0

    def query(self, sql: str, **params) -> pa.Table:
        return duckdb.execute(sql, params).to_arrow_table()


def _merge_write(f: Path, schema: pa.Schema, rows: list[dict], key: tuple[str, ...]) -> None:
    tbl = pa.Table.from_pylist(rows, schema=schema)
    if f.exists():
        tbl = _dedupe(pa.concat_tables([pq.read_table(f), tbl], promote_options="default"), key)
    _write_parquet(tbl, f)


def _write_parquet(tbl: pa.Table, path: Path) -> None:
    tmp = path.parent / (path.name + ".tmp")
    pq.write_table(tbl, tmp)
    os.replace(tmp, path)


def _write_json(doc: dict, path: Path) -> None:
    tmp = path.parent / (path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2))
    os.replace(tmp, path)


def _dedupe(tbl: pa.Table, key: tuple[str, ...]) -> pa.Table:
    # stored rows are never overwritten by a rewrite
    cols = [tbl[k].to_pylist() for k in key]
    seen, keep = set(), []
    for i, ks in enumerate(zip(*cols)):
        if ks not in seen:
            seen.add(ks)
            keep.append(i)
    return tbl.take(pa.array(keep))
