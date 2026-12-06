import json

from flipbook.cli import _report, main
from flipbook.store import Store
from flipbook.synthetic import seed_synthetic


def test_synthetic_intro_and_labels(tmp_path, capsys):
    args = ["--store", str(tmp_path)]
    assert main(["demo", "--synthetic", *args]) == 0
    intro = capsys.readouterr().out
    store = Store(tmp_path)
    runs = {r["label"]: r for r in store.runs()}
    assert {r["run_id"] for r in runs.values()} == {
        "syn_baseline", "syn_step24", "syn_step48", "syn_final"}
    assert all(r["source"] == "synthetic" for r in runs.values())
    for label in ("baseline", "step24", "final"):
        assert f"{label} {runs[label]['provenance']['pass1']:.2f}" in intro
    traces = store.divergence("syn_baseline", "syn_step24").to_pylist()
    nats = sum(t["sum_nats"] for t in traces) / len(traces)
    assert f"{nats:.0f}-nat mean divergence" in intro
    seed_synthetic(store)
    assert len(store.runs()) == 4
    for command in (["status"], ["report", "synthetic"]):
        assert main([*command, *args]) == 0
        out = capsys.readouterr().out
        assert "synthetic demo data — numbers and costs are illustrative" in out
        assert "(illustrative)" in out
    assert "9 regressions · 0 gains · 1 reliability shifts" in out
    assert main(["compare", "synthetic/baseline", "synthetic/final", *args]) == 0
    out = capsys.readouterr().out
    assert "a_only 9 b_only 0" in out
    assert "flips: 9  reliability shifts: 1" in out


def test_guide_synthetic_walkthrough(capsys):
    assert main(["guide"]) == 0
    out = capsys.readouterr().out.split("no key? no spend?")[1].split("walkthrough")[0]
    assert "report synthetic" in out
    assert "compare synthetic/baseline synthetic/step24" in out
    assert "show synthetic/step24 synthetic-1" in out
    assert "flipbook serve" in out
    assert "sft/" not in out


def _study(store, base_vs, ckpt_vs):
    store.put_run({"run_id": "b", "study": "s", "manifest_hash": "mh",
                   "label": "baseline", "k": 1})
    store.put_run({"run_id": "c", "study": "s", "manifest_hash": "mh",
                   "label": "step5", "train_step": 5, "k": 1})
    for rid, vs in (("b", base_vs), ("c", ckpt_vs)):
        store.put_samples(rid, [
            {
                "run_id": rid, "row_id": f"r{i}", "sample_idx": 0,
                "text": "t", "prompt_tokens": 1, "gen_tokens": 10,
                "stop_reason": "stop", "verdict": float(v),
                "extracted": None, "failure_kind": None if v else "wrong_answer",
                "error": None, "est_cost_usd": 0.0,
            }
            for i, v in enumerate(vs)
        ])


def test_report_ci_spanning_zero_is_no_change(tmp_path, capsys):
    # 0.95 -> 0.90 on 20 paired rows: the point drop is 0.05 but the
    # bootstrap CI still spans zero, so the verdict must not call it a regression
    store = Store(tmp_path)
    _study(store, [1] * 20, [1] * 19 + [0])
    _report(store, "s")
    out = capsys.readouterr().out
    assert "no eval-visible change" in out
    assert "includes zero" in out


def test_report_ci_excluding_zero_is_regressed(tmp_path, capsys):
    store = Store(tmp_path)
    _study(store, [1] * 20, [0] * 20)
    _report(store, "s")
    out = capsys.readouterr().out
    assert "the fine-tune regressed this eval" in out


def test_report_uses_provenance_baseline_over_unstepped_final(tmp_path, capsys):
    # sft_ctrl shape: an unmeasured "final" checkpoint sits in the study, but
    # the checkpoints name a shared baseline in another study
    store = Store(tmp_path)
    store.put_run({"run_id": "ext", "study": "other", "manifest_hash": "mh",
                   "label": "baseline", "k": 1})
    store.put_run({"run_id": "fin", "study": "s", "manifest_hash": "mh",
                   "label": "final", "checkpoint_path": "tinker://x/final", "k": 1})
    store.put_run({"run_id": "c", "study": "s", "manifest_hash": "mh",
                   "label": "step5", "train_step": 5, "k": 1,
                   "provenance": {"baseline_run_id": "ext", "train_step_measured": 5}})
    for rid, vs in (("ext", [1] * 20), ("fin", [1] * 20), ("c", [0] * 20)):
        store.put_samples(rid, [
            {
                "run_id": rid, "row_id": f"r{i}", "sample_idx": 0,
                "text": "t", "prompt_tokens": 1, "gen_tokens": 10,
                "stop_reason": "stop", "verdict": float(v),
                "extracted": None, "failure_kind": None if v else "wrong_answer",
                "error": None, "est_cost_usd": 0.0,
            }
            for i, v in enumerate(vs)
        ])
    _report(store, "s")
    out = capsys.readouterr().out
    # the arc starts at the shared baseline's score, not final's
    assert "pass@1: 1.00 -> 0.00 (step 5)" in out
    assert "compare other/baseline s/step5" in out


def _reward_metrics(store, first, last, n=10):
    import numpy as np

    vals = np.linspace(first, last, n).tolist()
    store.put_training_metrics("s", [
        {"step": i, "key": "env/all/reward/total", "value": v}
        for i, v in enumerate(vals)
    ])


def test_report_reward_saturated(tmp_path, capsys):
    store = Store(tmp_path)
    _study(store, [1] * 20, [1] * 19 + [0])
    _reward_metrics(store, 1.0, 1.0)
    _report(store, "s")
    out = capsys.readouterr().out
    assert "reward: 1.00 -> 1.00" in out
    assert "saturated" in out


def test_report_reward_up_eval_down(tmp_path, capsys):
    store = Store(tmp_path)
    _study(store, [1] * 20, [0] * 20)
    _reward_metrics(store, 0.2, 0.8)
    _report(store, "s")
    out = capsys.readouterr().out
    assert "reward up, held-out eval down" in out
    assert "fitting the reward" in out



def test_report_skips_runs_still_sampling(tmp_path, capsys):
    # mid-training report: the newest checkpoint is still writing samples and
    # must not narrate as a data point
    store = Store(tmp_path)
    _study(store, [1] * 20, [1] * 19 + [0])
    store.put_run({"run_id": "c2", "study": "s", "manifest_hash": "mh",
                   "label": "step10", "train_step": 10, "k": 1,
                   "state": "running"})
    store.put_samples("c2", [
        {"run_id": "c2", "row_id": f"r{i}", "sample_idx": 0,
         "text": "t", "prompt_tokens": 1, "gen_tokens": 10,
         "stop_reason": "stop", "verdict": 0.0,
         "extracted": None, "failure_kind": "wrong_answer",
         "error": None, "est_cost_usd": 0.0}
        for i in range(20)
    ])
    _report(store, "s")
    out = capsys.readouterr().out
    assert "step 10" not in out
    assert "step 5" in out


def test_report_json_is_the_same_read(tmp_path, capsys):
    import json
    store = Store(tmp_path)
    _study(store, [1] * 20, [0] * 20)
    _report(store, "s")
    text = capsys.readouterr().out
    _report(store, "s", as_json=True)
    d = json.loads(capsys.readouterr().out)
    assert d["verdict"] in text
    assert all(b in text for b in d["bullets"])
    assert [p["step"] for p in d["pass1"]] == [0, 5]
    assert d["delta_ci"][1] < 0 and d["compare"].startswith("flipbook compare s/")


def test_report_compare_ref_uses_the_baselines_own_study(tmp_path, capsys):
    # shared baseline: rl_short's checkpoints point at rl_len/baseline, so the
    # compare hint must print that study, not rl_short/baseline
    store = Store(tmp_path)
    _study(store, [1] * 20, [0] * 20)
    store.put_run({"run_id": "other_base", "study": "other", "manifest_hash": "mh",
                   "label": "baseline", "model_id": "m", "k": 1, "state": "done"})
    r = json.loads((tmp_path / "runs" / "c.json").read_text())
    r["study"] = "s2"
    r.setdefault("provenance", {})["baseline_run_id"] = "other_base"
    (tmp_path / "runs" / "c.json").write_text(json.dumps(r))
    _report(store, "s2")
    out = capsys.readouterr().out
    assert "compare: flipbook compare other/baseline" in out


def _status_study(store):
    # baseline + step0 (the base weights again) + step5, nothing scored yet
    store.put_run({"run_id": "b", "study": "s", "manifest_hash": "mh",
                   "label": "baseline", "k": 1})
    store.put_run({"run_id": "c0", "study": "s", "manifest_hash": "mh",
                   "label": "step0", "train_step": 0, "k": 1,
                   "provenance": {"train_step_measured": 0}})
    store.put_run({"run_id": "c5", "study": "s", "manifest_hash": "mh",
                   "label": "step5", "train_step": 5, "k": 1,
                   "provenance": {"train_step_measured": 5}})


def test_status_effort_hint_uses_canonical_pair(tmp_path, capsys):
    store = Store(tmp_path)
    _status_study(store)
    main(["status", "--store", str(tmp_path)])
    out = capsys.readouterr().out
    assert "--pair 0.2,0.9" in out
    assert "LOW,HIGH" not in out


def test_status_step0_is_not_missing_divergence(tmp_path, capsys):
    # step-0 weights ARE the baseline, so divergence has nothing to score
    store = Store(tmp_path)
    _status_study(store)
    main(["status", "--store", str(tmp_path)])
    out = capsys.readouterr().out
    assert "--ckpt s/step5" in out
    assert "--ckpt s/step0" not in out


def test_status_counts_train_step_and_step0_measured(tmp_path, capsys):
    # step0 carries only the in-loop measured step; step5 only the
    # ref-resolved train_step - both count as checkpoints
    store = Store(tmp_path)
    store.put_run({"run_id": "b", "study": "s", "manifest_hash": "mh",
                   "label": "baseline", "k": 1})
    store.put_run({"run_id": "c0", "study": "s", "manifest_hash": "mh",
                   "label": "step0", "k": 1,
                   "provenance": {"train_step_measured": 0}})
    store.put_run({"run_id": "c5", "study": "s", "manifest_hash": "mh",
                   "label": "step5", "train_step": 5, "k": 1})
    main(["status", "--store", str(tmp_path)])
    out = capsys.readouterr().out
    assert "checkpoints  2 (steps 0..5)" in out
    assert "missing: step 0, 5" in out  # effort gap lists both
    assert "missing: step 5" in out    # divergence skips the step-0 weights


def test_status_warns_on_duplicate_labels(tmp_path, capsys):
    # two 'baseline' runs make the study/baseline ref ambiguous
    store = Store(tmp_path)
    _status_study(store)
    store.put_run({"run_id": "b2", "study": "s", "manifest_hash": "mh",
                   "label": "baseline", "k": 1})
    main(["status", "--store", str(tmp_path)])
    out = capsys.readouterr().out
    assert "warning: duplicate label 'baseline' - use run_id refs" in out


def test_budget_json_is_pure_json(tmp_path, capsys):
    # piping into jq must not hit the human-readable summary line
    store = Store(tmp_path)
    _study(store, [1] * 4, [0] * 4)
    main(["budget", "s/baseline", "--json", "--store", str(tmp_path)])
    assert json.loads(capsys.readouterr().out)["n_samples"] == 4


def test_import_rollouts_missing_dir_errors(tmp_path):
    import pytest

    with pytest.raises(SystemExit, match="no such log dir"):
        main(["import-rollouts", str(tmp_path / "nope"), "--study", "x",
              "--store", str(tmp_path)])


def test_missing_tinker_key_prints_hint(monkeypatch, capsys):
    import pytest
    from tinker.lib._auth_token_provider import MISSING_API_KEY_MESSAGE

    from flipbook import cli

    def no_key(argv):
        raise RuntimeError(MISSING_API_KEY_MESSAGE)

    monkeypatch.setattr(cli, "_main", no_key)
    with pytest.raises(SystemExit) as e:
        cli.main(["eval"])
    assert "flipbook doctor" in str(e.value)
    assert "tinker.env" in str(e.value)
    # lint doesn't autoload the dotenv file, so don't point it there
    with pytest.raises(SystemExit) as e:
        cli.main(["lint"])
    assert "tinker.env" not in str(e.value)
