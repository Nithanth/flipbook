import { useEffect, useState } from "react";
import { api, type Run } from "../api";
import { runLabel } from "../runLabel";
import PageHeader from "../PageHeader";
import Tip from "../Tip";
import { GLOSSARY } from "../glossary";

export default function Runs() {
  const [runs, setRuns] = useState<Run[] | null>(null);
  const [err, setErr] = useState<string | null>(null);
  // manifest_hash -> display name; run records carry only the hash
  const [mNames, setMNames] = useState<Record<string, string>>({});
  const [sel, setSel] = useState<string[]>([]);
  useEffect(() => {
    const load = () => api.runs().then(setRuns).catch((e) => setErr(String(e)));
    load();
    // poll while open - evals landing mid-training show up without a reload
    const t = setInterval(load, 10000);
    api.manifests().then((ms) =>
      setMNames(Object.fromEntries(ms.map((m) => [m.manifest_hash, m.name]))),
    );
    return () => clearInterval(t);
  }, []);

  if (err) return <p className="err">{err}</p>;
  if (!runs) return <p>loading…</p>;

  const studies = [...new Set(runs.map((r) => r.study ?? "ungrouped"))].sort(
    (a, b) =>
      runs.filter((r) => (r.study ?? "ungrouped") === b).length -
      runs.filter((r) => (r.study ?? "ungrouped") === a).length,
  );

  // a poll can drop a selected run (e.g. a reseeded demo), so resolve ids against the current list
  const selRuns = sel.flatMap((id) => runs.find((r) => r.run_id === id) ?? []);
  const comparable =
    selRuns.length === 2 &&
    selRuns[0].manifest_hash != null &&
    selRuns[0].manifest_hash === selRuns[1].manifest_hash;
  const toggle = (id: string) =>
    setSel((s) => {
      const live = s.filter((x) => runs.some((r) => r.run_id === x));
      return live.includes(id) ? live.filter((x) => x !== id) : [...live, id].slice(-2);
    });

  return (
    <>
      <PageHeader title="Evaluations" runs={runs}>Every model artifact evaluated on a manifest, grouped by study</PageHeader>
      <div className="select-bar" role="status">
        <span className="select-count">{selRuns.length}/2 selected</span>
        {selRuns.length ? (
          selRuns.map((r) => (
            <button key={r.run_id} className="select-chip" onClick={() => toggle(r.run_id)} aria-label={`Unselect ${runLabel(r)}`}>
              {runLabel(r)} ×
            </button>
          ))
        ) : (
          <span className="sub">Tick two runs graded on the same eval to compare them.</span>
        )}
        {selRuns.length === 1 && <span className="sub">Pick one more on the same eval.</span>}
        {selRuns.length === 2 && !comparable && (
          <span className="err">These were graded on different evals and can't be paired.</span>
        )}
        <span className="select-actions">
          {selRuns.length > 0 && <button className="theme-btn" onClick={() => setSel([])}>Clear</button>}
          {comparable ? (
            <a className="select-go" href={`#/compare?a=${selRuns[0].run_id}&b=${selRuns[1].run_id}`}>Compare selected →</a>
          ) : (
            <button className="select-go" disabled>Compare selected →</button>
          )}
        </span>
      </div>
      {studies.map((s) => (
        <section key={s}>
          <h2>
            {s}
            {s !== "ungrouped" && (
              <>
                {" "}
                <a href={`#/study?name=${s}`} className="sub">→ study</a>
              </>
            )}
          </h2>
          <table>
            <thead>
              <tr>
                <th></th>
                <th>label</th>
                <th><Tip text={GLOSSARY.pass1}>acc</Tip></th>
                <th>model</th>
                <th><Tip text={GLOSSARY.effort}>effort</Tip></th>
                <th><Tip text={GLOSSARY.k}>k</Tip></th>
                <th>manifest</th>
                <th>created</th>
                <th>run</th>
              </tr>
            </thead>
            <tbody>
              {runs
                .filter((r) => (r.study ?? "ungrouped") === s)
                .sort((x, y) => (x.train_step ?? -1) - (y.train_step ?? -1))
                .map((r) => {
                  const picked = sel.includes(r.run_id);
                  const offEval =
                    !picked && selRuns.length === 1 && selRuns[0].manifest_hash !== r.manifest_hash;
                  return (
                  <tr
                    key={r.run_id}
                    className={picked ? "row-picked" : offEval ? "row-off" : undefined}
                    title={offEval ? "Graded on a different eval than your selection" : undefined}
                  >
                    <td>
                      <input
                        type="checkbox"
                        aria-label={`Select ${runLabel(r)} to compare`}
                        checked={picked}
                        onChange={() => toggle(r.run_id)}
                      />
                    </td>
                    <td>{runLabel(r)}</td>
                    <td className="mono">
                      {r.acc != null ? `${((r.acc as number) * 100).toFixed(0)}%` : "-"}
                    </td>
                    <td className="mono" title={r.model_id as string | undefined}>
                      {shortModel((r.model_id ?? r.model) as string | undefined)}
                    </td>
                    <td>{r.effort ?? ""}</td>
                    <td>{r.k ?? ""}</td>
                    <td title={r.manifest_hash}>
                      {mNames[r.manifest_hash ?? ""] ??
                        (r.manifest_hash ?? "").slice(0, 10)}
                    </td>
                    <td className="sub">
                      {(r.created_at as string | undefined)?.slice(0, 10) ?? ""}
                    </td>
                    <td className="mono sub" title={trainTip(r)}>
                      {r.run_id.slice(0, 12)}
                    </td>
                  </tr>
                  );
                })}
            </tbody>
          </table>
        </section>
      ))}
    </>
  );
}

/** Hover text for the run id: the training knobs that produced this checkpoint. */
function trainTip(r: Run): string | undefined {
  const prov = r.provenance as Record<string, unknown> | undefined;
  if (!prov) return r.run_id;
  const tc = prov.train_config as Record<string, unknown> | undefined;
  const step = prov.train_step_measured;
  const parts = tc
    ? Object.entries(tc)
        .filter(([, v]) => v != null)
        .map(([k, v]) => `${k}=${v}`)
    : Object.entries(prov)
        .filter(([k]) => k !== "train_step_measured")
        .map(([k, v]) => `${k}=${String(v).slice(-30)}`);
  return `${r.run_id}\n${step != null ? `step ${step} · ` : ""}${parts.join(" · ")}`;
}

function shortModel(m?: string): string {
  if (!m) return "";
  if (m.startsWith("tinker://")) return m.slice(-24);
  return m.split("/").pop() ?? m;
}
