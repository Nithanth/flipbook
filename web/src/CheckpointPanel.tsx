import { useEffect, useRef, useState } from "react";
import { api, type PairReport, type Run } from "./api";
import Md from "./Md";
import RowPanel from "./RowPanel";
import { runLabel } from "./runLabel";

export type Against = "prev" | "base";

/** Side panel for one checkpoint on the Study page: what changed against the previous checkpoint (or the baseline). */
export default function CheckpointPanel({
  runs,
  step,
  against,
  setAgainst,
  openRow,
  setOpenRow,
  onClose,
}: {
  runs: Run[];
  step: number;
  against: Against;
  setAgainst: (a: Against) => void;
  openRow: string | null;
  setOpenRow: (row: string | null) => void;
  onClose: () => void;
}) {
  // a checkpoint names its baseline in provenance; fall back to the study's unstepped run
  const atStep = runs.filter((r) => r.train_step === step);
  const named = (r?: Run) => {
    const id = (r?.provenance as { baseline_run_id?: string } | undefined)?.baseline_run_id;
    return id ? runs.find((x) => x.run_id === id) : undefined;
  };
  const fallbackBase = runs.find((r) => r.train_step == null);
  // the run the Study chart plots at this step: the evaluator charts the
  // baseline's effort (its first configured one), else the first finished run
  const done = atStep.filter((r) => r.state !== "running");
  const run = done.find((r) => r.effort === (named(r) ?? fallbackBase)?.effort) ?? done[0] ?? atStep[0];
  const base = named(run) ?? fallbackBase;
  const prev = runs
    .filter((r) => r.train_step != null && r.train_step < step && r.effort === run?.effort && r.study === run?.study)
    .sort((x, y) => y.train_step! - x.train_step!)[0];
  // the first checkpoint has no previous one, so it compares against the baseline
  const other = against === "prev" ? (prev ?? base) : base;
  const [res, setRes] = useState<{ key: string; pair?: PairReport; err?: string } | null>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const onCloseRef = useRef(onClose);
  useEffect(() => {
    onCloseRef.current = onClose;
  });

  useEffect(() => {
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onCloseRef.current();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // keyed on ids: the Study page re-polls its runs, which must not refetch or flash the pair
  const a = other?.run_id;
  const b = run?.run_id;
  const key = `${a}|${b}`;
  useEffect(() => {
    if (!a || !b) return;
    let active = true;
    api.compare(a, b)
      .then((p) => active && setRes({ key, pair: p }))
      .catch((e) => active && setRes({ key, err: String(e) }));
    return () => { active = false; };
  }, [a, b, key]);
  const pair = res?.key === key ? res.pair ?? null : null;
  const err = res?.key === key ? res.err ?? null : null;

  const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
  const cmp = a && b ? `#/compare?a=${a}&b=${b}` : null;
  return (
    <aside className={openRow ? "side-panel wide" : "side-panel"} aria-label={`step ${step} changes`}>
      <header>
        <div>
          <div className="mini-label">checkpoint</div>
          <h2>step {step}</h2>
        </div>
        <button ref={closeRef} className="theme-btn" onClick={onClose} aria-label="close panel">✕</button>
      </header>
      {!run ? <p className="sub">no eval run at this step</p> : !other ? <p className="sub">no baseline run to compare against</p> : <>
        <div className="seg" role="group" aria-label="compare against">
          <button aria-pressed={against === "prev"} disabled={!prev} onClick={() => setAgainst("prev")}>
            vs previous{prev ? ` (${runLabel(prev)})` : ""}
          </button>
          <button aria-pressed={against === "base"} disabled={!base} onClick={() => setAgainst("base")}>
            vs baseline
          </button>
        </div>
        {err && <p className="err">{err}</p>}
        {!pair && !err && <p className="sub">loading…</p>}
        {pair && <>
          <div className="side-score">
            <strong>{pct(pair.acc_a)} <i>→</i> {pct(pair.acc_b)}</strong>
            <span className="sub">{runLabel(other)} → {runLabel(run)} · {pair.n_pairs} questions</span>
          </div>
          <dl className="side-counts">
            <div><dt>Regressed</dt><dd className="neg">{pair.agreement.a_only}</dd></div>
            <div><dt>Improved</dt><dd className="pos">{pair.agreement.b_only}</dd></div>
            <div><dt>Same</dt><dd>{pair.agreement.both_right + pair.agreement.both_wrong}</dd></div>
          </dl>
          <h3>Changed questions ({pair.flips.length})</h3>
          {pair.flips.length === 0 ? <p className="sub">no question changed its majority outcome</p> : (
            <ul className="side-flips">
              {pair.flips.map((f) => (
                <li key={f.row_id} className={f.kind}>
                  <button className="flip-btn" aria-expanded={openRow === f.row_id} onClick={() => setOpenRow(openRow === f.row_id ? null : f.row_id)}>
                    <span className="flip-kind">{openRow === f.row_id ? "▾" : "▸"} {f.kind}{f.hard ? " (hard)" : ""} · {f.p_a.toFixed(2)} → {f.p_b.toFixed(2)}</span>
                    {openRow === f.row_id ? null : f.q ? <div className="qcell-md"><Md text={f.q} /></div> : <span className="mono">{f.row_id}</span>}
                  </button>
                  {openRow === f.row_id && (
                    <div className="side-row">
                      <RowPanel pair={pair} row={f.row_id} labelA={runLabel(other)} labelB={runLabel(run)} />
                    </div>
                  )}
                </li>
              ))}
            </ul>
          )}
        </>}
        {cmp && <div className="side-links"><a href={cmp}>Open in Compare →</a><a href={`${cmp}&investigate=1`}>Investigate →</a></div>}
      </>}
    </aside>
  );
}
