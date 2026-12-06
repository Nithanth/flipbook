import { useEffect, useState } from "react";
import { api, type TokenTrace, type PairReport, type RowDetail, type RowSample } from "./api";
import Md from "./Md";
import Tip from "./Tip";
import { firstDivPos, traceTokens, Trace } from "./Trace";

/** One question's outputs under both runs, plus where the checkpoint's tokens diverge. Used by Compare and the Study panel. */
export default function RowPanel({
  pair,
  row,
  labelA,
  labelB,
}: {
  pair: PairReport;
  row: string;
  labelA: string;
  labelB: string;
}) {
  const [d, setD] = useState<RowDetail | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [trace, setTrace] = useState<{ sample: number; t: TokenTrace } | null>(null);
  const toks = trace && traceTokens(trace.t);
  // different renderers → no shared vocabulary, so per-token views are meaningless
  const tokenViews = pair.comparability?.token_views !== false;
  useEffect(() => {
    setD(null);
    setErr(null);
    api.compareRow(pair.run_a, pair.run_b, row).then(setD).catch((e) => setErr(String(e)));
  }, [pair.run_a, pair.run_b, row]);
  useEffect(() => {
    setTrace(null);
    let active = true;
    if (!tokenViews) return;
    // the scorer traces the lowest clean sample, not always 0; no divergence
    // computed for this pair or question → the section just stays out
    api
      .divergence(pair.run_a, pair.run_b)
      .then((rows) => {
        const hit = rows.find((r) => r.row_id === row);
        if (!hit) return;
        return api.divergenceTrace(pair.run_a, pair.run_b, row, hit.sample_idx)
          .then((t) => { if (active) setTrace({ sample: hit.sample_idx, t }); });
      })
      .catch(() => {});
    return () => { active = false; };
  }, [pair.run_a, pair.run_b, row, tokenViews]);

  if (err) return <p className="err">{err}</p>;
  if (!d) return <p className="sub">loading…</p>;

  const divPos = toks ? firstDivPos(toks.map((t) => t.d)) : null;
  const q = [...d.question].reverse().find((m) => m.role === "user")?.content ?? "";
  return (
    <div>
      <div className="qtext"><Md text={q} /></div>
      <div className="sub">expected answer: {d.answer}</div>
      <div className="outputs">
        {/* cells emit in row order so sample i of each run shares a grid row */}
        <div className="mini-label">
          {labelA}
          {d.k_a != null ? ` · ${d.k_a} sample${d.k_a === 1 ? "" : "s"}` : ""}
        </div>
        <div className="mini-label">
          {labelB}
          {d.k_b != null ? ` · ${d.k_b} sample${d.k_b === 1 ? "" : "s"}` : ""}
        </div>
        {Array.from({ length: Math.max(d.a.length, d.b.length) }, (_, i) =>
          [d.a[i], d.b[i]].map((s, side) =>
            s ? (
              <SampleView key={`${i}${side}`} s={s} />
            ) : (
              <div key={`${i}${side}`} className="sub" style={{ opacity: 0.5 }}>
                (no sample {i})
              </div>
            ),
          ),
        )}
      </div>
      {toks && (
        <div style={{ marginTop: 12 }}>
          <div className="mini-label">
            where ckpt diverges on base's trace (sample {trace.sample})
          </div>
          <Trace tokens={toks} reason={trace.t.reason} mark={divPos} />
          <div className="sub" style={{ marginTop: 6 }}>
            {toks.length.toLocaleString()} tokens · Σ{" "}
            {toks.reduce((a, t) => a + t.d, 0).toFixed(1)} nats
            {divPos != null
              ? ` · first divergence at token ${divPos.toLocaleString()}`
              : ""}
          </div>
        </div>
      )}
      {toks ? (
        <div className="sub">
          <a
            href={`#/divergence?base=${pair.run_a}&ckpt=${pair.run_b}&row=${encodeURIComponent(row)}&sample=${trace.sample}`}
          >
            view divergence trace →
          </a>
        </div>
      ) : !tokenViews ? (
        <div className="sub">per-token divergence unavailable: different renderers</div>
      ) : null}
    </div>
  );
}

const TAIL = 1200;

/** Last ~TAIL chars, cut at a paragraph break so a math block isn't split. */
function tail(text: string): string {
  const from = text.length - TAIL;
  const brk = text.indexOf("\n\n", from);
  return text.slice(brk >= 0 && brk - from <= 600 ? brk + 2 : from);
}

function clamp(s: string, n: number): string {
  if (s.length <= n) return s;
  let cut = s.slice(0, n - 1);
  // never leave an open math delimiter - the tail would render raw LaTeX
  const nOpen = (str: string, a: string, b: string) =>
    (str.split(a).length - 1) - (str.split(b).length - 1);
  const nDollar = (cut.match(/\$/g) ?? []).length;
  if (nDollar % 2 === 1 || nOpen(cut, "\\(", "\\)") > 0 || nOpen(cut, "\\[", "\\]") > 0) {
    cut = cut.slice(
      0,
      Math.max(cut.lastIndexOf("$"), cut.lastIndexOf("\\("), cut.lastIndexOf("\\["), 0),
    );
  }
  if (/\\[a-zA-Z]*$/.test(cut)) cut = cut.replace(/\\[a-zA-Z]*$/, "");
  return `${cut.trimEnd()}…`;
}

function SampleView({ s }: { s: RowSample }) {
  const [full, setFull] = useState(false);
  const [think, setThink] = useState(false);
  const ok = s.verdict === 1;
  const text = s.text_clean ?? s.text.replace(/<\|[^|>]+\|>/g, "").trim();
  const empty = text.length === 0;
  const long = text.length > TAIL;
  const shown = long && !full ? tail(text) : text;
  const thinking = s.thinking ?? "";
  if (empty) {
    return (
      <div style={{ marginBottom: 10 }}>
        <div>
          <span className="badge neg">✗ empty</span>{" "}
          <span className="sub">
            {s.gen_tokens.toLocaleString()} token{s.gen_tokens === 1 ? "" : "s"} · empty
            response - the model emitted only the end-of-message token
          </span>
        </div>
        <div className="togglerow">
          <button className="theme-btn" style={{ visibility: "hidden" }}>&nbsp;</button>
        </div>
        <div className="outtext"><span className="muted">(no output)</span></div>
      </div>
    );
  }
  return (
    <div style={{ marginBottom: 10 }}>
      <div>
        <span className={`badge ${ok ? "pos" : "neg"}`}>
          {ok ? "✓ correct" : `✗ ${(s.failure_kind ?? "wrong").replace(/_/g, " ")}`}
        </span>{" "}
        <span className="sub">
          <Tip text="tokens the model generated for this sample, thinking included. The text shown is only the final message; the thinking is below it.">
            {s.gen_tokens.toLocaleString()} tokens incl. thinking
          </Tip>
          {" · "}
          <Tip text="stop reason: 'stop' = ended naturally at a message boundary, 'length' = hit the max-token cap mid-thought (truncated)">
            {s.stop_reason === "length" ? "truncated at cap" : "ended naturally"}
          </Tip>
          {" · "}
          <Tip text="the final answer the grader extracted from the text, shown literally - the verdict compares it to the expected answer numerically, so '050' == '50'">
            extracted: <span className="ext" title={s.extracted ?? undefined}>{clamp(s.extracted ?? "-", 40)}</span>
          </Tip>
          {s.grade_note && (
            <>
              {" · "}
              <Tip text="what the grader reported - for custom graders and judges this is the reason the verdict was given">
                <span className="muted" title={s.grade_note}>{clamp(s.grade_note, 50)}</span>
              </Tip>
            </>
          )}
        </span>
      </div>
      {/* reserved row: every cell gets one toggles line so paired boxes
          stay aligned whether or not buttons apply */}
      <div className="togglerow">
        <button
          className="theme-btn"
          style={{ visibility: long ? "visible" : "hidden" }}
          onClick={() => setFull(!full)}
        >
          {full ? "show tail" : `show full (${text.length.toLocaleString()} chars)`}
        </button>
        <button
          className="theme-btn"
          style={{ visibility: thinking.length > 0 ? "visible" : "hidden" }}
          onClick={() => setThink(!think)}
        >
          {think ? "hide thinking" : `thinking (${thinking.length.toLocaleString()} chars)`}
        </button>
      </div>
      <div className="outtext"><Md text={shown} /></div>
      {think && thinking.length > 0 && (
        <div className="outtext thinking"><Md text={thinking} /></div>
      )}
    </div>
  );
}
