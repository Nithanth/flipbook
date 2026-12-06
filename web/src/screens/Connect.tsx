import { useEffect, useState } from "react";
import { api, type Manifest } from "../api";
import PageHeader from "../PageHeader";

const quote = (s: string) => "'" + s.replaceAll("'", "'\\''") + "'";
type Mode = "Saved checkpoints" | "During training";

export default function Connect() {
  const [mode, setMode] = useState<Mode>("Saved checkpoints");
  const [recipe, setRecipe] = useState<"SFT" | "RL">("SFT");
  const [study, setStudy] = useState("");
  const [manifest, setManifest] = useState("");
  const [manifests, setManifests] = useState<Manifest[]>([]);
  const [error, setError] = useState("");
  const [logDir, setLogDir] = useState("");
  const [baseline, setBaseline] = useState("");
  const [store, setStore] = useState("./flipbook_store");
  useEffect(() => {
    api.manifests().then(setManifests).catch(() => setError("Could not load frozen evaluations. Enter the manifest name from your store."));
  }, []);
  const saved = mode === "Saved checkpoints";
  const fields: [string, string, string][] = [
    ["Study name", study, "study"], ["Frozen evaluation", manifest, "manifest"], ["Flipbook store", store, "store"],
    saved ? ["Cookbook log directory", logDir, "log-dir"] : ["Baseline model or run", baseline, "baseline"],
  ];
  const missing = fields.filter(([, v]) => !v.trim()).map(([label]) => label);
  const ready = !missing.length;
  // empty fields render as <placeholders> so the command is visible while it is being filled in
  const sh = (v: string, ph: string) => (v.trim() ? quote(v) : `<${ph}>`);
  const python = (v: string, ph: string) => (v.trim() ? JSON.stringify(v) : `<${ph}>`);
  const track = `uv run flipbook track --manifest=${sh(manifest, "manifest")} --study=${sh(study, "study")} --store=${sh(store, "store")} --include-base`;
  const preClass = ready ? undefined : "preview-incomplete";
  const hook = recipe === "SFT" ? "infrequent_eval" : "eval";
  return (
    <section className="connect">
      <PageHeader title="Evaluate Tinker checkpoints">
        Score SFT or RL checkpoints against a baseline on the same held-out questions.
      </PageHeader>
      <p>Already have scores? <a href="#/compare">Compare evaluated runs</a>.</p>
      <div className="row" role="group" aria-label="When to evaluate">
        {(["Saved checkpoints", "During training"] as const).map(m =>
          <button key={m} aria-pressed={m === mode} onClick={() => setMode(m)}>{m}</button>)}
      </div>
      {!saved && <div className="row">
        <label>Cookbook training loop{" "}
          <select value={recipe} onChange={e => setRecipe(e.target.value === "RL" ? "RL" : "SFT")}>
            <option value="SFT">Supervised fine-tuning (SFT)</option>
            <option value="RL">Reinforcement learning (RL)</option>
          </select>
        </label>
      </div>}
      <div className="connect-fields">
        <label>Study name<input placeholder="my-experiment" value={study} onChange={e => setStudy(e.target.value)} /></label>
        <label>Frozen evaluation<input list="connect-manifests" placeholder="Manifest name" value={manifest} onChange={e => setManifest(e.target.value)} /></label>
        <datalist id="connect-manifests">{manifests.map(m => <option key={m.manifest_hash} value={m.name}>{m.n_rows} questions</option>)}</datalist>
        {saved ? <label>Cookbook log directory<input placeholder="/path/to/run" value={logDir} onChange={e => setLogDir(e.target.value)} /></label>
          : <label>Baseline model or run<input placeholder="Model ID or study/baseline" value={baseline} onChange={e => setBaseline(e.target.value)} /></label>}
        <label>Flipbook store<input value={store} onChange={e => setStore(e.target.value)} /></label>
      </div>
      {error && <p role="alert">{error}</p>}
      <p className="sub">Use the store served by this dashboard. To create a frozen evaluation, run <code>uv run flipbook freeze --help</code>.</p>
      {saved ? <>
        <h2>Evaluate saved checkpoints</h2>
        <p>Use the cookbook directory containing checkpoints.jsonl with saved sampler paths. The evaluator scores the base model and each saved checkpoint. Review the forecast before running the sampling command.</p>
        <h3>Forecast evaluation cost</h3>
        <pre className={preClass}>{`${track} --forecast -- ${sh(logDir, "log-dir")}`}</pre>
        <h3>Run the evaluation</h3>
        <pre className={preClass}>{`${track} -- ${sh(logDir, "log-dir")}`}</pre>
      </> : <>
        <h2>Attach the checkpoint evaluator</h2>
        <p>Before starting your recipe, add this evaluator and merge the settings into your cookbook config. It samples the baseline and checkpoints using your Tinker account.</p>
        <pre className={preClass}>{`from flipbook.evaluator import RegressionEvaluator
from flipbook.store import Store

evaluator = RegressionEvaluator(
    study=${python(study, "study")}, manifest=${python(manifest, "manifest")},
    baseline=${python(baseline, "baseline")}, store=Store(${python(store, "store")}),
    eval_every=8, diverge=False, effort_pair=None,
)

# Apply these settings to your recipe config.
# Append the builder if your recipe already has evaluators.
${hook}_every = 8
save_every = 8
${recipe === "SFT" ? "infrequent_evaluator_builders" : "evaluator_builders"} = [lambda: evaluator]`}</pre>
      </>}
      {ready ? <p>After the first results are written, <a href={`#/study?name=${encodeURIComponent(study)}`}>open the regression study</a> to inspect score changes and individual answers.</p>
        : <p className="sub" role="status">Preview - fill in {missing.join(", ")} to replace the &lt;placeholders&gt; before copying.</p>}
    </section>
  );
}
