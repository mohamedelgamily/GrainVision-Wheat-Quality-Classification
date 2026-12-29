import { useEffect, useRef, useState } from "react";
import type { DragEvent } from "react";
import { createRoot } from "react-dom/client";
import {
  ArrowDown, ArrowRight, ArrowUpRight, Check, ChevronDown, CircleAlert, Clock3, Eye, EyeOff,
  FlaskConical, Image as ImageIcon, Layers3, ScanLine, ShieldCheck, Sparkles, UploadCloud, Wheat, X,
} from "lucide-react";
import "./style.css";

const classes = ["Healthy", "Unhealthy", "FDK"] as const;
type Label = typeof classes[number];
const labels: Record<Label, string> = {
  Healthy: "Healthy appearance", Unhealthy: "Unhealthy appearance", FDK: "Fusarium-damaged appearance",
};
type Example = { id: number; label: Label; available: boolean };
type Source = { title: string; url: string; file?: File; example?: Example };
type Analysis = {
  model: string; champion: string; review: boolean; comparison: Record<string,Record<Label,number>>; label: Label; scores: Record<Label, number>; duration_ms: number; features: Record<string, number>;
  stages: Record<"view" | "mask" | "foreground", string>;
};
type Explanation = { label: Label; probability: number; heat: string; overlay: string; inside: number|null };
type Model = { ready: boolean; model?: string; version?: string };
const pct = (v: number) => (v * 100).toFixed(1) + "%";
const classesCss = (v: Label) => v.toLowerCase();
const sampleUrl = (v: Example) => `/api/examples/${v.id}/image`;
const message = (error: unknown) => error instanceof Error ? error.message : "Inspection failed. Try again.";

async function call<T>(source: Source, operation: "analyze" | "explain", signal: AbortSignal): Promise<T> {
  const path = source.example ? `/api/examples/${source.example.id}/${operation}` : `/api/inspection/${operation}`;
  const response = await fetch(path, {method: "POST", body: source.file, signal});
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The request could not be completed.");
  return data;
}

function Visual({url, alt, hidden}: {url: string; alt: string; hidden: boolean}) {
  return hidden ? <div className="redacted"><EyeOff size={22}/><span>Image hidden</span></div> : <img src={url} alt={alt}/>;
}

function ExplanationView({data,hidden}: {data: Explanation; hidden:boolean}) {
  return <><div className="stages">{[["Grad-CAM heatmap",data.heat],["Grad-CAM overlay",data.overlay]].map(([title,url]) =>
    <figure key={title}><Visual url={url} hidden={hidden} alt={title}/><figcaption>{title}</figcaption></figure>)}</div>
    <p>Warm regions contributed positively to the CNN score for {labels[data.label].toLowerCase()}. {data.inside === null ? "No positive activation was measured." : pct(data.inside)+" of positive activation lies inside the kernel mask."} The map has coarse spatial resolution and cannot locate disease.</p></>;
}

function GrainVision() {
  const [examples, setExamples] = useState<Example[]>([]);
  const [model, setModel] = useState<Model>();
  const [source, setSource] = useState<Source>();
  const [result, setResult] = useState<Analysis>();
  const [explanation, setExplanation] = useState<Explanation>();
  const [busy, setBusy] = useState<"analyze" | "explain">();
  const [error, setError] = useState("");
  const [explainError, setExplainError] = useState("");
  const [showExplanation, setShowExplanation] = useState(false);
  const [showProcessing, setShowProcessing] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [hidden, setHidden] = useState(false);
  const picker = useRef<HTMLInputElement>(null);
  const about = useRef<HTMLDialogElement>(null);
  const resultPanel = useRef<HTMLElement>(null);
  const request = useRef<AbortController | undefined>(undefined);

  useEffect(() => {
    const load = (path: string) => fetch(path).then(r => { if (!r.ok) throw new Error(); return r.json(); });
    void load("/api/status").then(setModel).catch(() => setModel({ready: false}));
    void load("/api/examples").then(setExamples).catch(() => setExamples([]));
    return () => request.current?.abort();
  }, []);
  useEffect(() => () => { if (source?.file) URL.revokeObjectURL(source.url); }, [source]);

  function reset(next?: Source) {
    request.current?.abort();
    setBusy(undefined); setSource(next); setResult(undefined); setExplanation(undefined);
    setError(""); setExplainError(""); setShowExplanation(false); setShowProcessing(false);
    if (picker.current) picker.current.value = "";
  }

  function upload(file?: File) {
    if (!file) return;
    if (file.size > 12 * 1024 * 1024 || !/\.(jpe?g|png)$/i.test(file.name)) {
      reset();
      setError("Choose a JPEG or PNG image smaller than 12 MiB.");
      return;
    }
    reset({title: file.name, file, url: URL.createObjectURL(file)});
  }

  function select(example: Example) {
    reset({title: `Development sample ${example.id + 1}`, url: sampleUrl(example), example});
    document.getElementById("inspection")?.scrollIntoView({block: "nearest"});
  }

  async function run() {
    if (!source || busy) return;
    const controller = new AbortController();
    request.current = controller;
    setBusy("analyze"); setError(""); setResult(undefined); setExplanation(undefined); setExplainError("");
    setShowExplanation(false); setShowProcessing(false);
    try {
      const data = await call<Analysis>(source, "analyze", controller.signal);
      if (!controller.signal.aborted) {
        setResult(data);
        window.requestAnimationFrame(() => resultPanel.current?.scrollIntoView({block: "nearest", behavior: "smooth"}));
      }
    } catch (cause) {
      if (!controller.signal.aborted) setError(message(cause));
    } finally {
      if (!controller.signal.aborted) setBusy(undefined);
    }
  }

  async function explain() {
    setShowExplanation(!showExplanation);
    if (showExplanation || explanation || !source || !result || busy) return;
    const controller = new AbortController();
    request.current = controller;
    setBusy("explain"); setExplainError("");
    try {
      const data = await call<Explanation>(source, "explain", controller.signal);
      if (data.label !== result.label || Math.abs(data.probability - result.scores[result.label]) > 1e-6) {
        throw new Error("The explanation did not match this inspection.");
      }
      if (!controller.signal.aborted) setExplanation(data);
    } catch (cause) {
      if (!controller.signal.aborted) setExplainError(message(cause));
    } finally {
      if (!controller.signal.aborted) setBusy(undefined);
    }
  }

  function drop(event: DragEvent) {
    event.preventDefault(); setDragging(false); upload(event.dataTransfer.files[0]);
  }

  return <>
    <a className="skip" href="#inspection">Skip to inspection</a>
    <header className="topbar"><div className="shell nav">
      <a className="brand" href="#top" aria-label="GrainVision home"><span className="brand-icon"><Wheat size={22}/></span><span>GrainVision</span></a>
      <nav aria-label="Main navigation"><a href="#inspection" aria-current="page">Inspection</a><a href="#examples">Examples</a>
        <button className="nav-link" onClick={() => about.current?.showModal()}>About</button></nav>
      <div className="affiliation"><img src="/ngu-logo.png" alt="NGU"/><span>New Giza<br/>University</span></div>
    </div></header>

    <main id="top" className="shell">
      <section className="hero" aria-labelledby="title">
        <div className="hero-copy">
          <p className="eyebrow"><Wheat size={15}/> AI-Powered Wheat Inspection</p>
          <h1 id="title">Inspect a kernel.</h1>
          <p>Analyze a wheat conveyor capture and see the appearance scores, segmentation, and visual evidence behind its classification.</p>
          <a href="#inspection" className="hero-action">Start inspection <ArrowDown size={15}/></a>
        </div>
      </section>

      <section className="inspection" id="inspection" aria-labelledby="inspect-title">
        <div className="section-heading"><div><p className="overline">Inspection workspace</p><h2 id="inspect-title">Kernel inspection</h2></div>
          <span className={`readiness ${model?.ready ? "ready" : ""}`}><i/>{model ? model.ready ? "Model ready" : "Model unavailable" : "Checking model"}</span></div>
        <div className="workbench">
          <div className="upload-card">
            <div className="card-heading"><UploadCloud size={19}/><h3>Image input</h3></div>
            <input type="file" accept="image/jpeg,image/png" ref={picker} aria-label="Upload a kernel image"
              className="visually-hidden" tabIndex={-1} onChange={e => upload(e.currentTarget.files?.[0])}/>
            <button className={`dropzone ${dragging ? "dragging" : ""}`} onClick={() => picker.current?.click()}
              onDragOver={e => {e.preventDefault(); setDragging(true);}} onDragLeave={() => setDragging(false)} onDrop={drop}>
              <span className="drop-icon"><UploadCloud size={23}/></span>
              <strong>{source ? "Replace image" : "Drop a kernel image here"}</strong>
              <span>or <b>browse files</b></span>
              <small>JPEG or PNG · up to 12 MiB</small>
            </button>
            {error && <div className="issue" role="alert"><CircleAlert size={18}/>{error}</div>}
            <p className="input-note"><ShieldCheck size={16}/> Use a single-kernel WheatSeedBelt-style conveyor capture.</p>
            <button className="button primary analyze" disabled={!source || !!busy || model?.ready === false} onClick={run}>
              {busy === "analyze" ? <><span className="spinner"/> Analyzing…</> : <><ScanLine size={18}/> Analyze Kernel <ArrowRight size={16}/></>}
            </button>
          </div>

          <div className="preview-card">
            <div className="card-heading"><ImageIcon size={19}/><h3>Image preview</h3>{source && <button className="icon-button" onClick={() => reset()} aria-label="Remove image"><X size={17}/></button>}</div>
            <div className={`preview ${source ? "has-image" : ""}`}>
              {source ? <Visual url={source.url} alt="Selected kernel capture" hidden={hidden}/> :
                <div className="empty"><span className="focus-frame"><ScanLine size={32}/></span><strong>No image selected</strong><span>Upload a capture or choose an example below.</span></div>}
            </div>
            {source && <div className="preview-meta"><span>{source.title}</span>
              {source.example && <span className={`reference ${classesCss(source.example.label)}`}>Reference · {labels[source.example.label]}</span>}</div>}
          </div>
        </div>
      </section>

      {result && source && <section className="results" ref={resultPanel} aria-labelledby="result-title">
        <div className="section-heading"><div><p className="overline">Inspection complete</p><h2 id="result-title">Classification result</h2></div>
          <button className="button secondary" onClick={() => {reset(); document.getElementById("inspection")?.scrollIntoView();}}>Inspect Another Kernel <ArrowRight size={16}/></button>
        </div>
        <div className="result-grid">
          <article className={`result-main ${classesCss(result.label)}`}>
            <div className="result-top"><span><ScanLine size={18}/> Predicted appearance</span><Check size={18}/></div>
            <h3>{labels[result.label]}</h3>
            <p className="result-prob">{pct(result.scores[result.label])}</p><p className="score-caption">Model-estimated probability</p>
            <p>{result.model} · {result.model === result.champion ? "Overall champion" : "Validation-selected CNN"}</p><strong>{result.review ? "Manual review indicated" : "Meets validation confidence threshold"}</strong>{source.example && <p className="reference-label">Expert reference · {labels[source.example.label]}</p>}
            <div className="timing"><Clock3 size={15}/>{Math.round(result.duration_ms)} ms · Preprocessing passed</div>
          </article>
          <article className="result-chart"><h3>Appearance scores</h3>
            {classes.map(label => <div className={`probability ${classesCss(label)}`} key={label}>
              <div><span>{labels[label]}</span><strong data-label={label}>{pct(result.scores[label])}</strong></div>
              <div className="score-track"><i style={{width: pct(result.scores[label])}}/></div>
            </div>)}
            <p className="input-note"><CircleAlert size={16}/> Appearance scores are for research use. Food safety, biological diagnosis, and commercial grade require separate validation.</p>
          </article>
        </div>
        <div className="result-tools"><details className="tool-content"><summary>Compare CNN predictions</summary>{Object.entries(result.comparison).map(([name,probs])=><p key={name}><strong>{name}</strong> · {classes.map(k=>labels[k]+" "+pct(probs[k])).join(" · ")}</p>)}</details>
          <button className="tool-toggle" onClick={() => setShowProcessing(!showProcessing)} aria-expanded={showProcessing}>
            <span><Layers3 size={19}/> View image processing</span><ChevronDown className={showProcessing ? "rotate" : ""} size={18}/>
          </button>
          {showProcessing && <div className="tool-content" id="processing">
            <div className="stages">
              {([["Original capture",source.url],["Detected direct view",result.stages.view],["Segmentation mask",result.stages.mask],["Processed kernel",result.stages.foreground]] as const)
                .map(([title,url]) => <figure key={title}><Visual url={url} alt={title} hidden={hidden && title !== "Segmentation mask"}/><figcaption>{title}</figcaption></figure>)}
            </div>
            
          </div>}
          <button className="tool-toggle" onClick={explain} aria-expanded={showExplanation} disabled={busy === "explain"}>
            <span><Sparkles size={19}/> Why this prediction?</span><ChevronDown className={showExplanation ? "rotate" : ""} size={18}/>
          </button>
          {showExplanation && <div className="tool-content" id="explanation">
            {busy === "explain" && <div className="busy" role="status"><span className="spinner"/> Calculating Grad-CAM…</div>}
            {explainError && <p className="issue" role="alert">{explainError}</p>}
            {explanation && <ExplanationView data={explanation} hidden={hidden}/>}
          </div>}
        </div>
      </section>}

      <section className="gallery" id="examples" aria-labelledby="examples-title">
        <div className="section-heading"><div><p className="overline">Development samples</p><h2 id="examples-title">Try a real example</h2></div>
          <span className="muted gallery-meta">Expert-labeled conveyor captures</span></div>
        <div className="gallery-grid">
          {[...examples].sort((a,b) => classes.indexOf(a.label)-classes.indexOf(b.label)).map(example =>
            <button key={example.id} className="sample" disabled={!example.available} aria-pressed={source?.example?.id === example.id}
              onClick={() => select(example)}>
              <div className="sample-image">{example.available ? <Visual url={sampleUrl(example)} alt={`${labels[example.label]} reference capture`} hidden={hidden}/> :
                <div className="redacted"><ImageIcon size={24}/><span>Local image unavailable</span></div>}</div>
              <span className="sample-body"><span><small>Expert reference</small><strong>{labels[example.label]}</strong></span><ArrowUpRight size={17}/></span>
            </button>)}
          {examples.length === 0 && <p className="muted">Examples require the local WheatSeedBelt capture cache. You can upload a compatible image.</p>}
        </div>
      </section>
    </main>

    <footer className="footer"><div className="shell footer-row">
      <div><Wheat size={17}/><span>GrainVision</span><small>New Giza University</small></div>
      <button className="text-button" aria-pressed={hidden} onClick={() => setHidden(!hidden)}>{hidden ? <Eye size={15}/> : <EyeOff size={15}/>}
        {hidden ? "Show sample images" : "Hide sample images"}</button>
    </div></footer>

    <dialog ref={about} className="about" onClick={e => {if(e.target === e.currentTarget) about.current?.close();}} aria-labelledby="about-title">
      <div className="about-body">
        <button autoFocus className="icon-button close" aria-label="Close about" onClick={() => about.current?.close()}><X size={20}/></button>
        <div className="about-icon"><FlaskConical size={21}/></div><p className="overline">New Giza University · Selected Topics</p>
        <h2 id="about-title">About GrainVision</h2>
        <p>Grain Quality and Seed Grading Using Machine Learning</p>
        <p><strong>Mohamed Elgamily</strong> · 202300465<br/><strong>Ibrahim Shalaby</strong> · 202301022</p>
        <h3>Dataset and deployment</h3>
        <p>WheatSeedBelt describes 40,420 images, including 3,923 expert-labeled captures. The supervised study retained 3,311. The inspection view uses the highest-ranked validation CNN for its prediction and Grad-CAM. The overall champion is selected across the classical and CNN candidates.</p>
        <p>Supports single-kernel images from the released conveyor setup. Other devices, farms, and commercial grading require independent validation.</p>
        <div className="about-links"><a href="https://doi.org/10.1109/ICCVW60793.2023.00073" target="_blank" rel="noreferrer">WheatSeedBelt paper <ArrowUpRight size={15}/></a>
          <a href="http://127.0.0.1:5003" target="_blank" rel="noreferrer">Local MLflow <ArrowUpRight size={15}/></a></div>
        <p className="credit">Wheat photograph by <a href="https://commons.wikimedia.org/wiki/File:Wheat_on_filed.jpeg" target="_blank" rel="noreferrer">Cynthla</a> · CC0.</p>
      </div>
    </dialog>
  </>;
}

createRoot(document.getElementById("root")!).render(<GrainVision/>);
