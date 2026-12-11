# src/ui/app.py — Streamlit front end for the multi-agent scRNA-seq RAG pipeline
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # make 'src' importable

import pandas as pd
import requests
import streamlit as st

from src.config.settings import settings
from src.ui import api_client as api

st.set_page_config(page_title=settings.app_name, page_icon="🧬", layout="wide")
ROOT = Path(__file__).resolve().parents[2]
TISSUES = ["PBMC", "pancreas", "lung", "bone_marrow", "general"]
SPECIES = ["human", "mouse"]

st.markdown("""
<style>
:root{--ink:#191919;--ink2:#5c5c5c;--line:#e6e6e6;--brand:#1F3A5F;--accent:#2E6E6A;
      --ok:#0a7a2f;--okbg:#e8f5ec;--warn:#8a5a00;--warnbg:#fff4dc;--bad:#b42318;--badbg:#fdecea}
.block-container{padding-top:1.4rem;max-width:1200px}
.hero{background:linear-gradient(90deg,#2E6E6A,#1F3A5F);padding:18px 24px;border-radius:12px;color:#fff;margin-bottom:16px}
.hero h1{margin:0;font-size:24px}.hero p{margin:6px 0 0;opacity:.9;font-size:14px}
.card{border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:6px 0;background:#fff}
.card h4{margin:0 0 6px;font-size:15px}.muted{color:var(--ink2);font-size:13px}
.verdict{border-radius:10px;padding:12px 16px;margin:8px 0;font-size:15px}
.v-ok{background:var(--okbg);color:var(--ok);border:1px solid #b7dfc4}
.v-warn{background:var(--warnbg);color:var(--warn);border:1px solid #f0d58f}
.v-bad{background:var(--badbg);color:var(--bad);border:1px solid #f3b8b2}
.pill{display:inline-block;padding:1px 9px;border-radius:999px;font-size:12px;font-weight:600}
.p-HIGH{background:var(--okbg);color:var(--ok)}.p-MED{background:var(--warnbg);color:var(--warn)}.p-LOW{background:var(--badbg);color:var(--bad)}
.step{display:inline-block;padding:4px 10px;margin:2px;border-radius:6px;background:#f2f4f5;color:var(--ink2);font-size:13px}
.step.done{background:#e4efee;color:#2E6E6A;font-weight:600}
.quote{border-left:3px solid #2E6E6A;padding:6px 10px;background:#f7faf9;font-size:13px;margin:4px 0}
</style>""", unsafe_allow_html=True)

ss = st.session_state
for k, v in {"job_id": None, "file_id": None, "context": {}, "paper_result": None}.items():
    ss.setdefault(k, v)

# ------------------------------------------------------------------ sidebar
st.sidebar.markdown(f"### 🧬 {settings.app_name}")
PAGES = ["Home", "Analyse data", "Progress", "Results", "Evidence & decisions", "Check a paper", "Review", "Report"]
# shareable links: ?job=<id>&page=Results opens a finished job directly
qp = st.query_params
if qp.get("job") and not ss.job_id:
    ss.job_id = qp.get("job")
ss.setdefault("nav", qp.get("page") if qp.get("page") in PAGES else "Home")
if "_goto" in ss:                       # pending automatic move, applied before the widget is drawn
    ss.nav = ss.pop("_goto")
page = st.sidebar.radio("Navigate", PAGES, key="nav", label_visibility="collapsed")

if page != "Home" and not api.alive():
    st.error(f"The analysis server is not running (nothing answers at {settings.api_base_url}).")
    st.markdown("Start it in a separate PowerShell window from the project folder, wait for "
                "*Application startup complete*, then reload this page:")
    st.code("venv\\Scripts\\python -m uvicorn src.api.main:app --port 8000", language="powershell")
    st.caption("With Phoenix tracing (Phoenix must be running): put `$env:TRACING=\"1\";` in front. See docs/DEMO.md.")
    st.stop()


def goto(target: str) -> None:
    """Move the user to the next page of the flow."""
    ss._goto = target
    st.rerun()


def next_button(target: str, label: str | None = None) -> None:
    st.divider()
    if st.button(label or f"Next: {target} →", type="primary", use_container_width=True, key=f"next_{target}"):
        goto(target)
if ss.job_id:
    try:
        s = api.status(ss.job_id)
        st.sidebar.markdown(f"**Current job** `{ss.job_id}`")
        st.sidebar.progress(s.get("progress", 0) / 100.0, text=s.get("status", ""))
    except Exception:
        st.sidebar.warning("API not reachable")
else:
    st.sidebar.caption("No job yet. Start on **Analyse data**.")
st.sidebar.divider()
st.sidebar.caption("LLMs run locally (Ollama). Traces: Phoenix at http://localhost:6006 when TRACING=1.")


def pill(conf: str) -> str:
    return f'<span class="pill p-{conf}">{conf}</span>'


def guard_done() -> bool:
    if not ss.job_id:
        st.info("Run a dataset first on **Analyse data**.")
        return False
    s = api.status(ss.job_id)
    if s["status"] == "failed":
        st.error(f"The run failed: {s.get('error') or s.get('message')}")
        return False
    if s["status"] != "done":
        goto("Progress")                  # results not ready: show the live progress instead
    return True


def results() -> dict:
    if "results_cache" not in ss or ss.get("results_for") != ss.job_id:
        ss.results_cache, ss.results_for = api.results(ss.job_id), ss.job_id
    return ss.results_cache


def resolution_panel(d: dict) -> None:
    """How the resolution was chosen: stability curve, published values, alternatives with re-run."""
    rc, lc = d.get("resolution_choice") or {}, d.get("literature_check") or {}
    st.markdown("#### How the resolution was chosen")
    if rc.get("method") == "chosen by user":
        st.info(f"You chose resolution {rc['resolution']:g} (the data-driven choice is in the earlier run).")
    if not rc.get("grid_scores"):
        if lc.get("message"):
            st.caption(lc["message"])
        return
    import plotly.graph_objects as go
    xs = sorted(float(k) for k in rc["grid_scores"])
    ys = [rc["grid_scores"][str(x)] if str(x) in rc["grid_scores"] else rc["grid_scores"][x] for x in xs]
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines+markers", name="stability", line={"width": 2},
                               marker={"size": 8}, hovertemplate="resolution %{x:g}<br>stability %{y:.3f}<extra></extra>"))
    fig.add_vline(x=rc["resolution"], line_dash="dot", annotation_text=f"chosen {rc['resolution']:g}")
    src = lc.get("sources") or {}
    lit = ([("verified", v["value"], v.get("title")) for v in src.get("verified", [])]
           + [("indexed", v["value"], v.get("title")) for v in src.get("indexed", [])]
           + [("live (unverified)", f["value"], f.get("title")) for f in (src.get("live") or {}).get("findings", [])])
    y0 = min(ys) - 0.03
    for i, name in enumerate(["verified", "indexed", "live (unverified)"]):
        pts = [(v, t) for s, v, t in lit if s == name]
        if pts:
            fig.add_trace(go.Scatter(x=[min(max(v, 0.1), 2.0) for v, _ in pts], y=[y0 - 0.02 * i] * len(pts),
                                     mode="markers", name=f"published: {name}", marker={"symbol": "line-ns-open", "size": 14},
                                     text=[(t or "")[:80] for _, t in pts],
                                     hovertemplate="published %{x:g}<br>%{text}<extra></extra>"))
    fig.update_layout(height=320, margin={"l": 10, "r": 10, "t": 10, "b": 10}, plot_bgcolor="white",
                      xaxis={"title": "Leiden resolution", "showgrid": False},
                      yaxis={"title": "stability (mean ARI across subsamples)", "gridcolor": "#eee"},
                      legend={"orientation": "h", "y": -0.25})
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Leiden on {rc.get('subsamples', 20)} random {int(100 * rc.get('fraction', 0.8))}% subsamples at each value; "
               f"the most reproducible partition is chosen ({rc.get('cells_used', '?')} cells, {rc.get('seconds', '?')} s). "
               "Ticks below the curve are values reported in papers (out-of-grid values drawn at the ends).")
    if lc.get("message"):
        st.markdown(f'<div class="verdict {"v-ok" if lc.get("verdict") == "within_published_range" else "v-warn"}">'
                    f'<b>Literature check</b><br>{lc["message"]}</div>', unsafe_allow_html=True)
    alts = rc.get("alternatives") or []
    if len(alts) > 1:
        st.markdown("##### Other stable choices")
        st.caption("Coarser partitions are always a little more stable, so a nearly-as-stable finer peak is a "
                   "reasonable alternative, e.g. to separate more cell types. Re-running keeps everything else the same.")
        cols = st.columns(len(alts))
        for col, a in zip(cols, alts):
            col.metric(f"resolution {a['resolution']:g}" + (" (chosen)" if a["chosen"] else ""),
                       f"{a['n_clusters']} clusters", f"stability {a['stability']:.3f}", delta_color="off")
            if not a["chosen"] and ss.get("run_args") and col.button(f"Re-run at {a['resolution']:g}",
                                                                      key=f"rerun_{a['resolution']}"):
                ra = ss.run_args
                j = api.run_with_context(ra["file_id"], ra["tissue"], ra["disease"], ra["context"], a["resolution"])
                ss.job_id = j["job_id"]
                ss.pop("results_cache", None)
                goto("Progress")


# ------------------------------------------------------------------ Home
if page == "Home":
    st.markdown(f"""<div class="hero"><h1>🧬 {settings.app_name}</h1>
<p>Clusters and annotates single-cell RNA-seq data. <b>The data choose the clustering resolution</b>
(the most stable partition across subsamples); <b>the literature checks it</b>: verified papers, the
indexed corpus and a live PubMed Central search show what other studies used, and a verifier and a
router decide which of those papers apply to <i>your</i> dataset.</p></div>""", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="card"><h4>1 · Analyse data</h4><div class="muted">Pick an example or upload a .h5ad. '
                'Describe the sample so the router can judge whether published settings apply.</div></div>',
                unsafe_allow_html=True)
    c2.markdown('<div class="card"><h4>2 · See the decisions</h4><div class="muted">Which papers were retrieved, '
                'which values were verified or rejected and why, and the final parameters.</div></div>',
                unsafe_allow_html=True)
    c3.markdown('<div class="card"><h4>3 · Check a paper</h4><div class="muted">Upload a methods PDF: the system '
                'reads its clustering setting and says whether it would trust it for your data.</div></div>',
                unsafe_allow_html=True)
    st.markdown("#### How a run works")
    st.markdown("".join(f'<span class="step done">{x}</span> →' for x in
                        ["Load data", "Router", "QC & PCA", "Choose resolution (stability)", "Cluster (Leiden)",
                         "Literature check (verified + indexed + live PubMed)", "Annotate (SingleR + markers)"])[:-1],
                unsafe_allow_html=True)
    dag = ROOT / "docs/agent_dag.png"
    if dag.exists():
        with st.expander("Agent graph"):
            st.image(str(dag))
    st.markdown("#### What the evaluation showed")
    st.markdown("- Choosing the resolution by stability beat the default 0.7 on **12 of 14** datasets (mean +0.21 ARI).\n"
                "- Copying a resolution straight from a paper **lowered** clustering ARI by up to 0.20; published values "
                "for the same tissue range from 0.01 to 3.0, and only about 1 in 7 lands near the best one.\n"
                "- So the literature is used to **check**, not to set: the verifier rejected **38/38** defective claims "
                "and accepted **15/15** correct ones.")
    st.divider()
    b1, b2 = st.columns(2)
    if b1.button("🚀 Analyse a dataset →", type="primary", use_container_width=True):
        goto("Analyse data")
    if b2.button("🔎 Check a paper →", use_container_width=True):
        goto("Check a paper")

# ------------------------------------------------------------------ Analyse
elif page == "Analyse data":
    st.subheader("Analyse a dataset")
    ex = api.examples()
    tab_ex, tab_up = st.tabs(["Use an example", "Upload your own"])
    chosen, upload = None, None
    with tab_ex:
        if not ex["datasets"]:
            st.info("No examples found. Build them with `python scripts/build_examples.py`.")
        else:
            st.dataframe(pd.DataFrame(ex["datasets"])[["file", "cells", "tissue", "species", "note"]],
                         hide_index=True, use_container_width=True)
            names = [d["file"] for d in ex["datasets"]]
            pick = st.selectbox("Example dataset", names, key="example_pick")
            chosen = next(d for d in ex["datasets"] if d["file"] == pick)
    with tab_up:
        upload = st.file_uploader("Data file", type=["h5", "h5ad", "loom"], help="10x .h5, Scanpy .h5ad or .loom (raw counts)")
    use_upload = upload is not None
    default = chosen if (chosen and not use_upload) else {"tissue": "PBMC", "species": "human", "sample": ""}
    st.markdown("##### About the sample")
    st.caption("Used by the router to decide whether published clustering settings apply. Never includes cell labels.")
    c1, c2 = st.columns(2)
    tissue = c1.selectbox("Tissue", TISSUES, index=TISSUES.index(default["tissue"]) if default["tissue"] in TISSUES else 0)
    species = c2.selectbox("Species", SPECIES, index=SPECIES.index(default["species"]) if default["species"] in SPECIES else 0)
    sample = st.text_input("Sample description", default.get("sample", ""),
                           placeholder="e.g. PBMC from healthy donors; islets from type 2 diabetic donors")
    disease = st.text_input("Disease (optional)", "")
    label = f"Run on {'uploaded file' if use_upload else (chosen['file'] if chosen else '…')}"
    if st.button("🚀 " + label, type="primary", use_container_width=True, disabled=not (use_upload or chosen)):
        with st.spinner("Preparing data…"):
            r = api.upload(upload.getvalue(), upload.name) if use_upload else api.use_example(chosen["file"])
            ss.file_id = r["file_id"]
        ctx = {"species": species, "sample": sample}
        j = api.run_with_context(ss.file_id, tissue, disease, ctx)
        ss.job_id, ss.context = j["job_id"], {"tissue": tissue, **ctx}
        ss.run_args = {"file_id": ss.file_id, "tissue": tissue, "disease": disease, "context": ctx,
                       "name": chosen["file"] if (chosen and not use_upload) else upload.name}
        ss.pop("results_cache", None)
        goto("Progress")

# ------------------------------------------------------------------ Progress
elif page == "Progress":
    st.subheader("Progress")
    if not ss.job_id:
        st.info("No job running yet.")
        next_button("Analyse data", "Start an analysis →")
        st.stop()
    if ss.get("run_args"):
        st.caption(f"Dataset: **{ss.run_args['name']}** · tissue {ss.run_args['tissue']}")

    # Polls inside a fragment so the page itself finishes drawing at once (no faded widgets from the
    # previous page left on screen while waiting); only this block refreshes every 3 s.
    @st.fragment(run_every=3)
    def _progress() -> None:
        s = api.status(ss.job_id)
        st.progress(s["progress"] / 100.0, text=f"{s['status']} · {s['message']}")
        stages = ["Load", "Router", "QC & PCA", "Choose resolution", "Cluster", "Literature check", "Annotate", "Report"]
        done_n = int(s["progress"] / 100 * len(stages))
        st.markdown("".join(f'<span class="step {"done" if i < done_n else ""}">{x}</span>'
                            for i, x in enumerate(stages)), unsafe_allow_html=True)
        if s["status"] == "failed":
            st.error("The run failed.")
            with st.expander("Error detail"):
                st.code(s.get("error", ""))
        elif s["status"] == "done":
            if ss.get("auto_opened_for") != ss.job_id:      # jump to the results once per job
                ss.auto_opened_for = ss.job_id
                ss._goto = "Results"
                st.rerun(scope="app")
            st.success("Done.")
    _progress()
    if api.status(ss.job_id)["status"] == "done":
        next_button("Results")

# ------------------------------------------------------------------ Results
elif page == "Results":
    st.subheader("Results")
    if not guard_done():
        st.stop()
    d = results()
    anns = d["annotations"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clusters", d["n_clusters"])
    c2.metric("HIGH confidence", sum(a["confidence"] == "HIGH" for a in anns))
    c3.metric("Needs review", len(d["review_queue"]))
    rc = d.get("resolution_choice") or {}
    c4.metric("Resolution", d.get("config", {}).get("resolution", "–"),
              help="Chosen from the data (stability selector)" if rc.get("method") == "stability selector"
              else (rc.get("method") or "fixed value"))
    um = d.get("umap")
    if um:
        import plotly.express as px
        names = {a["cluster_id"]: a["cell_type"] for a in anns}
        df = pd.DataFrame({"UMAP 1": um["x"], "UMAP 2": um["y"], "cluster": um["cluster"]})
        df["cell type"] = df["cluster"].map(names).fillna("?")
        df["label"] = df["cluster"] + " · " + df["cell type"]
        order = sorted(df["label"].unique(), key=lambda s: int(s.split(" ·")[0]))
        fig = px.scatter(df, x="UMAP 1", y="UMAP 2", color="label", hover_data={"cluster": True, "cell type": True,
                         "label": False, "UMAP 1": False, "UMAP 2": False}, category_orders={"label": order},
                         render_mode="webgl", height=560)
        fig.update_traces(marker={"size": 3})
        fig.update_layout(legend_title_text="Cluster · cell type", margin={"l": 10, "r": 10, "t": 10, "b": 10},
                          plot_bgcolor="white", xaxis={"showgrid": False, "zeroline": False},
                          yaxis={"showgrid": False, "zeroline": False})
        st.plotly_chart(fig, use_container_width=True)
        if um["n_cells"] > len(um["x"]):
            st.caption(f"Showing a random {len(um['x']):,} of {um['n_cells']:,} cells.")
    st.markdown("#### Cluster annotations")
    if anns and all(not v for a in anns for k, v in a.get("method_votes", {}).items() if k != "singler"):
        st.info("Only SingleR could vote on this tissue (the marker panels and KB-2 cover blood cell types only). "
                "Confidence needs at least two agreeing methods, so every cluster is LOW and listed for review.")
    rows = [{"Cluster": a["cluster_id"], "Cell type": a["cell_type"], "Confidence": a["confidence"],
             "Votes": ", ".join(f"{k}: {v}" for k, v in a.get("method_votes", {}).items() if v),
             "Top markers": ", ".join(a["marker_genes"][:6])} for a in anns]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    resolution_panel(d)
    next_button("Evidence & decisions", "Next: what the literature says →")

# ------------------------------------------------------------------ Evidence
elif page == "Evidence & decisions":
    st.subheader("Evidence & decisions")
    if not guard_done():
        st.stop()
    d = results()
    r = d.get("router")
    if r:
        use = r["use_rag"]
        cls, head = (("v-ok", "Router: the verified papers apply to this dataset") if use else
                     ("v-warn", "Router: the verified papers do not fit this dataset (they are still shown as a check)"))
        facts = r.get("facts", {})
        vals = ", ".join(f"{v:g}" for v in facts.get("values", []))
        st.markdown(f'<div class="verdict {cls}"><b>{head}</b><br>{r["reason"]}<br>'
                    f'<span class="muted">Decided by {r["decided_by"]} · {facts.get("n_papers", 0)} verified papers for this '
                    f'tissue{f" (reported values {vals})" if vals else ""}</span></div>', unsafe_allow_html=True)
    lc = d.get("literature_check") or {}
    if lc:
        st.markdown("#### What the literature says")
        if lc.get("message"):
            st.markdown(f'<div class="verdict {"v-ok" if lc.get("verdict") == "within_published_range" else "v-warn"}">'
                        f'{lc["message"]}</div>', unsafe_allow_html=True)
        src = lc.get("sources") or {}
        rows = ([{"Source": "verified (reviewed)", "Value": v["value"], "Paper": v.get("pmid"), "Year": v.get("year"),
                  "Title": (v.get("title") or "")[:90]} for v in src.get("verified", [])]
                + [{"Source": "indexed corpus", "Value": v["value"], "Paper": v.get("pmcid"), "Year": v.get("year"),
                    "Title": (v.get("title") or "")[:90]} for v in src.get("indexed", [])]
                + [{"Source": "live PubMed (unverified)", "Value": f["value"], "Paper": f.get("pmcid"), "Year": f.get("year"),
                    "Title": (f.get("title") or "")[:90]} for f in (src.get("live") or {}).get("findings", [])])
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        live = src.get("live") or {}
        st.caption(f"Live search: {live.get('status', 'off')}"
                   + (f" · {live.get('papers_read', 0)} newest open-access papers read on {live.get('searched_on')}"
                      if live.get("status") == "ok" else f" · {live.get('note', '')}")
                   + ". Published values are shown for comparison only; none of them sets the resolution.")
        quotes = [v for v in src.get("indexed", []) if v.get("sentence")] + list(live.get("findings", []))
        if quotes:
            with st.expander("Quoted sentences"):
                for q in quotes:
                    st.markdown(f'<div class="quote"><b>{q.get("pmcid")}</b> · {q["value"]:g}<br>{q["sentence"]}</div>',
                                unsafe_allow_html=True)
    cfg = d.get("config", {})
    from src.schemas.config import PipelineConfig
    base = PipelineConfig().model_dump()
    st.markdown("#### Final parameters")
    st.dataframe(pd.DataFrame([{"Parameter": k, "Used": cfg.get(k), "Default": base.get(k),
                                "Changed": "yes" if cfg.get(k) != base.get(k) else ""}
                               for k in ("resolution", "n_pcs", "mito_pct", "n_hvg")]),
                 hide_index=True, use_container_width=True)
    decisions = d.get("parameter_decisions", [])
    if decisions:
        st.markdown("#### How each parameter was decided")
        for e in decisions:
            ok = e.get("verified")
            src = {"verified_reported_use_consensus": "median of ≥3 verified papers",
                   "verified_reported_use_no_promotion": "verified, but fewer than 3 papers: default kept",
                   "safe_default": "no verified evidence: default kept"}.get(e.get("source"), e.get("source"))
            ev = e.get("evidence") or {}
            extra = f" · papers {', '.join(ev.get('papers', []))} · values {ev.get('values')}" if ev.get("papers") else ""
            st.markdown(f'<div class="card"><h4>{e["parameter"]} → {e.get("final")}</h4>'
                        f'<div class="muted">{src}{extra} · outcome {e.get("evidence_outcome") or "–"}'
                        f'{" ✅" if ok else ""}</div></div>', unsafe_allow_html=True)
    claims = d.get("claims", [])
    if claims:
        st.markdown("#### Claims from the literature")
        st.dataframe(pd.DataFrame([{"Parameter": c["parameter"], "Value": c["value"], "Verified": "✅" if c["verified"] else "❌",
                                    "Outcome": c.get("evidence_outcome"), "Source": c.get("retrieval_source"),
                                    "Paper": c.get("pmcid") or c.get("pmid"), "Title": (c.get("title") or "")[:80],
                                    "Extractor": c.get("extractor")} for c in claims]),
                     hide_index=True, use_container_width=True)
        with st.expander("Quoted passages"):
            for c in claims:
                if c.get("snippet"):
                    st.markdown(f'<div class="quote"><b>{c.get("pmcid") or c.get("pmid")}</b> · {c["parameter"]} = {c["value"]}'
                                f'<br>{c["snippet"]}</div>', unsafe_allow_html=True)
    elif r and not r["use_rag"]:
        st.caption("The verified papers did not fit this dataset, so no verified value was proposed; "
                   "the resolution was chosen from the data and the papers above serve as a check.")
    if d.get("review_queue"):
        next_button("Review", f"Next: review {len(d['review_queue'])} low-confidence clusters →")
    else:
        next_button("Report", "Next: download the report →")

# ------------------------------------------------------------------ Check a paper
elif page == "Check a paper":
    st.subheader("Check a paper")
    st.caption("Would the pipeline trust this paper's clustering resolution for your dataset?")
    ex = api.examples()
    t1, t2 = st.tabs(["Example papers", "Upload a PDF"])
    pick, pdf = None, None
    with t1:
        if ex["papers"]:
            st.dataframe(pd.DataFrame(ex["papers"])[["file", "expected"]], hide_index=True, use_container_width=True)
            pick = st.selectbox("Example paper", [p["file"] for p in ex["papers"]])
        else:
            st.info("No example papers. Build them with `python scripts/build_examples.py`.")
    with t2:
        pdf = st.file_uploader("Methods paper (PDF)", type=["pdf"])
    st.markdown("##### Your dataset")
    c1, c2 = st.columns(2)
    tissue = c1.selectbox("Tissue", TISSUES, key="pc_t")
    species = c2.selectbox("Species", SPECIES, key="pc_s")
    sample = st.text_input("Sample description", "healthy donors", key="pc_d")
    ctx = {"tissue": tissue, "species": species, "sample": sample}
    if st.button("🔎 Check", type="primary", use_container_width=True, disabled=not (pdf or pick)):
        with st.spinner("Reading the paper with gemma3:27b…"):
            ss.paper_result = api.check_paper(pdf.getvalue(), pdf.name, ctx) if pdf else api.check_example_paper(pick, ctx)
    res = ss.paper_result
    if res:
        if res.get("error") or res.get("detail"):
            st.error(res.get("error") or res.get("detail"))
            st.stop()
        v, issues = res["verification"], res["applicability_issues"]
        if res["pipeline_would_use"]:
            cls, head = "v-ok", "The pipeline would use this value"
        elif v.get("in_verified_evidence") and v.get("outcome", "").startswith("verified"):
            cls, head = "v-warn", "Verified evidence, but it does not fit your dataset"
        else:
            cls, head = "v-bad", "The pipeline would not use this value"
        st.markdown(f'<div class="verdict {cls}"><b>{head}</b><br>{res["summary"]}</div>', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        idm = res["identity"].get("corpus_match") or {}
        a.markdown(f'<div class="card"><h4>Paper</h4><div class="muted">{(idm.get("title") or res["file"])[:120]}<br>'
                   f'{idm.get("pmcid") or res["identity"].get("pmcid_in_pdf") or "–"} · '
                   f'DOI {res["identity"].get("doi_in_pdf") or "–"}</div></div>', unsafe_allow_html=True)
        b.markdown(f'<div class="card"><h4>Evidence check</h4><div class="muted">{v.get("outcome")}<br>'
                   f'{v.get("explanation", "")}</div></div>', unsafe_allow_html=True)
        sd = res["study"]
        c.markdown(f'<div class="card"><h4>Study samples</h4><div class="muted">{sd.get("species")} · '
                   f'{sd.get("tissue_state")} · {sd.get("tissue") or ""}<br>{sd.get("reason", "")}</div></div>',
                   unsafe_allow_html=True)
        for i in issues:
            st.warning(f"Applicability: {i}")
        if res["statements"]:
            st.markdown("#### Resolution statements found")
            st.dataframe(pd.DataFrame([{"Value": s["value"], "Note": s.get("flag") or ("range or not a single value" if s["value"] is None else ""),
                                        "Sentence": s["sentence"]} for s in res["statements"]]),
                         hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ Review
elif page == "Review":
    st.subheader("Review low-confidence clusters")
    if not guard_done():
        st.stop()
    queue = api.review_queue(ss.job_id)
    if not queue:
        st.success("No low-confidence clusters.")
        next_button("Report", "Next: download the report →")
        st.stop()
    for a in queue:
        with st.expander(f"Cluster {a['cluster_id']} · {a['cell_type']}"):
            st.write("**Method votes:**", a.get("method_votes", {}))
            st.write("**Top markers:**", ", ".join(a.get("marker_genes", [])[:8]))
            override = st.text_input("Corrected label (optional)", key=f"ov_{a['cluster_id']}")
            c1, c2 = st.columns(2)
            if c1.button("Approve", key=f"ap_{a['cluster_id']}", use_container_width=True):
                api.submit_review(ss.job_id, a["cluster_id"], True, override or None)
                st.success("Recorded.")
            if c2.button("Reject", key=f"rj_{a['cluster_id']}", use_container_width=True):
                api.submit_review(ss.job_id, a["cluster_id"], False, override or None)
                st.warning("Recorded.")
    next_button("Report", "Next: download the report →")

# ------------------------------------------------------------------ Report
elif page == "Report":
    st.subheader("Report")
    if not guard_done():
        st.stop()
    st.write("Reliability scorecard, annotated UMAP, Methods with citations, marker evidence and composition.")
    c1, c2, c3 = st.columns(3)
    c1.link_button("📄 PDF", api.report_url(ss.job_id, "pdf"), use_container_width=True)
    c2.link_button("🌐 HTML", api.report_url(ss.job_id, "html"), use_container_width=True)
    c3.link_button("{ } JSON", api.report_url(ss.job_id, "json"), use_container_width=True)
