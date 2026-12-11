# scripts/build_examples.py — demo folder: example datasets and paper excerpts
"""Creates examples/ for live demos (files are regenerated, not committed):

examples/datasets/   small .h5ad files, labels removed (as a user's upload would be)
examples/papers/     Methods excerpts as PDFs, each showing one verdict of "Check a paper".
                     They are prepared from open-access PubMed Central full text already in the
                     KB-1 corpus and are clearly labelled as excerpts with the original citation.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import anndata as ad

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"

DATASETS = [
    ("01_PBMC_pbmc3k_10x.h5ad", "data/raw/pbmc3k/pbmc3k_raw.h5ad", None,
     "PBMC", "human", "peripheral blood mononuclear cells from a healthy donor", "Fast first demo (2,700 cells)."),
    ("02_PBMC_He2020_blood.h5ad", "data/raw/heldout/he_blood/he_blood.h5ad", "label",
     "PBMC", "human", "peripheral blood cells from a healthy adult organ donor", "Held-out dataset from the paper (1,407 cells)."),
    ("03_pancreas_Segerstolpe2016_islets.h5ad", "data/raw/heldout/segerstolpe/segerstolpe.h5ad", "label",
     "pancreas", "human", "pancreatic islet cells from healthy and type 2 diabetic organ donors", "Router skips RAG: evidence is from tumour papers."),
    ("04_bone_marrow_Paul15_MOUSE.h5ad", "data/raw/extra/paul15.h5ad", "paul15_clusters",
     "bone_marrow", "mouse", "sorted myeloid progenitor cells from mouse bone marrow", "Router skips RAG: human evidence, mouse data."),
    ("05_lung_TabulaSapiens_3k_subsample.h5ad", "data/raw/tabula_sapiens/ts_lung_10x.h5ad", "cell_type",
     "lung", "human", "whole lung tissue from deceased organ donors (Tabula Sapiens)",
     "Router uses RAG: verified lung evidence agrees on 0.5 (random 3,000-cell subsample)."),
    ("06_bone_marrow_TabulaSapiens_3k_subsample.h5ad", "data/raw/tabula_sapiens/ts_bone_marrow_10x.h5ad", "cell_type",
     "bone_marrow", "human", "bone marrow from deceased organ donors (Tabula Sapiens)",
     "Router skips RAG: the verified bone-marrow papers are disease samples, this donor is healthy (random 3,000-cell subsample)."),
]
# Demo scope: only the four tissues covered by the verified evidence (PBMC, pancreas, bone marrow, lung).
SUBSAMPLE = {"05_lung_TabulaSapiens_3k_subsample.h5ad": 3000, "06_bone_marrow_TabulaSapiens_3k_subsample.h5ad": 3000}

PAPERS = [
    ("VERIFIED_PBMC_gout_PMC13325085.pdf", "PMC13325085",
     "Verified evidence (PBMC, 0.8). Used for a gout-PBMC dataset; flagged for healthy PBMC (disease samples)."),
    ("VERIFIED_bone_marrow_PMC13806390.pdf", "PMC13806390",
     "Verified evidence (bone marrow, 0.3). Flagged for a healthy dataset: osteoporosis samples."),
    ("FLAG_tumour_lung_PMC13806175.pdf", "PMC13806175",
     "Verified lung evidence (0.5) from lung adenocarcinoma: applicability warning for healthy lung."),
    ("FAIL_mouse_bone_marrow_PMC13684682.pdf", "PMC13684682",
     "Mouse study: not in the verified evidence; species mismatch for human data."),
    ("FAIL_range_only_PBMC_PMC13845175.pdf", "PMC13845175",
     "Only a range of resolutions explored (0.01-0.2): no single value to use."),
    ("FAIL_not_reviewed_PBMC_PMC13738982.pdf", "PMC13738982",
     "States a resolution (0.8) but was removed in the human review: not in the verified evidence."),
]


def build_datasets() -> list[dict]:
    out = EX / "datasets"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, src, label, tissue, species, sample, note in DATASETS:
        a = ad.read_h5ad(ROOT / src)
        if name in SUBSAMPLE:
            import numpy as np
            keep = np.sort(np.random.default_rng(0).choice(a.n_obs, SUBSAMPLE[name], replace=False))
            a = a[keep].copy()
        a.obs = a.obs[[c for c in a.obs.columns if c == label]] if label in a.obs else a.obs.iloc[:, :0]
        if label and label in a.obs:
            a.obs = a.obs.drop(columns=[label])
        a.write(out / name)
        rows.append({"file": name, "cells": int(a.n_obs), "genes": int(a.n_vars), "tissue": tissue,
                     "species": species, "sample": sample, "note": note})
        print("dataset", name, a.shape)
    (out / "datasets.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows


def build_papers() -> list[dict]:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    from xml.sax.saxutils import escape

    corpus = {p["pmcid"]: p for p in map(json.loads, (ROOT / "data/kb/corpus_clean.v2.jsonl").read_text(encoding="utf-8").splitlines())}
    out = EX / "papers"
    out.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    rows = []
    for name, pmcid, expect in PAPERS:
        p = corpus[pmcid]
        story = [Paragraph("<b>Methods excerpt prepared for a software demonstration</b>", styles["Normal"]),
                 Paragraph(f"Source: open-access full text, PubMed Central {pmcid} (PMID {p['pmid']}), DOI {p['doi']}. "
                           "Only the title, abstract and Methods are reproduced; see the original article for the full work.",
                           styles["Italic"]),
                 Spacer(1, 0.4 * cm),
                 Paragraph(escape(p["title"]), styles["Title"]),
                 Paragraph(f"{escape(str(p.get('journal') or ''))} ({p.get('year')}) · {pmcid}", styles["Normal"]),
                 Spacer(1, 0.3 * cm), Paragraph("Abstract", styles["Heading2"]),
                 Paragraph(escape(p.get("abstract") or ""), styles["BodyText"]),
                 Paragraph("Methods", styles["Heading2"])]
        for sec in p["methods"]:
            story += [Paragraph(escape(sec["section"]), styles["Heading3"]), Paragraph(escape(sec["text"]), styles["BodyText"])]
        SimpleDocTemplate(str(out / name), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                          title=f"Methods excerpt {pmcid}").build(story)
        rows.append({"file": name, "pmcid": pmcid, "expected": expect})
        print("paper", name)
    (out / "papers.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows


def readme(datasets: list[dict], papers: list[dict]) -> None:
    lines = ["# Demo examples", "", "Regenerate with `python scripts/build_examples.py`. Files here are not committed.", "",
             "## Datasets (Analyse data page)", "", "| File | Cells | Tissue | Species | What it shows |", "|---|---|---|---|---|"]
    lines += [f"| `{d['file']}` | {d['cells']:,} | {d['tissue']} | {d['species']} | {d['note']} |" for d in datasets]
    lines += ["", "## Papers (Check a paper page)", "", "| File | What the check should show |", "|---|---|"]
    lines += [f"| `{p['file']}` | {p['expected']} |" for p in papers]
    lines += ["", "Suggested demo order: 01 (pipeline end to end) → 04 (router skips RAG for mouse data) → papers PASS, FLAG, FAIL."]
    (EX / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if EX.exists():
        shutil.rmtree(EX)
    readme(build_datasets(), build_papers())
