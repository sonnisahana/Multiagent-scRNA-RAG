# scripts/build_kb1_v2.py — KB-1 index from the cleaned corpus (single-cell papers only)
"""Chunks the Abstract and each Methods subsection separately (chunks never cross
a section boundary), keeps real identifiers per chunk, and writes the index to
data/kb/kb1_index_v2/. The original data/kb/kb1_index/ is left untouched so
retrieval can be compared before and after cleaning.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.knowledge_base.chunking import chunk_text
from src.knowledge_base.vector_store import VectorStore

CORPUS = Path("data/kb/corpus_clean.v2.jsonl")   # cleaned original + targeted expansion
OUT_DIR = Path("data/kb/kb1_index_v2")


def build() -> None:
    papers = [json.loads(line) for line in CORPUS.read_text(encoding="utf-8").splitlines() if line.strip()]
    papers = [p for p in papers if p["is_scrnaseq"]]
    chunks: list[dict] = []
    for p in papers:
        sections = [{"section": "Abstract", "text": p["abstract"]}] + p["methods"]
        for sec in sections:
            if not sec["text"]:
                continue
            for piece in chunk_text(sec["text"], chunk_size=250, overlap=50):
                chunks.append({
                    "text": piece,
                    "section": sec["section"],
                    "pmid": p["pmid"],
                    "pmcid": p["pmcid"],
                    "doi": p["doi"],
                    "title": p["title"],
                    "year": p["year"],
                    "tissue": p["tissue"],
                    "states_resolution": p["states_resolution"],
                })
    vs = VectorStore()
    vs.build(chunks)
    vs.save(str(OUT_DIR))
    manifest = {
        "corpus": str(CORPUS),
        "corpus_sha256": hashlib.sha256(CORPUS.read_bytes()).hexdigest(),
        "papers": len(papers),
        "chunks": len(chunks),
        "chunking": {"unit": "section", "chunk_size_words": 250, "overlap_words": 50},
        "embedding_model": "all-MiniLM-L6-v2",
        "index_type": "faiss.IndexFlatIP (cosine on normalised vectors)",
        "files_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                         for f in sorted(OUT_DIR.iterdir()) if f.suffix in {".faiss", ".json"}
                         and f.name != "manifest.json"},
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    build()
