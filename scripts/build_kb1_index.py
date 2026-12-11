# scripts/build_kb1_index.py — KB-1 index from a cleaned corpus with a chosen embedding model
"""python -m scripts.build_kb1_index <corpus.jsonl> <out_dir> <embedding_model>

Same chunking as scripts/build_kb1_v2.py (Abstract and each Methods subsection separately,
250 words, 50 overlap, single-cell papers only); the model is written to manifest.json."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from src.knowledge_base.chunking import chunk_text
from src.knowledge_base.vector_store import VectorStore


def chunks_from(corpus: Path) -> tuple[list[dict], int]:
    papers = [json.loads(line) for line in corpus.read_text(encoding="utf-8").splitlines() if line.strip()]
    papers = [p for p in papers if p["is_scrnaseq"]]
    chunks: list[dict] = []
    for p in papers:
        for sec in [{"section": "Abstract", "text": p["abstract"]}] + p["methods"]:
            if not sec["text"]:
                continue
            for piece in chunk_text(sec["text"], chunk_size=250, overlap=50):
                chunks.append({"text": piece, "section": sec["section"], "pmid": p["pmid"], "pmcid": p["pmcid"],
                               "doi": p["doi"], "title": p["title"], "year": p["year"], "tissue": p["tissue"],
                               "states_resolution": p["states_resolution"]})
    return chunks, len(papers)


def build(corpus: Path, out_dir: Path, model: str) -> dict:
    chunks, n_papers = chunks_from(corpus)
    vs = VectorStore(model)
    vs.build(chunks)
    vs.save(str(out_dir))
    manifest = {
        "corpus": corpus.as_posix(),
        "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "papers": n_papers, "chunks": len(chunks),
        "chunking": {"unit": "section", "chunk_size_words": 250, "overlap_words": 50},
        "embedding_model": model,
        "index_type": "faiss.IndexFlatIP (cosine on normalised vectors)",
        "files_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                         for f in sorted(out_dir.iterdir()) if f.suffix in {".faiss", ".json"} and f.name != "manifest.json"},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]), indent=2))
