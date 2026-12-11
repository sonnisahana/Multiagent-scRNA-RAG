# src/knowledge_base/vector_store.py — embeddings + FAISS index (Member 2, Task 1)
from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
from loguru import logger

from src.knowledge_base.embedders import DEFAULT, get_embedder


class VectorStore:
    """Embeds text chunks and searches them by cosine similarity via FAISS.
    FAISS stores only vectors, so a parallel self.metadata list holds the
    chunk text + citation info, aligned by position.

    The embedding model is recorded in the index's manifest.json ("embedding_model") and
    load() always switches to it, so queries are embedded by the model that built the index.
    Indexes without that entry were built with all-MiniLM-L6-v2."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name
        self._embedder = None
        self.index: faiss.Index | None = None
        self.metadata: list[dict] = []

    @property
    def embedder(self):
        if self._embedder is None or self._embedder.name != (self.model_name or DEFAULT):
            self._embedder = get_embedder(self.model_name or DEFAULT)
        return self._embedder

    def build(self, chunks: list[dict]) -> None:
        """chunks: list of dicts, each with a 'text' key + metadata."""
        texts = [c["text"] for c in chunks]
        if (self.model_name or DEFAULT) == "medcpt":
            emb = self.embedder.encode_docs(texts, titles=[c.get("title", "") for c in chunks])
        else:
            emb = self.embedder.encode_docs(texts)
        self.index = faiss.IndexFlatIP(emb.shape[1])   # inner product on normalised = cosine
        self.index.add(emb)
        self.metadata = chunks
        logger.info("Built KB-1 index ({}): {} vectors, dim {}", self.model_name or DEFAULT,
                    self.index.ntotal, emb.shape[1])

    def save(self, dir_path: str = "data/kb/kb1_index") -> None:
        p = Path(dir_path); p.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(p / "kb1.faiss"))
        (p / "kb1_meta.json").write_text(json.dumps(self.metadata))
        logger.info("Saved KB-1 to {}", p)

    def load(self, dir_path: str = "data/kb/kb1_index") -> "VectorStore":
        p = Path(dir_path)
        self.index = faiss.read_index(str(p / "kb1.faiss"))
        self.metadata = json.loads((p / "kb1_meta.json").read_text())
        manifest = p / "manifest.json"
        recorded = json.loads(manifest.read_text(encoding="utf-8")).get("embedding_model") if manifest.exists() else None
        self.model_name = recorded or DEFAULT
        logger.info("Loaded KB-1: {} vectors ({})", self.index.ntotal, self.model_name)
        return self

    def search(self, query: str, k: int = 5) -> list[dict]:
        q = self.embedder.encode_queries([query])
        scores, idx = self.index.search(q, k)
        results = []
        for score, i in zip(scores[0], idx[0]):
            if i == -1:
                continue
            hit = dict(self.metadata[i])
            hit["score"] = float(score)
            results.append(hit)
        return results
