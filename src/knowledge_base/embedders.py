# src/knowledge_base/embedders.py — text embedders for KB-1 (general and biomedical)
"""All embedders return L2-normalised float32 vectors, so FAISS inner product = cosine.

    general   all-MiniLM-L6-v2                    (v1/v2 indexes)
    biomedical NeuML/pubmedbert-base-embeddings    (PubMedBERT, sentence-transformers)
               pritamdeka/S-PubMedBert-MS-MARCO    (PubMedBERT tuned for passage retrieval)
               medcpt                              (NCBI MedCPT: separate query and article
                                                    encoders, trained on PubMed search logs)
The model that built an index is written to its manifest.json; VectorStore.load reads it,
so a query is always embedded by the same model as the chunks."""
from __future__ import annotations

import numpy as np

DEFAULT = "all-MiniLM-L6-v2"
CANDIDATES = ["all-MiniLM-L6-v2", "NeuML/pubmedbert-base-embeddings",
              "pritamdeka/S-PubMedBert-MS-MARCO", "medcpt"]


class STEmbedder:
    """Symmetric sentence-transformers model (same encoder for queries and chunks)."""

    def __init__(self, name: str) -> None:
        from sentence_transformers import SentenceTransformer
        self.name = name
        self.model = SentenceTransformer(name)

    def _enc(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=32,
                                            show_progress_bar=len(texts) > 100), dtype="float32")

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self._enc(texts)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._enc(texts)


class MedCPTEmbedder:
    """NCBI MedCPT (Jin et al. 2023, Bioinformatics): CLS embedding of a query encoder and an
    article encoder. Articles are encoded as [title, text] pairs, as in the model card."""

    QUERY, ARTICLE = "ncbi/MedCPT-Query-Encoder", "ncbi/MedCPT-Article-Encoder"

    def __init__(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.name, self.torch = "medcpt", torch
        self.q_tok, self.q_model = AutoTokenizer.from_pretrained(self.QUERY), AutoModel.from_pretrained(self.QUERY).eval()
        self.a_tok, self.a_model = AutoTokenizer.from_pretrained(self.ARTICLE), AutoModel.from_pretrained(self.ARTICLE).eval()

    def _cls(self, model, enc) -> np.ndarray:
        with self.torch.no_grad():
            v = model(**enc).last_hidden_state[:, 0, :].numpy().astype("float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        enc = self.q_tok(texts, truncation=True, padding=True, return_tensors="pt", max_length=64)
        return self._cls(self.q_model, enc)

    def encode_docs(self, texts: list[str], titles: list[str] | None = None, batch: int = 16) -> np.ndarray:
        titles = titles or [""] * len(texts)
        out = []
        for i in range(0, len(texts), batch):
            pairs = [[t, x] for t, x in zip(titles[i:i + batch], texts[i:i + batch])]
            enc = self.a_tok(pairs, truncation=True, padding=True, return_tensors="pt", max_length=512)
            out.append(self._cls(self.a_model, enc))
            if i and i % (batch * 50) == 0:
                print(f"  medcpt {i}/{len(texts)}", flush=True)
        return np.vstack(out)


def get_embedder(name: str = DEFAULT):
    return MedCPTEmbedder() if name == "medcpt" else STEmbedder(name)
