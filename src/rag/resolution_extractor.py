# src/rag/resolution_extractor.py — clustering-resolution extraction for arm A1
"""Pulls a clustering resolution out of a retrieved KB-1 chunk.

The chunk is split into sentences and only sentences mentioning "resolution" are
sent to the extractor, one at a time, which is how the extractor was evaluated
(benchmarks/extraction_test, PROTOCOL.md section 6.4). The first sentence that
yields a value wins.

Extractor: settings.resolution_extractor ("gemma3:27b" chosen on the extraction
test, or "regex"). If the LLM cannot be reached or returns no JSON, the sentence
is re-read with settings.extractor_fallback and the fallback is recorded in the
result, never silently.

LLM answers are cached on disk keyed by (model, prompt hash, sentence), so a
rerun reproduces the same values without calling the model again.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from src.config.settings import settings
from src.rag import llm_extractor

# the pipeline regex evaluated as "regex" in the extraction test
RES_REGEX = re.compile(r"resolution[^.]*?(\d\.\d+)", re.I)
_SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-Z(])")
_MENTIONS = re.compile(r"resolution", re.I)


@dataclass(frozen=True)
class Extraction:
    value: float | None
    sentence: str | None
    extractor: str            # model or "regex" actually used for the winning sentence
    fallback_used: bool
    failures: tuple[str, ...] = ()


def _as_resolution(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def _regex(sentence: str) -> float | None:
    m = RES_REGEX.search(sentence)
    return float(m.group(1)) if m else None


class _Cache:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.items: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.items[rec["key"]] = rec

    @staticmethod
    def key(model: str, sentence: str) -> str:
        raw = f"{model}|{llm_extractor.PROMPT_SHA256}|{sentence}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, model: str, sentence: str) -> dict | None:
        return self.items.get(self.key(model, sentence))

    def put(self, model: str, sentence: str, raw: dict) -> None:
        rec = {"key": self.key(model, sentence), "model": model,
               "prompt_sha256": llm_extractor.PROMPT_SHA256, "sentence": sentence, "raw": raw}
        self.items[rec["key"]] = rec
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


class ResolutionExtractor:
    def __init__(self, model: str | None = None, fallback: str | None = None,
                 cache_path: str | Path | None = None) -> None:
        self.model = model or settings.resolution_extractor
        self.fallback = fallback or settings.extractor_fallback
        self.cache = _Cache(cache_path or settings.extraction_cache) if self.model != "regex" else None

    def _llm(self, sentence: str) -> float | None:
        cached = self.cache.get(self.model, sentence)
        if cached is None:
            raw = llm_extractor.extract_parameters_llm_strict([sentence], model=self.model)
            self.cache.put(self.model, sentence, raw)
        else:
            raw = cached["raw"]
        return _as_resolution(raw.get("resolution"))

    def from_sentence(self, sentence: str) -> tuple[float | None, str, str | None]:
        """Returns (value, extractor used, failure reason or None)."""
        if self.model == "regex":
            return _regex(sentence), "regex", None
        try:
            return self._llm(sentence), self.model, None
        except Exception as exc:  # unreachable model or malformed output: fall back, loudly
            reason = f"{self.model}:{type(exc).__name__}"
            logger.warning("Resolution extractor {} failed ({}); using {}", self.model, exc, self.fallback)
            if self.fallback == "regex":
                return _regex(sentence), "regex", reason
            return None, self.fallback, reason

    def from_text(self, text: str) -> Extraction:
        failures: list[str] = []
        for sentence in _SPLIT.split(text):
            if not _MENTIONS.search(sentence):
                continue
            value, used, failure = self.from_sentence(sentence)
            if failure:
                failures.append(failure)
            if value is not None:
                return Extraction(value, sentence, used, used != self.model, tuple(failures))
        return Extraction(None, None, self.model, bool(failures), tuple(failures))
