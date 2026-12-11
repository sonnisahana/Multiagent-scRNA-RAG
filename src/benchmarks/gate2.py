# src/benchmarks/gate2.py — Gate 2 freeze (PROTOCOL.md sections 5 and 9)
"""Records, and later verifies, checksums of every input the protocol freezes at
Gate 2: datasets, KB-1 index and corpus, evidence manifest and its sources,
extractor and router (model digests, prompt hashes, settings), router facts and
decisions, and label maps.

    build_lock()  -> dict written to reproducibility/gate2_lock.json
    verify_lock() -> raises Gate2Mismatch listing every changed item

Benchmarks call verify_lock() before running so a changed input cannot slip
into the frozen run unnoticed.
"""
from __future__ import annotations

import glob
import hashlib
import json
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "reproducibility/gate2_lock.json"
DATASET_MANIFESTS = ["zheng68k_real", "pbmc12k", "muraro", "paul15", "ts_lung", "ts_bone_marrow"]
BARON_EXPERIMENT_GLOB = "benchmarks/independent_runs/baron_pancreas/*/experiment_manifest.json"


class Gate2Mismatch(RuntimeError):
    pass


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _files(patterns: list[str]) -> dict[str, str]:
    out = {}
    for pattern in patterns:
        matches = sorted(glob.glob(str(ROOT / pattern), recursive=True))
        if not matches:
            raise FileNotFoundError(f"Gate 2 input missing: {pattern}")
        for m in matches:
            p = Path(m)
            if p.is_file():
                out[_rel(p)] = _sha(p)
    return out


def _ollama_digests(models: list[str]) -> dict[str, str | None]:
    from src.config.settings import settings
    base = settings.ollama_base_url.removesuffix("/v1")
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=10) as r:
            tags = {m["name"]: m["digest"] for m in json.load(r)["models"]}
    except OSError:
        tags = {}
    return {m: tags.get(m if ":" in m else f"{m}:latest") for m in models}


def _datasets() -> dict[str, Any]:
    out = {}
    for name in DATASET_MANIFESTS:
        manifest = ROOT / f"benchmarks/manifests/{name}.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        source = ROOT / data["canonical_source_path"]
        entry = {"manifest": _rel(manifest), "manifest_sha256": _sha(manifest),
                 "file": _rel(source), "file_sha256": _sha(source)}
        if data.get("sha256") and data["sha256"] != entry["file_sha256"]:
            raise Gate2Mismatch(f"{name}: data file does not match its manifest sha256")
        out[name] = entry
    baron = sorted(glob.glob(str(ROOT / BARON_EXPERIMENT_GLOB)))[-1]
    exp = json.loads(Path(baron).read_text(encoding="utf-8"))["preparation_provenance"]
    src = Path(exp["input_path"])
    entry = {"manifest": _rel(Path(baron)), "manifest_sha256": _sha(Path(baron)),
             "file": _rel(src), "file_sha256": _sha(src)}
    if exp.get("input_sha256") and exp["input_sha256"] != entry["file_sha256"]:
        raise Gate2Mismatch("baron: data file does not match its experiment manifest")
    out["baron"] = entry
    return out


def build_lock(include_datasets: bool = True) -> dict[str, Any]:
    from src.agents import router_agent
    from src.config.settings import settings
    from src.rag import evidence, llm_extractor

    lock: dict[str, Any] = {
        "gate": "G2", "protocol": "PROTOCOL.md v1 + section 10 deviations",
        "settings": {k: getattr(settings, k) for k in (
            "kb1_index", "evidence_manifest", "resolution_extractor", "extractor_fallback",
            "router_model", "ollama_base_url")},
        "knowledge": _files([
            f"{settings.kb1_index}/*", "data/kb/corpus_clean.v2.jsonl", settings.evidence_manifest,
            "data/kb/evidence_sources/*", "data/kb/evidence_snapshots/*"]),
        "trusted_snapshot_pins": dict(evidence.PRODUCTION_TRUSTED_SNAPSHOT_PINS),
        "extractor": {"model": settings.resolution_extractor,
                      "prompt_sha256": llm_extractor.PROMPT_SHA256},
        "router": {"model": settings.router_model, "prompt_sha256": router_agent.PROMPT_SHA256,
                   "evidence_format": router_agent.EVIDENCE_FORMAT,
                   "files": _files(["benchmarks/router/dataset_facts.v1.json",
                                    "benchmarks/router/decisions.v2.json"])},
        "model_digests": _ollama_digests(sorted({settings.resolution_extractor, settings.router_model})),
        "label_maps": _files(["benchmarks/manifests/label_maps/*.json"]),
    }
    if include_datasets:
        lock["datasets"] = _datasets()
    return lock


def _diff(expected: Any, actual: Any, path: str = "") -> list[str]:
    if isinstance(expected, dict) and isinstance(actual, dict):
        out = []
        for k in sorted(set(expected) | set(actual)):
            if k not in actual:
                out.append(f"{path}/{k}: missing now")
            elif k not in expected:
                out.append(f"{path}/{k}: not in lock")
            else:
                out += _diff(expected[k], actual[k], f"{path}/{k}")
        return out
    return [] if expected == actual else [f"{path}: locked {expected!r}, now {actual!r}"]


def write_lock(path: Path = LOCK) -> dict[str, Any]:
    lock = build_lock()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    lock["meta"] = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": commit}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lock, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return lock


def verify_lock(path: Path = LOCK, include_datasets: bool = True, include_models: bool = True) -> None:
    """include_models=False skips the Ollama model digests (only for environments without Ollama,
    e.g. CI). Benchmark runs always call it with the defaults."""
    if not path.exists():
        raise Gate2Mismatch(f"No Gate 2 lock at {path}; run scripts/gate2_lock.py first")
    locked = json.loads(path.read_text(encoding="utf-8"))
    locked.pop("meta", None)
    if not include_datasets:
        locked.pop("datasets", None)
    current = build_lock(include_datasets)
    if not include_models:
        locked.pop("model_digests", None)
        current.pop("model_digests", None)
    problems = _diff(locked, current)
    if problems:
        raise Gate2Mismatch("Gate 2 inputs changed since the freeze:\n  " + "\n  ".join(problems))
