"""Gate 2 lock: unchanged inputs verify, any change is reported."""
import json

import pytest

from src.benchmarks.gate2 import LOCK, Gate2Mismatch, verify_lock


def test_committed_lock_verifies():
    # datasets and Ollama model digests are machine-specific; scripts/gate2_lock.py --check covers them
    verify_lock(include_datasets=False, include_models=False)


def test_changed_input_is_reported(tmp_path):
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    name = next(iter(lock["label_maps"]))
    lock["label_maps"][name] = "0" * 64
    lock["router"]["prompt_sha256"] = "edited"
    path = tmp_path / "lock.json"
    path.write_text(json.dumps(lock), encoding="utf-8")
    with pytest.raises(Gate2Mismatch) as err:
        verify_lock(path, include_datasets=False, include_models=False)
    assert name in str(err.value) and "prompt_sha256" in str(err.value)


def test_missing_lock_fails(tmp_path):
    with pytest.raises(Gate2Mismatch, match="No Gate 2 lock"):
        verify_lock(tmp_path / "none.json")
