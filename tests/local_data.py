"""Skip marker for tests that read local data files kept out of git (large .h5ad inputs).

On a developer machine with the data the tests run; in a fresh clone or CI they are skipped
with a reason instead of failing."""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def requires_local_data(*paths: str):
    missing = [p for p in paths if not (ROOT / p).exists()]
    return pytest.mark.skipif(bool(missing), reason=f"local data not present (git-ignored): {', '.join(missing)}")
