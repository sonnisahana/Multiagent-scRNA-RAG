# scripts/gate2_lock.py — write or check the Gate 2 lock (PROTOCOL.md section 9)
"""python scripts/gate2_lock.py           write reproducibility/gate2_lock.json
   python scripts/gate2_lock.py --check   verify every frozen input is unchanged"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.benchmarks.gate2 import LOCK, Gate2Mismatch, verify_lock, write_lock  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--check", action="store_true")
args = ap.parse_args()
t = time.time()
if args.check:
    try:
        verify_lock()
    except Gate2Mismatch as exc:
        print(exc)
        sys.exit(1)
    print(f"Gate 2 lock OK ({time.time() - t:.0f}s)")
else:
    lock = write_lock()
    print(f"wrote {LOCK} ({time.time() - t:.0f}s): {len(lock['datasets'])} datasets, "
          f"{len(lock['knowledge'])} knowledge files, {len(lock['label_maps'])} label maps, "
          f"digests {lock['model_digests']}")
