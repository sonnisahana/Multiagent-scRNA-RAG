"""Closed-loop agent logic: diagnostics and the rule decision (synthetic data, no LLM)."""
import numpy as np

from src.benchmarks import closed_loop_agent as cl

TYPES = [{"name": "A", "markers": ["a1", "a2"]}, {"name": "B", "markers": ["b1", "b2"]}]
GENES = ["a1", "a2", "b1", "b2"]


def _z(n_a=50, n_b=50):
    """Cells 0..n_a-1 express A markers, the rest express B markers."""
    z = np.zeros((n_a + n_b, 4))
    z[:n_a, :2], z[:n_a, 2:] = 2.0, -1.0
    z[n_a:, :2], z[n_a:, 2:] = -1.0, 2.0
    return z


def test_clean_partition_is_fully_coherent():
    labels = np.array(["0"] * 50 + ["1"] * 50)
    d = cl.diagnose(_z(), GENES, TYPES, labels, 0.5, None)
    assert d.assignment == {"0": "A", "1": "B"} and d.coherence == 1.0 and not d.mixed and not d.split


def test_merged_cluster_is_mixed_and_incoherent():
    z = _z()
    z[:, :] = np.vstack([np.tile([1.0, 1.0, 0.9, 0.9], (50, 1)), np.tile([1.0, 1.0, 0.9, 0.9], (50, 1))])
    d = cl.diagnose(z, GENES, TYPES, np.array(["0"] * 100), 0.1, None)
    assert d.mixed and d.coherence == 0.0


def test_oversplit_type_is_penalised():
    labels = np.array(["0"] * 25 + ["1"] * 25 + ["2"] * 50)
    d = cl.diagnose(_z(), GENES, TYPES, labels, 1.0, None)
    assert d.split == {"A": 2} and d.split_excess == 1 and d.objective() < d.coherence


def test_rule_moves_only_for_a_real_gain():
    clean = cl.diagnose(_z(), GENES, TYPES, np.array(["0"] * 50 + ["1"] * 50), 0.5, None)
    split = cl.diagnose(_z(), GENES, TYPES, np.array(["0"] * 25 + ["1"] * 25 + ["2"] * 50), 1.0, None)
    assert cl.rule_decision(clean, split, None) == "accept"         # higher resolution is worse
    assert cl.rule_decision(split, None, clean) == "decrease"       # lower resolution is better
    assert cl.rule_decision(clean, clean, clean) == "accept"        # no gain above MIN_GAIN
