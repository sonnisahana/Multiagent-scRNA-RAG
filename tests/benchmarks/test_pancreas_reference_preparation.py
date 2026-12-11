from __future__ import annotations

import pandas as pd
import pytest

from src.benchmarks.pancreas_reference_preparation import (
    AUTHOR_LABEL, CELL_ID, DISEASE, DONOR, MAIN_MAPPING, QUALITY,
    selected_reference_metadata, validate_and_align_metadata,
)


def metadata(ids=("a", "b")):
    return pd.DataFrame({CELL_ID:list(ids), QUALITY:["OK"]*len(ids), AUTHOR_LABEL:["alpha cell","mast cell"][:len(ids)], DONOR:["d1"]*len(ids), DISEASE:["normal"]*len(ids)})


def test_metadata_exact_set_and_order_alignment():
    aligned=validate_and_align_metadata(metadata(), ["b","a"])
    assert aligned[CELL_ID].tolist()==["b","a"]


def test_metadata_rejects_duplicate_and_missing_ids():
    with pytest.raises(ValueError, match="duplicated"):
        validate_and_align_metadata(metadata(("a","a")), ["a","b"])
    with pytest.raises(ValueError, match="mismatch"):
        validate_and_align_metadata(metadata(), ["a","c"])


def test_reference_selection_and_predeclared_abstention():
    frame=metadata()
    frame.loc[1, AUTHOR_LABEL]="MHC class II cell"
    selected=selected_reference_metadata(frame)
    assert selected.iloc[0]["baron_main_mapping"]=="alpha"
    assert pd.isna(selected.iloc[1]["baron_main_mapping"])
    assert selected.iloc[1]["mapping_status_main"]=="abstain_unsupported_or_ambiguous"
    assert MAIN_MAPPING["other" if "other" in MAIN_MAPPING else "epsilon cell"] is None


def test_quality_failed_cells_are_not_reference_training_cells():
    frame=metadata()
    frame.loc[0, QUALITY]="OK, filtered"
    selected=selected_reference_metadata(frame)
    assert selected[CELL_ID].tolist()==["b"]
