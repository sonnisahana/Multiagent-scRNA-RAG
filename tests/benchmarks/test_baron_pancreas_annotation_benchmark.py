import pandas as pd
import pytest
from src.benchmarks.baron_pancreas_annotation_benchmark import UNASSIGNED, expand_predictions, load_fixed_assignments, map_prediction, score_predictions

def test_frozen_mapping_and_unsupported_abstention():
    assert map_prediction("alpha cell","main")==("alpha","mapped_supported_reference_label")
    assert map_prediction("MHC class II cell","main")[0]==UNASSIGNED
    assert map_prediction("mast cell","main")[0]==UNASSIGNED
    assert map_prediction("mast cell","fine")[0]=="immune__mast"

def test_pruned_label_abstains():
    assert map_prediction(UNASSIGNED,"main")[0]==UNASSIGNED
    assert map_prediction(None,"fine")[0]==UNASSIGNED

def test_fixed_assignments_require_cell_order_and_count(tmp_path):
    path=tmp_path/"a.csv"; pd.DataFrame({"cell_id":["a","b"],"leiden":["0","1"]}).to_csv(path,index=False)
    from src.benchmarks.baron_pancreas_annotation_benchmark import sha256_file
    with pytest.raises(ValueError,match="cell order"):
        load_fixed_assignments(path,["b","a"],expected_sha256=sha256_file(path),expected_clusters=2)

def test_expand_predictions_preserves_cell_order():
    pred=pd.DataFrame([{"partition":"p","cluster_id":"0","raw_label":"alpha cell","pruned_label":"alpha cell","main_prediction":"alpha","main_abstention_reason":"mapped","fine_prediction":"alpha","fine_abstention_reason":"mapped"}])
    assignments={"p":pd.Series(["0","0"],index=["c1","c2"])}
    assert expand_predictions(pred,assignments).cell_id.tolist()==["c1","c2"]

def test_unassigned_counts_in_denominator_and_coverage():
    frame=pd.DataFrame({"truth":["alpha","beta","beta"],"pred":["alpha",UNASSIGNED,"alpha"]})
    metrics,_,_=score_predictions(frame,"truth","pred",["alpha","beta"],{"alpha","beta"})
    assert metrics["all_cell_accuracy"]==pytest.approx(1/3)
    assert metrics["prediction_coverage"]==pytest.approx(2/3)
    assert metrics["accuracy_among_assigned"]==pytest.approx(1/2)

def test_unsupported_false_assignment_rate():
    frame=pd.DataFrame({"truth":["other","other","alpha"],"pred":[UNASSIGNED,"alpha","alpha"]})
    metrics,_,_=score_predictions(frame,"truth","pred",["alpha","other"],{"alpha"})
    assert metrics["taxonomy_eligibility"]==pytest.approx(1/3)
    assert metrics["unsupported_true_classes"]["false_assignment_rate"]==pytest.approx(.5)

def test_annotation_ari_is_reported():
    perfect=pd.DataFrame({"truth":["alpha","alpha","beta","beta"],"pred":["alpha","alpha","beta","beta"]})
    relabelled=pd.DataFrame({"truth":["alpha","alpha","beta","beta"],"pred":["beta","beta","alpha","alpha"]})
    mixed=pd.DataFrame({"truth":["alpha","alpha","beta","beta"],"pred":["alpha","beta","alpha","beta"]})
    score=lambda f: score_predictions(f,"truth","pred",["alpha","beta"],{"alpha","beta"})[0]["annotation_ari"]
    assert score(perfect)==pytest.approx(1.0)
    assert score(relabelled)==pytest.approx(1.0)   # ARI ignores label names; accuracy does not
    assert score(mixed)<=0.0
