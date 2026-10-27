
from unittest.mock import patch

from src.schemas.state import PipelineState, Claim
from src.schemas.config import PipelineConfig
from src.agents.verifier_agent import VerifierAgent


def test_accepted_resolution_updates_config():
    state = PipelineState(
        input_path="test.h5ad",
        tissue="blood",
    )

    state.proposed_config = PipelineConfig(resolution=0.8)

    state.claims = [
        Claim(
            parameter="resolution",
            value=0.8,
            pmid="12345678",
            tissue="blood",
        )
    ]

    with patch(
        "src.rag.parameter_recommender.retrieve_alternative"
    ) as mock_alternative:
        result = VerifierAgent().run(state)

    assert result.config.resolution == 0.8
    assert result.proposed_config.resolution == 0.8
    assert result.claims[0].verified is True
    mock_alternative.assert_not_called()

def test_rejected_resolution_uses_safe_default():
    state = PipelineState(
        input_path="test.h5ad",
        tissue="blood",
    )

    state.proposed_config = PipelineConfig(resolution=0.8)

    state.claims = [
        Claim(
            parameter="resolution",
            value=99.0,
            pmid="12345678",
            tissue="blood",
        )
    ]

    with patch(
        "src.rag.parameter_recommender.retrieve_alternative",
        return_value=None,
    ) as mock_alternative:
        result = VerifierAgent().run(state)

    # Invalid recommendation must not become approved.
    assert result.config.resolution == PipelineConfig().resolution

    # The claim must remain unverified.
    assert result.claims[0].verified is False

    # The verifier should attempt to find a valid alternative.
    mock_alternative.assert_called_once()

def test_rejected_resolution_replaced_by_valid_alternative():
    state = PipelineState(
        input_path="test.h5ad",
        tissue="blood",
    )

    state.proposed_config = PipelineConfig(resolution=0.8)

    state.claims = [
        Claim(
            parameter="resolution",
            value=99.0,
            pmid="12345678",
            tissue="blood",
        )
    ]

    alternative = {
        "value": 0.8,
        "pmid": "87654321",
        "tissue": "blood",
    }

    with patch(
        "src.rag.parameter_recommender.retrieve_alternative",
        return_value=alternative,
    ) as mock_alternative:
        result = VerifierAgent().run(state)

    assert result.config.resolution == 0.8
    assert result.claims[0].verified is True
    assert result.claims[0].value == 0.8
    assert result.claims[0].pmid == "87654321"
    assert result.proposed_config.resolution == 0.8

    mock_alternative.assert_called_once()

def test_approved_resolution_reaches_leiden():
    from unittest.mock import MagicMock
    from src.pipeline.runner import run_analysis

    state = PipelineState(
        input_path="test.h5ad",
        tissue="blood",
    )

    state.proposed_config = PipelineConfig(resolution=0.8)
    state.claims = [
        Claim(
            parameter="resolution",
            value=0.8,
            pmid="12345678",
            tissue="blood",
        )
    ]

    with patch(
        "src.rag.parameter_recommender.retrieve_alternative"
    ):
        VerifierAgent().run(state)

    adata = MagicMock()

    # Mock expensive preprocessing so the test stays fast.
    with patch(
        "src.pipeline.runner.compute_qc_metrics",
        side_effect=lambda a: a,
    ), patch(
        "src.pipeline.runner.filter_cells_genes",
        side_effect=lambda a, *args: a,
    ), patch(
        "src.pipeline.runner.normalize",
        side_effect=lambda a, *args: a,
    ), patch(
        "src.pipeline.runner.select_hvg",
        side_effect=lambda a, *args: a,
    ), patch(
        "src.pipeline.runner.scale",
        side_effect=lambda a, *args: a,
    ), patch(
        "src.pipeline.runner.run_pca",
        side_effect=lambda a, *args: a,
    ), patch(
        "src.pipeline.runner.build_neighbors",
        side_effect=lambda a, *args: a,
    ), patch(
        "src.pipeline.runner.run_leiden",
        side_effect=lambda a, *args: a,
    ) as mock_leiden, patch(
        "src.pipeline.runner.run_umap",
        side_effect=lambda a, *args: a,
    ), patch(
        "src.pipeline.runner.rank_markers",
        side_effect=lambda a, *args: a,
    ):
        run_analysis(adata, state.config)

    # run_leiden(adata, resolution, random_state)
    assert mock_leiden.call_args.args[1] == 0.8



def _trusted_config():
    return PipelineConfig(
        min_genes=500,
        min_cells=10,
        target_sum=20_000,
        n_hvg=3000,
        use_harmony=True,
        batch_key="patient",
        random_state=42,
        resolution=0.6,
    )


def _assert_trusted_non_rag_settings(config):
    assert config.min_genes == 500
    assert config.min_cells == 10
    assert config.target_sum == 20_000
    assert config.n_hvg == 3000
    assert config.use_harmony is True
    assert config.batch_key == "patient"
    assert config.random_state == 42


def test_accepted_resolution_preserves_trusted_configuration():
    state = PipelineState(
        input_path="test.h5ad",
        tissue="blood",
        config=_trusted_config(),
    )
    trusted_before = state.trusted_config.model_dump()
    state.proposed_config = PipelineConfig(resolution=0.8)
    state.claims = [
        Claim("resolution", 0.8, pmid="12345679", tissue="blood")
    ]

    with patch(
        "src.rag.parameter_recommender.retrieve_alternative",
        return_value=None,
    ):
        VerifierAgent().run(state)

    assert state.config.resolution == 0.8
    _assert_trusted_non_rag_settings(state.config)
    assert state.trusted_config.model_dump() == trusted_before


def test_rejected_resolution_retains_trusted_baseline():
    state = PipelineState(
        input_path="test.h5ad",
        tissue="blood",
        config=_trusted_config(),
    )
    trusted_before = state.trusted_config.model_dump()
    state.proposed_config = PipelineConfig(resolution=0.8)
    state.claims = [
        Claim("resolution", 99.0, pmid="12345679", tissue="blood")
    ]

    with patch(
        "src.rag.parameter_recommender.retrieve_alternative",
        return_value=None,
    ):
        VerifierAgent().run(state)

    assert state.config.resolution == 0.6
    _assert_trusted_non_rag_settings(state.config)
    assert state.claims[0].verified is False
    assert state.trusted_config.model_dump() == trusted_before
    finalized = [
        event for event in state.log
        if event["action"] == "parameter_finalized"
    ][-1]
    assert finalized["detail"]["source"] == "trusted_config"
    assert finalized["detail"]["final"] == 0.6


def test_valid_alternative_preserves_trusted_configuration():
    state = PipelineState(
        input_path="test.h5ad",
        tissue="blood",
        config=_trusted_config(),
    )
    trusted_before = state.trusted_config.model_dump()
    state.proposed_config = PipelineConfig(resolution=0.8)
    state.claims = [
        Claim("resolution", 99.0, pmid="bad", tissue="blood")
    ]
    alternative = {
        "value": 0.8,
        "pmid": "87654322",
        "tissue": "blood",
    }

    with patch(
        "src.rag.parameter_recommender.retrieve_alternative",
        return_value=alternative,
    ):
        VerifierAgent().run(state)

    assert state.config.resolution == 0.8
    _assert_trusted_non_rag_settings(state.config)
    assert state.claims[0].verified is True
    assert state.trusted_config.model_dump() == trusted_before
    finalized = [
        event for event in state.log
        if event["action"] == "parameter_finalized"
    ][-1]
    assert finalized["detail"]["source"] == "verified_alternative"


def test_repeated_verifier_execution_is_idempotent():
    state = PipelineState(
        input_path="test.h5ad",
        tissue="blood",
        config=_trusted_config(),
    )
    trusted_before = state.trusted_config.model_dump()
    state.proposed_config = PipelineConfig(resolution=0.8)
    state.claims = [
        Claim("resolution", 0.8, pmid="12345679", tissue="blood")
    ]

    with patch(
        "src.rag.parameter_recommender.retrieve_alternative",
        return_value=None,
    ):
        VerifierAgent().run(state)
        first_approved = state.config.model_dump()
        VerifierAgent().run(state)
        second_approved = state.config.model_dump()

    assert second_approved == first_approved
    assert second_approved["resolution"] == 0.8
    _assert_trusted_non_rag_settings(state.config)
    assert state.trusted_config.model_dump() == trusted_before
