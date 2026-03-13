"""Smoke tests for all model classes."""

import numpy as np
import pandas as pd
import pytest


def test_list_models():
    """Registry lists all 12 models."""
    from xia_cog_model_v2.models.registry import list_models

    models = list_models()
    assert len(models) == 12
    assert "rl_ab" in models
    assert "bayesian_sr_1k1v" in models
    assert "bayesian_observer_behrens2007" in models


def test_get_model_returns_instance():
    from xia_cog_model_v2.models.registry import get_model

    model = get_model("rl_ab")
    assert model.name == "rl_ab"
    assert "alpha" in model.param_names


def test_get_model_unknown_raises():
    from xia_cog_model_v2.models.registry import get_model

    with pytest.raises(KeyError, match="not found"):
        get_model("nonexistent_model")


def test_bayesian_models_have_stan_files():
    """All Bayesian models point to existing Stan files."""
    from pathlib import Path

    from xia_cog_model_v2.models.registry import get_model, list_models

    for name in list_models():
        if name.startswith("bayesian"):
            model = get_model(name)
            assert model.stan_file is not None
            assert Path(model.stan_file).exists(), f"Stan file missing for {name}"


def test_rl_models_have_no_stan_file():
    from xia_cog_model_v2.models.registry import get_model, list_models

    for name in list_models():
        if name.startswith("rl_"):
            model = get_model(name)
            assert model.stan_file is None


def test_ab_model_simulate():
    from xia_cog_model_v2.models.rl import ABModel

    model = ABModel()
    df = model.simulate({"alpha": 0.5}, n_trials=50, seed=42)
    assert len(df) == 50
    assert "stim_consistency" in df.columns
    assert "prediction" in df.columns
    assert "prediction_error" in df.columns


def test_bayesian_observer_simulate():
    from xia_cog_model_v2.models.bayesian import BayesianObserverBehrens2007

    model = BayesianObserverBehrens2007()
    df = model.simulate({"h": 0.1}, n_trials=100, seed=42)
    assert len(df) == 100
    assert "outcome" in df.columns


def test_sr_volatility_simulate():
    from xia_cog_model_v2.models.rl import SRVolatilityModel

    model = SRVolatilityModel()
    df = model.simulate({"alpha_s": 0.3, "alpha_v": 0.7}, n_trials=80, seed=42)
    assert len(df) == 80
    assert "prediction_error" in df.columns


def test_model_result_dataclass():
    from xia_cog_model_v2.models.base import ModelResult

    result = ModelResult(
        model_name="test",
        params={"a": 1.0},
        log_likelihood=np.array([-10.0]),
    )
    assert result.model_name == "test"
    assert result.summary() == {"a": 1.0}

    with pytest.raises(ValueError, match="No regressors"):
        result.extract_regressors("pe")


def test_model_result_extract_regressors():
    from xia_cog_model_v2.models.base import ModelResult

    result = ModelResult(
        model_name="test",
        params={},
        regressors={"pe": np.array([1.0, 2.0])},
    )
    pe = result.extract_regressors("pe")
    np.testing.assert_array_equal(pe, [1.0, 2.0])

    with pytest.raises(KeyError, match="not found"):
        result.extract_regressors("missing")
