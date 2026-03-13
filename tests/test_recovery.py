"""Tests for parameter recovery utilities."""

import numpy as np
import pytest


def test_parameter_recovery_ab_model():
    """AB model should recover alpha from simulated data."""
    from xia_cog_model_v2.diagnostics.recovery import parameter_recovery
    from xia_cog_model_v2.models.rl import ABModel

    model = ABModel()
    true_params_list = [{"alpha": 0.3}, {"alpha": 0.7}]

    df = parameter_recovery(
        model,
        true_params_list,
        n_trials=200,
        seed=42,
    )

    assert len(df) == 2
    assert "alpha_true" in df.columns
    assert "alpha_recovered" in df.columns

    # Recovered values should be in valid range
    for _, row in df.iterrows():
        assert 0.0 <= row["alpha_recovered"] <= 1.0
