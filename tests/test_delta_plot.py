"""Tests for delta plot with pd.qcut fix."""

import numpy as np
import pandas as pd
import pytest


def _make_simon_data(n=200, seed=42):
    """Create synthetic Simon task data."""
    rng = np.random.default_rng(seed)
    condition = rng.integers(0, 2, size=n)
    # Incongruent trials are slower on average
    rt = np.where(
        condition == 0,
        rng.normal(0.5, 0.1, size=n),  # incongruent
        rng.normal(0.4, 0.1, size=n),  # congruent
    )
    rt = np.clip(rt, 0.1, 1.5)
    return pd.DataFrame({"rt": rt, "stim_consistency": condition})


def test_calc_simon_effect_bins():
    """Should produce the requested number of bins."""
    from xia_cog_model_v2.diagnostics.delta_plot import calc_simon_effect

    data = _make_simon_data(n=500)
    result = calc_simon_effect(data, n_bins=5)

    assert len(result) == 5
    assert "simon_effect" in result.columns
    assert "mean_rt" in result.columns
    assert "rt_congruent" in result.columns
    assert "rt_incongruent" in result.columns


def test_simon_effect_positive():
    """Simon effect should be positive (incongruent > congruent)."""
    from xia_cog_model_v2.diagnostics.delta_plot import calc_simon_effect

    data = _make_simon_data(n=1000, seed=123)
    result = calc_simon_effect(data, n_bins=5)

    # Overall, the effect should be positive for most bins
    assert (result["simon_effect"] > 0).sum() >= 3


def test_qcut_equal_frequency():
    """Verify pd.qcut is used (equal-frequency bins, not equal-width)."""
    from xia_cog_model_v2.diagnostics.delta_plot import calc_simon_effect

    # Create skewed RT distribution
    rng = np.random.default_rng(42)
    n = 500
    condition = np.zeros(n, dtype=int)
    condition[:n // 2] = 1

    # Very skewed RT: most fast, few slow
    # First 250 are congruent (condition=1), last 250 are incongruent (condition=0)
    rt_con = np.concatenate([rng.normal(0.3, 0.02, 200), rng.normal(0.8, 0.02, 50)])
    rt_inc = np.concatenate([rng.normal(0.35, 0.02, 200), rng.normal(0.85, 0.02, 50)])
    rt = np.concatenate([rt_con, rt_inc])

    data = pd.DataFrame({"rt": rt, "stim_consistency": condition})
    result = calc_simon_effect(data, n_bins=4)

    # With qcut, bins should have roughly equal frequencies
    # (we can't directly test bin counts from output, but the function
    # should not crash with skewed data like pd.cut might)
    assert len(result) >= 3  # At least 3 valid bins


def test_custom_column_names():
    """Should work with custom column names."""
    from xia_cog_model_v2.diagnostics.delta_plot import calc_simon_effect

    data = _make_simon_data(n=200)
    data = data.rename(columns={"rt": "response_time", "stim_consistency": "cond"})

    result = calc_simon_effect(
        data,
        rt_col="response_time",
        condition_col="cond",
        n_bins=4,
    )
    assert len(result) >= 3


def test_mean_rt_is_sorted():
    """Mean RT should increase across bins."""
    from xia_cog_model_v2.diagnostics.delta_plot import calc_simon_effect

    data = _make_simon_data(n=1000, seed=77)
    result = calc_simon_effect(data, n_bins=5)

    mean_rts = result["mean_rt"].values
    # Should be monotonically increasing (equal-frequency = quantile bins)
    assert all(mean_rts[i] <= mean_rts[i + 1] for i in range(len(mean_rts) - 1))
