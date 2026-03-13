"""Tests for Bayesian Model Selection algorithm."""

import numpy as np
import pytest


def test_bms_clear_winner():
    """When one model has much higher evidence, it should win."""
    from xia_cog_model_v2.comparison.bms import bayesian_model_selection

    rng = np.random.default_rng(42)
    n_subjects = 30
    n_models = 3

    # Model 0 is clearly the best
    log_ev = rng.normal(0, 1, size=(n_subjects, n_models))
    log_ev[:, 0] += 10.0  # Strong evidence for model 0

    result = bayesian_model_selection(log_ev, seed=42)

    assert result.exceedance_prob[0] > 0.95
    assert result.protected_ep[0] > 0.90
    assert result.expected_freq[0] > 0.5
    assert result.bor < 0.05


def test_bms_equal_models():
    """When models are equally good, BOR should be high and EP ≈ 1/K."""
    from xia_cog_model_v2.comparison.bms import bayesian_model_selection

    rng = np.random.default_rng(123)
    n_subjects = 20
    n_models = 3

    log_ev = rng.normal(0, 0.1, size=(n_subjects, n_models))

    result = bayesian_model_selection(log_ev, seed=123)

    # With equal evidence, protected EP should be near uniform
    for k in range(n_models):
        assert abs(result.protected_ep[k] - 1.0 / n_models) < 0.25

    # BOR should be relatively high
    assert result.bor > 0.1


def test_bms_output_shape():
    """Output arrays have correct shape."""
    from xia_cog_model_v2.comparison.bms import bayesian_model_selection

    log_ev = np.random.default_rng(0).normal(size=(10, 4))
    result = bayesian_model_selection(log_ev, seed=0)

    assert result.alpha.shape == (4,)
    assert result.expected_freq.shape == (4,)
    assert result.exceedance_prob.shape == (4,)
    assert result.protected_ep.shape == (4,)
    assert isinstance(result.bor, float)


def test_bms_ep_sums_to_one():
    """Exceedance probabilities should sum to ~1."""
    from xia_cog_model_v2.comparison.bms import bayesian_model_selection

    log_ev = np.random.default_rng(7).normal(size=(15, 3))
    result = bayesian_model_selection(log_ev, seed=7)

    np.testing.assert_allclose(result.exceedance_prob.sum(), 1.0, atol=0.02)
    np.testing.assert_allclose(result.expected_freq.sum(), 1.0, atol=1e-10)


def test_bms_protected_ep_sum():
    """Protected EP should sum to ~1."""
    from xia_cog_model_v2.comparison.bms import bayesian_model_selection

    log_ev = np.random.default_rng(99).normal(size=(20, 5))
    result = bayesian_model_selection(log_ev, seed=99)

    np.testing.assert_allclose(result.protected_ep.sum(), 1.0, atol=0.02)


def test_bms_convergence():
    """VB should converge — alpha should stabilise."""
    from xia_cog_model_v2.comparison.bms import bayesian_model_selection

    rng = np.random.default_rng(55)
    log_ev = rng.normal(0, 2, size=(25, 3))
    log_ev[:, 1] += 5.0

    result = bayesian_model_selection(log_ev, max_iter=5000, tol=1e-12, seed=55)

    # Model 1 should have the highest alpha
    assert result.alpha[1] > result.alpha[0]
    assert result.alpha[1] > result.alpha[2]
