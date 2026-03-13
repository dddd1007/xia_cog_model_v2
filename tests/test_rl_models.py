"""Tests for JAX RL model correctness and bug fixes."""

import jax.numpy as jnp
import numpy as np
import pytest


def test_ab_model_known_alpha():
    """With alpha=0.5, PE and predictions should follow RW update."""
    from xia_cog_model_v2.models.rl import ab_model_fn

    seq = jnp.array([1.0, 1.0, 0.0, 0.0, 1.0])
    result = ab_model_fn(0.5, seq)

    preds = np.array(result["prediction_sequence"])
    pes = np.array(result["prediction_error"])

    # Trial 1: pred=0.5, outcome=1 → PE=0.5
    np.testing.assert_allclose(preds[0], 0.5, atol=1e-5)
    np.testing.assert_allclose(pes[0], 0.5, atol=1e-5)

    # Trial 2: pred=0.5+0.5*0.5=0.75, outcome=1 → PE=0.25
    np.testing.assert_allclose(preds[1], 0.75, atol=1e-5)
    np.testing.assert_allclose(pes[1], 0.25, atol=1e-5)

    # Trial 3: pred=0.75+0.5*0.25=0.875, outcome=0 → PE=-0.875
    np.testing.assert_allclose(preds[2], 0.875, atol=1e-5)
    np.testing.assert_allclose(pes[2], -0.875, atol=1e-5)


def test_ab_model_alpha_zero():
    """With alpha=0, predictions never change from 0.5."""
    from xia_cog_model_v2.models.rl import ab_model_fn

    seq = jnp.array([1.0, 0.0, 1.0, 0.0])
    result = ab_model_fn(0.0, seq)
    preds = np.array(result["prediction_sequence"])
    np.testing.assert_allclose(preds, 0.5, atol=1e-5)


def test_ab_model_alpha_one():
    """With alpha=1, prediction becomes previous outcome."""
    from xia_cog_model_v2.models.rl import ab_model_fn

    seq = jnp.array([1.0, 0.0, 1.0])
    result = ab_model_fn(1.0, seq)
    preds = np.array(result["prediction_sequence"])
    # pred[0] = 0.5 (initial)
    # pred[1] = 0.5 + 1*(1-0.5) = 1.0
    # pred[2] = 1.0 + 1*(0-1.0) = 0.0
    np.testing.assert_allclose(preds, [0.5, 1.0, 0.0], atol=1e-5)


def test_sr_volatility_pe_bug_fix():
    """Verify the PE bug fix: PE = outcome - prediction, no -1.

    The original Julia code had an inconsistent -1 subtraction in the
    stable condition for right-stimulus trials. The fixed version uses
    PE = reaction_loc - current_prediction consistently.
    """
    from xia_cog_model_v2.models.rl import sr_volatility_model_fn

    # Single right-stimulus trial in stable condition
    stim_loc = jnp.array([1.0])  # right
    reaction_loc = jnp.array([1.0])  # right response
    volatility = jnp.array([0.0])  # stable

    result = sr_volatility_model_fn(0.5, 0.5, stim_loc, reaction_loc, volatility)

    pe = float(result["prediction_error"][0])
    # Initial predict_r = 0.5, outcome = 1.0
    # Correct: PE = 1.0 - 0.5 = 0.5
    # Bug would give: PE = 1.0 - 1.0 - 0.5 = -0.5
    np.testing.assert_allclose(pe, 0.5, atol=1e-5)


def test_sr_volatility_pe_consistent_across_conditions():
    """PE formula should be the same in stable and volatile conditions."""
    from xia_cog_model_v2.models.rl import sr_volatility_model_fn

    stim_loc = jnp.array([1.0])
    reaction_loc = jnp.array([1.0])

    result_stable = sr_volatility_model_fn(
        0.5, 0.5, stim_loc, reaction_loc, jnp.array([0.0])
    )
    result_volatile = sr_volatility_model_fn(
        0.5, 0.5, stim_loc, reaction_loc, jnp.array([1.0])
    )

    # Same PE regardless of condition (same initial state)
    np.testing.assert_allclose(
        result_stable["prediction_error"][0],
        result_volatile["prediction_error"][0],
        atol=1e-5,
    )


def test_sr_model_left_right_separate():
    """SR model should track left and right predictions independently."""
    from xia_cog_model_v2.models.rl import sr_volatility_model_fn

    # Alternate left and right stimuli
    stim_loc = jnp.array([0.0, 1.0, 0.0, 1.0])
    reaction_loc = jnp.array([1.0, 0.0, 1.0, 0.0])
    volatility = jnp.array([0.0, 0.0, 0.0, 0.0])

    result = sr_volatility_model_fn(0.5, 0.5, stim_loc, reaction_loc, volatility)

    pred_l = np.array(result["prediction_left"])
    pred_r = np.array(result["prediction_right"])

    # Left predictions should increase (outcome=1), right should decrease (outcome=0)
    assert pred_l[2] > pred_l[0]  # Left updated on trials 0,2
    assert pred_r[3] < pred_r[1]  # Right updated on trials 1,3


def test_ab_volatility_model():
    """AB volatility model uses different LR for stable/volatile."""
    from xia_cog_model_v2.models.rl import ab_volatility_model_fn

    seq = jnp.array([1.0, 1.0])
    vol = jnp.array([0.0, 1.0])

    result = ab_volatility_model_fn(0.1, 0.9, seq, vol)
    pes = np.array(result["prediction_error"])

    # Both start at pred=0.5, outcome=1 → PE=0.5
    np.testing.assert_allclose(pes[0], 0.5, atol=1e-5)

    # After trial 1: pred = 0.5 + 0.1*0.5 = 0.55 (stable LR)
    # Trial 2: PE = 1 - 0.55 = 0.45
    np.testing.assert_allclose(pes[1], 0.45, atol=1e-5)


def test_sr_sep_alpha_model():
    """Separate alpha model uses different LR for left vs right."""
    from xia_cog_model_v2.models.rl import sr_sep_alpha_model_fn

    stim_loc = jnp.array([0.0, 1.0, 0.0])
    reaction_loc = jnp.array([1.0, 1.0, 1.0])

    result = sr_sep_alpha_model_fn(0.1, 0.9, stim_loc, reaction_loc)
    pred_l = np.array(result["prediction_left"])
    pred_r = np.array(result["prediction_right"])

    # Left updates with alpha_l=0.1 (slow), right with alpha_r=0.9 (fast)
    # After trial 0 (left stim): pred_l = 0.5 + 0.1*0.5 = 0.55
    np.testing.assert_allclose(pred_l[1], 0.55, atol=1e-5)

    # After trial 1 (right stim): pred_r = 0.5 + 0.9*0.5 = 0.95
    np.testing.assert_allclose(pred_r[2], 0.95, atol=1e-5)


def test_compute_regressors():
    """CogModel wrapper computes regressors correctly."""
    import pandas as pd

    from xia_cog_model_v2.models.rl import ABModel

    model = ABModel()
    data = pd.DataFrame({"stim_consistency": [1, 1, 0, 0, 1]})
    regs = model.compute_regressors({"alpha": 0.5}, data)

    assert "prediction_error" in regs
    assert "prediction_sequence" in regs
    assert len(regs["prediction_error"]) == 5
