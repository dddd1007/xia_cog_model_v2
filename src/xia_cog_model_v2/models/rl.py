"""Reinforcement learning models ported from Julia to JAX.

Five RL model variants for the Simon task:
1. ab_model — Abstract-Bias (Jiang 2014 Eq.3)
2. ab_volatility_model — AB with separate stable/volatile learning rates
3. sr_volatility_model — S-R learning with volatility (core innovation)
4. sr_sep_alpha_model — S-R with separate left/right learning rates
5. sr_sep_alpha_volatility_model — S-R with 4 learning rates

All models use ``jax.lax.scan`` for efficient trial-by-trial computation
and are decorated with ``@jax.jit`` for compilation.
"""

from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from xia_cog_model_v2.models.base import CogModel, ModelResult


# ---------------------------------------------------------------------------
# Pure-JAX model functions (jit-compiled, vmap-compatible)
# ---------------------------------------------------------------------------


@jax.jit
def ab_model_fn(
    alpha: float,
    stim_consistency_seq: jnp.ndarray,
) -> Dict[str, jnp.ndarray]:
    """Abstract-Bias RL model (Jiang 2014 Eq.3).

    Parameters
    ----------
    alpha : float
        Learning rate in (0, 1).
    stim_consistency_seq : array of int
        Stimulus consistency sequence (0=incongruent, 1=congruent).

    Returns
    -------
    dict
        ``prediction_sequence``, ``prediction_error``.
    """
    n_trials = stim_consistency_seq.shape[0]

    def step(pred: float, outcome: jnp.ndarray) -> Tuple[float, Tuple[float, float]]:
        pe = outcome - pred
        new_pred = pred + alpha * pe
        return new_pred, (pred, pe)

    _, (predictions, pes) = jax.lax.scan(step, 0.5, stim_consistency_seq)

    return {
        "prediction_sequence": predictions,
        "prediction_error": pes,
    }


@jax.jit
def ab_volatility_model_fn(
    alpha_s: float,
    alpha_v: float,
    stim_consistency_seq: jnp.ndarray,
    exp_volatility_seq: jnp.ndarray,
) -> Dict[str, jnp.ndarray]:
    """AB model with separate learning rates for stable/volatile conditions.

    Parameters
    ----------
    alpha_s : float
        Learning rate for stable condition.
    alpha_v : float
        Learning rate for volatile condition.
    stim_consistency_seq : array
        Stimulus consistency (0/1).
    exp_volatility_seq : array
        Experimental volatility condition (0=stable, 1=volatile).
    """
    def step(
        pred: float, inputs: Tuple[jnp.ndarray, jnp.ndarray]
    ) -> Tuple[float, Tuple[float, float]]:
        outcome, vol = inputs
        pe = outcome - pred
        lr = jnp.where(vol == 0, alpha_s, alpha_v)
        new_pred = pred + lr * pe
        return new_pred, (pred, pe)

    _, (predictions, pes) = jax.lax.scan(
        step, 0.5, (stim_consistency_seq, exp_volatility_seq)
    )

    return {
        "prediction_sequence": predictions,
        "prediction_error": pes,
    }


@jax.jit
def sr_volatility_model_fn(
    alpha_s: float,
    alpha_v: float,
    stim_loc_seq: jnp.ndarray,
    reaction_loc_seq: jnp.ndarray,
    exp_volatility_seq: jnp.ndarray,
) -> Dict[str, jnp.ndarray]:
    """S-R learning model with volatility — core innovation from Xia et al.

    Tracks separate left/right stimulus predictions. Uses different learning
    rates for stable vs. volatile conditions.

    BUG FIX: The original Julia code had an inconsistent ``-1`` subtraction
    in the stable+right-stimulus PE computation (line 142). This has been
    removed so PE = outcome - prediction consistently.

    Parameters
    ----------
    alpha_s : float
        Learning rate for stable condition.
    alpha_v : float
        Learning rate for volatile condition.
    stim_loc_seq : array
        Stimulus location (0=left, 1=right).
    reaction_loc_seq : array
        Reaction location (0=left, 1=right).
    exp_volatility_seq : array
        Volatility condition (0=stable, 1=volatile).
    """
    # State: (predict_l, predict_r)
    init_state = (0.5, 0.5)

    def step(
        state: Tuple[float, float],
        inputs: Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
    ) -> Tuple[
        Tuple[float, float], Tuple[float, float, float, float]
    ]:
        predict_l, predict_r = state
        stim_loc, reaction_loc, vol = inputs

        lr = jnp.where(vol == 0, alpha_s, alpha_v)

        # Select prediction based on stimulus location
        current_pred = jnp.where(stim_loc == 0, predict_l, predict_r)

        # PE = outcome - prediction (BUG FIX: no -1 subtraction)
        pe = reaction_loc - current_pred

        # Update only the active side
        new_predict_l = jnp.where(stim_loc == 0, predict_l + lr * pe, predict_l)
        new_predict_r = jnp.where(stim_loc == 1, predict_r + lr * pe, predict_r)

        return (new_predict_l, new_predict_r), (
            current_pred,
            pe,
            predict_l,
            predict_r,
        )

    _, (predictions, pes, pred_lefts, pred_rights) = jax.lax.scan(
        step,
        init_state,
        (stim_loc_seq, reaction_loc_seq, exp_volatility_seq),
    )

    return {
        "prediction_sequence": predictions,
        "prediction_error": pes,
        "prediction_left": pred_lefts,
        "prediction_right": pred_rights,
    }


@jax.jit
def sr_sep_alpha_model_fn(
    alpha_l: float,
    alpha_r: float,
    stim_loc_seq: jnp.ndarray,
    reaction_loc_seq: jnp.ndarray,
) -> Dict[str, jnp.ndarray]:
    """S-R model with separate learning rates for left/right stimuli.

    Parameters
    ----------
    alpha_l : float
        Learning rate for left-stimulus trials.
    alpha_r : float
        Learning rate for right-stimulus trials.
    stim_loc_seq : array
        Stimulus location (0=left, 1=right).
    reaction_loc_seq : array
        Reaction location (0=left, 1=right).
    """
    init_state = (0.5, 0.5)

    def step(
        state: Tuple[float, float],
        inputs: Tuple[jnp.ndarray, jnp.ndarray],
    ) -> Tuple[
        Tuple[float, float], Tuple[float, float, float, float]
    ]:
        predict_l, predict_r = state
        stim_loc, reaction_loc = inputs

        current_pred = jnp.where(stim_loc == 0, predict_l, predict_r)
        pe = reaction_loc - current_pred
        lr = jnp.where(stim_loc == 0, alpha_l, alpha_r)

        new_predict_l = jnp.where(stim_loc == 0, predict_l + lr * pe, predict_l)
        new_predict_r = jnp.where(stim_loc == 1, predict_r + lr * pe, predict_r)

        return (new_predict_l, new_predict_r), (
            current_pred,
            pe,
            predict_l,
            predict_r,
        )

    _, (predictions, pes, pred_lefts, pred_rights) = jax.lax.scan(
        step, init_state, (stim_loc_seq, reaction_loc_seq)
    )

    return {
        "prediction_sequence": predictions,
        "prediction_error": pes,
        "prediction_left": pred_lefts,
        "prediction_right": pred_rights,
    }


@jax.jit
def sr_sep_alpha_volatility_model_fn(
    alpha_s_l: float,
    alpha_s_r: float,
    alpha_v_l: float,
    alpha_v_r: float,
    stim_loc_seq: jnp.ndarray,
    reaction_loc_seq: jnp.ndarray,
    exp_volatility_seq: jnp.ndarray,
) -> Dict[str, jnp.ndarray]:
    """S-R model with 4 learning rates (stable/volatile x left/right).

    The most complex RL variant, with separate learning rates for each
    combination of volatility condition and stimulus side.

    Parameters
    ----------
    alpha_s_l, alpha_s_r : float
        Learning rates for stable condition (left/right).
    alpha_v_l, alpha_v_r : float
        Learning rates for volatile condition (left/right).
    stim_loc_seq : array
        Stimulus location (0=left, 1=right).
    reaction_loc_seq : array
        Reaction location (0=left, 1=right).
    exp_volatility_seq : array
        Volatility condition (0=stable, 1=volatile).
    """
    init_state = (0.5, 0.5)

    def step(
        state: Tuple[float, float],
        inputs: Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
    ) -> Tuple[
        Tuple[float, float], Tuple[float, float, float, float]
    ]:
        predict_l, predict_r = state
        stim_loc, reaction_loc, vol = inputs

        current_pred = jnp.where(stim_loc == 0, predict_l, predict_r)
        pe = reaction_loc - current_pred

        # Select learning rate based on volatility and stimulus side
        lr_stable = jnp.where(stim_loc == 0, alpha_s_l, alpha_s_r)
        lr_volatile = jnp.where(stim_loc == 0, alpha_v_l, alpha_v_r)
        lr = jnp.where(vol == 0, lr_stable, lr_volatile)

        new_predict_l = jnp.where(stim_loc == 0, predict_l + lr * pe, predict_l)
        new_predict_r = jnp.where(stim_loc == 1, predict_r + lr * pe, predict_r)

        return (new_predict_l, new_predict_r), (
            current_pred,
            pe,
            predict_l,
            predict_r,
        )

    _, (predictions, pes, pred_lefts, pred_rights) = jax.lax.scan(
        step,
        init_state,
        (stim_loc_seq, reaction_loc_seq, exp_volatility_seq),
    )

    return {
        "prediction_sequence": predictions,
        "prediction_error": pes,
        "prediction_left": pred_lefts,
        "prediction_right": pred_rights,
    }


# ---------------------------------------------------------------------------
# CogModel wrappers
# ---------------------------------------------------------------------------


class ABModel(CogModel):
    """Abstract-Bias RL model (Jiang 2014 Eq.3)."""

    name = "rl_ab"
    param_names = ["alpha"]

    def prepare_data(self, data: pd.DataFrame) -> Dict[str, Any]:
        return {
            "stim_consistency_seq": jnp.array(
                data["stim_consistency"].values, dtype=jnp.float32
            ),
        }

    def fit(self, data: Any, **kwargs: Any) -> ModelResult:
        from xia_cog_model_v2.estimation.jax_backend import grid_search

        prepped = self.prepare_data(data) if isinstance(data, pd.DataFrame) else data
        param_grid = kwargs.pop("param_grid", {"alpha": np.linspace(0.01, 0.99, 50)})
        result = grid_search(
            lambda alpha: ab_model_fn(alpha, prepped["stim_consistency_seq"]),
            prepped,
            param_grid,
            **kwargs,
        )
        return result

    def simulate(
        self, params: Dict[str, float], n_trials: int, **kwargs: Any
    ) -> pd.DataFrame:
        rng = np.random.default_rng(kwargs.get("seed", None))
        consistency = rng.integers(0, 2, size=n_trials)
        result = ab_model_fn(
            params["alpha"], jnp.array(consistency, dtype=jnp.float32)
        )
        return pd.DataFrame(
            {
                "stim_consistency": consistency,
                "prediction": np.array(result["prediction_sequence"]),
                "prediction_error": np.array(result["prediction_error"]),
            }
        )

    def compute_regressors(
        self, params: Dict[str, Any], data: pd.DataFrame
    ) -> Dict[str, np.ndarray]:
        prepped = self.prepare_data(data)
        result = ab_model_fn(params["alpha"], prepped["stim_consistency_seq"])
        return {
            "prediction_error": np.array(result["prediction_error"]),
            "prediction_sequence": np.array(result["prediction_sequence"]),
        }


class ABVolatilityModel(CogModel):
    """AB model with separate stable/volatile learning rates."""

    name = "rl_ab_volatility"
    param_names = ["alpha_s", "alpha_v"]

    def prepare_data(self, data: pd.DataFrame) -> Dict[str, Any]:
        return {
            "stim_consistency_seq": jnp.array(
                data["stim_consistency"].values, dtype=jnp.float32
            ),
            "exp_volatility_seq": jnp.array(
                data["exp_volatility"].values, dtype=jnp.float32
            ),
        }

    def fit(self, data: Any, **kwargs: Any) -> ModelResult:
        from xia_cog_model_v2.estimation.jax_backend import grid_search

        prepped = self.prepare_data(data) if isinstance(data, pd.DataFrame) else data
        param_grid = kwargs.pop(
            "param_grid",
            {
                "alpha_s": np.linspace(0.01, 0.99, 30),
                "alpha_v": np.linspace(0.01, 0.99, 30),
            },
        )
        result = grid_search(
            lambda alpha_s, alpha_v: ab_volatility_model_fn(
                alpha_s,
                alpha_v,
                prepped["stim_consistency_seq"],
                prepped["exp_volatility_seq"],
            ),
            prepped,
            param_grid,
            **kwargs,
        )
        return result

    def simulate(
        self, params: Dict[str, float], n_trials: int, **kwargs: Any
    ) -> pd.DataFrame:
        rng = np.random.default_rng(kwargs.get("seed", None))
        consistency = rng.integers(0, 2, size=n_trials)
        volatility = rng.integers(0, 2, size=n_trials)
        result = ab_volatility_model_fn(
            params["alpha_s"],
            params["alpha_v"],
            jnp.array(consistency, dtype=jnp.float32),
            jnp.array(volatility, dtype=jnp.float32),
        )
        return pd.DataFrame(
            {
                "stim_consistency": consistency,
                "exp_volatility": volatility,
                "prediction": np.array(result["prediction_sequence"]),
                "prediction_error": np.array(result["prediction_error"]),
            }
        )

    def compute_regressors(
        self, params: Dict[str, Any], data: pd.DataFrame
    ) -> Dict[str, np.ndarray]:
        prepped = self.prepare_data(data)
        result = ab_volatility_model_fn(
            params["alpha_s"],
            params["alpha_v"],
            prepped["stim_consistency_seq"],
            prepped["exp_volatility_seq"],
        )
        return {
            "prediction_error": np.array(result["prediction_error"]),
            "prediction_sequence": np.array(result["prediction_sequence"]),
        }


class SRVolatilityModel(CogModel):
    """S-R learning model with volatility (core innovation, Xia et al. 2023)."""

    name = "rl_sr_volatility"
    param_names = ["alpha_s", "alpha_v"]

    def prepare_data(self, data: pd.DataFrame) -> Dict[str, Any]:
        return {
            "stim_loc_seq": jnp.array(
                data["stim_loc"].values, dtype=jnp.float32
            ),
            "reaction_loc_seq": jnp.array(
                data["reaction_loc"].values, dtype=jnp.float32
            ),
            "exp_volatility_seq": jnp.array(
                data["exp_volatility"].values, dtype=jnp.float32
            ),
        }

    def fit(self, data: Any, **kwargs: Any) -> ModelResult:
        from xia_cog_model_v2.estimation.jax_backend import grid_search

        prepped = self.prepare_data(data) if isinstance(data, pd.DataFrame) else data
        param_grid = kwargs.pop(
            "param_grid",
            {
                "alpha_s": np.linspace(0.01, 0.99, 30),
                "alpha_v": np.linspace(0.01, 0.99, 30),
            },
        )
        result = grid_search(
            lambda alpha_s, alpha_v: sr_volatility_model_fn(
                alpha_s,
                alpha_v,
                prepped["stim_loc_seq"],
                prepped["reaction_loc_seq"],
                prepped["exp_volatility_seq"],
            ),
            prepped,
            param_grid,
            **kwargs,
        )
        return result

    def simulate(
        self, params: Dict[str, float], n_trials: int, **kwargs: Any
    ) -> pd.DataFrame:
        rng = np.random.default_rng(kwargs.get("seed", None))
        stim_loc = rng.integers(0, 2, size=n_trials)
        reaction_loc = rng.integers(0, 2, size=n_trials)
        volatility = rng.integers(0, 2, size=n_trials)
        result = sr_volatility_model_fn(
            params["alpha_s"],
            params["alpha_v"],
            jnp.array(stim_loc, dtype=jnp.float32),
            jnp.array(reaction_loc, dtype=jnp.float32),
            jnp.array(volatility, dtype=jnp.float32),
        )
        return pd.DataFrame(
            {
                "stim_loc": stim_loc,
                "reaction_loc": reaction_loc,
                "exp_volatility": volatility,
                "prediction": np.array(result["prediction_sequence"]),
                "prediction_error": np.array(result["prediction_error"]),
            }
        )

    def compute_regressors(
        self, params: Dict[str, Any], data: pd.DataFrame
    ) -> Dict[str, np.ndarray]:
        prepped = self.prepare_data(data)
        result = sr_volatility_model_fn(
            params["alpha_s"],
            params["alpha_v"],
            prepped["stim_loc_seq"],
            prepped["reaction_loc_seq"],
            prepped["exp_volatility_seq"],
        )
        return {
            "prediction_error": np.array(result["prediction_error"]),
            "prediction_sequence": np.array(result["prediction_sequence"]),
            "prediction_left": np.array(result["prediction_left"]),
            "prediction_right": np.array(result["prediction_right"]),
        }


class SRSepAlphaModel(CogModel):
    """S-R model with separate left/right learning rates."""

    name = "rl_sr_sep_alpha"
    param_names = ["alpha_l", "alpha_r"]

    def prepare_data(self, data: pd.DataFrame) -> Dict[str, Any]:
        return {
            "stim_loc_seq": jnp.array(
                data["stim_loc"].values, dtype=jnp.float32
            ),
            "reaction_loc_seq": jnp.array(
                data["reaction_loc"].values, dtype=jnp.float32
            ),
        }

    def fit(self, data: Any, **kwargs: Any) -> ModelResult:
        from xia_cog_model_v2.estimation.jax_backend import grid_search

        prepped = self.prepare_data(data) if isinstance(data, pd.DataFrame) else data
        param_grid = kwargs.pop(
            "param_grid",
            {
                "alpha_l": np.linspace(0.01, 0.99, 30),
                "alpha_r": np.linspace(0.01, 0.99, 30),
            },
        )
        result = grid_search(
            lambda alpha_l, alpha_r: sr_sep_alpha_model_fn(
                alpha_l,
                alpha_r,
                prepped["stim_loc_seq"],
                prepped["reaction_loc_seq"],
            ),
            prepped,
            param_grid,
            **kwargs,
        )
        return result

    def simulate(
        self, params: Dict[str, float], n_trials: int, **kwargs: Any
    ) -> pd.DataFrame:
        rng = np.random.default_rng(kwargs.get("seed", None))
        stim_loc = rng.integers(0, 2, size=n_trials)
        reaction_loc = rng.integers(0, 2, size=n_trials)
        result = sr_sep_alpha_model_fn(
            params["alpha_l"],
            params["alpha_r"],
            jnp.array(stim_loc, dtype=jnp.float32),
            jnp.array(reaction_loc, dtype=jnp.float32),
        )
        return pd.DataFrame(
            {
                "stim_loc": stim_loc,
                "reaction_loc": reaction_loc,
                "prediction": np.array(result["prediction_sequence"]),
                "prediction_error": np.array(result["prediction_error"]),
            }
        )

    def compute_regressors(
        self, params: Dict[str, Any], data: pd.DataFrame
    ) -> Dict[str, np.ndarray]:
        prepped = self.prepare_data(data)
        result = sr_sep_alpha_model_fn(
            params["alpha_l"],
            params["alpha_r"],
            prepped["stim_loc_seq"],
            prepped["reaction_loc_seq"],
        )
        return {
            "prediction_error": np.array(result["prediction_error"]),
            "prediction_sequence": np.array(result["prediction_sequence"]),
            "prediction_left": np.array(result["prediction_left"]),
            "prediction_right": np.array(result["prediction_right"]),
        }


class SRSepAlphaVolatilityModel(CogModel):
    """S-R model with 4 learning rates (stable/volatile x left/right)."""

    name = "rl_sr_sep_alpha_volatility"
    param_names = ["alpha_s_l", "alpha_s_r", "alpha_v_l", "alpha_v_r"]

    def prepare_data(self, data: pd.DataFrame) -> Dict[str, Any]:
        return {
            "stim_loc_seq": jnp.array(
                data["stim_loc"].values, dtype=jnp.float32
            ),
            "reaction_loc_seq": jnp.array(
                data["reaction_loc"].values, dtype=jnp.float32
            ),
            "exp_volatility_seq": jnp.array(
                data["exp_volatility"].values, dtype=jnp.float32
            ),
        }

    def fit(self, data: Any, **kwargs: Any) -> ModelResult:
        from xia_cog_model_v2.estimation.jax_backend import grid_search

        prepped = self.prepare_data(data) if isinstance(data, pd.DataFrame) else data
        param_grid = kwargs.pop(
            "param_grid",
            {
                "alpha_s_l": np.linspace(0.01, 0.99, 10),
                "alpha_s_r": np.linspace(0.01, 0.99, 10),
                "alpha_v_l": np.linspace(0.01, 0.99, 10),
                "alpha_v_r": np.linspace(0.01, 0.99, 10),
            },
        )
        result = grid_search(
            lambda alpha_s_l, alpha_s_r, alpha_v_l, alpha_v_r: sr_sep_alpha_volatility_model_fn(
                alpha_s_l,
                alpha_s_r,
                alpha_v_l,
                alpha_v_r,
                prepped["stim_loc_seq"],
                prepped["reaction_loc_seq"],
                prepped["exp_volatility_seq"],
            ),
            prepped,
            param_grid,
            **kwargs,
        )
        return result

    def simulate(
        self, params: Dict[str, float], n_trials: int, **kwargs: Any
    ) -> pd.DataFrame:
        rng = np.random.default_rng(kwargs.get("seed", None))
        stim_loc = rng.integers(0, 2, size=n_trials)
        reaction_loc = rng.integers(0, 2, size=n_trials)
        volatility = rng.integers(0, 2, size=n_trials)
        result = sr_sep_alpha_volatility_model_fn(
            params["alpha_s_l"],
            params["alpha_s_r"],
            params["alpha_v_l"],
            params["alpha_v_r"],
            jnp.array(stim_loc, dtype=jnp.float32),
            jnp.array(reaction_loc, dtype=jnp.float32),
            jnp.array(volatility, dtype=jnp.float32),
        )
        return pd.DataFrame(
            {
                "stim_loc": stim_loc,
                "reaction_loc": reaction_loc,
                "exp_volatility": volatility,
                "prediction": np.array(result["prediction_sequence"]),
                "prediction_error": np.array(result["prediction_error"]),
            }
        )

    def compute_regressors(
        self, params: Dict[str, Any], data: pd.DataFrame
    ) -> Dict[str, np.ndarray]:
        prepped = self.prepare_data(data)
        result = sr_sep_alpha_volatility_model_fn(
            params["alpha_s_l"],
            params["alpha_s_r"],
            params["alpha_v_l"],
            params["alpha_v_r"],
            prepped["stim_loc_seq"],
            prepped["reaction_loc_seq"],
            prepped["exp_volatility_seq"],
        )
        return {
            "prediction_error": np.array(result["prediction_error"]),
            "prediction_sequence": np.array(result["prediction_sequence"]),
            "prediction_left": np.array(result["prediction_left"]),
            "prediction_right": np.array(result["prediction_right"]),
        }
