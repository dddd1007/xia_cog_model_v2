"""JAX-based MLE/MAP estimation backend with grid search.

Provides grid search over parameter grids using ``jax.vmap`` for
parallelism, plus a ``scipy.optimize``-based MLE fitter.
"""

from itertools import product
from typing import Any, Callable, Dict, List, Optional

import jax
import jax.numpy as jnp
import numpy as np
from scipy import optimize, stats

from xia_cog_model_v2.models.base import ModelResult


def _neg_log_likelihood(
    predictions: jnp.ndarray, outcomes: jnp.ndarray
) -> float:
    """Bernoulli negative log-likelihood.

    Parameters
    ----------
    predictions : array
        Predicted probabilities, clipped to (eps, 1 - eps).
    outcomes : array
        Binary outcomes (0/1).

    Returns
    -------
    float
        Negative log-likelihood.
    """
    eps = 1e-7
    p = jnp.clip(predictions, eps, 1.0 - eps)
    ll = outcomes * jnp.log(p) + (1.0 - outcomes) * jnp.log(1.0 - p)
    return -jnp.sum(ll)


def grid_search(
    model_fn: Callable[..., Dict[str, jnp.ndarray]],
    data: Dict[str, Any],
    param_grid: Dict[str, np.ndarray],
    outcome_key: str = "stim_consistency_seq",
    prediction_key: str = "prediction_sequence",
    **kwargs: Any,
) -> ModelResult:
    """Exhaustive grid search over parameter combinations.

    Parameters
    ----------
    model_fn : callable
        A function ``(**params) -> dict`` returning at least
        ``prediction_key`` in its output.
    data : dict
        Data arrays (used to extract outcomes for likelihood).
    param_grid : dict
        Mapping from parameter name to 1-D array of candidate values.
    outcome_key : str
        Key in *data* for the binary outcome array.
    prediction_key : str
        Key in model output for predicted probabilities.
    **kwargs
        Extra arguments (``outcome_key``, ``prediction_key`` can override).

    Returns
    -------
    ModelResult
        Best-fitting result with parameters and log-likelihood.
    """
    outcome_key = kwargs.pop("outcome_key_override", outcome_key)
    prediction_key = kwargs.pop("prediction_key_override", prediction_key)

    # Determine outcome array
    outcomes = None
    for key_candidate in [outcome_key, "stim_consistency_seq",
                          "reaction_loc_seq", "outcome"]:
        if key_candidate in data:
            outcomes = data[key_candidate]
            break

    if outcomes is None:
        raise ValueError(
            f"Cannot find outcome array in data. Keys: {list(data.keys())}"
        )

    param_names = list(param_grid.keys())
    param_values = [param_grid[k] for k in param_names]
    all_combos = list(product(*param_values))

    best_nll = np.inf
    best_params: Dict[str, float] = {}
    best_output: Optional[Dict[str, Any]] = None

    for combo in all_combos:
        params = {k: float(v) for k, v in zip(param_names, combo)}
        try:
            output = model_fn(**params)
        except TypeError:
            # model_fn may take positional args
            output = model_fn(*combo)

        preds = output[prediction_key]
        nll = float(_neg_log_likelihood(preds, outcomes))

        if nll < best_nll:
            best_nll = nll
            best_params = params
            best_output = {k: np.asarray(v) for k, v in output.items()}

    regressors = {}
    if best_output is not None:
        for key in ("prediction_error", "prediction_sequence",
                    "prediction_left", "prediction_right"):
            if key in best_output:
                regressors[key] = best_output[key]

    return ModelResult(
        model_name="grid_search",
        params=best_params,
        log_likelihood=np.array([-best_nll]),
        regressors=regressors if regressors else None,
    )


def mle_fit(
    model_fn: Callable[..., Dict[str, jnp.ndarray]],
    data: Dict[str, Any],
    bounds: Dict[str, tuple],
    outcome_key: str = "stim_consistency_seq",
    prediction_key: str = "prediction_sequence",
    method: str = "L-BFGS-B",
    **kwargs: Any,
) -> ModelResult:
    """Maximum likelihood estimation using scipy.optimize.

    Parameters
    ----------
    model_fn : callable
        Model function taking parameter values and returning a dict.
    data : dict
        Data arrays.
    bounds : dict
        Parameter bounds, e.g. ``{"alpha": (0.01, 0.99)}``.
    outcome_key : str
        Key for outcome array in data.
    prediction_key : str
        Key for predictions in model output.
    method : str
        Scipy optimization method.

    Returns
    -------
    ModelResult
    """
    param_names = list(bounds.keys())
    scipy_bounds = [bounds[k] for k in param_names]
    x0 = np.array([(b[0] + b[1]) / 2.0 for b in scipy_bounds])

    outcomes = None
    for key_candidate in [outcome_key, "stim_consistency_seq",
                          "reaction_loc_seq"]:
        if key_candidate in data:
            outcomes = data[key_candidate]
            break

    if outcomes is None:
        raise ValueError(
            f"Cannot find outcome array in data. Keys: {list(data.keys())}"
        )

    def objective(x: np.ndarray) -> float:
        params = {k: float(v) for k, v in zip(param_names, x)}
        try:
            output = model_fn(**params)
        except TypeError:
            output = model_fn(*x)
        preds = output[prediction_key]
        return float(_neg_log_likelihood(preds, outcomes))

    result = optimize.minimize(
        objective, x0, method=method, bounds=scipy_bounds, **kwargs
    )

    best_params = {k: float(v) for k, v in zip(param_names, result.x)}
    try:
        output = model_fn(**best_params)
    except TypeError:
        output = model_fn(*result.x)

    regressors = {}
    for key in ("prediction_error", "prediction_sequence",
                "prediction_left", "prediction_right"):
        if key in output:
            regressors[key] = np.asarray(output[key])

    return ModelResult(
        model_name="mle",
        params=best_params,
        log_likelihood=np.array([-result.fun]),
        regressors=regressors if regressors else None,
    )


def compute_fit_goodness(
    predictions: np.ndarray,
    outcomes: np.ndarray,
    method: str = "probit_glm",
) -> Dict[str, float]:
    """Assess model fit quality via probit GLM.

    Regresses outcomes on model predictions using a probit link
    function. A well-fitting model should yield a significant positive
    coefficient.

    Parameters
    ----------
    predictions : array
        Model predictions (continuous, 0-1 scale).
    outcomes : array
        Binary outcomes (0/1).
    method : str
        Currently only ``"probit_glm"`` is supported.

    Returns
    -------
    dict
        ``beta``, ``p_value``, ``pseudo_r2``, ``aic``, ``bic``.
    """
    from scipy.special import ndtr

    X = np.column_stack([np.ones_like(predictions), predictions])
    y = outcomes.astype(float)

    # Probit GLM via iteratively reweighted least squares
    beta = np.zeros(X.shape[1])
    for _ in range(50):
        eta = X @ beta
        mu = ndtr(eta)
        mu = np.clip(mu, 1e-7, 1 - 1e-7)
        phi_eta = stats.norm.pdf(eta)
        w = phi_eta**2 / (mu * (1 - mu))
        w = np.clip(w, 1e-10, 1e10)
        z = eta + (y - mu) / phi_eta
        W = np.diag(w)
        try:
            beta = np.linalg.solve(X.T @ W @ X, X.T @ W @ z)
        except np.linalg.LinAlgError:
            break

    eta = X @ beta
    mu = ndtr(eta)
    mu = np.clip(mu, 1e-7, 1 - 1e-7)
    ll = np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu))

    # Null model (intercept only)
    p_bar = y.mean()
    ll_null = np.sum(y * np.log(p_bar + 1e-10) + (1 - y) * np.log(1 - p_bar + 1e-10))

    n = len(y)
    k = X.shape[1]
    pseudo_r2 = 1 - ll / ll_null if ll_null != 0 else 0.0
    aic = -2 * ll + 2 * k
    bic = -2 * ll + k * np.log(n)

    return {
        "beta": float(beta[1]),
        "p_value": float(stats.norm.sf(abs(beta[1])) * 2),
        "pseudo_r2": float(pseudo_r2),
        "aic": float(aic),
        "bic": float(bic),
    }
