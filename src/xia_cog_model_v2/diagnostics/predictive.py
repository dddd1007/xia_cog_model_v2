"""Posterior predictive checks."""

from typing import Any, Optional

import numpy as np


def posterior_predictive_check(
    inference_data: Any,
    y_obs_key: str = "y",
    y_rep_key: str = "y_rep",
) -> dict:
    """Run basic posterior predictive checks.

    Parameters
    ----------
    inference_data : InferenceData
        ArviZ InferenceData with observed data and posterior
        predictive samples.
    y_obs_key : str
        Key for observed data in ``observed_data`` group.
    y_rep_key : str
        Key for replications in ``posterior_predictive`` group.

    Returns
    -------
    dict
        ``p_value_mean``: Bayesian p-value for the mean statistic.
        ``p_value_std``: Bayesian p-value for the std statistic.
        ``observed_mean``, ``predicted_mean``.
    """
    import arviz as az

    y_obs = inference_data.observed_data[y_obs_key].values
    y_rep = inference_data.posterior_predictive[y_rep_key].values

    # Flatten chain dimension if present
    if y_rep.ndim == 3:
        y_rep = y_rep.reshape(-1, y_rep.shape[-1])

    obs_mean = float(y_obs.mean())
    obs_std = float(y_obs.std())

    rep_means = y_rep.mean(axis=1)
    rep_stds = y_rep.std(axis=1)

    p_mean = float(np.mean(rep_means >= obs_mean))
    p_std = float(np.mean(rep_stds >= obs_std))

    return {
        "p_value_mean": p_mean,
        "p_value_std": p_std,
        "observed_mean": obs_mean,
        "predicted_mean": float(rep_means.mean()),
    }
