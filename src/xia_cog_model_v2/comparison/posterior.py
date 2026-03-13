"""Posterior analysis utilities."""

from typing import Any, Dict, List, Optional

import numpy as np


def posterior_summary(
    inference_data: Any,
    var_names: Optional[List[str]] = None,
    **kwargs: Any,
) -> Any:
    """Summarise posterior distributions.

    Parameters
    ----------
    inference_data : InferenceData
        ArviZ InferenceData object.
    var_names : list of str, optional
        Variables to summarise.
    **kwargs
        Forwarded to ``arviz.summary``.

    Returns
    -------
    DataFrame
    """
    import arviz as az

    return az.summary(inference_data, var_names=var_names, **kwargs)


def hdi(
    inference_data: Any,
    var_names: Optional[List[str]] = None,
    hdi_prob: float = 0.94,
) -> Dict[str, np.ndarray]:
    """Compute highest-density intervals.

    Parameters
    ----------
    inference_data : InferenceData
        ArviZ InferenceData.
    var_names : list of str, optional
    hdi_prob : float
        Credible interval width.

    Returns
    -------
    dict
        Mapping variable names to (lower, upper) arrays.
    """
    import arviz as az

    hdi_data = az.hdi(inference_data, var_names=var_names, hdi_prob=hdi_prob)
    result = {}
    for var in hdi_data.data_vars:
        result[var] = hdi_data[var].values
    return result
