"""LOO-CV model comparison wrapping ArviZ."""

from typing import Any, Dict

import pandas as pd

from xia_cog_model_v2.models.base import ModelResult


def compare_models(results: Dict[str, ModelResult], **kwargs: Any) -> pd.DataFrame:
    """Compare models using LOO-CV via ArviZ.

    Parameters
    ----------
    results : dict
        Mapping from model name to :class:`ModelResult` with
        ``inference_data`` containing ``log_likelihood``.
    **kwargs
        Forwarded to ``arviz.compare``.

    Returns
    -------
    DataFrame
        ArviZ comparison table sorted by ELPD.
    """
    import arviz as az

    idata_dict = {}
    for name, r in results.items():
        if r.inference_data is not None:
            idata_dict[name] = r.inference_data

    if not idata_dict:
        raise ValueError("No InferenceData objects found in the provided results.")

    return az.compare(idata_dict, **kwargs)
