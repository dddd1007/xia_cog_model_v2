"""Trial-by-trial regressor extraction for fMRI analysis.

Extracts prediction error and surprise signals from fitted models
for use as parametric modulators in SPM/FSL GLM analyses.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from xia_cog_model_v2.models.base import CogModel, ModelResult


def extract_regressors(
    model: CogModel,
    result: ModelResult,
    data: pd.DataFrame,
    regressor_names: Optional[List[str]] = None,
) -> Dict[str, np.ndarray]:
    """Extract trial-by-trial regressors from a fitted model.

    Parameters
    ----------
    model : CogModel
        The fitted model.
    result : ModelResult
        Fitting result (may already contain regressors).
    data : DataFrame
        Original experimental data.
    regressor_names : list of str, optional
        Subset of regressors to extract.  If *None*, all
        available regressors are returned.

    Returns
    -------
    dict
        Mapping regressor names to 1-D arrays of length
        ``n_trials``.
    """
    if result.regressors is not None:
        regs = result.regressors
    else:
        regs = model.compute_regressors(result.params, data)

    if regressor_names is not None:
        regs = {k: v for k, v in regs.items() if k in regressor_names}

    return regs


def regressors_to_spm_format(
    regressors: Dict[str, np.ndarray],
    onsets: np.ndarray,
    durations: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Convert regressors to SPM-compatible parametric modulator format.

    Parameters
    ----------
    regressors : dict
        Mapping regressor names to trial-by-trial arrays.
    onsets : array
        Trial onset times (seconds).
    durations : array, optional
        Trial durations (defaults to 0).

    Returns
    -------
    list of dict
        Each dict has ``name``, ``onset``, ``duration``, ``value``.
    """
    n_trials = len(onsets)
    if durations is None:
        durations = np.zeros(n_trials)

    spm_regs = []
    for name, values in regressors.items():
        spm_regs.append(
            {
                "name": name,
                "onset": onsets.tolist(),
                "duration": durations.tolist(),
                "value": values.tolist(),
            }
        )
    return spm_regs
