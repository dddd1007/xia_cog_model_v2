"""Parameter and model recovery tests."""

from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from xia_cog_model_v2.models.base import CogModel, ModelResult


def parameter_recovery(
    model: CogModel,
    true_params_list: List[Dict[str, float]],
    n_trials: int = 200,
    seed: Optional[int] = None,
    **fit_kwargs: Any,
) -> pd.DataFrame:
    """Test parameter recovery by simulating and refitting.

    Parameters
    ----------
    model : CogModel
        Model to test.
    true_params_list : list of dict
        List of true parameter dictionaries.
    n_trials : int
        Trials per simulated dataset.
    seed : int, optional
        Base random seed.
    **fit_kwargs
        Passed to ``model.fit``.

    Returns
    -------
    DataFrame
        Columns: one per parameter (true/recovered pairs) plus
        ``iteration``.
    """
    records = []
    for i, true_params in enumerate(true_params_list):
        sim_seed = (seed + i) if seed is not None else None
        sim_data = model.simulate(true_params, n_trials, seed=sim_seed)
        result = model.fit(sim_data, **fit_kwargs)

        record = {"iteration": i}
        for pname in true_params:
            record[f"{pname}_true"] = true_params[pname]
            record[f"{pname}_recovered"] = result.params.get(pname, np.nan)
        records.append(record)

    return pd.DataFrame(records)


def model_recovery(
    models: List[CogModel],
    true_params_per_model: Dict[str, Dict[str, float]],
    n_trials: int = 200,
    n_subjects: int = 20,
    seed: Optional[int] = None,
    **fit_kwargs: Any,
) -> np.ndarray:
    """Test model recovery: simulate from each model, fit all, check winner.

    Parameters
    ----------
    models : list of CogModel
        Models to test.
    true_params_per_model : dict
        Mapping model name to true parameter dict.
    n_trials : int
        Trials per simulated dataset.
    n_subjects : int
        Number of simulated subjects per generating model.
    seed : int, optional
        Base random seed.
    **fit_kwargs
        Passed to ``model.fit``.

    Returns
    -------
    ndarray, shape (n_models, n_models)
        Confusion matrix: entry (i, j) = how often data generated
        by model i was best fit by model j.
    """
    n_models = len(models)
    confusion = np.zeros((n_models, n_models), dtype=int)

    for gen_idx, gen_model in enumerate(models):
        gen_params = true_params_per_model.get(gen_model.name, {})
        for subj in range(n_subjects):
            sim_seed = (seed + gen_idx * n_subjects + subj) if seed else None
            sim_data = gen_model.simulate(gen_params, n_trials, seed=sim_seed)

            best_ll = -np.inf
            best_fit_idx = 0
            for fit_idx, fit_model in enumerate(models):
                try:
                    result = fit_model.fit(sim_data, **fit_kwargs)
                    ll = float(result.log_likelihood.sum()) if result.log_likelihood is not None else -np.inf
                except Exception:
                    ll = -np.inf
                if ll > best_ll:
                    best_ll = ll
                    best_fit_idx = fit_idx

            confusion[gen_idx, best_fit_idx] += 1

    return confusion
