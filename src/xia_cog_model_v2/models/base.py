"""Abstract base class for cognitive models and result container."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class ModelResult:
    """Container for model fitting results.

    Parameters
    ----------
    model_name : str
        Name of the fitted model.
    params : dict
        Estimated parameter values.
    log_likelihood : ndarray, optional
        Pointwise log-likelihood array, shape (n_samples, n_trials).
    inference_data : Any, optional
        ArviZ InferenceData object (for Bayesian models).
    regressors : dict, optional
        Trial-by-trial regressors for fMRI analysis.
    fit_object : Any, optional
        Raw fit object (CmdStanMCMC or JAX result).
    """

    model_name: str
    params: Dict[str, Any]
    log_likelihood: Optional[np.ndarray] = None
    inference_data: Any = None
    regressors: Optional[Dict[str, np.ndarray]] = None
    fit_object: Any = None

    def summary(self) -> Any:
        """Print ArviZ-style posterior summary."""
        if self.inference_data is not None:
            import arviz as az

            return az.summary(self.inference_data)
        return self.params

    def plot_trace(self, **kwargs: Any) -> Any:
        """Plot MCMC trace.

        Parameters
        ----------
        **kwargs
            Passed to ``arviz.plot_trace``.
        """
        import arviz as az

        if self.inference_data is not None:
            return az.plot_trace(self.inference_data, **kwargs)
        return None

    def extract_regressors(self, regressor_name: str) -> np.ndarray:
        """Extract a trial-by-trial regressor for fMRI analysis.

        Parameters
        ----------
        regressor_name : str
            Name of the regressor (e.g. ``"prediction_error"``).

        Returns
        -------
        ndarray
            The regressor array.
        """
        if self.regressors is None:
            raise ValueError(
                "No regressors available. Refit with extract_regressors=True."
            )
        if regressor_name not in self.regressors:
            available = list(self.regressors.keys())
            raise KeyError(
                f"Regressor '{regressor_name}' not found. Available: {available}"
            )
        return self.regressors[regressor_name]


class CogModel(ABC):
    """Abstract base class for cognitive models.

    Attributes
    ----------
    name : str
        Human-readable model name.
    stan_file : str or None
        Path to Stan model file (Bayesian models only).
    param_names : list of str
        Names of free parameters.
    """

    name: str = ""
    stan_file: Optional[str] = None
    param_names: List[str] = []

    @abstractmethod
    def prepare_data(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Validate and prepare data for model fitting.

        Parameters
        ----------
        data : DataFrame
            Raw experimental data.

        Returns
        -------
        dict
            Data dictionary ready for Stan or JAX.
        """

    @abstractmethod
    def fit(self, data: Any, **kwargs: Any) -> ModelResult:
        """Fit the model to data.

        Parameters
        ----------
        data : DataFrame or dict
            Input data.
        **kwargs
            Backend-specific arguments.

        Returns
        -------
        ModelResult
        """

    @abstractmethod
    def simulate(
        self, params: Dict[str, float], n_trials: int, **kwargs: Any
    ) -> pd.DataFrame:
        """Simulate data from the model with known parameters.

        Parameters
        ----------
        params : dict
            Parameter values.
        n_trials : int
            Number of trials to simulate.

        Returns
        -------
        DataFrame
            Simulated trial data.
        """

    def compute_regressors(
        self, params: Dict[str, Any], data: pd.DataFrame
    ) -> Dict[str, np.ndarray]:
        """Compute trial-by-trial regressors (PE, surprise) for fMRI.

        Parameters
        ----------
        params : dict
            Fitted parameter values.
        data : DataFrame
            Experimental data.

        Returns
        -------
        dict
            Mapping regressor names to arrays.
        """
        raise NotImplementedError(f"Regressors not implemented for {self.name}")
