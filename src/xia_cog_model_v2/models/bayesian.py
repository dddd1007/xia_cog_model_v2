"""Bayesian observer model family wrapping Stan models.

Provides CogModel subclasses for all Bayesian learning models:
- BayesianAB: Abstract-Bias Bayesian learner
- BayesianSR1K1V: S-R with 1 k, 1 v
- BayesianSR1K1VNegV: S-R with negative v
- BayesianSR1K1VNoUpdate: S-R with no other-side update
- BayesianSR1K2V: S-R with 1 k, 2 v
- BayesianSR2K2V: S-R with 2 k, 2 v
- BayesianObserverBehrens2007: Behrens 2007 hazard-rate model
"""

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from xia_cog_model_v2.models.base import CogModel, ModelResult

_STAN_DIR = Path(__file__).parent.parent / "stan"


class BayesianAB(CogModel):
    """Bayesian Abstract-Bias learner with volatility."""

    name = "bayesian_ab"
    stan_file = str(_STAN_DIR / "bayesian_ab.stan")
    param_names = ["k", "r", "v"]

    def prepare_data(self, data: pd.DataFrame) -> Dict[str, Any]:
        y = data["outcome"].values.astype(int)
        return {"N": len(y), "y": y}

    def fit(self, data: Any, **kwargs: Any) -> ModelResult:
        from xia_cog_model_v2.estimation.stan_backend import StanBackend

        backend = kwargs.pop("backend", StanBackend())
        prepped = self.prepare_data(data) if isinstance(data, pd.DataFrame) else data
        return backend.fit(self, prepped, **kwargs)

    def simulate(
        self, params: Dict[str, float], n_trials: int, **kwargs: Any
    ) -> pd.DataFrame:
        rng = np.random.default_rng(kwargs.get("seed", None))
        outcomes = rng.integers(0, 2, size=n_trials)
        return pd.DataFrame({"outcome": outcomes, "trial": np.arange(1, n_trials + 1)})


class BayesianSR1K1V(CogModel):
    """Bayesian S-R learner with 1 k and 1 v."""

    name = "bayesian_sr_1k1v"
    stan_file = str(_STAN_DIR / "bayesian_sr_1k1v.stan")
    param_names = ["k", "r_l", "r_r", "v"]

    def prepare_data(self, data: pd.DataFrame) -> Dict[str, Any]:
        return {
            "N": len(data),
            "corr_react": data["corr_react"].values.astype(int),
            "space_loc": data["space_loc"].values.astype(int),
        }

    def fit(self, data: Any, **kwargs: Any) -> ModelResult:
        from xia_cog_model_v2.estimation.stan_backend import StanBackend

        backend = kwargs.pop("backend", StanBackend())
        prepped = self.prepare_data(data) if isinstance(data, pd.DataFrame) else data
        return backend.fit(self, prepped, **kwargs)

    def simulate(
        self, params: Dict[str, float], n_trials: int, **kwargs: Any
    ) -> pd.DataFrame:
        rng = np.random.default_rng(kwargs.get("seed", None))
        return pd.DataFrame(
            {
                "corr_react": rng.integers(0, 2, size=n_trials),
                "space_loc": rng.integers(0, 2, size=n_trials),
                "trial": np.arange(1, n_trials + 1),
            }
        )


class BayesianSR1K1VNegV(CogModel):
    """Bayesian S-R learner with negative v (exp(-v) precision)."""

    name = "bayesian_sr_1k1v_neg_v"
    stan_file = str(_STAN_DIR / "bayesian_sr_1k1v_neg_v.stan")
    param_names = ["k", "r_l", "r_r", "v"]

    def prepare_data(self, data: pd.DataFrame) -> Dict[str, Any]:
        return {
            "N": len(data),
            "corr_react": data["corr_react"].values.astype(int),
            "space_loc": data["space_loc"].values.astype(int),
        }

    def fit(self, data: Any, **kwargs: Any) -> ModelResult:
        from xia_cog_model_v2.estimation.stan_backend import StanBackend

        backend = kwargs.pop("backend", StanBackend())
        prepped = self.prepare_data(data) if isinstance(data, pd.DataFrame) else data
        return backend.fit(self, prepped, **kwargs)

    def simulate(
        self, params: Dict[str, float], n_trials: int, **kwargs: Any
    ) -> pd.DataFrame:
        rng = np.random.default_rng(kwargs.get("seed", None))
        return pd.DataFrame(
            {
                "corr_react": rng.integers(0, 2, size=n_trials),
                "space_loc": rng.integers(0, 2, size=n_trials),
            }
        )


class BayesianSR1K1VNoUpdate(CogModel):
    """Bayesian S-R learner, non-stimulated side uses lagged volatility."""

    name = "bayesian_sr_1k1v_no_update"
    stan_file = str(_STAN_DIR / "bayesian_sr_1k1v_no_update.stan")
    param_names = ["k", "r_l", "r_r", "v"]

    def prepare_data(self, data: pd.DataFrame) -> Dict[str, Any]:
        return {
            "N": len(data),
            "corr_react": data["corr_react"].values.astype(int),
            "space_loc": data["space_loc"].values.astype(int),
        }

    def fit(self, data: Any, **kwargs: Any) -> ModelResult:
        from xia_cog_model_v2.estimation.stan_backend import StanBackend

        backend = kwargs.pop("backend", StanBackend())
        prepped = self.prepare_data(data) if isinstance(data, pd.DataFrame) else data
        return backend.fit(self, prepped, **kwargs)

    def simulate(
        self, params: Dict[str, float], n_trials: int, **kwargs: Any
    ) -> pd.DataFrame:
        rng = np.random.default_rng(kwargs.get("seed", None))
        return pd.DataFrame(
            {
                "corr_react": rng.integers(0, 2, size=n_trials),
                "space_loc": rng.integers(0, 2, size=n_trials),
            }
        )


class BayesianSR1K2V(CogModel):
    """Bayesian S-R learner with 1 k, separate v_l and v_r."""

    name = "bayesian_sr_1k2v"
    stan_file = str(_STAN_DIR / "bayesian_sr_1k2v.stan")
    param_names = ["k", "r_l", "r_r", "v_l", "v_r"]

    def prepare_data(self, data: pd.DataFrame) -> Dict[str, Any]:
        return {
            "N": len(data),
            "react": data["react"].values.astype(int),
            "space_loc": data["space_loc"].values.astype(int),
        }

    def fit(self, data: Any, **kwargs: Any) -> ModelResult:
        from xia_cog_model_v2.estimation.stan_backend import StanBackend

        backend = kwargs.pop("backend", StanBackend())
        prepped = self.prepare_data(data) if isinstance(data, pd.DataFrame) else data
        return backend.fit(self, prepped, **kwargs)

    def simulate(
        self, params: Dict[str, float], n_trials: int, **kwargs: Any
    ) -> pd.DataFrame:
        rng = np.random.default_rng(kwargs.get("seed", None))
        return pd.DataFrame(
            {
                "react": rng.integers(0, 2, size=n_trials),
                "space_loc": rng.integers(0, 2, size=n_trials),
            }
        )


class BayesianSR2K2V(CogModel):
    """Bayesian S-R learner with separate k_l/k_r and v_l/v_r."""

    name = "bayesian_sr_2k2v"
    stan_file = str(_STAN_DIR / "bayesian_sr_2k2v.stan")
    param_names = ["k_l", "k_r", "r_l", "r_r", "v_l", "v_r"]

    def prepare_data(self, data: pd.DataFrame) -> Dict[str, Any]:
        return {
            "N": len(data),
            "react": data["react"].values.astype(int),
            "space_loc": data["space_loc"].values.astype(int),
        }

    def fit(self, data: Any, **kwargs: Any) -> ModelResult:
        from xia_cog_model_v2.estimation.stan_backend import StanBackend

        backend = kwargs.pop("backend", StanBackend())
        prepped = self.prepare_data(data) if isinstance(data, pd.DataFrame) else data
        return backend.fit(self, prepped, **kwargs)

    def simulate(
        self, params: Dict[str, float], n_trials: int, **kwargs: Any
    ) -> pd.DataFrame:
        rng = np.random.default_rng(kwargs.get("seed", None))
        return pd.DataFrame(
            {
                "react": rng.integers(0, 2, size=n_trials),
                "space_loc": rng.integers(0, 2, size=n_trials),
            }
        )


class BayesianObserverBehrens2007(CogModel):
    """Behrens et al. (2007) hazard-rate Bayesian observer."""

    name = "bayesian_observer_behrens2007"
    stan_file = str(_STAN_DIR / "bayesian_observer_behrens2007.stan")
    param_names = ["h"]

    def prepare_data(self, data: pd.DataFrame) -> Dict[str, Any]:
        y = data["outcome"].values.astype(int)
        return {"T": len(y), "y": y}

    def fit(self, data: Any, **kwargs: Any) -> ModelResult:
        from xia_cog_model_v2.estimation.stan_backend import StanBackend

        backend = kwargs.pop("backend", StanBackend())
        prepped = self.prepare_data(data) if isinstance(data, pd.DataFrame) else data
        return backend.fit(self, prepped, **kwargs)

    def simulate(
        self, params: Dict[str, float], n_trials: int, **kwargs: Any
    ) -> pd.DataFrame:
        rng = np.random.default_rng(kwargs.get("seed", None))
        h = params["h"]
        outcomes = []
        p = 0.5
        for _ in range(n_trials):
            outcome = rng.binomial(1, p)
            outcomes.append(outcome)
            alpha = 1.0 + outcome
            beta = 1.0 + (1 - outcome)
            p = (1 - h) * (alpha / (alpha + beta)) + h * 0.5
        return pd.DataFrame({"outcome": outcomes, "trial": np.arange(1, n_trials + 1)})
