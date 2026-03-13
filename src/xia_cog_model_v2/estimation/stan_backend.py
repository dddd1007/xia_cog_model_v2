"""CmdStanPy estimation backend for Bayesian models."""

from typing import Any, Dict, Optional

import numpy as np

from xia_cog_model_v2.models.base import CogModel, ModelResult


class StanBackend:
    """Compile and fit Stan models via CmdStanPy.

    Caches compiled models so each ``.stan`` file is compiled only once per
    session.

    Examples
    --------
    >>> backend = StanBackend()
    >>> result = backend.fit(model, data, n_chains=4, n_samples=2000)
    """

    def __init__(self) -> None:
        self._compiled_models: Dict[str, Any] = {}

    def compile_model(self, stan_file: str) -> Any:
        """Compile a Stan model, returning a cached result if available.

        Parameters
        ----------
        stan_file : str
            Path to the ``.stan`` file.

        Returns
        -------
        CmdStanModel
        """
        if stan_file in self._compiled_models:
            return self._compiled_models[stan_file]

        import cmdstanpy

        model = cmdstanpy.CmdStanModel(stan_file=stan_file)
        self._compiled_models[stan_file] = model
        return model

    def fit(
        self,
        model: CogModel,
        data: Dict[str, Any],
        n_chains: int = 4,
        n_samples: int = 2000,
        n_warmup: int = 1000,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> ModelResult:
        """Fit a Bayesian model using MCMC sampling.

        Parameters
        ----------
        model : CogModel
            A Bayesian model with a ``stan_file`` attribute.
        data : dict
            Stan data dictionary.
        n_chains : int
            Number of MCMC chains.
        n_samples : int
            Number of post-warmup samples per chain.
        n_warmup : int
            Number of warmup samples per chain.
        seed : int, optional
            Random seed for reproducibility.
        **kwargs
            Forwarded to ``CmdStanModel.sample``.

        Returns
        -------
        ModelResult
        """
        import arviz as az

        stan_model = self.compile_model(model.stan_file)

        fit = stan_model.sample(
            data=data,
            chains=n_chains,
            iter_sampling=n_samples,
            iter_warmup=n_warmup,
            seed=seed,
            **kwargs,
        )

        idata = az.from_cmdstanpy(
            posterior=fit,
            observed_data=data,
            log_likelihood="log_lik",
            posterior_predictive="y_rep",
        )

        # Extract parameter summaries
        params: Dict[str, Any] = {}
        for pname in model.param_names:
            try:
                vals = fit.stan_variable(pname)
                params[pname] = float(np.mean(vals))
            except (ValueError, KeyError):
                pass

        # Extract log-likelihood matrix
        log_lik: Optional[np.ndarray] = None
        try:
            log_lik = fit.stan_variable("log_lik")
        except (ValueError, KeyError):
            pass

        # Extract regressors from generated quantities
        regressors: Dict[str, np.ndarray] = {}
        for reg_name in ("prediction_error", "surprise"):
            try:
                vals = fit.stan_variable(reg_name)
                regressors[reg_name] = np.mean(vals, axis=0)
            except (ValueError, KeyError):
                pass

        return ModelResult(
            model_name=model.name,
            params=params,
            log_likelihood=log_lik,
            inference_data=idata,
            regressors=regressors if regressors else None,
            fit_object=fit,
        )
