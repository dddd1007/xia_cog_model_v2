"""Bayesian Model Selection — Stephan et al. (2009) + Rigoux et al. (2014).

Implements random-effects BMS with variational Dirichlet inference,
exceedance probabilities, Bayesian Omnibus Risk (BOR), and protected
exceedance probabilities.

References
----------
Stephan, K. E., et al. (2009). Bayesian model selection for group
    studies. *NeuroImage*, 46(4), 1004-1017.
Rigoux, L., et al. (2014). Bayesian model selection for group
    studies — Revisited. *NeuroImage*, 84, 971-985.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.special import digamma, gammaln


@dataclass
class BMSResult:
    """Result container for Bayesian Model Selection.

    Attributes
    ----------
    alpha : ndarray, shape (n_models,)
        Posterior Dirichlet parameters.
    expected_freq : ndarray, shape (n_models,)
        Expected model frequencies E[r_k] = alpha_k / sum(alpha).
    exceedance_prob : ndarray, shape (n_models,)
        Raw exceedance probabilities (probability each model is
        the most frequent).
    protected_ep : ndarray, shape (n_models,)
        Protected exceedance probabilities accounting for BOR.
    bor : float
        Bayesian Omnibus Risk — posterior probability that the data
        are better explained under H0 (all models equally likely).
    """

    alpha: np.ndarray
    expected_freq: np.ndarray
    exceedance_prob: np.ndarray
    protected_ep: np.ndarray
    bor: float


def _free_energy_h1(
    log_evidences: np.ndarray,
    alpha: np.ndarray,
    z: np.ndarray,
    alpha0: float,
    n_models: int,
) -> float:
    """Variational free energy under H1 (random effects).

    F1 = sum_i sum_k z_ik * L_ik
         + sum_k (psi(alpha_k) - psi(sum alpha)) * sum_i z_ik
         + log Gamma(K * alpha0) - K * log Gamma(alpha0)
         - log Gamma(sum alpha_k) + sum_k log Gamma(alpha_k)
         - sum_i sum_k z_ik * log(z_ik)

    Parameters
    ----------
    log_evidences : ndarray, shape (n_subjects, n_models)
    alpha : ndarray, shape (n_models,)
    z : ndarray, shape (n_subjects, n_models)
    alpha0 : float
    n_models : int

    Returns
    -------
    float
    """
    # Data term
    data_term = np.sum(z * log_evidences)

    # Digamma term
    psi_term = np.sum(
        (digamma(alpha) - digamma(alpha.sum())) * z.sum(axis=0)
    )

    # Prior Dirichlet normalisation
    prior_term = (
        gammaln(n_models * alpha0)
        - n_models * gammaln(alpha0)
    )

    # Posterior Dirichlet normalisation
    posterior_term = (
        -gammaln(alpha.sum())
        + np.sum(gammaln(alpha))
    )

    # Entropy of z
    z_safe = np.clip(z, 1e-16, None)
    entropy = -np.sum(z * np.log(z_safe))

    return data_term + psi_term + prior_term + posterior_term + entropy


def _free_energy_h0(
    log_evidences: np.ndarray,
    n_models: int,
) -> float:
    """Variational free energy under H0 (all models equally likely).

    F0 = sum_i sum_k w_ik * L_ik - N * log(K)
         - sum_i sum_k w_ik * log(w_ik)

    where w_ik = softmax(L_ik) over k.

    Parameters
    ----------
    log_evidences : ndarray, shape (n_subjects, n_models)
    n_models : int

    Returns
    -------
    float
    """
    # Softmax per subject (numerically stable)
    log_max = log_evidences.max(axis=1, keepdims=True)
    w = np.exp(log_evidences - log_max)
    w = w / w.sum(axis=1, keepdims=True)

    n_subjects = log_evidences.shape[0]

    data_term = np.sum(w * log_evidences)
    prior_term = -n_subjects * np.log(n_models)
    w_safe = np.clip(w, 1e-16, None)
    entropy = -np.sum(w * np.log(w_safe))

    return data_term + prior_term + entropy


def bayesian_model_selection(
    log_evidences: np.ndarray,
    alpha0: float = 1.0,
    max_iter: int = 1000,
    tol: float = 1e-8,
    n_samples: int = 100_000,
    seed: Optional[int] = None,
) -> BMSResult:
    """Random-effects Bayesian Model Selection.

    Parameters
    ----------
    log_evidences : ndarray, shape (n_subjects, n_models)
        Log model evidence for each subject and model.  Can be
        obtained from ``-0.5 * loo_ic`` or log marginal likelihood
        from Stan.
    alpha0 : float
        Dirichlet prior concentration (1.0 = uniform).
    max_iter : int
        Maximum VB iterations.
    tol : float
        Convergence tolerance on Dirichlet parameters.
    n_samples : int
        Number of Dirichlet samples for exceedance probabilities.
    seed : int, optional
        Random seed for Dirichlet sampling.

    Returns
    -------
    BMSResult
    """
    log_evidences = np.asarray(log_evidences, dtype=np.float64)
    n_subjects, n_models = log_evidences.shape

    alpha = np.full(n_models, alpha0, dtype=np.float64)

    # ------------------------------------------------------------------
    # Variational Bayes iteration
    # ------------------------------------------------------------------
    z = np.zeros_like(log_evidences)
    for _ in range(max_iter):
        alpha_old = alpha.copy()

        # E-step: update responsibilities z_ik
        psi_alpha = digamma(alpha) - digamma(alpha.sum())
        log_z = log_evidences + psi_alpha[np.newaxis, :]

        # Softmax (numerically stable)
        log_z_max = log_z.max(axis=1, keepdims=True)
        z = np.exp(log_z - log_z_max)
        z = z / z.sum(axis=1, keepdims=True)

        # M-step: update Dirichlet parameters
        alpha = alpha0 + z.sum(axis=0)

        # Check convergence
        if np.max(np.abs(alpha - alpha_old)) < tol:
            break

    # ------------------------------------------------------------------
    # Expected frequencies
    # ------------------------------------------------------------------
    expected_freq = alpha / alpha.sum()

    # ------------------------------------------------------------------
    # Exceedance probabilities via Dirichlet sampling
    # ------------------------------------------------------------------
    rng = np.random.default_rng(seed)
    samples = rng.dirichlet(alpha, size=n_samples)
    winners = samples.argmax(axis=1)
    ep = np.zeros(n_models)
    for k in range(n_models):
        ep[k] = np.mean(winners == k)

    # ------------------------------------------------------------------
    # Free energies and BOR
    # ------------------------------------------------------------------
    f1 = _free_energy_h1(log_evidences, alpha, z, alpha0, n_models)
    f0 = _free_energy_h0(log_evidences, n_models)

    # BOR = 1 / (1 + exp(F1 - F0))  — posterior probability of H0
    log_diff = f1 - f0
    # Clip to avoid overflow
    log_diff = np.clip(log_diff, -500, 500)
    bor = 1.0 / (1.0 + np.exp(log_diff))

    # ------------------------------------------------------------------
    # Protected exceedance probabilities (Rigoux et al. 2014)
    # ------------------------------------------------------------------
    protected_ep = ep * (1.0 - bor) + (1.0 / n_models) * bor

    return BMSResult(
        alpha=alpha,
        expected_freq=expected_freq,
        exceedance_prob=ep,
        protected_ep=protected_ep,
        bor=float(bor),
    )
