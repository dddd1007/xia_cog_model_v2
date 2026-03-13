"""Plotting utilities for model results and diagnostics."""

from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_learning_trajectories(
    predictions: np.ndarray,
    outcomes: Optional[np.ndarray] = None,
    title: str = "Learning trajectory",
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot model predictions over trials.

    Parameters
    ----------
    predictions : array
        Trial-by-trial prediction sequence.
    outcomes : array, optional
        Observed outcomes (plotted as dots).
    title : str
        Plot title.
    ax : Axes, optional
        Existing axes to plot on.

    Returns
    -------
    Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))

    trials = np.arange(1, len(predictions) + 1)
    ax.plot(trials, predictions, linewidth=1.5, label="Prediction")

    if outcomes is not None:
        ax.scatter(trials, outcomes, s=8, alpha=0.4, color="grey", label="Outcome")

    ax.set_xlabel("Trial")
    ax.set_ylabel("P(outcome)")
    ax.set_title(title)
    ax.legend()
    ax.set_ylim(-0.05, 1.05)
    return ax


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Bar plot of ELPD differences from ArviZ compare output.

    Parameters
    ----------
    comparison_df : DataFrame
        Output from ``arviz.compare`` or :func:`compare_models`.
    ax : Axes, optional

    Returns
    -------
    Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    elpd_col = "elpd_loo" if "elpd_loo" in comparison_df.columns else comparison_df.columns[0]
    se_col = "se" if "se" in comparison_df.columns else None

    models = comparison_df.index.tolist()
    elpd_vals = comparison_df[elpd_col].values

    bars = ax.barh(models, elpd_vals, color="steelblue", edgecolor="white")

    if se_col and se_col in comparison_df.columns:
        se_vals = comparison_df[se_col].values
        ax.errorbar(elpd_vals, models, xerr=se_vals, fmt="none", color="black")

    ax.set_xlabel("ELPD (LOO)")
    ax.set_title("Model Comparison")
    ax.invert_yaxis()
    return ax


def plot_parameter_recovery(
    recovery_df: pd.DataFrame,
    param_names: Optional[List[str]] = None,
    axes: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Scatter plot of true vs recovered parameters.

    Parameters
    ----------
    recovery_df : DataFrame
        Output from :func:`parameter_recovery` with columns
        ``{param}_true`` and ``{param}_recovered``.
    param_names : list of str, optional
        Parameters to plot. Inferred from column names if *None*.
    axes : ndarray of Axes, optional

    Returns
    -------
    ndarray of Axes
    """
    if param_names is None:
        param_names = [
            c.replace("_true", "")
            for c in recovery_df.columns
            if c.endswith("_true")
        ]

    n = len(param_names)
    if axes is None:
        _, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = np.array([axes])

    for ax, pname in zip(axes.flat, param_names):
        true_vals = recovery_df[f"{pname}_true"]
        rec_vals = recovery_df[f"{pname}_recovered"]
        ax.scatter(true_vals, rec_vals, s=30, alpha=0.7)
        lims = [
            min(true_vals.min(), rec_vals.min()) - 0.05,
            max(true_vals.max(), rec_vals.max()) + 0.05,
        ]
        ax.plot(lims, lims, "k--", linewidth=0.8)
        ax.set_xlabel(f"True {pname}")
        ax.set_ylabel(f"Recovered {pname}")
        ax.set_title(pname)

    plt.tight_layout()
    return axes


def plot_delta(
    delta_df: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Delta plot visualisation.

    Parameters
    ----------
    delta_df : DataFrame
        Output from :func:`calc_simon_effect`.
    ax : Axes, optional

    Returns
    -------
    Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    ax.plot(
        delta_df["mean_rt"],
        delta_df["simon_effect"],
        "o-",
        color="darkred",
        linewidth=1.5,
        markersize=6,
    )
    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Mean RT")
    ax.set_ylabel("Simon Effect (Incongruent - Congruent)")
    ax.set_title("Delta Plot")
    return ax
