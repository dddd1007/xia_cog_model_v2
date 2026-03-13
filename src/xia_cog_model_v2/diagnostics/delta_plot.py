"""Delta plot analysis for Simon task — fixed to use pd.qcut.

Computes the Simon effect (incongruent RT - congruent RT) across
equal-frequency RT bins, following Ridderinkhof (2004).

BUG FIX: The original code used ``pd.cut`` (equal-width bins).
This is replaced with ``pd.qcut`` (equal-frequency bins) to
properly implement the delta plot methodology.
"""

from typing import Optional

import numpy as np
import pandas as pd


def calc_simon_effect(
    data: pd.DataFrame,
    rt_col: str = "rt",
    condition_col: str = "stim_consistency",
    n_bins: int = 5,
    congruent_val: int = 1,
    incongruent_val: int = 0,
) -> pd.DataFrame:
    """Compute the Simon effect (delta) across RT quantile bins.

    Parameters
    ----------
    data : DataFrame
        Trial-level data with at least RT and condition columns.
    rt_col : str
        Name of the reaction-time column (in seconds or ms).
    condition_col : str
        Name of the congruency condition column.
    n_bins : int
        Number of equal-frequency bins (default 5).
    congruent_val : int
        Value in ``condition_col`` marking congruent trials.
    incongruent_val : int
        Value in ``condition_col`` marking incongruent trials.

    Returns
    -------
    DataFrame
        Columns: ``bin``, ``rt_congruent``, ``rt_incongruent``,
        ``simon_effect``, ``mean_rt``.
    """
    df = data.copy()

    con = df[df[condition_col] == congruent_val].copy()
    inc = df[df[condition_col] == incongruent_val].copy()

    # Equal-frequency binning (pd.qcut, NOT pd.cut)
    con["bin"] = pd.qcut(con[rt_col], q=n_bins, labels=False, duplicates="drop")
    inc["bin"] = pd.qcut(inc[rt_col], q=n_bins, labels=False, duplicates="drop")

    con_means = con.groupby("bin")[rt_col].mean()
    inc_means = inc.groupby("bin")[rt_col].mean()

    # Align on bins present in both
    shared_bins = con_means.index.intersection(inc_means.index)
    con_means = con_means.loc[shared_bins]
    inc_means = inc_means.loc[shared_bins]

    result = pd.DataFrame(
        {
            "bin": shared_bins,
            "rt_congruent": con_means.values,
            "rt_incongruent": inc_means.values,
            "simon_effect": inc_means.values - con_means.values,
            "mean_rt": (con_means.values + inc_means.values) / 2.0,
        }
    )
    result = result.reset_index(drop=True)
    return result
