"""Data validation and formatting utilities."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def validate_simon_data(
    data: pd.DataFrame,
    required_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Validate and clean Simon task data.

    Parameters
    ----------
    data : DataFrame
        Raw experimental data.
    required_cols : list of str, optional
        Columns that must be present.  Defaults to a standard set.

    Returns
    -------
    DataFrame
        Validated data (copy).

    Raises
    ------
    ValueError
        If required columns are missing or data contains unexpected
        values.
    """
    if required_cols is None:
        required_cols = []

    df = data.copy()

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Validate binary columns
    for col in ["stim_consistency", "stim_loc", "reaction_loc",
                "space_loc", "corr_react", "react", "outcome"]:
        if col in df.columns:
            vals = df[col].dropna().unique()
            if not set(vals).issubset({0, 1}):
                raise ValueError(
                    f"Column '{col}' should contain only 0/1 values, "
                    f"got: {sorted(vals)}"
                )

    # Validate RT if present
    for rt_col in ["rt", "key_resp.rt"]:
        if rt_col in df.columns:
            if (df[rt_col].dropna() < 0).any():
                raise ValueError(f"Column '{rt_col}' contains negative values.")

    return df


def prepare_subject_data(
    data: pd.DataFrame,
    subject_col: str = "subject",
) -> Dict[Any, pd.DataFrame]:
    """Split data by subject.

    Parameters
    ----------
    data : DataFrame
        Data with a subject identifier column.
    subject_col : str
        Name of the subject column.

    Returns
    -------
    dict
        Mapping subject ID to per-subject DataFrame.
    """
    return {sid: sdf.reset_index(drop=True) for sid, sdf in data.groupby(subject_col)}
