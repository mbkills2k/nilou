"""Clinical design: training-only median imputation, 'unknown' indicators, z-scoring.

A column with at least `min_flag` missing and at least `min_flag` observed training values receives an indicator
`<column>_unknown` (1 = missing). Missing values are replaced by the training median. Non-constant columns are z-scored
with the training mean and standard deviation; binary columns keep a standard deviation of 1 (they are only centred).
"""
import numpy as np
import pandas as pd


def fit_clinical_design(frame, columns, min_flag=20):
    """Return (standardised design DataFrame, meta). `meta` is JSON-serialisable and fully determines apply_clinical_design."""
    x = frame[list(columns)].copy()
    medians = {}
    for c in columns:
        if x[c].isna().sum() >= min_flag and x[c].notna().sum() >= min_flag:
            x[c + "_unknown"] = x[c].isna().astype(float)
        m = float(x[c].median()) if x[c].notna().any() else 0.0
        medians[c] = m
        x[c] = x[c].fillna(m)
    keep = x.columns[x.std().gt(1e-10)]
    x = x[keep]
    mu, sd = x.mean(), x.std()
    sd[[c for c in x if x[c].nunique() <= 2]] = 1.0
    meta = dict(medians=medians, mean={k: float(v) for k, v in mu.items()}, sd={k: float(v) for k, v in sd.items()},
                columns=list(x.columns))
    return (x - mu) / sd, meta


def apply_clinical_design(frame, meta):
    """Standardise `frame` with the training constants stored in `meta` (missing values -> median, unknown flags).

    The unknown indicators are read from the raw values before any imputation, as in training; the indicator columns follow
    the value columns in `meta["columns"]`, so computing them inside the imputation loop would set every indicator to 0.
    """
    K = frame.copy()
    flags = {col: K[col[:-8]].isna().astype(float) for col in meta["columns"] if col.endswith("_unknown")}
    for col in meta["columns"]:
        if col.endswith("_unknown"):
            K[col] = flags[col]
        else:
            K[col] = K[col].fillna(meta["medians"][col])
    D = (K[meta["columns"]] - pd.Series(meta["mean"], dtype=float)) / pd.Series(meta["sd"], dtype=float)
    return D[meta["columns"]]
