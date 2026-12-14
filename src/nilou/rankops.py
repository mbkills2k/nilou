"""Rank transformations.

percentile_ranks  within-sample percentile rank rank/p over all genes of the sample (ties receive the average rank).
relative_ranks    assay-agnostic ordinal feature: the position of every gene value among the sorted values of the
                  reference genes of the same sample, (count_below + count_not_above + 1) / (2 (R + 1)).
                  Both transformations are invariant to any increasing transformation of a sample's expression values.
"""
import numpy as np
from scipy.stats import rankdata


def percentile_ranks(expression):
    """Rank of each value within its row divided by the number of genes (float32)."""
    x = np.asarray(expression, dtype=float)
    return (rankdata(x, axis=1, method="average") / x.shape[1]).astype(np.float32)


def relative_ranks(values, reference_columns, columns=None):
    """Relative ranks of `columns` (default all) of `values` against the columns listed in `reference_columns`.

    values: (n_samples, n_genes) array; returns float32 (n_samples, n_selected). The arithmetic follows the frozen scoring
    convention (float64 division, rounded once to float32) so results are bit-reproducible.
    """
    arr = np.asarray(values)
    ref = np.asarray(reference_columns, dtype=int)
    cols = slice(None) if columns is None else np.asarray(columns, dtype=int)
    out = np.empty((arr.shape[0], arr[:1, cols].shape[1]), np.float32)
    for i, r in enumerate(arr):
        y = np.sort(r[ref])
        x = r[cols]
        out[i] = (np.searchsorted(y, x, "left") + np.searchsorted(y, x, "right") + 1) / (2 * (len(y) + 1))
    return out
