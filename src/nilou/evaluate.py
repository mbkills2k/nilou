"""Paired bootstrap of the difference in C-index between a reference score and comparator scores in one cohort.

Patients are resampled with replacement (the same draw for every score), each C-index is recomputed on the draw, and no model
is refitted. The interval is the percentile interval of the differences; the P value is the centred two-sided bootstrap P
value (1 + #{|d* - d| >= |d|}) / (B + 1), where d is the observed difference. Holm adjustment runs over the comparators within
each metric. Two metrics are reported: Harrell's C (all comparable pairs) and Uno's truncated IPCW C.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .errors import InputContractError
from .metrics import harrell_c, uno_c
from .programmes import UNO_TAU
from .stats import holm

METRICS = ("harrell_c", "uno_c")


def paired_differences(time, event, scores: dict, reference: str, B: int = 2000, seed: int = 20261213,
                       same_time_pairs: bool = True, tau: float = UNO_TAU, cohort: str = "all") -> pd.DataFrame:
    """Rows: one per comparator and metric. `scores` maps names to risk arrays (higher = worse prognosis)."""
    if reference not in scores or len(scores) < 2:
        raise InputContractError("paired differences need the reference score and at least one comparator")
    t, e = np.asarray(time, float), np.asarray(event, float)
    n = len(t)
    if n < 5 or e.sum() < 2:
        raise InputContractError(f"cohort {cohort!r}: too few patients or events for a paired bootstrap")
    names = list(scores)
    risk = {k: np.asarray(v, float) for k, v in scores.items()}
    fn = {"harrell_c": lambda tt, ee, rr: harrell_c(tt, ee, rr, same_time_pairs),
          "uno_c": lambda tt, ee, rr: uno_c(tt, ee, rr, tau)}
    obs = {(m, k): fn[m](t, e, risk[k]) for m in METRICS for k in names}
    draws = {key: np.empty(B) for key in obs}
    rng = np.random.default_rng(seed)
    for b in range(B):
        ix = rng.integers(0, n, n)
        tt, ee = t[ix], e[ix]
        for m in METRICS:
            for k in names:
                draws[(m, k)][b] = fn[m](tt, ee, risk[k][ix])
    rows = []
    for m in METRICS:
        block = []
        for k in names:
            if k == reference:
                continue
            d0 = obs[(m, reference)] - obs[(m, k)]
            d = draws[(m, reference)] - draws[(m, k)]
            ok = np.isfinite(d)
            if not ok.any() or not np.isfinite(d0):
                block.append(dict(cohort=cohort, metric=m, reference=reference, comparator=k, reference_value=obs[(m, reference)],
                                  comparator_value=obs[(m, k)], difference=d0, ci_low=np.nan, ci_high=np.nan, p_centred=np.nan,
                                  valid_draws=int(ok.sum())))
                continue
            dv = d[ok]
            p = (1 + int(np.sum(np.abs(dv - d0) >= abs(d0)))) / (len(dv) + 1)
            block.append(dict(cohort=cohort, metric=m, reference=reference, comparator=k, reference_value=obs[(m, reference)],
                              comparator_value=obs[(m, k)], difference=d0, ci_low=float(np.quantile(dv, .025)),
                              ci_high=float(np.quantile(dv, .975)), p_centred=p, valid_draws=int(ok.sum())))
        if block:
            adj = holm([r["p_centred"] if np.isfinite(r["p_centred"]) else 1.0 for r in block])
            for r, a in zip(block, adj):
                r["p_holm"] = a
            rows.extend(block)
    out = pd.DataFrame(rows)
    out["bootstrap_draws"] = B
    out["seed"] = seed
    return out
