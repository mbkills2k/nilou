"""Paired conditional bootstrap of cohort-level metrics and Holm adjustment.

The bootstrap is conditional on the predictions: patients are resampled within each cohort (the same draw is used for every
model), the censoring distribution is re-estimated in every draw, and no model is refitted. It quantifies the sampling
uncertainty of the performance of fixed prediction rules, not the uncertainty of the training procedure.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .programmes import AUC_HORIZONS, IBS_WINDOW, UNO_TAU

LOWER_IS_BETTER = ("ibs_12_36m",)


class CohortBootstrap:
    """Weighted (count-vector) statistics of one cohort for M models: IBS (optional), Uno C and AUC at the horizons."""

    def __init__(self, time, event, risks, survival=None, times=None, horizons=AUC_HORIZONS, tau=UNO_TAU, window=IBS_WINDOW):
        self.t = np.asarray(time, float)
        self.e = np.asarray(event, float)
        self.n = len(self.t)
        self.tau = tau
        self.horizons = np.asarray(horizons, float)
        self.u, self.uidx = np.unique(self.t, return_inverse=True)
        r = np.asarray(risks, float)
        self.W = ((r[:, :, None] > r[:, None, :]) + .5 * (r[:, :, None] == r[:, None, :])).astype(np.float64)
        self.mask = (self.t[:, None] < self.t[None, :]).astype(np.float64)
        self.MW = self.W * self.mask[None]
        self.before = (self.t[None, :] <= self.horizons[:, None]).astype(float)
        self.after = (self.t[None, :] > self.horizons[:, None]).astype(float)
        self.labels = ["uno_c"] + [f"auc_{int(h)}m" for h in self.horizons]
        self.surv = None
        if survival is not None:
            times = np.asarray(times, float)
            sel = (times >= window[0]) & (times <= window[1])
            self.grid = times[sel]
            self.surv = np.asarray(survival, float)[:, sel, :]
            self.kh = np.searchsorted(self.u, self.grid, side="right") - 1
            self.bb = (self.t[None, :] <= self.grid[:, None]).astype(float)
            self.ba = (self.t[None, :] > self.grid[:, None]).astype(float)
            self.labels = ["ibs_12_36m"] + self.labels

    def stats(self, counts=None):
        """(M, K) statistics for the resample defined by `counts` (default: the observed sample)."""
        c = np.ones(self.n) if counts is None else np.asarray(counts, float)
        d = np.bincount(self.uidx, weights=c * (1 - self.e), minlength=len(self.u))
        r = np.cumsum(np.bincount(self.uidx, weights=c, minlength=len(self.u))[::-1])[::-1]
        cs = np.cumprod(np.where(r > 0, 1 - d / np.maximum(r, 1e-12), 1.0))
        gl = np.maximum(np.r_[1.0, cs[:-1]][self.uidx], 1e-10)
        a = c * self.e * (self.t <= self.tau) / gl ** 2
        den = (a @ self.mask) @ c
        uno = ((self.MW @ c) @ a) / den if den > 0 else np.full(self.W.shape[0], np.nan)
        cases = c[None, :] * self.e[None, :] * self.before / gl[None, :]
        ctrl = c[None, :] * self.after
        num = np.einsum("hi,mih->mh", cases, np.einsum("mij,hj->mih", self.W, ctrl))
        dn = (cases.sum(1) * ctrl.sum(1))[None, :]
        auc = np.where(dn > 0, num / np.where(dn > 0, dn, 1.0), np.nan)
        cols = [uno[:, None], auc]
        if self.surv is not None:
            Gh = np.where(self.kh >= 0, cs[np.maximum(self.kh, 0)], 1.0)
            ca = c[None, :] * self.e[None, :] * self.bb / gl[None, :]
            co = c[None, :] * self.ba / Gh[:, None]
            br = (ca[None] * self.surv ** 2 + co[None] * (1 - self.surv) ** 2).sum(-1) / self.n
            trap = getattr(np, "trapezoid", None) or np.trapz
            cols.insert(0, (trap(br, self.grid, axis=1) / (self.grid[-1] - self.grid[0]))[:, None])
        return np.hstack(cols)

    def draws(self, B, rng):
        out = np.empty((B + 1, self.W.shape[0], len(self.labels)))
        out[0] = self.stats()
        for b, cnt in enumerate(rng.multinomial(self.n, np.ones(self.n) / self.n, size=B)):
            out[b + 1] = self.stats(cnt)
        return out


def aggregate_equal_source(draws_by_cohort: dict, group_of: dict):
    """Mean over cohorts within each source group, then over source groups (NaN-aware). Input arrays: (B+1, M, K)."""
    by = {}
    for c, arr in draws_by_cohort.items():
        by.setdefault(group_of[c], []).append(arr)
    with warnings.catch_warnings():                                   # all-NaN slices (undefined metrics) are expected
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean([np.nanmean(v, axis=0) for v in by.values()], axis=0)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


def contrasts(S, labels, models, reference, families=None):
    """Paired contrasts of `reference` against every other model. S: (B+1, M, K) aggregated draws, row 0 observed.

    The favourable difference is reference minus comparator (comparator minus reference for IBS). The interval is the
    percentile interval of the bootstrap distribution; the P value is the centred two-sided bootstrap P value.
    Holm adjustment runs within each family (dict comparator -> family name; default: one family over all contrasts and metrics).
    """
    ref = models.index(reference)
    rows = []
    for k, m in enumerate(models):
        if k == ref:
            continue
        for j, lab in enumerate(labels):
            if not lab.startswith(("ibs", "uno")):
                continue
            sign = -1.0 if lab in LOWER_IS_BETTER else 1.0
            v = sign * (S[:, ref, j] - S[:, k, j])
            if np.isnan(v).any():
                continue
            p = (1 + np.sum(np.abs(v[1:] - v[0]) >= abs(v[0]))) / len(v)
            rows.append(dict(reference=reference, comparator=m, metric=lab, family=(families or {}).get(m, "all"),
                             reference_value=S[0, ref, j], comparator_value=S[0, k, j], favourable_difference=v[0],
                             ci_low=np.quantile(v[1:], .025), ci_high=np.quantile(v[1:], .975), p_centred=p))
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = np.nan
        for fam, idx in df.groupby("family").groups.items():          # one Holm family = all contrasts sharing a family label
            df.loc[idx, "p_holm"] = holm(df.loc[idx, "p_centred"].to_numpy())
    return df
