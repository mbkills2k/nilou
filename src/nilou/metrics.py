"""Discrimination and calibration metrics for right-censored outcomes.

harrell_c   pairs (i, j) with event_i = 1 and (t_i < t_j, or t_i = t_j and event_j = 0); risk ties count 1/2
            (the convention of the 'lifelines' library; `same_time_pairs=False` keeps only t_i < t_j).
uno_c       truncated inverse-probability-of-censoring-weighted C; pairs with t_i <= tau and t_i < t_j weighted by 1/G(t_i-)^2.
auc         cumulative/dynamic AUC at horizon h: cases = events by h (weight 1/G(t_i-)), controls = event-free beyond h; ties 1/2.
ibs         integrated IPCW Brier score over a window of horizons (trapezoid rule, divided by the window length).
G is the Kaplan-Meier estimate of the censoring distribution (a censoring is the 'event').
"""
from __future__ import annotations

import numpy as np

from .programmes import AUC_HORIZONS, IBS_WINDOW, UNO_TAU


def censoring_curve(time, event):
    """Kaplan-Meier survival of the censoring times: returns (times, survival)."""
    t = np.asarray(time, float)
    cens = np.asarray(event) == 0
    u = np.unique(t[cens])
    if len(u) == 0:
        return u, np.array([])
    d = np.array([np.sum(t[cens] == x) for x in u])
    n = np.array([np.sum(t >= x) for x in u])
    return u, np.cumprod(1 - d / n)


def _g(ct, cs, x, side):
    p = np.searchsorted(ct, x, side=side) - 1
    if len(cs) == 0:
        return np.ones(np.shape(x))
    return np.where(p >= 0, cs[np.maximum(p, 0)], 1.0)


def _win(risk):
    r = np.asarray(risk, float)
    return (r[:, None] > r[None, :]) + .5 * (r[:, None] == r[None, :])


def harrell_c(time, event, risk, same_time_pairs=True):
    t, e = np.asarray(time, float), np.asarray(event) == 1
    comp = e[:, None] & ((t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & ~e[None, :] if same_time_pairs else False))
    den = comp.sum()
    return float((_win(risk) * comp).sum() / den) if den else float("nan")


def uno_c(time, event, risk, tau=UNO_TAU):
    t, e = np.asarray(time, float), np.asarray(event) == 1
    ct, cs = censoring_curve(t, e)
    gl = _g(ct, cs, t, "left")
    w = (e[:, None] & (t[:, None] <= tau) & (t[:, None] < t[None, :])) / np.maximum(gl[:, None], 1e-10) ** 2
    den = w.sum()
    return float((_win(risk) * w).sum() / den) if den else float("nan")


def auc_at(time, event, risk, horizons=AUC_HORIZONS):
    t, e = np.asarray(time, float), np.asarray(event) == 1
    ct, cs = censoring_curve(t, e)
    gl = _g(ct, cs, t, "left")
    win = _win(risk)
    out = {}
    for h in horizons:
        cases = ((t <= h) & e) / np.maximum(gl, 1e-10)
        pr = cases[:, None] * (t > h)[None, :]
        out[float(h)] = float((win * pr).sum() / pr.sum()) if pr.sum() > 0 else float("nan")
    return out


def brier_curve(time, event, survival, times):
    """IPCW Brier score at each horizon; survival has shape (len(times), n)."""
    t, e = np.asarray(time, float), np.asarray(event) == 1
    ct, cs = censoring_curve(t, e)
    gl = _g(ct, cs, t, "left")
    out = []
    for tau, p in zip(times, survival):
        cases = ((t <= tau) & e) / np.maximum(gl, 1e-10)
        controls = (t > tau) / float(_g(ct, cs, np.array([tau]), "right")[0])
        out.append(np.mean(cases * p ** 2 + controls * (1 - p) ** 2))
    return np.array(out)


def ibs(time, event, survival, times, window=IBS_WINDOW):
    times = np.asarray(times, float)
    sel = (times >= window[0]) & (times <= window[1])
    br = brier_curve(time, event, np.asarray(survival)[sel], times[sel])
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(br, times[sel]) / (times[sel][-1] - times[sel][0]))


def evaluate(time, event, risk, survival=None, times=None, horizons=AUC_HORIZONS, tau=UNO_TAU, same_time_pairs=True):
    """All metrics for one cohort; IBS requires `survival` and `times` covering the window on the integer-month grid."""
    out = dict(n=int(len(risk)), events=int(np.sum(np.asarray(event) == 1)),
               harrell_c=harrell_c(time, event, risk, same_time_pairs), uno_c=uno_c(time, event, risk, tau))
    for h, v in auc_at(time, event, risk, horizons).items():
        out[f"auc_{int(h)}m"] = v
    out["ibs_12_36m"] = float("nan") if survival is None else ibs(time, event, survival, times)
    return out
