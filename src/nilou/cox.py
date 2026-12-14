"""Cox partial likelihood blocks, the source-relative soft worst-case objective and the Breslow baseline.

Notation
  L_c(eta)   negative log partial likelihood (Breslow ties) of cohort c, divided by its number of events;
  L_s(eta)   loss of source group s: the mean of L_c over the cohorts of s;
  ref_s      L_s of the baseline-only offset (the loss every source group would incur without the molecular layer);
  objective  T * log( mean_s exp( (L_s(eta) - ref_s) / T ) ) + 0.5 * sum_k pen_k * beta_k^2.
The first term is a smooth maximum of the per-source excess loss ('soft worst case'); T -> 0 gives the worst source group,
T -> infinity the plain average.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from .errors import NumericalError


class Block:
    """Risk-set block of one cohort. Rows are addressed by `indices` into the global linear predictor."""

    def __init__(self, indices, time, event):
        order = np.argsort(time, kind="stable")
        self.indices = np.asarray(indices)[order]
        t = np.asarray(time, float)[order]
        self.event = np.asarray(event, float)[order]
        self.unique, self.first, self.inverse = np.unique(t, return_index=True, return_inverse=True)
        self.deaths = np.bincount(self.inverse, weights=self.event)
        self.nev = self.event.sum()
        if self.nev <= 0:
            raise NumericalError("a cohort contains no events; the partial likelihood is undefined")

    def loss_grad(self, eta):
        v = eta[self.indices]
        m = v.max()
        r = np.exp(v - m)
        den = np.cumsum(r[::-1])[::-1][self.first]
        loss = (self.deaths @ (np.log(den) + m) - self.event @ v) / self.nev
        grad = (r * np.cumsum(self.deaths / den)[self.inverse] - self.event) / self.nev
        return float(loss), grad


def make_blocks(group, cohort, time, event):
    """records[s] = list of Blocks (one per cohort) for each source group s, in order of first appearance."""
    group = np.asarray(group); cohort = np.asarray(cohort)
    time = np.asarray(time, float); event = np.asarray(event, float)
    names, seen = [], set()
    for g in group:
        if g not in seen:
            seen.add(g); names.append(g)
    records = []
    for s in names:
        sub, cseen = [], set()
        for c in cohort[group == s]:
            if c in cseen:
                continue
            cseen.add(c)
            ix = np.flatnonzero(cohort == c)
            sub.append(Block(ix, time[ix], event[ix]))
        records.append(sub)
    return records, names


def source_losses(eta, records):
    values, grads = [], []
    for sub in records:
        v = 0.0
        g = np.zeros(len(eta))
        for b in sub:
            l, gr = b.loss_grad(eta)
            v += l / len(sub)
            g[b.indices] = gr / len(sub)
        values.append(v)
        grads.append(g)
    return np.array(values), np.stack(grads)


def _lbfgs(fun, x0, **extra):
    r = minimize(fun, x0, method="L-BFGS-B", jac=True,
                 options={"maxiter": 500, "gtol": 1e-7, "ftol": 1e-12, **extra})
    if not r.success:
        raise NumericalError(f"L-BFGS-B did not converge: {r.message}")
    return r.x


def fit_beta(X, records, penalty, reference=None, temperature=None, x0=None):
    """Minimise the (soft worst-case) Cox objective with a ridge penalty vector. temperature None = plain mean over sources."""
    X = np.asarray(X, float)
    ref = np.zeros(len(records)) if reference is None else reference

    def f(b):
        v, dg = source_losses(X @ b, records)
        v = v - ref
        if temperature is None:
            loss = v.mean(); g = dg.mean(0)
        else:
            loss = temperature * (logsumexp(v / temperature) - np.log(len(v))); g = softmax(v / temperature) @ dg
        return float(loss + 0.5 * np.sum(penalty * b * b)), X.T @ g + penalty * b

    return _lbfgs(f, np.zeros(X.shape[1]) if x0 is None else x0, maxls=40)


def fit_latent_offset(Lm, offset, records, reference, penalty, temperature):
    """Soft worst-case fit of latent coefficients b for a fixed baseline offset: eta = offset + Lm @ b, isotropic ridge `penalty`."""
    def obj(b):
        v, dg = source_losses(offset + Lm @ b, records)
        v = (v - reference) / temperature
        return (float(temperature * (logsumexp(v) - np.log(len(v))) + 0.5 * penalty * b @ b),
                (softmax(v) @ dg) @ Lm + penalty * b)

    return _lbfgs(obj, np.zeros(Lm.shape[1]))             # scipy default line-search limit, as in the frozen procedure


def baseline_hazard(time, event, eta, times, shift):
    """Breslow cumulative baseline hazard at `times` for the linear predictor eta - shift."""
    time = np.asarray(time, float); event = np.asarray(event, float)
    o = np.argsort(time, kind="stable")
    t, e = time[o], event[o]
    u, first, inv = np.unique(t, return_index=True, return_inverse=True)
    den = np.cumsum(np.exp(eta[o] - shift)[::-1])[::-1][first]
    inc = np.bincount(inv, weights=e) / den
    return np.r_[0, np.cumsum(inc)][np.searchsorted(u, times, side="right")]
