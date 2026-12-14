"""Metrics are compared with naive double-loop implementations written independently of the package code."""
import numpy as np
import pandas as pd
import pytest

from nilou.evaluate import paired_differences
from nilou.metrics import auc_at, brier_curve, evaluate, harrell_c, ibs, uno_c
from nilou.stats import CohortBootstrap, aggregate_equal_source, contrasts, holm


def make_case(n=70, seed=0, discrete=True):
    rng = np.random.default_rng(seed)
    risk = rng.normal(size=n)
    t = rng.exponential(30, n) * np.exp(-0.5 * risk)
    c = rng.exponential(45, n)
    time, event = np.minimum(t, c), (t <= c).astype(float)
    if discrete:
        time = np.ceil(time / 3.0) * 3.0                                   # ties in time
        risk = np.round(risk, 1)                                           # ties in risk
    return time, event, risk


def km_censoring_before(time, event, x):
    """G(x-): product over censoring times u < x of (1 - d_u / n_u)."""
    g = 1.0
    for u in sorted(set(time[event == 0])):
        if u < x:
            g *= 1 - np.sum((time == u) & (event == 0)) / np.sum(time >= u)
    return g


def km_censoring_upto(time, event, x):
    g = 1.0
    for u in sorted(set(time[event == 0])):
        if u <= x:
            g *= 1 - np.sum((time == u) & (event == 0)) / np.sum(time >= u)
    return g


def naive_harrell(t, e, r, same_time=True):
    num = den = 0.0
    for i in range(len(t)):
        if not e[i]:
            continue
        for j in range(len(t)):
            if t[i] < t[j] or (same_time and t[i] == t[j] and not e[j] and i != j):
                den += 1
                num += 1.0 if r[i] > r[j] else 0.5 if r[i] == r[j] else 0.0
    return num / den


def naive_uno(t, e, r, tau=60.0):
    num = den = 0.0
    for i in range(len(t)):
        if not e[i] or t[i] > tau:
            continue
        w = 1.0 / km_censoring_before(t, e, t[i]) ** 2
        for j in range(len(t)):
            if t[i] < t[j]:
                den += w
                num += w * (1.0 if r[i] > r[j] else 0.5 if r[i] == r[j] else 0.0)
    return num / den


def naive_auc(t, e, r, h):
    num = den = 0.0
    for i in range(len(t)):
        if not (e[i] and t[i] <= h):
            continue
        w = 1.0 / km_censoring_before(t, e, t[i])
        for j in range(len(t)):
            if t[j] > h:
                den += w
                num += w * (1.0 if r[i] > r[j] else 0.5 if r[i] == r[j] else 0.0)
    return num / den


def naive_brier(t, e, surv_at_tau, tau):
    total = 0.0
    g_tau = km_censoring_upto(t, e, tau)
    for i in range(len(t)):
        if t[i] <= tau and e[i]:
            total += surv_at_tau[i] ** 2 / km_censoring_before(t, e, t[i])
        elif t[i] > tau:
            total += (1 - surv_at_tau[i]) ** 2 / g_tau
    return total / len(t)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_harrell_matches_naive(seed):
    t, e, r = make_case(seed=seed)
    assert harrell_c(t, e, r) == pytest.approx(naive_harrell(t, e, r), abs=1e-12)
    assert harrell_c(t, e, r, same_time_pairs=False) == pytest.approx(naive_harrell(t, e, r, same_time=False), abs=1e-12)


def test_harrell_matches_lifelines_when_available():
    lifelines = pytest.importorskip("lifelines")
    t, e, r = make_case(seed=5)
    assert harrell_c(t, e, r) == pytest.approx(lifelines.utils.concordance_index(t, -r, e), abs=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_uno_matches_naive(seed):
    t, e, r = make_case(seed=seed)
    assert uno_c(t, e, r, tau=60.0) == pytest.approx(naive_uno(t, e, r, 60.0), abs=1e-12)
    assert uno_c(t, e, r, tau=30.0) == pytest.approx(naive_uno(t, e, r, 30.0), abs=1e-12)


def test_auc_matches_naive():
    t, e, r = make_case(seed=3)
    got = auc_at(t, e, r, (12.0, 24.0, 36.0, 48.0))
    for h, v in got.items():
        assert v == pytest.approx(naive_auc(t, e, r, h), abs=1e-12)


def test_brier_and_ibs_match_naive():
    t, e, r = make_case(seed=4, discrete=False)
    times = np.arange(12.0, 61.0)
    lp = np.exp(0.4 * r)
    surv = np.exp(-(times[:, None] / 60.0) * lp[None, :])
    bc = brier_curve(t, e, surv, times)
    for k in (0, 12, 24, 48):
        assert bc[k] == pytest.approx(naive_brier(t, e, surv[k], times[k]), abs=1e-12)
    sel = (times >= 12) & (times <= 36)
    manual = np.sum((bc[sel][1:] + bc[sel][:-1]) / 2 * np.diff(times[sel])) / 24.0
    assert ibs(t, e, surv, times) == pytest.approx(manual, abs=1e-12)


def test_ordering_extremes():
    t = np.arange(1.0, 11.0)
    e = np.ones(10)
    assert harrell_c(t, e, -t) == 1.0 and harrell_c(t, e, t) == 0.0
    assert harrell_c(t, e, np.zeros(10)) == 0.5
    assert np.isnan(harrell_c(t, np.zeros(10), t))                       # no events, no comparable pair


def test_evaluate_collects_all_metrics():
    t, e, r = make_case(seed=6, discrete=False)
    times = np.arange(12.0, 61.0)
    surv = np.exp(-(times[:, None] / 70.0) * np.exp(0.3 * r)[None, :])
    out = evaluate(t, e, r, surv, times)
    assert set(out) >= {"n", "events", "harrell_c", "uno_c", "auc_12m", "auc_60m", "ibs_12_36m"}
    assert out["n"] == 70 and out["events"] == int(e.sum())
    assert np.isnan(evaluate(t, e, r)["ibs_12_36m"])


# ------------------------------------------------------------------------------------------------------------ statistics
def test_holm_known_values():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    assert np.all(holm([0.5, 0.9]) <= 1.0)
    np.testing.assert_allclose(holm([0.2]), [0.2])


def test_cohort_bootstrap_observed_row_equals_the_metric_functions():
    t, e, r = make_case(n=90, seed=7, discrete=False)
    rng = np.random.default_rng(1)
    risks = np.stack([r, rng.normal(size=90)])
    times = np.arange(12.0, 61.0)
    surv = np.stack([np.exp(-(times[:, None] / 70.0) * np.exp(0.3 * x)[None, :]) for x in risks])
    cb = CohortBootstrap(t, e, risks, surv, times)
    obs = cb.stats()
    for m in range(2):
        assert obs[m, cb.labels.index("uno_c")] == pytest.approx(uno_c(t, e, risks[m]), abs=1e-10)
        assert obs[m, cb.labels.index("ibs_12_36m")] == pytest.approx(ibs(t, e, surv[m], times), abs=1e-10)
        for h, v in auc_at(t, e, risks[m]).items():
            assert obs[m, cb.labels.index(f"auc_{int(h)}m")] == pytest.approx(v, abs=1e-10)


def test_bootstrap_draws_are_reproducible_and_centred():
    t, e, r = make_case(n=90, seed=8, discrete=False)
    risks = np.stack([r, -r])
    cb = CohortBootstrap(t, e, risks)
    d1 = cb.draws(60, np.random.default_rng(5))
    d2 = cb.draws(60, np.random.default_rng(5))
    np.testing.assert_array_equal(d1, d2)
    assert d1.shape == (61, 2, len(cb.labels))
    j = cb.labels.index("uno_c")
    assert np.all(d1[0, 0, j] + d1[0, 1, j] == pytest.approx(1.0, abs=1e-12))     # opposite scores


def test_aggregate_equal_source_is_a_mean_of_means():
    a = np.full((1, 1, 1), 1.0)
    b = np.full((1, 1, 1), 3.0)
    c = np.full((1, 1, 1), 8.0)
    out = aggregate_equal_source({"x": a, "y": b, "z": c}, {"x": "S1", "y": "S1", "z": "S2"})
    assert out[0, 0] == pytest.approx((2.0 + 8.0) / 2)


def test_contrasts_signs_families_and_holm():
    rng = np.random.default_rng(0)
    B = 400
    S = np.zeros((B + 1, 3, 2))                                          # labels: ibs_12_36m, uno_c
    S[:, 0, 0] = 0.18 + rng.normal(0, .002, B + 1)                       # reference: lower IBS
    S[:, 1, 0] = 0.20 + rng.normal(0, .002, B + 1)
    S[:, 2, 0] = 0.25 + rng.normal(0, .002, B + 1)
    S[:, 0, 1] = 0.66 + rng.normal(0, .01, B + 1)
    S[:, 1, 1] = 0.60 + rng.normal(0, .01, B + 1)
    S[:, 2, 1] = 0.66 + rng.normal(0, .01, B + 1)
    df = contrasts(S, ["ibs_12_36m", "uno_c"], ["ref", "a", "b"], "ref", families={"a": "F", "b": "F"})
    assert len(df) == 4 and set(df.family) == {"F"}
    ibs_a = df[(df.comparator == "a") & (df.metric == "ibs_12_36m")].iloc[0]
    assert ibs_a.favourable_difference == pytest.approx(0.02, abs=2e-3) and ibs_a.ci_low > 0 and ibs_a.p_holm < 0.05
    uno_b = df[(df.comparator == "b") & (df.metric == "uno_c")].iloc[0]
    assert abs(uno_b.favourable_difference) < 0.03 and uno_b.p_holm > 0.05
    assert (df.p_holm >= df.p_centred - 1e-12).all()


def test_contrasts_skip_undefined_metrics():
    S = np.random.default_rng(1).normal(size=(21, 2, 2))
    S[:, 1, 0] = np.nan
    df = contrasts(S, ["ibs_12_36m", "uno_c"], ["ref", "a"], "ref")
    assert list(df.metric) == ["uno_c"]


# ------------------------------------------------------------------------------------------------------ paired differences
def test_paired_differences_detect_a_better_score_and_are_reproducible():
    rng = np.random.default_rng(3)
    n = 160
    truth = rng.normal(size=n)
    t = rng.exponential(30, n) * np.exp(-0.8 * truth)
    c = rng.exponential(60, n)
    time, event = np.minimum(t, c), (t <= c).astype(float)
    scores = {"good": truth + rng.normal(0, .3, n), "noise": rng.normal(size=n)}
    a = paired_differences(time, event, scores, "good", B=300, seed=11, cohort="x")
    b = paired_differences(time, event, scores, "good", B=300, seed=11, cohort="x")
    pd.testing.assert_frame_equal(a, b)
    row = a[a.metric == "harrell_c"].iloc[0]
    assert row.difference > 0.1 and row.ci_low > 0 and row.p_holm < 0.05 and row.valid_draws == 300
    assert set(a.metric) == {"harrell_c", "uno_c"} and (a.seed == 11).all()


def test_identical_scores_give_zero_difference():
    t, e, r = make_case(n=60, seed=9, discrete=False)
    out = paired_differences(t, e, {"a": r, "b": r.copy()}, "a", B=50, seed=1)
    assert (out.difference == 0).all() and (out.p_centred == 1.0).all()
