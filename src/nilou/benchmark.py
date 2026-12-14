"""Leave-one-source-group-out benchmark.

Each source group is held out in turn; the complete procedure (stage 1, panel selection, stage 2, head) is refitted on the
remaining groups and applied to the held-out group through the same scoring path used for new patients. Hyper-parameters are
fixed (no tuning inside the folds), so the held-out predictions are honest out-of-fold predictions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import evaluate
from .predict import score
from .programmes import AUC_HORIZONS
from .stats import CohortBootstrap, aggregate_equal_source
from .train import Options, TrainingData, fit, fit_stage1_baseline

SCORES = ("nilou", "clinical_and_biology", "clinical_only")
# `clinical_and_biology` is the in-fold baseline fitted on the full gene universe (the comparator of the development benchmark);
# `clinical_and_biology_panel` is the baseline inside the fitted model (panel genes only), kept for reference.


def _frame(data: TrainingData) -> pd.DataFrame:
    return pd.DataFrame(data.ranks, index=data.ids, columns=data.genes)


def out_of_fold(data: TrainingData, opts: Options = Options(), log=None):
    """Return (predictions DataFrame, survival ndarray (H, n) in data order, times)."""
    n = len(data.ids)
    cols = {k: np.full(n, np.nan) for k in ("risk", "clinical_and_biology", "clinical_only", "clinical_and_biology_panel")}
    surv = None
    times = None
    for g in dict.fromkeys(data.group):
        te_mask = data.group == g
        if log:
            log(f"holding out source group {str(g)!r} (n={int(te_mask.sum())})")
        train = data.subset(~te_mask)
        model = fit(train, opts)
        te = data.subset(te_mask)
        pr = score(model, _frame(te), te.clinical)
        cols["risk"][te_mask] = pr.risk
        cols["clinical_only"][te_mask] = pr.clinical_only
        cols["clinical_and_biology_panel"][te_mask] = pr.clinical_and_biology
        cols["clinical_and_biology"][te_mask] = fit_stage1_baseline(train, opts)(te)
        if surv is None:
            surv = np.full((len(pr.times), n), np.nan)
            times = pr.times
        surv[:, te_mask] = pr.survival
    pred = pd.DataFrame(dict(source_group=data.group, cohort=data.cohort, **cols), index=data.ids)
    pred.index.name = "sample_id"
    return pred, surv, times


def cohort_metrics(data: TrainingData, pred: pd.DataFrame, surv, times) -> pd.DataFrame:
    rows = []
    for co in dict.fromkeys(data.cohort):
        m = data.cohort == co
        for name, col in zip(SCORES, ("risk", "clinical_and_biology", "clinical_only")):
            r = evaluate(data.time[m], data.event[m], pred[col].to_numpy()[m], surv[:, m] if name == "nilou" else None, times)
            rows.append(dict(source_group=data.group[m][0], cohort=co, score=name, **r))
    return pd.DataFrame(rows)


def study_equal(table: pd.DataFrame) -> pd.DataFrame:
    """Mean over cohorts within each source group, then over source groups."""
    num = table.drop(columns=["cohort", "n", "events"])
    per_group = num.groupby(["score", "source_group"]).mean(numeric_only=True)
    return per_group.groupby("score").mean(numeric_only=True)


def bootstrap_study_equal(data: TrainingData, pred: pd.DataFrame, surv, times, B=2000, seed=20261213):
    """Paired conditional bootstrap of the three scores. Returns (aggregated draws (B+1, 3, K), labels)."""
    rng = np.random.default_rng(seed)
    draws, gof, labels = {}, {}, None
    for co in dict.fromkeys(data.cohort):
        m = data.cohort == co
        risks = np.stack([pred[c].to_numpy()[m] for c in ("risk", "clinical_and_biology", "clinical_only")])
        # survival is available for the NILOU score only; the others receive a copy so that the array shapes agree,
        # and their IBS entry is discarded below.
        sv = np.stack([surv[:, m]] * 3)
        cb = CohortBootstrap(data.time[m], data.event[m], risks, sv, times, AUC_HORIZONS)
        draws[co] = cb.draws(B, rng)
        gof[co] = data.group[m][0]
        labels = cb.labels
    S = aggregate_equal_source(draws, gof)
    S[:, 1:, labels.index("ibs_12_36m")] = np.nan                  # IBS is defined for the calibrated NILOU score only
    return S, labels
