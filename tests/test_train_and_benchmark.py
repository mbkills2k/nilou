import numpy as np
import pandas as pd
import pytest

import nilou.benchmark as bm
from nilou import Options, fit, prepare_training, score
from nilou.errors import InputContractError
from nilou.metrics import uno_c
from nilou.programmes import CAF7, EPIDEV19, PEMT15
from nilou.synthetic import make_synthetic


def test_fit_is_deterministic(training_data, options):
    a, b = fit(training_data, options), fit(training_data, options)
    assert a.meta == b.meta
    for k in a.arrays:
        np.testing.assert_array_equal(a.arrays[k], b.arrays[k])


def test_fit_does_not_depend_on_sample_order(synth, options, model):
    e, c, o = synth
    perm = np.random.default_rng(4).permutation(len(e))
    other = fit(prepare_training(e.iloc[perm], c.iloc[perm], o.iloc[perm]), options)
    np.testing.assert_allclose(other.arrays["gene"], model.arrays["gene"], rtol=0, atol=1e-5)
    np.testing.assert_allclose(other.arrays["anchor"], model.arrays["anchor"], rtol=0, atol=1e-5)
    assert list(other.arrays["genes"]) == list(model.arrays["genes"])
    assert list(other.arrays["references"]) == list(model.arrays["references"])


def test_model_structure(model):
    z, m = model.arrays, model.meta
    panel = list(z["genes"])
    assert len(panel) == 300 and len(set(panel)) == 300
    assert len(z["references"]) == 96 and len(set(z["references"])) == 96
    assert not set(z["references"]) & set(PEMT15 + CAF7 + EPIDEV19)         # reference genes are not programme genes
    assert set(PEMT15 + CAF7 + EPIDEV19) <= set(panel) and set(z["references"]) <= set(panel)
    assert set(z["molecular_genes"]) == set(panel) - set(EPIDEV19)
    assert z["times"][0] == 12.0 and z["times"][-1] == 60.0 and len(z["times"]) == 49
    assert np.all(np.diff(z["baseline"]) >= 0)                              # cumulative hazard
    assert m["development_n"] == 460 and m["development_events"] == 296
    assert m["training"]["source_groups"] == 4 and m["training"]["cohorts"] == 5
    assert m["affine_slope"] > 0 and m["epi_sd"] > 0
    assert m["clinical_only_columns"] and all(not c.startswith(("B_user15", "cafproxy")) for c in m["clinical_only_columns"])


def test_unknown_indicators_follow_the_missingness(model):
    cols = model.meta["ordered_clinical_columns"]
    assert "late_stage_unknown" in cols and "hpvp_unknown" in cols          # both are missing in >= 20 patients
    assert "age_unknown" not in cols


def test_the_model_recovers_the_planted_signal_out_of_fold(training_data, options):
    pred, surv, times = bm.out_of_fold(training_data, options)
    assert np.isfinite(pred[["risk", "clinical_and_biology", "clinical_only"]].to_numpy()).all()
    t, e = training_data.time, training_data.event
    assert uno_c(t, e, pred["risk"].to_numpy()) > 0.62
    assert uno_c(t, e, pred["risk"].to_numpy()) > uno_c(t, e, pred["clinical_only"].to_numpy())


def test_stage1_baseline_is_fitted_on_training_data_only(training_data):
    import dataclasses

    from nilou.train import fit_stage1_baseline
    tr = training_data.subset(training_data.group != "SRC_A")
    te = training_data.subset(training_data.group == "SRC_A")
    apply = fit_stage1_baseline(tr)
    s = apply(te)
    assert s.shape == (len(te.ids),) and np.isfinite(s).all()
    perm = np.random.default_rng(2).permutation(len(te.ids))
    np.testing.assert_allclose(apply(te.subset(np.isin(np.arange(len(te.ids)), perm)))[:5], s[:5])
    assert uno_c(te.time, te.event, s) > 0.55                                # the baseline carries signal in the held-out group
    with pytest.raises(InputContractError, match="same gene universe"):
        apply(dataclasses.replace(te, genes=te.genes[::-1].copy()))


def test_out_of_fold_columns(training_data, options):
    pred, surv, times = bm.out_of_fold(training_data, options)
    assert list(pred.columns) == ["source_group", "cohort", "risk", "clinical_and_biology", "clinical_only", "clinical_and_biology_panel"]
    # the benchmark baseline (full gene universe) and the baseline inside the panel model are related but not identical
    r = pred["clinical_and_biology"].corr(pred["clinical_and_biology_panel"], method="spearman")
    assert 0.9 < r < 1.0


def test_out_of_fold_never_trains_on_the_held_out_group(training_data, options, monkeypatch):
    seen = []
    real_fit = bm.fit

    def spy(data, opts):
        seen.append(set(data.group))
        return real_fit(data, opts)

    monkeypatch.setattr(bm, "fit", spy)
    bm.out_of_fold(training_data, options)
    groups = list(dict.fromkeys(training_data.group))
    assert len(seen) == len(groups) == 4
    for g, trained_on in zip(groups, seen):
        assert g not in trained_on and trained_on == set(groups) - {g}


def test_study_equal_averages_cohorts_then_groups():
    table = pd.DataFrame(dict(source_group=["S1", "S1", "S2"], cohort=["a", "b", "c"], score=["nilou"] * 3, n=[10, 30, 20],
                              events=[5, 15, 9], uno_c=[0.6, 0.8, 0.5]))
    assert bm.study_equal(table).loc["nilou", "uno_c"] == pytest.approx((0.7 + 0.5) / 2)


def test_bootstrap_study_equal_is_reproducible(training_data, options):
    pred, surv, times = bm.out_of_fold(training_data, options)
    S1, labels = bm.bootstrap_study_equal(training_data, pred, surv, times, B=20, seed=3)
    S2, _ = bm.bootstrap_study_equal(training_data, pred, surv, times, B=20, seed=3)
    np.testing.assert_array_equal(S1, S2)
    assert S1.shape == (21, 3, len(labels)) and "ibs_12_36m" in labels
    assert np.isnan(S1[:, 1:, labels.index("ibs_12_36m")]).all() and np.isfinite(S1[:, 0, :]).all()


# ------------------------------------------------------------------------------------------------------------ error cases
def test_single_source_group_is_rejected(training_data, options):
    one = training_data.subset(training_data.group == "SRC_A")
    with pytest.raises(InputContractError, match="two source groups"):
        fit(one, options)


def test_panel_size_limits(training_data):
    with pytest.raises(InputContractError, match="smaller than"):
        fit(training_data, Options(panel_size=100))
    with pytest.raises(InputContractError, match="fewer than panel_size"):
        fit(training_data, Options(panel_size=600))


def test_incomplete_or_incompatible_training_tables_are_rejected(synth):
    e, c, o = synth
    bad = e.copy()
    bad.iloc[3, 5] = np.nan
    with pytest.raises(InputContractError, match="non-finite"):
        prepare_training(bad, c, o)
    with pytest.raises(InputContractError, match="same sample_id"):
        prepare_training(e.iloc[:-1], c, o)
    no_programmes = e.drop(columns=PEMT15[:6])
    with pytest.raises(InputContractError, match="p-EMT"):
        prepare_training(no_programmes, c, o)


def test_too_small_a_gene_universe_cannot_supply_reference_genes():
    e, c, o = make_synthetic(genes=130)
    with pytest.raises(InputContractError):
        fit(prepare_training(e, c, o), Options(panel_size=120))


def test_training_data_scores_through_the_public_interface(synth, model):
    e, c, _ = synth
    pr = score(model, e.iloc[:25], c.iloc[:25])
    assert len(pr.ids) == 25 and np.isfinite(pr.risk).all()
