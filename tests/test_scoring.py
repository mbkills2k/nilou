import numpy as np
import pandas as pd
import pytest

from nilou import score
from nilou.errors import InputContractError

from reference_scorer import reference_score


@pytest.fixture(scope="module")
def new_patients(synth):
    e, c, _ = synth
    rng = np.random.default_rng(11)
    ix = np.sort(rng.choice(len(e), 40, replace=False))
    return e.iloc[ix].copy(), c.iloc[ix].copy()


def test_score_matches_the_independent_reference(model, new_patients):
    e, c = new_patients
    got, ref = score(model, e, c), reference_score(model, e, c)
    np.testing.assert_allclose(got.risk, ref["risk"], rtol=0, atol=5e-6)
    np.testing.assert_allclose(got.survival, ref["survival"], rtol=0, atol=5e-6)
    np.testing.assert_allclose(got.clinical_and_biology, ref["clinical_and_biology"], rtol=0, atol=5e-6)
    np.testing.assert_allclose(got.clinical_only, ref["clinical_only"], rtol=0, atol=5e-6)


def test_scores_depend_on_ranks_only(model, new_patients):
    e, c = new_patients
    base = score(model, e, c)
    for f in (lambda v: 2.5 * v + 40.0, lambda v: np.exp(v / 6.0)):
        other = score(model, f(e), c)
        np.testing.assert_array_equal(other.risk, base.risk)
        np.testing.assert_array_equal(other.survival, base.survival)


def test_sample_order_does_not_matter(model, new_patients):
    e, c = new_patients
    base = score(model, e, c)
    perm = np.random.default_rng(3).permutation(len(e))
    other = score(model, e.iloc[perm], c.iloc[perm])
    pd.testing.assert_series_equal(pd.Series(other.risk, index=other.ids).sort_index(), pd.Series(base.risk, index=base.ids).sort_index())
    # the clinical table may come in a different order from the expression table
    other = score(model, e, c.iloc[perm])
    np.testing.assert_array_equal(other.risk, base.risk)


def test_extra_genes_are_ignored(model, new_patients):
    e, c = new_patients
    extra = e.copy()
    extra["ZZZ_EXTRA_1"] = 1.0
    extra["ZZZ_EXTRA_2"] = np.nan                              # an unused gene may be missing
    np.testing.assert_array_equal(score(model, extra, c).risk, score(model, e, c).risk)


def test_survival_curves_are_proper(model, new_patients):
    e, c = new_patients
    pr = score(model, e, c)
    S = pr.survival
    assert S.shape == (49, len(e)) and np.all((S > 0) & (S <= 1))
    assert np.all(np.diff(S, axis=0) <= 1e-12)                  # non-increasing in time
    order = np.argsort(pr.risk)
    assert np.all(np.diff(S[:, order], axis=1) <= 1e-12)        # higher risk, lower survival at every horizon
    assert list(pr.times[[0, -1]]) == [12.0, 60.0]


def test_missing_clinical_values_use_stored_training_constants(model, new_patients):
    e, c = new_patients
    c2 = c.copy()
    c2["hpvp"] = np.nan
    c2.iloc[:5, c2.columns.get_loc("late_stage")] = np.nan
    pr = score(model, e, c2)
    assert np.isfinite(pr.risk).all() and np.isfinite(pr.survival).all()
    ref = reference_score(model, e, c2)
    np.testing.assert_allclose(pr.risk, ref["risk"], rtol=0, atol=5e-6)


def test_missing_panel_gene_is_an_error(model, new_patients):
    e, c = new_patients
    gene = model.panel_genes[17]
    with pytest.raises(InputContractError, match="absent"):
        score(model, e.drop(columns=[gene]), c)


def test_missing_value_in_a_panel_gene_is_an_error(model, new_patients):
    e, c = new_patients
    bad = e.copy()
    bad.loc[bad.index[2], model.panel_genes[5]] = np.nan
    with pytest.raises(InputContractError, match="missing or non-finite"):
        score(model, bad, c)


def test_clinical_contract_violations_are_errors(model, new_patients):
    e, c = new_patients
    with pytest.raises(InputContractError, match="required column"):
        score(model, e, c.drop(columns=["age"]))
    bad = c.copy()
    bad.iloc[0, bad.columns.get_loc("male")] = 2.0
    with pytest.raises(InputContractError, match="'male'"):
        score(model, e, bad)


def test_sample_id_mismatch_is_an_error(model, new_patients):
    e, c = new_patients
    with pytest.raises(InputContractError, match="one-to-one"):
        score(model, e.iloc[:-1], c)
    dup = pd.concat([e.iloc[:1], e.iloc[:1]])
    with pytest.raises(InputContractError):
        score(model, dup, pd.concat([c.iloc[:1], c.iloc[:1]]))
