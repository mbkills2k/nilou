import numpy as np

from nilou.programmes import CAF7, EPIDEV19, PEMT15
from nilou.synthetic import DEFAULT_DESIGN, make_synthetic


def test_design_and_determinism():
    e1, c1, o1 = make_synthetic()
    e2, c2, o2 = make_synthetic()
    assert e1.equals(e2) and c1.equals(c2) and o1.equals(o2)
    assert len(e1) == sum(n for *_, n in DEFAULT_DESIGN) == 460
    assert e1.shape[1] == 520 and o1.source_group.nunique() == 4 and o1.cohort.nunique() == 5
    assert e1.index.name == c1.index.name == o1.index.name == "sample_id"
    assert make_synthetic(seed=8)[0].equals(e1) is False


def test_synthetic_tables_carry_no_real_data():
    e, c, o = make_synthetic()
    names = set(e.columns)
    assert set(PEMT15 + CAF7 + EPIDEV19) <= names                         # programme symbols are public gene names
    assert all(n.startswith("GENE") for n in names - set(PEMT15 + CAF7 + EPIDEV19))
    assert all(i.startswith("COH_") for i in e.index)                     # sample identifiers are synthetic labels


def test_clinical_and_outcome_ranges():
    _, c, o = make_synthetic()
    assert c.age.between(25, 90).all()
    for col in ("male", "late_stage", "hpvp", "site_oral"):
        assert set(c[col].dropna().unique()) <= {0.0, 1.0}
    assert (o.time_months > 0).all() and set(o.event.unique()) == {0.0, 1.0}
    assert c.late_stage.isna().any() and c.hpvp.isna().any()


def test_unmeasured_field_option():
    _, c, o = make_synthetic(hpv_unmeasured=("COH_B",))
    assert c.loc[o.cohort == "COH_B", "hpvp"].isna().all()
    assert not np.isnan(c.loc[o.cohort == "COH_D", "hpvp"]).all()
