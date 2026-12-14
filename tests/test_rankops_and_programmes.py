import numpy as np

from nilou.programmes import AUC_HORIZONS, BINARY_FIELDS, CAF7, CLINICAL_FIELDS, EPIDEV19, HORIZONS, PEMT15
from nilou.rankops import percentile_ranks, relative_ranks


def test_programme_lists():
    assert (len(PEMT15), len(CAF7), len(EPIDEV19)) == (15, 7, 19)
    assert len(set(PEMT15 + CAF7 + EPIDEV19)) == 41
    assert CLINICAL_FIELDS[0] == "age" and set(BINARY_FIELDS) == set(CLINICAL_FIELDS) - {"age"}
    assert HORIZONS[0] == 12.0 and HORIZONS[-1] == 60.0 and len(HORIZONS) == 49
    assert set(AUC_HORIZONS) <= set(HORIZONS)


def test_percentile_ranks_with_ties():
    r = percentile_ranks(np.array([[5.0, 1.0, 5.0, 3.0]]))
    np.testing.assert_allclose(r, [[3.5 / 4, 1 / 4, 3.5 / 4, 2 / 4]])
    assert r.dtype == np.float32


def test_relative_rank_formula():
    # reference genes = columns 1, 3, 4, 5 (values 1, 3, 4, 5); a value x gets (#{y < x} + #{y <= x} + 1) / (2 (R + 1)), R = 4
    values = np.array([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
    out = relative_ranks(values, reference_columns=[1, 3, 4, 5])
    ref_vals = np.sort(values[0, [1, 3, 4, 5]])
    expected = [(np.sum(ref_vals < x) + np.sum(ref_vals <= x) + 1) / (2 * (len(ref_vals) + 1)) for x in values[0]]
    np.testing.assert_allclose(out[0], expected, atol=1e-7)
    assert out.dtype == np.float32
    assert out.min() > 0 and out.max() < 1


def test_relative_ranks_are_invariant_to_increasing_transformations():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(6, 40))
    refs = [3, 7, 11, 19, 23]
    base = relative_ranks(x, refs)
    for f in (lambda v: 3 * v + 7, np.exp, lambda v: np.arctan(v), lambda v: v ** 3):
        np.testing.assert_array_equal(relative_ranks(f(x), refs), base)


def test_relative_ranks_column_selection_matches_full():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(5, 30))
    refs = [0, 4, 9, 14]
    cols = [2, 5, 20, 29]
    np.testing.assert_array_equal(relative_ranks(x, refs, cols), relative_ranks(x, refs)[:, cols])
