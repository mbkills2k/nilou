import gzip

import numpy as np
import pandas as pd
import pytest

from nilou.contract import (align, read_clinical, read_expression, read_outcomes, read_table, sha256_file, validate)
from nilou.errors import InputContractError

from conftest import write_tsv


def test_expression_roundtrip(small_tables, tmp_path):
    expr, _, _ = small_tables
    p = write_tsv(expr, tmp_path / "e.tsv")
    back = read_expression(p)
    pd.testing.assert_frame_equal(back, expr)


def test_csv_and_gzip_are_read(small_tables, tmp_path):
    expr, _, _ = small_tables
    expr.to_csv(tmp_path / "e.csv")
    pd.testing.assert_frame_equal(read_expression(tmp_path / "e.csv"), expr)
    with gzip.open(tmp_path / "e.tsv.gz", "wt", newline="") as fh:
        expr.to_csv(fh, sep="\t", lineterminator="\n")
    pd.testing.assert_frame_equal(read_expression(tmp_path / "e.tsv.gz"), expr)


def test_missing_value_tokens_are_missing(tmp_path):
    p = tmp_path / "e.tsv"
    p.write_text("sample_id\tG1\tG2\ns1\t1\tNA\ns2\t\tnan\ns3\t3\tN/A\n", encoding="utf-8")
    e = read_expression(p)
    assert e.isna().to_numpy().tolist() == [[False, True], [True, True], [False, True]]


def test_non_numeric_expression_is_rejected(tmp_path):
    p = tmp_path / "e.tsv"
    p.write_text("sample_id\tG1\ns1\t1\ns2\tabc\n", encoding="utf-8")
    with pytest.raises(InputContractError, match="non-numeric"):
        read_expression(p)


def test_duplicate_sample_ids_are_rejected(tmp_path):
    p = tmp_path / "e.tsv"
    p.write_text("sample_id\tG1\ns1\t1\ns1\t2\n", encoding="utf-8")
    with pytest.raises(InputContractError, match="duplicated sample_id"):
        read_expression(p)


def test_duplicate_gene_columns_are_rejected(tmp_path):
    p = tmp_path / "e.tsv"
    p.write_text("sample_id\tG1\tG1\ns1\t1\t2\n", encoding="utf-8")
    with pytest.raises(InputContractError, match="duplicated column names"):
        read_expression(p)


def test_first_column_must_be_sample_id(tmp_path):
    p = tmp_path / "e.tsv"
    p.write_text("id\tG1\ns1\t1\n", encoding="utf-8")
    with pytest.raises(InputContractError, match="sample_id"):
        read_expression(p)


def test_missing_file_is_reported_by_name(tmp_path):
    with pytest.raises(InputContractError, match="not found"):
        read_expression(tmp_path / "absent.tsv")


def test_clinical_requires_all_fields(small_tables, tmp_path):
    _, clin, _ = small_tables
    write_tsv(clin.drop(columns=["hpvp"]), tmp_path / "c.tsv")
    with pytest.raises(InputContractError, match="hpvp"):
        read_clinical(tmp_path / "c.tsv")


def test_clinical_checks(small_tables):
    _, clin, _ = small_tables
    assert validate(clinical=clin).ok
    bad = clin.copy()
    bad.loc["s1", "male"] = 2.0
    assert any("'male' must be 0, 1 or missing" in e for e in validate(clinical=bad).errors)
    bad = clin.copy()
    bad.loc["s2", "age"] = 130.0
    assert any("age" in e for e in validate(clinical=bad).errors)
    bad = clin.copy()
    bad.loc["s3", "age"] = np.inf
    assert not validate(clinical=bad).ok
    rep = validate(clinical=clin)
    assert rep.info["clinical_missing_counts"] == {"late_stage": 1, "hpvp": 4}
    assert any("hpvp" in w for w in rep.warnings)


def test_outcome_checks(small_tables):
    _, _, outc = small_tables
    assert validate(outcomes=outc, training=True).ok
    bad = outc.copy()
    bad.loc["s1", "time_months"] = 0.0
    assert any("time_months" in e for e in validate(outcomes=bad).errors)
    bad = outc.copy()
    bad.loc["s2", "event"] = 2.0
    assert any("event" in e for e in validate(outcomes=bad).errors)
    bad = outc.copy()
    bad["event"] = 0.0
    assert any("without any event" in e for e in validate(outcomes=bad, training=True).errors)
    bad = outc.copy()
    bad.loc["s2", "source_group"] = "B"
    assert any("more than one source_group" in e for e in validate(outcomes=bad, training=True).errors)


def test_outcomes_need_group_columns_for_training(small_tables, tmp_path):
    _, _, outc = small_tables
    write_tsv(outc[["time_months", "event"]], tmp_path / "o.tsv")
    assert list(read_outcomes(tmp_path / "o.tsv", need_groups=False).columns) == ["time_months", "event"]
    with pytest.raises(InputContractError, match="source_group"):
        read_outcomes(tmp_path / "o.tsv", need_groups=True)


def test_mismatched_ids_are_reported(small_tables):
    expr, clin, outc = small_tables
    rep = validate(expression=expr.iloc[:3], clinical=clin, outcomes=outc)
    assert any("sample_id mismatch" in e for e in rep.errors)
    with pytest.raises(InputContractError, match="sample_id mismatch"):
        align(expr.iloc[:3], clin, outc)


def test_align_follows_the_clinical_order(small_tables):
    expr, clin, outc = small_tables
    e2, c2, o2 = align(expr.iloc[::-1], clin, outc.iloc[[2, 0, 3, 1]])
    assert list(e2.index) == list(c2.index) == list(o2.index) == list(clin.index)


def test_expression_gene_coverage_and_missing_values(small_tables):
    expr, _, _ = small_tables
    assert validate(expression=expr, required_genes=["G1", "G2"]).ok
    assert any("absent" in e for e in validate(expression=expr, required_genes=["G1", "G9"]).errors)
    bad = expr.copy()
    bad.iloc[0, 0] = np.nan
    assert any("missing or non-finite" in e for e in validate(expression=bad).errors)


def test_read_table_and_hash(tmp_path):
    p = tmp_path / "t.tsv"
    p.write_text("sample_id\tx\na\t1\nb\t2\n", encoding="utf-8")
    assert list(read_table(p, "t").index) == ["a", "b"]
    assert len(sha256_file(p)) == 64
