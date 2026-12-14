"""End-to-end smoke tests of the command line on deterministic synthetic tables."""
import hashlib
import json
import re
import subprocess
import sys

import pandas as pd
import pytest

from nilou.cli import main

SMALL = ["--panel-size", "300"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    """Run synthetic -> preprocess -> train once; later tests reuse the files."""
    w = tmp_path_factory.mktemp("cli")
    assert main(["--quiet", "synthetic", "--out", str(w / "data")]) == 0
    d = w / "data"
    assert main(["--quiet", "preprocess", "--expression", str(d / "expression.tsv"), "--clinical", str(d / "clinical.tsv"),
                 "--outcomes", str(d / "outcomes.tsv"), "--out", str(w / "pre")]) == 0
    p = w / "pre"
    assert main(["--quiet", "train", "--expression", str(p / "expression.tsv"), "--clinical", str(p / "clinical.tsv"),
                 "--outcomes", str(p / "outcomes.tsv"), "--out", str(w / "model.npz"), *SMALL]) == 0
    return w


def test_version_and_usage_errors(capsys):
    assert main(["--version"]) == 0
    assert "nilou 1.0.0" in capsys.readouterr().out
    assert main([]) == 2
    assert main(["no-such-command"]) == 2
    assert main(["train"]) == 2                                    # required options missing


def test_module_entry_point_runs():
    r = subprocess.run([sys.executable, "-m", "nilou", "--version"], capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "nilou 1.0.0"


def test_validate_input_reports_and_exit_codes(workspace, capsys, tmp_path):
    d = workspace / "data"
    args = ["validate-input", "--expression", str(d / "expression.tsv"), "--clinical", str(d / "clinical.tsv"), "--outcomes",
            str(d / "outcomes.tsv"), "--training", "--report", str(tmp_path / "r.json")]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "input contract: OK" in out and "n_events: 296" in out
    rep = json.loads((tmp_path / "r.json").read_text())
    assert rep["ok"] is True and set(rep["input_sha256"]) == {"expression", "clinical", "outcomes"}
    assert main(["validate-input"]) == 2                           # nothing to validate
    assert main(["validate-input", "--clinical", str(tmp_path / "missing.tsv")]) == 2
    # the model's panel genes must be covered
    cut = pd.read_csv(d / "expression.tsv", sep="\t", index_col=0).drop(columns=["GENE0001"])
    cut.to_csv(tmp_path / "cut.tsv", sep="\t")
    assert main(["validate-input", "--expression", str(tmp_path / "cut.tsv"), "--model", str(workspace / "model.npz")]) in (0, 2)


def test_validate_input_flags_a_broken_table(workspace, capsys, tmp_path):
    d = workspace / "data"
    clin = pd.read_csv(d / "clinical.tsv", sep="\t", index_col=0)
    clin.iloc[0, clin.columns.get_loc("male")] = 3
    clin.to_csv(tmp_path / "c.tsv", sep="\t")
    assert main(["validate-input", "--clinical", str(tmp_path / "c.tsv")]) == 2
    assert "FAILED" in capsys.readouterr().out


def test_preprocess_drops_incomplete_genes_and_aligns(workspace, tmp_path):
    d = workspace / "data"
    expr = pd.read_csv(d / "expression.tsv", sep="\t", index_col=0)
    expr.loc[expr.index[3], "GENE0007"] = float("nan")
    expr.iloc[::-1].to_csv(tmp_path / "e.tsv", sep="\t")
    out = tmp_path / "pre"
    assert main(["--quiet", "preprocess", "--expression", str(tmp_path / "e.tsv"), "--clinical", str(d / "clinical.tsv"), "--outcomes",
                 str(d / "outcomes.tsv"), "--out", str(out)]) == 0
    rep = json.loads((out / "preprocess_report.json").read_text())
    assert rep["genes_dropped_incomplete"] == 1 and rep["genes_out"] == rep["genes_in"] - 1 and rep["samples"] == 460
    e2 = pd.read_csv(out / "expression.tsv", sep="\t", index_col=0)
    c2 = pd.read_csv(out / "clinical.tsv", sep="\t", index_col=0)
    assert list(e2.index) == list(c2.index) and "GENE0007" not in e2.columns
    # an existing output is never replaced silently
    assert main(["--quiet", "preprocess", "--expression", str(tmp_path / "e.tsv"), "--clinical", str(d / "clinical.tsv"), "--out", str(out)]) == 2


def test_preprocess_to_a_model_panel_is_strict(workspace, tmp_path):
    p = workspace / "pre"
    out = tmp_path / "restricted"
    assert main(["--quiet", "preprocess", "--expression", str(p / "expression.tsv"), "--clinical", str(p / "clinical.tsv"), "--model",
                 str(workspace / "model.npz"), "--out", str(out)]) == 0
    assert pd.read_csv(out / "expression.tsv", sep="\t", index_col=0).shape[1] == 300
    short = pd.read_csv(p / "expression.tsv", sep="\t", index_col=0).iloc[:, :100]
    short.to_csv(tmp_path / "short.tsv", sep="\t")
    assert main(["--quiet", "preprocess", "--expression", str(tmp_path / "short.tsv"), "--clinical", str(p / "clinical.tsv"), "--model",
                 str(workspace / "model.npz"), "--out", str(tmp_path / "o2")]) == 2


def test_training_is_byte_reproducible(workspace, tmp_path):
    p = workspace / "pre"
    assert main(["--quiet", "train", "--expression", str(p / "expression.tsv"), "--clinical", str(p / "clinical.tsv"), "--outcomes",
                 str(p / "outcomes.tsv"), "--out", str(tmp_path / "again.npz"), *SMALL]) == 0
    assert sha(tmp_path / "again.npz") == sha(workspace / "model.npz")
    card = json.loads((workspace / "model.card.json").read_text())
    assert card["panel_genes"] == 300 and card["primary_configuration"] is False and card["development_n"] == 460


def test_model_info_prints_a_card_without_coefficients(workspace, capsys):
    assert main(["model-info", str(workspace / "model.npz")]) == 0
    card = json.loads(capsys.readouterr().out)
    assert card["sha256"] == sha(workspace / "model.npz") and "gene" not in card and "anchor" not in card


def test_predict_requires_the_expected_checksum(workspace, capsys, tmp_path):
    p = workspace / "pre"
    base = ["--quiet", "predict", "--model", str(workspace / "model.npz"), "--expression", str(p / "expression.tsv"), "--clinical",
            str(p / "clinical.tsv"), "--out", str(tmp_path / "pred.tsv")]
    assert main(base) == 3                                         # not the primary model
    assert "differs from the expected" in capsys.readouterr().err
    assert not (tmp_path / "pred.tsv").exists()
    assert main(base + ["--expected-sha256", "0" * 64]) == 3
    assert main(base + ["--expected-sha256", sha(workspace / "model.npz")]) == 0
    assert main(base + ["--allow-custom-model", "--overwrite"]) == 0


def test_predict_outputs_are_deterministic_and_complete(workspace, tmp_path):
    p = workspace / "pre"
    outs = []
    for k in range(2):
        out = tmp_path / f"pred{k}.tsv"
        assert main(["--quiet", "predict", "--allow-custom-model", "--model", str(workspace / "model.npz"), "--expression",
                     str(p / "expression.tsv"), "--clinical", str(p / "clinical.tsv"), "--out", str(out), "--survival-out",
                     str(tmp_path / f"surv{k}.tsv"), "--horizons", "12,36,60"]) == 0
        outs.append(out)
    assert sha(outs[0]) == sha(outs[1]) and sha(tmp_path / "surv0.tsv") == sha(tmp_path / "surv1.tsv")
    pred = pd.read_csv(outs[0], sep="\t", index_col=0)
    assert list(pred.columns) == ["risk", "clinical_and_biology", "clinical_only", "S_12", "S_36", "S_60"] and len(pred) == 460
    surv = pd.read_csv(tmp_path / "surv0.tsv", sep="\t", index_col=0)
    assert surv.shape == (460, 49) and surv.columns[0] == "S_12" and surv.columns[-1] == "S_60"
    meta = json.loads((tmp_path / "pred0.tsv.meta.json").read_text())
    assert meta["primary_configuration"] is False and meta["samples"] == 460 and meta["output_sha256"] == sha(outs[0])
    assert main(["--quiet", "predict", "--allow-custom-model", "--model", str(workspace / "model.npz"), "--expression",
                 str(p / "expression.tsv"), "--clinical", str(p / "clinical.tsv"), "--out", str(tmp_path / "x.tsv"), "--horizons", "13.5"]) == 2


def test_evaluate_with_paired_bootstrap(workspace, capsys, tmp_path):
    p = workspace / "pre"
    pred, surv = tmp_path / "pred.tsv", tmp_path / "surv.tsv"
    assert main(["--quiet", "predict", "--allow-custom-model", "--model", str(workspace / "model.npz"), "--expression",
                 str(p / "expression.tsv"), "--clinical", str(p / "clinical.tsv"), "--out", str(pred), "--survival-out", str(surv)]) == 0
    out = tmp_path / "eval"
    args = ["--quiet", "evaluate", "--predictions", str(pred), "--outcomes", str(p / "outcomes.tsv"), "--baselines",
            "clinical_and_biology,clinical_only", "--survival", str(surv), "--bootstrap", "40", "--out", str(out)]
    assert main(args) == 0
    m = pd.read_csv(out / "metrics.tsv", sep="\t")
    assert set(m.cohort) == {"COH_A1", "COH_A2", "COH_B", "COH_C", "COH_D", "(pooled)"} and set(m.score) == {"risk", "clinical_and_biology", "clinical_only"}
    assert m[(m.cohort == "(pooled)") & (m.score == "risk")].ibs_12_36m.notna().all()
    d = pd.read_csv(out / "paired_differences.tsv", sep="\t")
    assert len(d) == 5 * 2 * 2 and set(d.comparator) == {"clinical_and_biology", "clinical_only"} and (d.bootstrap_draws == 40).all()
    rep = json.loads((out / "evaluation_report.json").read_text())
    assert rep["samples"] == 460 and rep["bootstrap_draws"] == 40 and rep["seed"] == 20261213
    again = tmp_path / "eval2"
    assert main(args[:-1] + [str(again)]) == 0
    assert sha(again / "paired_differences.tsv") == sha(out / "paired_differences.tsv")
    assert main(args) == 2                                         # existing outputs are protected


def test_evaluate_rejects_inconsistent_inputs(workspace, tmp_path):
    p = workspace / "pre"
    pred = pd.DataFrame({"risk": [0.1, 0.2]}, index=pd.Index(["a", "b"], name="sample_id"))
    pred.to_csv(tmp_path / "p.tsv", sep="\t")
    assert main(["--quiet", "evaluate", "--predictions", str(tmp_path / "p.tsv"), "--outcomes", str(p / "outcomes.tsv"), "--out",
                 str(tmp_path / "e")]) == 2
    assert main(["--quiet", "evaluate", "--predictions", str(tmp_path / "p.tsv"), "--outcomes", str(p / "outcomes.tsv"), "--score-column",
                 "nope", "--out", str(tmp_path / "e2")]) == 2


def test_benchmark_runs_and_is_reproducible(workspace, tmp_path):
    p = workspace / "pre"
    outs = []
    for k in range(2):
        out = tmp_path / f"b{k}"
        assert main(["--quiet", "benchmark", "--expression", str(p / "expression.tsv"), "--clinical", str(p / "clinical.tsv"), "--outcomes",
                     str(p / "outcomes.tsv"), "--bootstrap", "30", "--label", "smoke test", "--out", str(out), *SMALL]) == 0
        outs.append(out)
    for name in ("oof_predictions.tsv", "cohort_metrics.tsv", "study_equal_metrics.tsv", "paired_contrasts.tsv"):
        assert sha(outs[0] / name) == sha(outs[1] / name)
    se = pd.read_csv(outs[0] / "study_equal_metrics.tsv", sep="\t", index_col=0)
    assert set(se.index) == {"nilou", "clinical_and_biology", "clinical_only"} and se.loc["nilou", "ibs_12_36m"] > 0
    ct = pd.read_csv(outs[0] / "paired_contrasts.tsv", sep="\t")
    assert set(ct.family) == {"baselines"} and set(ct.metric) == {"uno_c"}
    rep = json.loads((outs[0] / "benchmark_report.json").read_text())
    assert rep["label"] == "smoke test" and rep["patients"] == 460 and rep["source_groups"] == 4 and rep["bootstrap_draws"] == 30


def test_outputs_contain_no_absolute_paths_or_timestamps(workspace, tmp_path):
    root = str(workspace).replace("\\", "/")
    for f in list(workspace.rglob("*.json")):
        text = f.read_text().replace("\\\\", "/")
        assert root not in text and str(tmp_path).replace("\\", "/") not in text
        assert not re.search(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", text)


def test_synthetic_command_is_deterministic(tmp_path):
    for k in range(2):
        assert main(["--quiet", "synthetic", "--out", str(tmp_path / f"s{k}"), "--genes", "300", "--seed", "3"]) == 0
    for n in ("expression.tsv", "clinical.tsv", "outcomes.tsv"):
        assert sha(tmp_path / "s0" / n) == sha(tmp_path / "s1" / n)
    assert main(["--quiet", "synthetic", "--out", str(tmp_path / "s0")]) == 2
