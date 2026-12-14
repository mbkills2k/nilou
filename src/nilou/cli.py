"""Command-line interface of NILOU.

  nilou validate-input   check the input tables against the input contract
  nilou preprocess       harmonise the tables (identical sample IDs, complete gene universe) and write them
  nilou train            fit a model on development data
  nilou predict          score new patients with a model (default: the primary NILOU model, verified by SHA-256)
  nilou evaluate         discrimination and calibration metrics; paired bootstrap against baseline scores
  nilou benchmark        leave-one-source-group-out benchmark of the complete procedure
  nilou model-info       non-sensitive summary of a model file
  nilou synthetic        write deterministic synthetic example tables

Exit codes: 0 success, 1 other error, 2 input-contract error or usage, 3 model-file error, 4 numerical error.
Research software: not validated for clinical use. Output files never contain absolute paths or time stamps.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from . import __version__
from .contract import (CONTRACT, Report, align, check_clinical, check_outcomes, read_clinical, read_expression, read_outcomes,
                       read_table, sha256_file, to_numeric, validate)
from .errors import InputContractError, ModelFormatError, NilouError, NumericalError
from .evaluate import paired_differences
from .metrics import evaluate as metrics_evaluate
from .modelio import FROZEN_SHA256, load_model, save_model
from .predict import score
from .synthetic import write_synthetic
from .train import Options, fit, prepare_training

EXIT = {InputContractError: 2, ModelFormatError: 3, NumericalError: 4}
DEFAULT_SEED = 20261213
FLOAT = "%.12g"


# ------------------------------------------------------------------------------------------------------------------ helpers
def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def write_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_clean(obj), indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return sha256_file(p)


def write_table(df, path, float_format=FLOAT):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, sep="\t", float_format=float_format, lineterminator="\n", na_rep="NA", index=not isinstance(df.index, pd.RangeIndex))
    return sha256_file(p)


def _free(path, overwrite):
    p = Path(path)
    if p.exists() and not overwrite:
        raise InputContractError(f"output exists: {p.name} (use --overwrite to replace it)")
    return p


def _software():
    return dict(nilou=__version__, input_contract=CONTRACT, python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, pandas=pd.__version__)


def _log_factory(quiet):
    def log(msg):
        if not quiet:
            print(msg, file=sys.stderr)
    return log


def _hashes(**paths):
    return {k: sha256_file(v) for k, v in paths.items() if v}


# ----------------------------------------------------------------------------------------------------------- validate-input
def cmd_validate(a, log):
    expr = read_expression(a.expression) if a.expression else None
    clin = read_clinical(a.clinical) if a.clinical else None
    outc = read_outcomes(a.outcomes, need_groups=a.training) if a.outcomes else None
    if expr is None and clin is None and outc is None:
        raise InputContractError("give at least one of --expression, --clinical, --outcomes")
    required = load_model(a.model).panel_genes if a.model else None
    rep = validate(expr, clin, outc, required_genes=required, training=a.training)
    if a.training:
        for name, tbl in (("expression", expr), ("clinical", clin), ("outcomes", outc)):
            if tbl is None:
                rep.errors.append(f"training needs the {name} table")
    out = rep.as_dict()
    out["input_sha256"] = _hashes(expression=a.expression, clinical=a.clinical, outcomes=a.outcomes)
    out["software"] = _software()
    if a.report:
        write_json(_free(a.report, a.overwrite), out)
    if rep.ok:
        print("input contract: OK")
    else:
        print("input contract: FAILED")
        for e in rep.errors:
            print(f"  error: {e}")
    for w in rep.warnings:
        print(f"  warning: {w}")
    for k, v in sorted(rep.info.items()):
        print(f"  {k}: {v}")
    return 0 if rep.ok else 2


# -------------------------------------------------------------------------------------------------------------- preprocess
def cmd_preprocess(a, log):
    out = Path(a.out)
    targets = [out / n for n in ("expression.tsv", "clinical.tsv", "outcomes.tsv", "preprocess_report.json")]
    for t in targets:
        _free(t, a.overwrite)
    expr, clin = read_expression(a.expression), read_clinical(a.clinical)
    outc = read_outcomes(a.outcomes, need_groups=False) if a.outcomes else None
    rep = Report()
    check_clinical(clin, rep)
    if outc is not None:
        check_outcomes(outc, rep, need_groups=False)
    if rep.errors:
        raise InputContractError("; ".join(rep.errors))
    expr, clin, outc = align(expr, clin, outc)
    n_in = int(expr.shape[1])
    if a.model:
        genes = load_model(a.model).panel_genes
        absent = [g for g in genes if g not in expr.columns]
        if absent:
            raise InputContractError(f"expression: {len(absent)} model gene(s) absent (e.g. {absent[:8]}); no imputation is performed")
        expr = expr[genes]
        if not np.isfinite(expr.to_numpy()).all():
            raise InputContractError("expression: missing or non-finite values among the model genes; no imputation is performed")
        dropped = 0
    else:
        keep = np.isfinite(expr.to_numpy()).all(axis=0)
        dropped = int((~keep).sum())
        expr = expr.loc[:, keep]
        if expr.shape[1] == 0:
            raise InputContractError("no gene is measured in every sample")
    log(f"{len(clin)} samples, {expr.shape[1]} of {n_in} genes kept")
    h = {"expression": write_table(expr, targets[0], "%.17g"), "clinical": write_table(clin, targets[1], "%.17g")}
    if outc is not None:
        h["outcomes"] = write_table(outc, targets[2], "%.17g")
    report = dict(samples=int(len(clin)), genes_in=n_in, genes_out=int(expr.shape[1]), genes_dropped_incomplete=dropped,
                  restricted_to_model_panel=bool(a.model), clinical_missing_counts=rep.info.get("clinical_missing_counts", {}),
                  events=rep.info.get("n_events"), input_sha256=_hashes(expression=a.expression, clinical=a.clinical, outcomes=a.outcomes),
                  output_sha256=h, warnings=rep.warnings, software=_software())
    write_json(targets[3], report)
    print(f"wrote {sum(1 for k in h)} table(s) and preprocess_report.json to {out.name}/")
    return 0


# -------------------------------------------------------------------------------------------------------------------- train
def _add_train_options(p):
    d = Options()
    g = p.add_argument_group("model options (defaults reproduce the primary configuration)")
    g.add_argument("--panel-size", type=int, default=d.panel_size, help="number of panel genes (default %(default)s)")
    g.add_argument("--reference-bins", type=int, default=d.reference_bins, help="median-rank bins for reference genes (default %(default)s)")
    g.add_argument("--references-per-bin", type=int, default=d.references_per_bin, help="reference genes per bin (default %(default)s)")
    g.add_argument("--alpha", type=float, default=d.alpha, help="saturation of the latent ridge weights (default %(default)s)")
    g.add_argument("--ridge", type=float, default=d.ridge, help="latent ridge level (default %(default)s)")
    g.add_argument("--temperature", type=float, default=d.temperature,
                   help="smoothing of the worst-case aggregation over source groups (default %(default)s)")
    g.add_argument("--baseline-penalty", type=float, default=d.baseline_penalty,
                   help="ridge penalty of the clinical + biology baseline (default %(default)s)")
    g.add_argument("--residual-ridge", type=float, default=d.residual_ridge,
                   help="ridge of the clinical residualisation of the molecular block (default %(default)s)")
    g.add_argument("--min-unknown-flag", type=int, default=d.min_unknown_flag,
                   help="minimum missing and observed counts for an 'unknown' indicator (default %(default)s)")


def _options(a):
    return Options(alpha=a.alpha, ridge=a.ridge, temperature=a.temperature, baseline_penalty=a.baseline_penalty,
                   residual_ridge=a.residual_ridge, panel_size=a.panel_size, reference_bins=a.reference_bins,
                   references_per_bin=a.references_per_bin, min_unknown_flag=a.min_unknown_flag)


def _load_training(a, log):
    expr, clin = read_expression(a.expression), read_clinical(a.clinical)
    outc = read_outcomes(a.outcomes, need_groups=True)
    rep = validate(expr, clin, outc, training=True)
    for w in rep.warnings:
        log(f"warning: {w}")
    if not rep.ok:
        raise InputContractError("; ".join(rep.errors))
    expr, clin, outc = align(expr, clin, outc)
    data = prepare_training(expr, clin, outc, _hashes(expression=a.expression, clinical=a.clinical, outcomes=a.outcomes))
    log(f"{len(data.ids)} patients, {int(data.event.sum())} events, {len(data.genes)} genes, "
        f"{len(np.unique(data.cohort))} cohorts in {len(np.unique(data.group))} source groups")
    return data


def cmd_train(a, log):
    out = _free(a.out, a.overwrite)
    card_path = out.with_suffix(".card.json")
    _free(card_path, a.overwrite)
    data = _load_training(a, log)
    log("fitting ...")
    model = fit(data, _options(a))
    sha = save_model(out, model.arrays, model.meta)
    model = load_model(out)
    write_json(card_path, model.card())
    print(f"model {out.name}  sha256 {sha}")
    print(f"model card {card_path.name}  (panel {len(model.panel_genes)} genes; no coefficients are written to the card)")
    return 0


# ----------------------------------------------------------------------------------------------------------------- predict
def _grid(times):
    return [f"S_{int(t)}" for t in times]


def cmd_predict(a, log):
    out = _free(a.out, a.overwrite)
    surv_out = _free(a.survival_out, a.overwrite) if a.survival_out else None
    meta_path = out.with_name(out.name + ".meta.json")
    _free(meta_path, a.overwrite)
    model = load_model(a.model)
    expected = (a.expected_sha256 or FROZEN_SHA256).lower()
    if model.sha256 != expected and not a.allow_custom_model:
        raise ModelFormatError(f"model checksum {model.sha256[:12]}... differs from the expected {expected[:12]}... "
                               "(the primary NILOU model); use --expected-sha256 to pin another model or "
                               "--allow-custom-model to score with a model you trained")
    primary = model.sha256 == FROZEN_SHA256
    if not primary:
        log("note: this is not the primary NILOU model; results describe the model you supplied")
    expr, clin = read_expression(a.expression), read_clinical(a.clinical)
    pr = score(model, expr, clin)
    times = [float(t) for t in pr.times]
    want = [float(h) for h in a.horizons.split(",")] if a.horizons else [12., 24., 36., 48., 60.]
    miss = [h for h in want if h not in times]
    if miss:
        raise InputContractError(f"horizons {miss} are not stored in the model (available: {int(times[0])}-{int(times[-1])} months)")
    table = pd.DataFrame(dict(risk=pr.risk, clinical_and_biology=pr.clinical_and_biology, clinical_only=pr.clinical_only), index=pr.ids)
    for h in want:
        table[f"S_{int(h)}"] = pr.survival[times.index(h)]
    table.index.name = "sample_id"
    h_out = write_table(table, out)
    h_surv = None
    if surv_out is not None:
        h_surv = write_table(pd.DataFrame(pr.survival.T, index=pr.ids, columns=_grid(times)).rename_axis("sample_id"), surv_out)
    write_json(meta_path, dict(model_sha256=model.sha256, primary_configuration=primary, samples=len(pr.ids),
                               input_sha256=_hashes(expression=a.expression, clinical=a.clinical), output_sha256=h_out,
                               survival_output_sha256=h_surv, horizons_months=want,
                               columns=dict(risk="linear predictor of NILOU (higher = worse prognosis)",
                                            clinical_and_biology="linear predictor without the expression component",
                                            clinical_only="linear predictor of the clinical covariates alone",
                                            S_h="survival probability at h months, valid only for the primary score"),
                               software=_software()))
    print(f"scored {len(pr.ids)} samples -> {out.name}")
    return 0


# --------------------------------------------------------------------------------------------------------------- evaluate
def _read_survival(path):
    s = to_numeric(read_table(path, "survival"), "survival")
    try:
        t = [float(c.split("_", 1)[1]) for c in s.columns]
    except (IndexError, ValueError):
        raise InputContractError("survival: columns must be named S_<months> (for example S_12 ... S_60)") from None
    order = np.argsort(t)
    return s.iloc[:, order], np.array(t)[order]


def cmd_evaluate(a, log):
    out = Path(a.out)
    names = ("metrics.tsv", "paired_differences.tsv", "evaluation_report.json")
    for n in names:
        _free(out / n, a.overwrite)
    pred = read_table(a.predictions, "predictions")
    outc = read_outcomes(a.outcomes, need_groups=False)
    base_cols = [c.strip() for c in a.baselines.split(",") if c.strip()] if a.baselines else []
    cols = [a.score_column] + base_cols
    absent = [c for c in cols if c not in pred.columns]
    if absent:
        raise InputContractError(f"predictions: column(s) {absent} not found (available: {list(pred.columns)[:12]})")
    rep = Report()
    check_outcomes(outc, rep, need_groups=False)
    if rep.errors:
        raise InputContractError("; ".join(rep.errors))
    if set(pred.index) != set(outc.index):
        raise InputContractError(f"sample_id mismatch between predictions and outcomes: {len(set(pred.index) - set(outc.index))} only in "
                                 f"predictions, {len(set(outc.index) - set(pred.index))} only in outcomes")
    ids = list(outc.index)
    num = to_numeric(pred.loc[ids], "predictions", cols)
    if not np.isfinite(num.to_numpy()).all():
        raise InputContractError("predictions: missing or non-finite scores")
    surv, times = (None, None)
    if a.survival:
        s_tbl, times = _read_survival(a.survival)
        if set(s_tbl.index) != set(ids):
            raise InputContractError("survival: sample_id values differ from the outcomes table")
        surv = s_tbl.loc[ids].to_numpy().T
        in_window = int(((times >= 12) & (times <= 36)).sum())
        if in_window < 25:
            log(f"warning: {in_window} horizon(s) in 12-36 months; the integrated Brier score is defined on the monthly grid (25 points)")
    if a.cohort_column in outc.columns:
        coh = outc[a.cohort_column].astype(str).to_numpy()
    elif a.cohort_column in pred.columns:
        coh = pred.loc[ids, a.cohort_column].astype(str).to_numpy()
    else:
        coh = np.array(["all"] * len(ids))
    t, e = outc["time_months"].to_numpy(float), outc["event"].to_numpy(float)
    rows, diffs = [], []
    groups = list(dict.fromkeys(coh))
    if len(groups) > 1:
        groups.append("(pooled)")
    for g in groups:
        m = np.ones(len(ids), bool) if g == "(pooled)" else coh == g
        for j, c in enumerate(cols):
            sv = surv[:, m] if (surv is not None and j == 0) else None
            r = metrics_evaluate(t[m], e[m], num[c].to_numpy()[m], sv, times, same_time_pairs=not a.strict_time_pairs)
            rows.append(dict(cohort=g, score=c, **r))
        if base_cols and g != "(pooled)":
            log(f"paired bootstrap: cohort {g!r} (n={int(m.sum())}, {a.bootstrap} draws)")
            diffs.append(paired_differences(t[m], e[m], {c: num[c].to_numpy()[m] for c in cols}, a.score_column, a.bootstrap, a.seed,
                                            not a.strict_time_pairs, cohort=g))
    mt = pd.DataFrame(rows)
    h = {"metrics": write_table(mt, out / names[0])}
    if diffs:
        h["paired_differences"] = write_table(pd.concat(diffs, ignore_index=True), out / names[1])
    write_json(out / names[2], dict(samples=len(ids), events=int(e.sum()), cohorts=[g for g in groups if g != "(pooled)"],
                                    score_column=a.score_column, baseline_columns=base_cols, bootstrap_draws=a.bootstrap if base_cols else 0,
                                    seed=a.seed, same_time_pairs=not a.strict_time_pairs, input_sha256=_hashes(predictions=a.predictions,
                                    outcomes=a.outcomes, survival=a.survival), output_sha256=h, software=_software()))
    show = mt[mt.cohort.eq(groups[-1])][["score", "n", "events", "harrell_c", "uno_c", "ibs_12_36m"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return 0


# --------------------------------------------------------------------------------------------------------------- benchmark
def cmd_benchmark(a, log):
    from .benchmark import bootstrap_study_equal, cohort_metrics, out_of_fold, study_equal
    from .stats import contrasts

    out = Path(a.out)
    names = ("oof_predictions.tsv", "cohort_metrics.tsv", "study_equal_metrics.tsv", "paired_contrasts.tsv", "benchmark_report.json")
    for n in names:
        _free(out / n, a.overwrite)
    data = _load_training(a, log)
    opts = _options(a)
    pred, surv, times = out_of_fold(data, opts, log=log)
    cm = cohort_metrics(data, pred, surv, times)
    se = study_equal(cm)
    log(f"bootstrap: {a.bootstrap} paired draws within cohorts (seed {a.seed})")
    S, labels = bootstrap_study_equal(data, pred, surv, times, B=a.bootstrap, seed=a.seed)
    models = ["nilou", "clinical_and_biology", "clinical_only"]
    ct = contrasts(S, labels, models, "nilou", families={m: "baselines" for m in models[1:]})
    h = {"oof_predictions": write_table(pred, out / names[0]), "cohort_metrics": write_table(cm, out / names[1]),
         "study_equal_metrics": write_table(se.reset_index(), out / names[2]), "paired_contrasts": write_table(ct, out / names[3])}
    write_json(out / names[4], dict(label=a.label, patients=len(data.ids), events=int(data.event.sum()), cohorts=len(np.unique(data.cohort)),
                                    source_groups=len(np.unique(data.group)), options=vars(opts) | {"horizons": "12..60 months"},
                                    bootstrap_draws=a.bootstrap, seed=a.seed, input_sha256=data.source_hashes, output_sha256=h,
                                    notes="Held-out predictions come from refitting the complete procedure with each source group left out; the "
                                          "bootstrap resamples patients within cohorts and does not refit. IBS is reported for NILOU only.",
                                    software=_software()))
    print(se.to_string(float_format=lambda v: f"{v:.4f}"))
    if len(ct):
        print(ct[["comparator", "metric", "favourable_difference", "ci_low", "ci_high", "p_holm"]].to_string(
            index=False, float_format=lambda v: f"{v:.4f}"))
    return 0


# ------------------------------------------------------------------------------------------------- model-info and synthetic
def cmd_model_info(a, log):
    m = load_model(a.model)
    card = m.card()
    card["frozen_sha256_expected"] = FROZEN_SHA256
    print(json.dumps(_clean(card), indent=2, sort_keys=True))
    return 0


def cmd_synthetic(a, log):
    out = Path(a.out)
    for n in ("expression.tsv", "clinical.tsv", "outcomes.tsv"):
        _free(out / n, a.overwrite)
    paths = write_synthetic(out, genes=a.genes, seed=a.seed)
    for k, p in paths.items():
        print(f"{p.name}  sha256 {sha256_file(p)}")
    return 0


# ------------------------------------------------------------------------------------------------------------------ parser
def build_parser():
    p = argparse.ArgumentParser(prog="nilou", description="NILOU: Network-Informed Learning and Optimisation Under Uncertainty. "
                                "Research software for head and neck squamous cell carcinoma survival models; not validated for clinical use.")
    p.add_argument("--version", action="version", version=f"nilou {__version__}")
    p.add_argument("--quiet", action="store_true", help="suppress progress messages")
    p.add_argument("--debug", action="store_true", help="show the traceback of unexpected errors")
    sub = p.add_subparsers(dest="command", required=True, metavar="command")

    def add(name, fn, help_):
        s = sub.add_parser(name, help=help_, description=help_)
        s.set_defaults(func=fn)
        s.add_argument("--overwrite", action="store_true", help="replace existing output files")
        return s

    s = add("validate-input", cmd_validate, "Check input tables against the input contract (no file is modified).")
    s.add_argument("--expression"), s.add_argument("--clinical"), s.add_argument("--outcomes")
    s.add_argument("--model", help="also check that the expression table covers the panel genes of this model")
    s.add_argument("--training", action="store_true", help="apply the requirements of training (outcomes with source_group and cohort)")
    s.add_argument("--report", help="write the validation report as JSON")

    s = add("preprocess", cmd_preprocess, "Harmonise tables: identical sample IDs in clinical order, complete gene universe.")
    s.add_argument("--expression", required=True), s.add_argument("--clinical", required=True), s.add_argument("--outcomes")
    s.add_argument("--model", help="restrict the expression table to the panel genes of this model (prediction) instead of "
                                   "dropping genes that are missing in any sample (training)")
    s.add_argument("--out", required=True, help="output directory")

    s = add("train", cmd_train, "Fit a model on development data (expression, clinical and outcomes tables).")
    s.add_argument("--expression", required=True), s.add_argument("--clinical", required=True), s.add_argument("--outcomes", required=True)
    s.add_argument("--out", required=True, help="model file to write (.npz); a .card.json summary is written beside it")
    _add_train_options(s)

    s = add("predict", cmd_predict, "Score new patients (expression of the panel genes and the nine clinical fields).")
    s.add_argument("--model", required=True, help="model file; the primary NILOU model is identified by its SHA-256")
    s.add_argument("--expression", required=True), s.add_argument("--clinical", required=True)
    s.add_argument("--out", required=True, help="predictions table (.tsv); a .meta.json sidecar is written beside it")
    s.add_argument("--survival-out", help="also write survival probabilities on the monthly grid 12-60")
    s.add_argument("--horizons", help="comma-separated horizons in months for the summary columns (default 12,24,36,48,60)")
    s.add_argument("--expected-sha256", help="SHA-256 the model file must have (default: the primary NILOU model)")
    s.add_argument("--allow-custom-model", action="store_true", help="accept a model with any checksum (for example one you trained)")

    s = add("evaluate", cmd_evaluate, "Metrics for predictions; paired bootstrap of C-index differences against baseline scores.")
    s.add_argument("--predictions", required=True), s.add_argument("--outcomes", required=True)
    s.add_argument("--score-column", default="risk"), s.add_argument("--baselines", help="comma-separated baseline score columns")
    s.add_argument("--survival", help="survival table from `predict --survival-out` (enables the integrated Brier score)")
    s.add_argument("--cohort-column", default="cohort"), s.add_argument("--strict-time-pairs", action="store_true",
                                                                         help="exclude pairs with equal times (default: an event counts against a censoring at the same time)")
    s.add_argument("--bootstrap", type=int, default=2000), s.add_argument("--seed", type=int, default=DEFAULT_SEED)
    s.add_argument("--out", required=True, help="output directory")

    s = add("benchmark", cmd_benchmark, "Leave-one-source-group-out benchmark of the complete training procedure.")
    s.add_argument("--expression", required=True), s.add_argument("--clinical", required=True), s.add_argument("--outcomes", required=True)
    s.add_argument("--out", required=True, help="output directory"), s.add_argument("--label", default="primary analysis",
                                                                                       help="free-text label stored in the report")
    s.add_argument("--bootstrap", type=int, default=2000), s.add_argument("--seed", type=int, default=DEFAULT_SEED)
    _add_train_options(s)

    s = add("model-info", cmd_model_info, "Print the non-sensitive summary of a model file (no coefficients).")
    s.add_argument("model")

    s = add("synthetic", cmd_synthetic, "Write deterministic synthetic example tables (no real data).")
    s.add_argument("--out", required=True), s.add_argument("--genes", type=int, default=520), s.add_argument("--seed", type=int, default=7)
    return p


def main(argv=None) -> int:
    parser = build_parser()
    try:
        a = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    log = _log_factory(a.quiet)
    try:
        return int(a.func(a, log))
    except NilouError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT.get(type(exc), 1)
    except Exception as exc:                                     # noqa: BLE001 - last-resort handler of the command line
        if a.debug:
            raise
        print(f"unexpected error ({type(exc).__name__}): {exc}\n(re-run with --debug for the traceback)", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
