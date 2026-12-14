# Command reference

```
nilou [--version] [--quiet] [--debug] COMMAND [options]
```

`--quiet` suppresses progress messages (written to standard error). `--debug` prints the traceback of unexpected errors.
Every command accepts `--overwrite`; without it an existing output file is never replaced. Exit codes: 0 success, 1 other
error, 2 input-contract error or usage, 3 model-file error, 4 numerical error.

Reports are JSON with sorted keys; tables are tab-separated with `NA` for missing values and numbers written with 12
significant digits (17 for `preprocess`, which must round-trip). Reports record SHA-256 checksums of the input and output
files, the input-contract version and the versions of Python, NumPy, SciPy and pandas. They contain no time stamps and no
absolute paths.

## validate-input

```
nilou validate-input [--expression F] [--clinical F] [--outcomes F] [--model M.npz] [--training] [--report R.json]
```

Checks whichever tables are given against [the input contract](INPUT_CONTRACT.md). `--training` applies the requirements of
training (all three tables, `source_group` and `cohort`). `--model` also checks that the expression table covers the panel
genes of the model. Prints `input contract: OK` or the errors; exit code 2 if any check failed.

## preprocess

```
nilou preprocess --expression F --clinical F [--outcomes F] [--model M.npz] --out DIR
```

Aligns the tables by `sample_id` and writes `expression.tsv`, `clinical.tsv`, (`outcomes.tsv`) and `preprocess_report.json`
into `DIR`. Without `--model`, genes that are not finite in every sample are dropped; with `--model`, the table is restricted
to the panel genes (in the order of the model) and any absent gene is an error. Nothing is imputed.

## train

```
nilou train --expression F --clinical F --outcomes F --out MODEL.npz [model options]
```

Fits the complete procedure on the supplied patients and writes `MODEL.npz` (deterministic bytes, so the same inputs and software
give the same checksum) and `MODEL.card.json` (panel size, counts, software, input checksums; no coefficients). The outcome
table needs `source_group` and `cohort`.

Model options (defaults are the primary configuration, see [MODEL_DEFINITION.md](MODEL_DEFINITION.md)): `--panel-size 3000`,
`--reference-bins 24`, `--references-per-bin 4`, `--alpha 16`, `--ridge 0.025`, `--temperature 0.075`,
`--baseline-penalty 0.035` (ridge of the clinical + biology baseline), `--residual-ridge 0.5`, `--min-unknown-flag 20`.

## predict

```
nilou predict --model MODEL.npz --expression F --clinical F --out PRED.tsv
              [--survival-out SURV.tsv] [--horizons 12,24,36,48,60]
              [--expected-sha256 HEX | --allow-custom-model]
```

Scores new patients. By default the model must have the checksum of the primary NILOU model (`README.md`); a model with another
checksum is refused (exit code 3) unless it is pinned with `--expected-sha256` or accepted with `--allow-custom-model`, so a
model you trained is never reported as the primary model. Outputs:

* `PRED.tsv`: `sample_id`, `risk`, `clinical_and_biology`, `clinical_only` and `S_<h>` for every horizon;
* `PRED.tsv.meta.json`: model checksum, whether it is the primary model, input and output checksums, column descriptions;
* `SURV.tsv` (optional): survival probabilities on the monthly grid from 12 to 60 months.

The input must contain every panel gene without missing values and the nine clinical fields.

## evaluate

```
nilou evaluate --predictions PRED.tsv --outcomes F --out DIR [--score-column risk]
               [--baselines COL1,COL2] [--survival SURV.tsv] [--cohort-column cohort]
               [--strict-time-pairs] [--bootstrap 2000] [--seed 20261213]
```

Computes, for each cohort and for all patients pooled, Harrell's C, Uno's C at 60 months, the time-dependent AUC at 12, 24, 36, 48
and 60 months and (with `--survival`) the integrated Brier score over 12 to 36 months for the primary score. With `--baselines`,
the paired bootstrap difference of Harrell's C and Uno's C between the primary score and each baseline column is computed within
each cohort (percentile interval, centred two-sided P, Holm adjustment across the baselines within each metric). Ties in follow-up
time count as comparable pairs unless `--strict-time-pairs` is given. Pairs defined by delayed entry are not supported.

Files: `metrics.tsv`, `paired_differences.tsv` (when baselines are given) and `evaluation_report.json`.

## benchmark

```
nilou benchmark --expression F --clinical F --outcomes F --out DIR [model options]
                [--bootstrap 2000] [--seed 20261213] [--label TEXT]
```

Holds out each source group in turn, refits every data-dependent step on the remaining groups, and scores the held-out patients
with NILOU, the clinical + biology baseline (full gene universe) and the clinical-only model. Metrics are computed within each
cohort and averaged with equal weight per source group. The paired bootstrap resamples patients within cohorts (the fixed
held-out predictions, with no refitting) and gives the favourable differences of NILOU with percentile intervals and Holm-adjusted
P values within the family of baseline contrasts. The integrated Brier score is reported for NILOU only.

`--label` names the analysis in the report (for example `annotation sensitivity analysis` when the clinical table has been
changed in a documented way). Files: `oof_predictions.tsv` (including `clinical_and_biology_panel`, the baseline of the fitted
model on its reduced panel), `cohort_metrics.tsv`, `study_equal_metrics.tsv`, `paired_contrasts.tsv` and `benchmark_report.json`.

## model-info

```
nilou model-info MODEL.npz
```

Prints a summary without coefficients: format, checksum, whether it is the primary model, counts of genes, input fields,
horizons, and the development sample size recorded in the model.

## synthetic

```
nilou synthetic --out DIR [--genes 520] [--seed 7]
```

Writes `expression.tsv`, `clinical.tsv` and `outcomes.tsv` for 460 simulated patients in five cohorts and four source groups,
with a planted prognostic gene signal. The data are random, bear no relation to any patient and are deterministic for a given
seed and NumPy version.
