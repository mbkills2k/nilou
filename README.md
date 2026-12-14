# NILOU

Network-Informed Learning and Optimisation Under Uncertainty (NILOU) is a cross-cohort survival model for head and neck
squamous cell carcinoma (HNSCC). This package contains the command-line tool `nilou` and the Python library behind it. It
accompanies the manuscript on cross-cohort survival models in HNSCC by Mohit Batra and Rui Vitorino (University of Aveiro,
iBiMED).

**Research software. It has not been validated for clinical use** and must not inform treatment decisions
([docs/LIMITS.md](docs/LIMITS.md)).

## What the package does

| Command | Purpose |
| --- | --- |
| `nilou validate-input` | Check expression, clinical and outcome tables against the input contract. No file is modified. |
| `nilou preprocess` | Align the tables by `sample_id`, keep genes measured in every sample (or the panel genes of a model) and write the aligned tables. |
| `nilou train` | Fit NILOU on development data with source groups and cohorts. Writes a model file and a summary card without coefficients. |
| `nilou predict` | Score new patients with a model. The primary NILOU model is recognised by its SHA-256 checksum. |
| `nilou evaluate` | Harrell and Uno concordance, time-dependent AUC and integrated Brier score, with paired bootstrap differences against baseline scores. |
| `nilou benchmark` | Leave-one-source-group-out evaluation of the complete procedure against the clinical baselines, with Holm-adjusted paired contrasts. |
| `nilou model-info` | Non-sensitive summary of a model file. |
| `nilou synthetic` | Deterministic synthetic example tables for trying the tool. |

`python -m nilou` runs the same interface. Exit codes: 0 success, 1 other error, 2 input-contract error or usage, 3 model-file
error, 4 numerical error. Output files contain neither time stamps nor absolute paths, so repeated runs on the same inputs with
the same software versions give identical files.

## What is and is not in this package

* Included: source code, tests, documentation, a synthetic-data generator and the reproducibility manifest.
* Not included: patient-level expression, clinical or outcome data, and the model file of the primary NILOU configuration.
  The checksum of that file is recorded so that a copy obtained later can be verified:
  `375de0fcb57b7982d7990e81997f46db727292b3c2ca4e6e658431982f45965b`.
  `nilou predict` refuses a model with a different checksum unless `--allow-custom-model` or `--expected-sha256` is given, so
  that scores from a model you trained yourself are never presented as the primary NILOU model.
* `nilou train` run on the six development cohorts reproduces the arrays of that model to numerical precision (largest absolute
  difference 3e-10 in the authors' check), but the file it writes is a different file with a different checksum, so it must be
  used with `--allow-custom-model` ([docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)). The cohorts are public; where to
  obtain them is listed in [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md).

## Installation

Python 3.10 or later is required. From the directory that contains `pyproject.toml`:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install .
.venv\Scripts\nilou --version
```

On Linux or macOS use `.venv/bin/python` and `.venv/bin/nilou`. The tested dependency versions are pinned in
`requirements-lock.txt`; `pip install -r requirements-lock.txt` reproduces them. For the tests use `pip install ".[test]"`
and run `pytest`.

## Quick start on synthetic data

The synthetic tables have 460 patients, 520 genes, five cohorts in four source groups and no relation to any real patient.
Because they have only 520 genes, the panel is reduced to 300 genes (the primary model uses 3,000).

```powershell
nilou synthetic --out example_data
nilou validate-input --expression example_data/expression.tsv --clinical example_data/clinical.tsv --outcomes example_data/outcomes.tsv --training
nilou train --expression example_data/expression.tsv --clinical example_data/clinical.tsv --outcomes example_data/outcomes.tsv --panel-size 300 --out example_model/model.npz
nilou predict --model example_model/model.npz --allow-custom-model --expression example_data/expression.tsv --clinical example_data/clinical.tsv --out example_out/predictions.tsv --survival-out example_out/survival.tsv
nilou evaluate --predictions example_out/predictions.tsv --outcomes example_data/outcomes.tsv --baselines clinical_and_biology,clinical_only --survival example_out/survival.tsv --out example_out/evaluation
nilou benchmark --expression example_data/expression.tsv --clinical example_data/clinical.tsv --outcomes example_data/outcomes.tsv --panel-size 300 --bootstrap 200 --out example_out/benchmark
```

The predictions of the fifth command are in-sample, so their metrics only demonstrate the file formats. The estimate of
out-of-sample performance is the output of `nilou benchmark`, in which every data-dependent step is refitted without the
held-out source group. `examples/run_synthetic_example.py` runs the sequence above, checks the outputs and compares them with
the repeat of the same run.

## Input tables

All tables are delimited text (`.tsv` tab, `.csv` comma, optionally gzip-compressed) with a first column named `sample_id`.

| Table | Columns |
| --- | --- |
| expression | one column per gene symbol; any monotone scale (counts, TPM, log values, ranks) because only within-sample ranks are used |
| clinical | `age`, `male`, `late_stage`, `hpvp`, `site_oral`, `site_oropharynx`, `site_larynx`, `site_hypopharynx`, `site_blank`; unknown values empty or `NA` |
| outcomes | `time_months`, `event` (1 = death), and for training `source_group` and `cohort` |

Details, accepted missing-value tokens and the checks that `validate-input` performs are in
[docs/INPUT_CONTRACT.md](docs/INPUT_CONTRACT.md). No feature is imputed when scoring: a missing expression value among the
panel genes is an error.

## Documentation

* [docs/COMMAND_REFERENCE.md](docs/COMMAND_REFERENCE.md): every command, option and output file.
* [docs/INPUT_CONTRACT.md](docs/INPUT_CONTRACT.md): input tables and validation.
* [docs/MODEL_DEFINITION.md](docs/MODEL_DEFINITION.md): what the model computes, programme gene lists and their sources, settings.
* [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md): determinism, seeds, version pins, tests, parity checks and how to repeat them.
* [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md): sources, access routes and terms of the public cohorts; consent and licence notes.
* [docs/LIMITS.md](docs/LIMITS.md): documented limits of the software and of the evidence.

## Citation and licence

See `CITATION.cff`. No repository address or DOI exists yet. No licence has been granted: it will be set by the authors and
the University of Aveiro when the code is released, and the files stay unlicensed until then.
