# Reproducibility

## Determinism

* Output files contain no time stamps and no absolute paths. Reports record the checksums of the input and output files, the
  input-contract version and the versions of Python, NumPy, SciPy and pandas.
* Random numbers are used in two places only: the bootstrap (default seed 20261213, set with `--seed`) and the synthetic data
  generator (default seed 7). Model fitting has no random component.
* `nilou train` writes the model archive with sorted entries, fixed time stamps and fixed compression, so the same inputs and
  software versions give the same bytes.
* Repeated runs with the same software versions on the same platform give identical files. Across platforms or
  linear-algebra libraries, values can differ in the last digits (about 1e-12 in the checks below), so compare values with a
  tolerance when comparing machines.

## Environment

The versions in which the tests passed are pinned in `requirements-lock.txt` (runtime) and `requirements-test-lock.txt`
(runtime and pytest). They come from a fresh virtual environment (Python 3.12.10) into which the package was installed as a
regular, non-editable install. The package requires Python 3.10 or later and `numpy>=1.26`, `scipy>=1.11` and `pandas>=2.1`.
The tests and the synthetic run used these pinned versions. The development-resource checks below were run in two software
environments (NumPy 2.5.4 with pandas 2.3.3, and the pinned NumPy 2.5.5 with pandas 3.1.2) and the largest difference over the
two is reported.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-test-lock.txt
.venv\Scripts\python -m pip install .
.venv\Scripts\python -m pytest
```

## Tests

`pytest` runs 94 tests in eight modules. In the clean environment 93 passed and 1 was skipped; the skipped test is the optional
cross-check of the concordance functions against `lifelines`. With `lifelines` 0.30.3 installed (`pip install ".[crosscheck]"`)
all 94 passed, both with the pinned pandas 3.1.2 and with pandas 2.3.3. `lifelines` 0.30.3 declares pandas below 3, so `pip`
changes the pandas version when it installs the extra.

| Module | What it checks |
| --- | --- |
| `test_contract.py` | Reading and validation of the three tables: delimiters, compression, missing-value tokens, duplicated or empty identifiers, non-numeric values, coding of binary fields, mismatched identifiers |
| `test_rankops_and_programmes.py` | Within-sample and relative ranks (invariance to monotone transformations, ties, a loop-based reference), programme lists |
| `test_scoring.py` | The scoring function against an independent loop-based implementation written from the equations (agreement within 5e-6; the measured differences were below 1e-6), unknown-value handling, absent or missing panel genes |
| `test_modelio.py` | Deterministic archive, round trip, rejection of damaged or inconsistent files, legacy-format loading, checksum guard |
| `test_metrics_and_stats.py` | Harrell and Uno concordance, time-dependent AUC, Brier score and integrated Brier score against naive double-loop implementations and `lifelines`; bootstrap, aggregation and Holm adjustment |
| `test_train_and_benchmark.py` | Training on synthetic data recovers the planted signal out of fold; no use of the held-out group; reproducibility of the bootstrap; rejection of unusable training tables |
| `test_synthetic.py` | The synthetic generator is deterministic and respects its design |
| `test_cli.py` | Every command end to end, exit codes, overwrite protection, the checksum guard of `predict`, identical outputs on repeated runs |

## Deterministic synthetic run

```powershell
python examples/run_synthetic_example.py
```

runs `synthetic`, `validate-input`, `preprocess`, `train`, `model-info`, `predict`, `evaluate` and `benchmark` twice in separate
directories and stops if any file differs between the two runs. In the clean environment both runs produced identical files
(21 files). The checksums of those files are in `reproducibility/manifest.json`; they depend on the versions of NumPy,
SciPy and pandas listed there.

## Checks against the development resource

The following checks were run by the authors on the 1,137 development patients (468 deaths). They need the development tables,
which are not distributed, so they cannot be repeated from this package alone. No coefficient or patient-level value is
reproduced here.

| Check | Largest absolute difference |
| --- | --- |
| p-EMT score and fibroblast proxy recomputed by the package against those used in the manuscript | 5e-16 and 0 |
| Gene lists (panel, reference genes, programme genes, molecular genes) of a model trained by `nilou train` against those of the primary model | identical |
| Numerical arrays of that model against the primary model (gene weights, design coefficients, baseline hazard) | 3e-10 |
| Affine calibration constants and score intercept | 1e-10 |
| Out-of-fold NILOU linear predictor and survival probabilities (five held-out source groups) against the development predictions of the manuscript | 2e-10 and 8e-11 |
| Out-of-fold clinical + biology baseline and clinical-only scores against the same predictions | 2e-12 and 0 |
| Per-cohort Harrell's C, Uno's C, integrated Brier score and AUC at five horizons from the development predictions against the manuscript table (six cohorts) | 6e-16 |
| Study-equal integrated Brier score and Uno's C of NILOU from the package's own out-of-fold run against the recorded values (0.18595821 and 0.65120522) | 6e-13 and 1e-16 |

A model trained from the development tables therefore reproduces the primary model to numerical precision, and the held-out
predictions and development metrics of the manuscript, including those for patients with unknown stage or HPV status. The
file is not byte-identical to the primary model file, whose checksum is given in `README.md`.

## Repeating the benchmark on your own data

Assemble the three tables ([INPUT_CONTRACT.md](INPUT_CONTRACT.md)) and run

```powershell
nilou benchmark --expression expression.tsv --clinical clinical.tsv --outcomes outcomes.tsv --out benchmark_out
```

`study_equal_metrics.tsv` gives the metrics with equal weight per source group; `paired_contrasts.tsv` gives the favourable
differences of NILOU with percentile intervals and Holm-adjusted P values. For the development resource of the manuscript the
integrated Brier score of NILOU is 0.186 and Uno's C 0.651.

### Annotation sensitivity analysis

The manuscript repeats the development benchmark after correcting 82 of the 1,137 records against their sources
(Supplementary Table S20), with every model refitted on the corrected records (Supplementary Table S21). To repeat it with this
tool, apply the changes described in Supplementary Table S20 to the clinical and outcome tables, run `nilou benchmark` with
`--label "annotation sensitivity analysis"` and a separate output directory, and compare the result with Supplementary Table S21.
The primary analysis keeps the original records. Table S21 was produced by the authors' own refits and has not been re-derived
with this tool.

## Files of this package

`reproducibility/manifest.json` lists the package version, the input-contract and model-format versions, the checksum of the
primary model file, the seeds, the pinned environment, the test results, the checksums of the synthetic run and the checksums
of every file of the package.
