# Input contract (`nilou-input/1`)

The tools read three tables. The contract version is written into every report as `input_contract`.

## Files

Delimited text: `.tsv` or `.txt` (tab), `.csv` (comma), each optionally gzip-compressed (`.tsv.gz`, `.csv.gz`). The first
column is named `sample_id`. UTF-8, with or without a byte-order mark. Column names must be unique. Identifiers must be
non-empty and unique within a table, and the three tables must contain exactly the same identifiers (the order may differ).
Empty cells and the tokens `NA`, `NaN`, `nan`, `N/A`, `n/a`, `NULL`, `null` and `.` are read as missing.

## Expression table

One row per sample, one column per gene symbol (HGNC symbols as used by the model), numeric values.

* Any monotone scale is accepted: counts, TPM, FPKM, log-transformed values, microarray intensities or ranks. The model uses
  only the within-sample ranks of genes, so a monotone change of scale within a sample does not change the score.
* Tied values receive mid-ranks.
* For scoring, every panel gene of the model must be present and finite in every sample. Nothing is imputed at prediction time;
  a missing panel gene or value is an input-contract error (exit code 2). `nilou preprocess --model MODEL.npz` restricts the
  table to the panel genes and stops with a list if any is absent.
* For training, the gene universe is the set of columns. `nilou preprocess` drops genes that are not measured in every
  sample. `train` and `benchmark` warn when fewer than 300 genes remain, because reference-gene selection may fail.

## Clinical table

| Column | Coding |
| --- | --- |
| `age` | years at diagnosis, 0 to 120 |
| `male` | 1 male, 0 female |
| `late_stage` | 1 stage III or IV, 0 stage I or II |
| `hpvp` | 1 HPV-positive, 0 HPV-negative |
| `site_oral`, `site_oropharynx`, `site_larynx`, `site_hypopharynx` | 1 if the primary tumour is at that site |
| `site_blank` | 1 if the site was not recorded |

Binary columns hold 0, 1 or a missing value. **Unknown values must be empty or `NA`, never 0**: the model keeps a separate
indicator for unknown stage and unknown HPV status (when the training data contained enough missing and observed values) and
imputes the training median otherwise. More than one site indicator set to 1 for a sample raises a warning. Extra columns are
ignored. All nine columns must be present, even if a column is missing for every sample; in that case the training median
and the unknown encoding of the model are used and a warning is written.

Treatment, grade and other variables are not used by the model.

## Outcome table

| Column | Required for | Meaning |
| --- | --- | --- |
| `time_months` | `evaluate`, `train`, `benchmark` | follow-up time in months, finite and greater than 0 |
| `event` | the same | 1 death from any cause, 0 censored |
| `source_group` | `train`, `benchmark` | independent source of the cohort; cohorts that share patients or platform processing belong to one group |
| `cohort` | `train`, `benchmark` (optional for `evaluate`) | cohort label; every cohort lies in exactly one source group and has at least one event |

The development data used 72 months as the administrative censoring time. The tools do not censor automatically: apply the
cap before the analysis if it is part of the protocol.

## Checks performed by `nilou validate-input`

* The first column is `sample_id`; identifiers are present, unique and identical across tables.
* Expression values are numeric; missing or non-finite values are counted (errors for scoring and training).
* Clinical binary columns hold only 0, 1 or missing; age lies in 0 to 120; no infinite values.
* Outcome times are finite and positive; events are 0 or 1; each cohort belongs to one source group and has an event.
* With `--model`, the table contains every panel gene of the model.

A failed check gives exit code 2 and a message that names the column and at most five offending values or identifiers.
`--report FILE` writes the checks, counts, SHA-256 checksums of the input files and the software versions as JSON.
