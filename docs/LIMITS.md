# Documented limits

## Intended use

NILOU is research software. It has not been validated for clinical use, has no regulatory status and must not be used to guide
the care of a patient. Its performance has been examined in six public development cohorts and four small external cohorts
(Results of the manuscript). Those results do not extend to other populations, assays or endpoints, and they do not show that
the model has been examined in every population that might be of interest.

## Limits of the evidence (summary of the manuscript)

* The settings of the primary configuration were fixed by development-only screening on the same leave-one-source-group-out
  folds that serve the benchmark, so development estimates can be optimistic. The size of this effect was not quantified for
  the final model.
* The Brier-score advantage over the baseline is small, rests on fixed predictions and on the two Affymetrix cohorts, and was
  not established under full retraining.
* The four external cohorts (169 patients, 68 deaths) support imprecise estimates. None of the external contrasts was
  significant across the 14 contrasts of the original plan.
* Calibration differed between cohorts; survival probabilities from `nilou predict` should not be read as calibrated absolute
  risks in a new population without a local check.

## Limits of the software

* **Inputs.** The model needs the nine clinical fields (stage as early or late only, HPV status, five site indicators) and
  every gene of its panel. No feature is imputed when scoring, so assays that lack panel genes cannot be scored with the
  primary model. Gene names must match the HGNC symbols of the model; aliases are not mapped.
* **Unknown stage and HPV status.** The model keeps an `_unknown` indicator for these two fields. The package reads the
  indicator from the raw missingness, as training does. A routine that derives it after the median imputation would set it to
  zero for every patient and change the scores of patients with unknown stage or HPV status.
* **Survival probabilities** are defined from 12 to 60 months and for the primary score only. The two baseline scores are
  linear predictors without a baseline hazard.
* **`evaluate`.** Pairs defined by delayed entry (left truncation) are not supported. The integrated Brier score needs survival
  probabilities on the monthly grid between 12 and 36 months and is reported for the primary score only.
* **`benchmark`.** It repeats the complete procedure with each source group held out and compares NILOU with the clinical + biology
  baseline and the clinical-only model, with Uno's C for the contrasts. The comparisons of the manuscript with adaptations of
  published methods, elastic-net Cox regression and a random survival forest were run with separate code and are not part
  of this package. The bootstrap resamples patients within cohorts and does not refit, so it does not carry the uncertainty of
  retraining.
* **External evaluations.** The external results of the manuscript came from refits restricted to the genes and covariates
  each cohort measured. The command-line tool can restrict genes through the expression table and can omit a covariate that
  is missing for every training patient, but it has not been checked against the external results of the manuscript.
* **Annotation sensitivity analysis.** The values of Supplementary Table S21 come from the authors' own refits on records
  changed as listed in Supplementary Table S20. They have not been re-derived with this tool.
* **Numerical reproducibility.** Results are identical on repeated runs with the same software versions on the same platform.
  Across platforms or linear-algebra libraries, values can differ in the last digits (about 1e-12 in the checks reported in
  [REPRODUCIBILITY.md](REPRODUCIBILITY.md)), so checksums of tables and model files can differ while values agree.
* **Model file.** The file of the primary configuration is not distributed with this package. A model trained with
  `nilou train` reproduces its arrays to numerical precision on the development resource but is a different file.
* **Scale.** The tool holds the whole expression table in memory (a table of about 1,100 patients and 13,000 genes needs a few
  hundred megabytes in double precision).
