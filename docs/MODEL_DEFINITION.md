# Model definition

NILOU predicts overall survival of patients with head and neck squamous cell carcinoma from tumour gene expression and
nine clinical fields. This page summarises what the code computes. The equations, the fitting criteria and the choice of
settings are in the Supplementary Methods of the accompanying manuscript (equations S1 to S19 and Tables M1 to M3).

## Output

For each patient, `nilou predict` gives

* `risk`: the NILOU linear predictor (higher means worse prognosis);
* `clinical_and_biology`: the linear predictor of the clinical + biology baseline (clinical design and three expression-derived
  programme scores) evaluated on the panel genes, without the molecular contribution;
* `clinical_only`: the linear predictor of the clinical design alone;
* survival probabilities `S_12`, `S_24`, `S_36`, `S_48` and `S_60` (any month from 12 to 60 with `--survival-out`). These
  are valid for `risk` only.

## Steps

1. **Within-sample ranks.** In training, every gene of a sample is replaced by its percentile rank among all genes of the
   sample (average ranks for ties). Only the ordering of genes within a sample matters, so monotone differences in scale between
   assays do not change the result.
2. **Programme scores.** The partial EMT (p-EMT) score is a directional singscore of the genes in the list below, the fibroblast
   proxy is the mean percentile rank of seven genes and the epithelial-differentiation score is the mean percentile rank of 19
   genes. Genes absent from the assay are not used; training needs at least 12 of the 15 p-EMT genes, 5 of the 7 fibroblast
   genes and 3 of the 19 differentiation genes. In the development resource P4HA2 is absent, so 14 p-EMT genes were used.
3. **Clinical design.** Age, sex, stage, HPV status and the five site indicators. Missing values are replaced by the training
   median; stage and HPV status receive an `_unknown` indicator when at least 20 training values were missing and at least 20
   were observed. Columns are centred and, unless binary, scaled with training means and standard deviations.
4. **Baseline.** A ridge-penalised Cox model, stratified by cohort with a Breslow baseline hazard, on the clinical design and the
   three programme scores.
5. **Molecular contribution.** Gene ranks (without the differentiation genes, which enter the baseline directly) are
   residualised on the baseline covariates. The patient-patient similarity matrix of the residuals is decomposed into latent
   coordinates, a direction on which the source groups agree is amplified, and a ridge-penalised Cox model is fitted to the
   coordinates.
6. **Joint estimation.** Baseline and molecular coefficients are estimated together by minimising a smoothed maximum, over
   source groups, of each group's loss relative to the baseline alone (temperature 0.075).
7. **Reduced panel.** The panel holds the programme genes, 96 reference genes (the four most stable genes in each of 24 bins of
   median percentile rank) and the genes with the largest absolute weights, up to 3,000 genes. When scoring, every panel gene is
   re-expressed relative to the sorted reference genes of the same sample:

   ```
   rank_ig = (#{k: y_k < x_ig} + #{k: y_k <= x_ig} + 1) / (2 (R + 1)),   y = sorted values of the R reference genes of sample i
   ```

   The programme scores are recomputed from these relative ranks and the model is refitted on the panel, then expressed as a
   linear function of the clinical design and the relative ranks.
8. **Scoring.**

   ```
   risk_i   = score_intercept + A_i . beta + sum_g rank_ig w_g
   S(t | i) = exp(-H0(t) exp(affine_intercept + affine_slope risk_i - teacher_shift))
   ```

   where A_i holds the clinical design of patient i, the p-EMT and fibroblast scores and the standardised
   epithelial-differentiation score, beta are the coefficients of these 14 columns, w_g are the gene weights and H0 is a Breslow
   baseline cumulative hazard on a monthly grid from 12 to 60 months. The affine step rescales the panel score to the scale of
   the full-gene score before the baseline hazard is applied. Calibration differed between cohorts (Supplementary Table S9).

## Programme genes

| Programme | Genes | Origin |
| --- | --- | --- |
| p-EMT (15) | SERPINE1, TGFBI, MMP10, LAMC2, P4HA2, PDPN, ITGA5, LAMA3, CDH13, TNC, MMP2, EMP3, INHBA, LAMB3, VIM | Schinke et al., Mol Oncol 2022;16:347-367. The source study used EPIC to identify and exclude a fibroblast-rich cluster of TCGA patients and kept the 15-gene list; all patients are retained here and that patient exclusion is not applied. |
| Fibroblast proxy (7) | COL1A1, COL1A2, COL3A1, DCN, LUM, PDGFRA, FAP | Fibrillar collagens and stromal markers. The Supplementary Methods cite no published list for this proxy. |
| Epithelial differentiation (19) | GRHL3, OVOL1, DSC2, A2ML1, ZNF750, SERPINB2, RHCG, HOPX, PPL, SCEL, SPRR3, KRT19, KRT15, CSTB, SRD5A1, CSTA, IVL, EMP1, TRIM29 | Programme used in this study. The Supplementary Methods cite no published list for it. |

## Settings of the primary configuration

| Setting | Value |
| --- | --- |
| Baseline ridge penalty (per-event scale) | 0.035 |
| Residualisation ridge penalty | 0.5 |
| Latent penalty parameters (ridge, saturation) | 0.025 and 16 |
| Temperature of the soft maximum | 0.075 |
| Reference genes | 96 (24 bins of 4 genes) |
| Panel size | 3,000 genes, including programme and reference genes |
| Prediction horizons | 12 to 60 months (monthly grid) |
| Minimum count for an `_unknown` indicator | 20 missing and 20 observed |

These are the defaults of `nilou train` and `nilou benchmark`. They were fixed by development-only screening on the same
leave-one-source-group-out folds that serve the benchmark, so development estimates can be optimistic; the Supplementary
Methods discuss the size of this effect.

## Origin of the components

Rank-based scoring and relative-expression classifiers, the Cox model with ridge penalty and Breslow hazard, kernel principal
components and group distributionally robust optimisation are established methods. The way in which they are combined, the
consensus-direction amplification and the calibration head are specific to this study. Table M2 of the Supplementary Methods
lists each component with its source.

## Model file

A model file is a NumPy `.npz` archive with the arrays `genes`, `references`, `epi`, `pemt`, `caf`, `molecular_genes`, `gene`,
`anchor`, `anchor_only`, `clinical_only_coef`, `times`, `baseline` and a JSON entry `meta` with the clinical design constants
and scalars (`anchor` holds the 14 design coefficients of the NILOU linear predictor and `anchor_only` those of the clinical +
biology baseline; the names are kept for compatibility with the file of the primary configuration). Files written by
`nilou train` carry
`format = nilou-model/1`; the file of the primary configuration has no format entry and is read as `legacy/1`. A file holds
coefficients, so it is treated as private to its owners. `nilou model-info` prints a summary without coefficients.
