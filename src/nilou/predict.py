"""Scoring of new patients with a fitted model.

Inputs are outcome-free: assay expression for the model's panel genes and the nine clinical fields. The computation is
  rank_ij  = (#{k: y_k < x_ij} + #{k: y_k <= x_ij} + 1) / (2 (R + 1)),   y = sorted values of the R reference genes of patient i
  B_i      = mean_{g in p-EMT} rank_ig - 1/2,   C_i = mean_{g in CAF} rank_ig
  D_i      = standardised clinical design (stored medians, 'unknown' indicators, stored means and standard deviations)
  A_i      = [D_i, (mean_{g in epi} rank_ig - epi_mean) / epi_sd]
  risk_i   = score_intercept + A_i . beta + sum_g rank_ig gene_g
  S(t | i) = exp(-H0(t) exp(affine_intercept + affine_slope risk_i - teacher_shift)).
Any missing or non-finite value among the panel genes is an error: no feature is ever imputed at prediction time.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .contract import Report, check_clinical, check_expression
from .design import apply_clinical_design
from .errors import InputContractError
from .modelio import NilouModel
from .rankops import relative_ranks


@dataclass
class Prediction:
    ids: list
    risk: np.ndarray                    # (n,) linear predictor (higher = worse prognosis)
    survival: np.ndarray                # (len(times), n) survival probabilities
    clinical_and_biology: np.ndarray    # (n,) baseline score (clinical design + programme scores)
    clinical_only: np.ndarray           # (n,) clinical-only score
    times: np.ndarray                   # (len(times),) horizons in months


def check_alignment(expression: pd.DataFrame, clinical: pd.DataFrame):
    if not expression.columns.is_unique:
        raise InputContractError("expression: duplicated gene columns")
    if not (expression.index.is_unique and clinical.index.is_unique):
        raise InputContractError("sample_id values must be unique in expression and clinical tables")
    if len(expression) != len(clinical) or set(expression.index) != set(clinical.index):
        raise InputContractError("expression and clinical records must have exact one-to-one matching sample_id values")


def score(model: NilouModel, expression: pd.DataFrame, clinical: pd.DataFrame) -> Prediction:
    check_alignment(expression, clinical)
    clinical = clinical.loc[expression.index] if not expression.index.equals(clinical.index) else clinical
    m, z = model.meta, model.arrays
    genes = z["genes"]
    rep = Report()
    check_expression(expression, rep, required_genes=[str(g) for g in genes])
    if len(expression) == 0:
        rep.errors.append("expression: no samples")
    if rep.errors:
        raise InputContractError("; ".join(rep.errors))
    miss = [c for c in m["clinical_input_fields"] if c not in clinical.columns]
    if miss:
        raise InputContractError(f"clinical: required column(s) missing: {miss}; unknown values must be encoded as missing")
    rep = Report()
    check_clinical(clinical.reindex(columns=list(m["clinical_input_fields"])).astype(float), rep)
    if rep.errors:
        raise InputContractError("; ".join(rep.errors))

    arr = expression.reindex(columns=genes).to_numpy(dtype=float)
    lookup = {k: i for i, k in enumerate(genes)}
    refs = [lookup[k] for k in z["references"]]
    rank = relative_ranks(arr, refs)

    def take(name):
        return rank[:, [lookup[k] for k in z[name] if k in lookup]]

    K = clinical[m["clinical_input_fields"]].copy()
    K["B_user15"] = rank[:, np.isin(genes, z["pemt"])].mean(1) - .5
    K["cafproxy"] = rank[:, np.isin(genes, z["caf"])].mean(1)
    D = apply_clinical_design(K, m["clinical_design"] | {"columns": m["ordered_clinical_columns"]})
    A = np.c_[D.to_numpy(), (take("epi").mean(1).astype(float) - m["epi_mean"]) / m["epi_sd"]]
    risk = m["score_intercept"] + A @ z["anchor"] + take("molecular_genes") @ z["gene"]
    u = m["affine_intercept"] + m["affine_slope"] * risk - m["teacher_shift"]
    prob = np.exp(-z["baseline"][:, None] * np.exp(u)[None, :])
    return Prediction(ids=list(expression.index), risk=risk, survival=prob, clinical_and_biology=A @ z["anchor_only"],
                      clinical_only=D[m["clinical_only_columns"]].to_numpy() @ z["clinical_only_coef"], times=z["times"])
