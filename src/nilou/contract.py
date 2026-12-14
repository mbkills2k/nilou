"""Input contract: reading and validating the three input tables.

expression   sample_id, one column per gene symbol, numeric. Any monotone scale is accepted (counts, TPM, log values, ranks):
             the model uses within-sample ranks only.
clinical     sample_id, age, male, late_stage, hpvp, site_oral, site_oropharynx, site_larynx, site_hypopharynx, site_blank.
             Binary fields are 0/1; unknown values are empty or NA (never 0 as a stand-in). Extra columns are ignored.
outcomes     sample_id, time_months, event, source_group, cohort (train, benchmark); time_months and event suffice for evaluate.
All files are delimited text (.tsv/.txt tab, .csv comma; optionally gzip-compressed).
"""
from __future__ import annotations

import csv
import gzip
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .errors import InputContractError
from .programmes import BINARY_FIELDS, CLINICAL_FIELDS

CONTRACT = "nilou-input/1"          # version of the input contract described in the module docstring and docs/INPUT_CONTRACT.md
ID = "sample_id"
OUTCOME_FIELDS = ("time_months", "event")
GROUP_FIELDS = ("source_group", "cohort")
NA_TOKENS = ["", "NA", "NaN", "nan", "N/A", "n/a", "NULL", "null", "."]


@dataclass
class Report:
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def ok(self):
        return not self.errors

    def as_dict(self):
        return dict(ok=self.ok, errors=self.errors, warnings=self.warnings, info=self.info)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _separator(path):
    return "," if Path(path).name.lower().removesuffix(".gz").endswith(".csv") else "\t"


def _header(path, sep):
    """Column names exactly as written (the pandas parser silently renames repeated names)."""
    opener = gzip.open if Path(path).name.lower().endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as fh:
        line = fh.readline()
    return next(csv.reader([line], delimiter=sep), [])


def _parse(path, what, dtype):
    p = Path(path)
    if not p.is_file():
        raise InputContractError(f"{what}: file not found: {p.name}")
    sep = _separator(p)
    try:
        header = _header(p, sep)
        df = pd.read_csv(p, sep=sep, dtype=dtype, keep_default_na=False, na_values=NA_TOKENS, low_memory=False,
                         encoding="utf-8-sig")
    except Exception as exc:                                     # noqa: BLE001 - re-raised with context
        raise InputContractError(f"{what}: cannot parse {p.name} as delimited text ({exc})") from exc
    if ID not in df.columns:
        raise InputContractError(f"{what}: the first column must be named '{ID}' (found '{df.columns[0] if len(df.columns) else ''}')")
    names = pd.Series(header)
    if names.duplicated().any():
        raise InputContractError(f"{what}: duplicated column names (e.g. {names[names.duplicated()].unique()[:5].tolist()})")
    if df[ID].isna().any() or (df[ID].astype(str).str.strip() == "").any():
        raise InputContractError(f"{what}: empty sample_id values")
    if df[ID].duplicated().any():
        dup = df.loc[df[ID].duplicated(), ID].unique()[:5].tolist()
        raise InputContractError(f"{what}: duplicated sample_id values (e.g. {dup})")
    return df.set_index(ID)


def _read(path, what):
    """All values as text (small tables)."""
    return _parse(path, what, str)


# public helpers for tables that are not one of the three input tables (for example a predictions table)
read_table = _read


def _numeric(df, what, columns=None):
    cols = list(df.columns if columns is None else columns)
    out = {}
    for c in cols:
        try:
            out[c] = pd.to_numeric(df[c], errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            bad = df[c][pd.to_numeric(df[c], errors="coerce").isna() & df[c].notna()].unique()[:3].tolist()
            raise InputContractError(f"{what}: column '{c}' contains non-numeric values (e.g. {bad})") from exc
    return pd.DataFrame(out, index=df.index)


to_numeric = _numeric


def read_expression(path) -> pd.DataFrame:
    """Samples x genes, float64 (NaN where missing). Numbers are parsed directly (large matrices)."""
    df = _parse(path, "expression", {ID: str})
    if df.shape[1] == 0:
        raise InputContractError("expression: no gene columns")
    bad = [c for c in df.columns if not (pd.api.types.is_float_dtype(df[c]) or pd.api.types.is_integer_dtype(df[c]))]
    if bad:
        ex = df[bad[0]].dropna().astype(str).unique()[:3].tolist()
        raise InputContractError(f"expression: column '{bad[0]}' contains non-numeric values (e.g. {ex}); "
                                 f"{len(bad)} column(s) affected")
    return df.astype(float)


def read_clinical(path) -> pd.DataFrame:
    df = _read(path, "clinical")
    missing = [c for c in CLINICAL_FIELDS if c not in df.columns]
    if missing:
        raise InputContractError(f"clinical: required column(s) missing: {missing}")
    return _numeric(df, "clinical", CLINICAL_FIELDS)


def read_outcomes(path, need_groups=True) -> pd.DataFrame:
    df = _read(path, "outcomes")
    need = list(OUTCOME_FIELDS) + (list(GROUP_FIELDS) if need_groups else [])
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise InputContractError(f"outcomes: required column(s) missing: {missing}")
    out = _numeric(df, "outcomes", OUTCOME_FIELDS)
    for c in GROUP_FIELDS:
        if c in df.columns:
            if df[c].isna().any():
                raise InputContractError(f"outcomes: empty values in '{c}'")
            out[c] = df[c].astype(str)
    return out


# ------------------------------------------------------------------------------------------------ checks
def check_clinical(clin: pd.DataFrame, rep: Report):
    n = len(clin)
    if n == 0:
        rep.errors.append("clinical: no rows")
        return
    for c in BINARY_FIELDS:
        bad = clin[c].notna() & ~clin[c].isin([0.0, 1.0])
        if bad.any():
            rep.errors.append(f"clinical: '{c}' must be 0, 1 or missing; {int(bad.sum())} other value(s), e.g. {clin[c][bad].iloc[0]!r}")
    inf = ~np.isfinite(clin.to_numpy(dtype=float)) & clin.notna().to_numpy()
    if inf.any():
        rep.errors.append("clinical: non-finite values (inf) are not allowed; encode unknown values as missing")
    age = clin["age"]
    if ((age < 0) | (age > 120)).any():
        rep.errors.append("clinical: 'age' outside 0-120 years")
    miss = {c: int(clin[c].isna().sum()) for c in CLINICAL_FIELDS if clin[c].isna().any()}
    rep.info["clinical_missing_counts"] = miss
    for c, k in miss.items():
        if k == n:
            rep.warnings.append(f"clinical: '{c}' is missing for every sample; the model will use its training median / unknown encoding")
    sites = clin[["site_oral", "site_oropharynx", "site_larynx", "site_hypopharynx", "site_blank"]].fillna(0).sum(axis=1)
    if (sites > 1).any():
        rep.warnings.append(f"clinical: {int((sites > 1).sum())} sample(s) have more than one site indicator set to 1")


def check_outcomes(out: pd.DataFrame, rep: Report, need_groups=True):
    t, e = out["time_months"], out["event"]
    if t.isna().any() or not np.isfinite(t.to_numpy()).all() or (t <= 0).any():
        rep.errors.append("outcomes: 'time_months' must be finite and > 0 for every sample")
    if e.isna().any() or not e.isin([0.0, 1.0]).all():
        rep.errors.append("outcomes: 'event' must be 0 or 1 for every sample")
    rep.info["n_samples"] = int(len(out))
    rep.info["n_events"] = int(np.nansum(e.to_numpy()))
    if need_groups and all(c in out for c in GROUP_FIELDS):
        nest = out.groupby("cohort")["source_group"].nunique()
        if (nest > 1).any():
            rep.errors.append(f"outcomes: cohort(s) {nest[nest > 1].index.tolist()[:5]} appear in more than one source_group")
        ev = out.groupby("cohort")["event"].sum()
        if (ev < 1).any():
            rep.errors.append(f"outcomes: cohort(s) without any event: {ev[ev < 1].index.tolist()[:5]}")
        rep.info["source_groups"] = int(out["source_group"].nunique())
        rep.info["cohorts"] = int(out["cohort"].nunique())


def check_expression(expr: pd.DataFrame, rep: Report, required_genes=None, training=False):
    rep.info["expression_samples"] = int(expr.shape[0])
    rep.info["expression_genes"] = int(expr.shape[1])
    if required_genes is not None:
        absent = [g for g in required_genes if g not in expr.columns]
        if absent:
            rep.errors.append(f"expression: {len(absent)} model gene(s) absent from the table (e.g. {absent[:8]}); "
                              "the model cannot be applied without them (no imputation is performed)")
        present = [g for g in required_genes if g in expr.columns]
        sub = expr[present].to_numpy(dtype=float)
    else:
        sub = expr.to_numpy(dtype=float)
    bad = ~np.isfinite(sub)
    if bad.any():
        n_bad_samples = int(bad.any(axis=1).sum())
        rep.errors.append(f"expression: {int(bad.sum())} missing or non-finite value(s) in {n_bad_samples} sample(s) among the "
                          f"{'model' if required_genes is not None else 'analysed'} genes")
    if training and expr.shape[1] < 300:
        rep.warnings.append("expression: fewer than 300 genes; reference-gene selection may fail")


def align(expression, clinical, outcomes=None):
    """Align the tables by sample_id (identical, unique ID sets required). Output order follows the clinical table."""
    sets = {"expression": set(expression.index), "clinical": set(clinical.index)}
    if outcomes is not None:
        sets["outcomes"] = set(outcomes.index)
    ref = sets["clinical"]
    for name, s in sets.items():
        if s != ref:
            only_here, only_clin = sorted(s - ref)[:5], sorted(ref - s)[:5]
            raise InputContractError(f"sample_id mismatch between clinical and {name}: "
                                     f"{len(s - ref)} only in {name} (e.g. {only_here}), {len(ref - s)} only in clinical (e.g. {only_clin})")
    order = clinical.index
    return (expression.loc[order], clinical, None if outcomes is None else outcomes.loc[order])


def validate(expression=None, clinical=None, outcomes=None, required_genes=None, training=False) -> Report:
    """Validate whichever tables are given; never raises for content problems (they are listed in the report)."""
    rep = Report()
    try:
        if clinical is not None:
            check_clinical(clinical, rep)
        if outcomes is not None:
            check_outcomes(outcomes, rep, need_groups=training)
        if expression is not None:
            check_expression(expression, rep, required_genes, training)
        names = {k: set(v.index) for k, v in (("expression", expression), ("clinical", clinical), ("outcomes", outcomes)) if v is not None}
        if len(names) > 1:
            base_name = "clinical" if "clinical" in names else next(iter(names))
            for k, s in names.items():
                if s != names[base_name]:
                    rep.errors.append(f"sample_id mismatch between {base_name} and {k}: {len(s - names[base_name])} only in {k}, "
                                      f"{len(names[base_name] - s)} only in {base_name}")
        if clinical is not None and rep.ok:
            rep.info["n_samples"] = int(len(clinical))
    except InputContractError as exc:
        rep.errors.append(str(exc))
    return rep
