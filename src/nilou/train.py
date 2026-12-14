"""Model fitting.

Stage 1 (full gene universe): baseline design -> patient-similarity (Gram) representation of the clinically residualised
          rank profiles -> consensus direction -> soft worst-case Cox fit -> per-gene weights.
Panel:    non-core genes ranked by |weight|; the panel is the programme genes, the reference genes and the top-weighted genes up
          to `panel_size`. Expression is re-expressed as ranks relative to the reference genes of the same sample.
Stage 2 (panel): the same construction on the relative-rank panel; teacher fit; affine probability head; Breslow baseline.
Back-projection expresses the fitted model as a linear function of (clinical design, relative-rank panel genes).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import __version__
from .cox import baseline_hazard, fit_beta, fit_latent_offset, make_blocks, source_losses
from .design import apply_clinical_design, fit_clinical_design
from .errors import InputContractError, NumericalError
from .modelio import NilouModel
from .programmes import CAF7, CLINICAL_FIELDS, EPIDEV19, HORIZONS, MIN_CAF, MIN_EPI, MIN_PEMT, PEMT15
from .rankops import relative_ranks
from .spectral import amplify, consensus_direction, dense_representation, ridge_scale


@dataclass
class Options:
    alpha: float = 16.0                 # saturation of the latent ridge weights
    ridge: float = 0.025                # latent ridge level
    temperature: float = 0.075          # smoothing of the worst-case aggregation across source groups
    baseline_penalty: float = 0.035     # ridge of the clinical + biology baseline (clinical design + programme scores)
    residual_ridge: float = 0.5         # ridge of the clinical residualisation of the molecular block
    panel_size: int = 3000
    reference_bins: int = 24
    references_per_bin: int = 4
    min_unknown_flag: int = 20
    horizons: tuple = HORIZONS
    role: str = "research model; not validated for clinical use"


@dataclass
class TrainingData:
    ids: list
    genes: np.ndarray                   # (p,) gene symbols of the common universe
    ranks: np.ndarray                   # (n, p) float32 within-sample percentile ranks
    stage1_pemt: np.ndarray             # (n,) full-universe directional p-EMT score (minimum ranks)
    stage1_caf: np.ndarray              # (n,) mean percentile rank of the CAF genes
    clinical: pd.DataFrame              # CLINICAL_FIELDS, index = ids
    time: np.ndarray
    event: np.ndarray
    group: np.ndarray
    cohort: np.ndarray
    source_hashes: dict = field(default_factory=dict)

    def subset(self, mask):
        mask = np.asarray(mask, bool)
        return TrainingData([i for i, k in zip(self.ids, mask) if k], self.genes, self.ranks[mask], self.stage1_pemt[mask],
                            self.stage1_caf[mask], self.clinical.loc[mask], self.time[mask], self.event[mask], self.group[mask],
                            self.cohort[mask], self.source_hashes)


def prepare_training(expression: pd.DataFrame, clinical: pd.DataFrame, outcomes: pd.DataFrame, source_hashes=None) -> TrainingData:
    """Within-sample percentile ranks and the stage-1 programme scores. Tables must share identical sample_id sets."""
    if set(expression.index) != set(clinical.index) or set(expression.index) != set(outcomes.index):
        raise InputContractError("expression, clinical and outcomes must contain the same sample_id values")
    ids = list(clinical.index)
    expression, outcomes = expression.loc[ids], outcomes.loc[ids]
    x = expression.to_numpy(float)
    if not np.isfinite(x).all():
        raise InputContractError("training expression contains missing or non-finite values; use a common, complete gene universe")
    genes = np.array(expression.columns, dtype=str)
    if len(set(genes)) != len(genes):
        raise InputContractError("duplicated gene symbols in expression")
    p = x.shape[1]
    mp, mc = np.isin(genes, PEMT15), np.isin(genes, CAF7)
    if mp.sum() < MIN_PEMT or mc.sum() < MIN_CAF or np.isin(genes, EPIDEV19).sum() < MIN_EPI:
        raise InputContractError(f"gene universe must contain >= {MIN_PEMT} p-EMT, >= {MIN_CAF} CAF and >= {MIN_EPI} "
                                 f"differentiation genes (found {int(mp.sum())}, {int(mc.sum())}, {int(np.isin(genes, EPIDEV19).sum())})")
    r = rankdata(x, axis=1, method="average") / p
    m = int(mp.sum())
    rmin = rankdata(x, axis=1, method="min")[:, mp].mean(axis=1)
    pemt = (rmin - (m + 1) / 2) / (p - m) - 0.5
    caf = r[:, mc].mean(axis=1)
    return TrainingData(ids, genes, r.astype(np.float32), pemt, caf, clinical[list(CLINICAL_FIELDS)].astype(float),
                        outcomes["time_months"].to_numpy(float), outcomes["event"].to_numpy(float),
                        outcomes["source_group"].to_numpy(str), outcomes["cohort"].to_numpy(str), dict(source_hashes or {}))


# ------------------------------------------------------------------------------------------------------ building blocks
def stable_references(ranks, group, banned, bins=24, per_bin=4):
    """Per median-rank bin, the genes with the smallest dispersion (range of source-group medians + MAD)."""
    med = np.median(ranks, axis=0)
    gmed = np.stack([np.median(ranks[group == s], axis=0) for s in np.unique(group)])
    disp = np.ptp(gmed, axis=0) + np.median(abs(ranks - med), axis=0)
    refs = []
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        z = np.flatnonzero((med >= lo) & (med < hi) & ~banned)
        if len(z) < per_bin:
            raise InputContractError(f"only {len(z)} candidate reference genes with median rank in [{lo:.3f}, {hi:.3f}); "
                                     f"{per_bin} are required (the gene universe is too small or too uneven)")
        refs.extend(z[np.argsort(disp[z], kind="stable")[:per_bin]])
    return np.array(refs)


def select_panel(weights, core, refs, size):
    keep = core.copy()
    keep[refs] = True
    if size < int(keep.sum()):
        raise InputContractError(f"panel_size {size} is smaller than the {int(keep.sum())} programme and reference genes")
    order = np.argsort(-abs(weights), kind="stable")
    keep[order[~keep[order]][:size - int(keep.sum())]] = True
    cols = np.flatnonzero(keep)
    if len(cols) != size:
        raise InputContractError(f"gene universe has fewer than panel_size={size} genes")
    return cols


def _baseline_design(clin, pemt, caf, ranks, epi_idx, opts):
    frame = clin[list(CLINICAL_FIELDS)].copy()
    frame["B_user15"] = pemt
    frame["cafproxy"] = caf
    cx, meta = fit_clinical_design(frame, list(CLINICAL_FIELDS) + ["B_user15", "cafproxy"], opts.min_unknown_flag)
    epi = ranks[:, epi_idx].mean(axis=1).astype(float)
    em, es = float(epi.mean()), float(epi.std())
    if not es > 0:
        raise NumericalError("the epithelial-differentiation programme has no variance")
    return np.c_[cx.to_numpy(), (epi - em) / es], cx, meta, em, es


def _fit_stage(X, mol, rec, opts):
    """Baseline fit, patient-similarity representation, consensus direction and soft worst-case joint fit."""
    na = X.shape[1]
    rep = dense_representation(np.c_[np.ones(len(X)), X], mol, opts.residual_ridge)
    ba = fit_beta(X, rec, np.full(na, opts.baseline_penalty))
    off = X @ ba
    ref, pg = source_losses(off, rec)
    v = consensus_direction(pg, rep["U"])
    L, c = amplify(rep["U"], v)
    pen = np.r_[np.full(na, opts.baseline_penalty), np.full(L.shape[1], ridge_scale(rep["ev"], opts.alpha, opts.ridge))]
    beta = fit_beta(np.c_[X, L], rec, pen, ref, opts.temperature)
    return dict(rep=rep, X=X, na=na, baseline_beta=ba, off=off, ref=ref, v=v, c=c, L=L, beta=beta,
                ridge=ridge_scale(rep["ev"], opts.alpha, opts.ridge))


def _gene_weights(st):
    rep, na = st["rep"], st["na"]
    b_lat = st["beta"][na:]
    b = st["c"] * (b_lat + st["v"] * (st["v"] @ b_lat))
    return (rep["M"].T @ ((rep["U"] / rep["ev"]) @ b)) / rep["scale"], b


# ------------------------------------------------------------------------------------------------- baseline comparator
def fit_stage1_baseline(data: TrainingData, opts: Options = Options()):
    """Clinical + biology baseline on the full gene universe (the comparator of the development benchmark).

    Source-stratified ridge Cox model on the clinical design plus the p-EMT, fibroblast-proxy and epithelial-differentiation
    scores computed from all genes of the training universe. Returns a function that scores a TrainingData object (patients
    with the same gene universe). Unlike the baseline inside a fitted model, it needs every gene of the universe.
    """
    e_mask = np.isin(data.genes, EPIDEV19)
    x1, _, meta, em, es = _baseline_design(data.clinical, data.stage1_pemt, data.stage1_caf, data.ranks, np.flatnonzero(e_mask), opts)
    rec, _ = make_blocks(data.group, data.cohort, data.time, data.event)
    beta = fit_beta(x1, rec, np.full(x1.shape[1], opts.baseline_penalty))
    genes = np.asarray(data.genes)

    def apply(new: TrainingData) -> np.ndarray:
        if not np.array_equal(np.asarray(new.genes), genes):
            raise InputContractError("the baseline needs the same gene universe in the training and the new patients")
        frame = new.clinical.copy()
        frame["B_user15"], frame["cafproxy"] = new.stage1_pemt, new.stage1_caf
        design = apply_clinical_design(frame, meta)
        epi = new.ranks[:, e_mask].mean(axis=1).astype(float)
        return np.c_[design.to_numpy(), (epi - em) / es] @ beta

    return apply


# ------------------------------------------------------------------------------------------------------------- fit
def fit(data: TrainingData, opts: Options = Options()) -> NilouModel:
    n, p = data.ranks.shape
    genes = np.asarray(data.genes)
    if len(np.unique(data.group)) < 2:
        raise InputContractError("training requires at least two source groups")
    E_mask = np.isin(genes, EPIDEV19)
    E = genes[E_mask].tolist()
    core = np.isin(genes, PEMT15 + CAF7 + E)
    rec, _ = make_blocks(data.group, data.cohort, data.time, data.event)

    # stage 1: full gene universe -> gene weights
    X1, _, _, _, _ = _baseline_design(data.clinical, data.stage1_pemt, data.stage1_caf, data.ranks, np.flatnonzero(E_mask), opts)
    s1 = _fit_stage(X1, data.ranks[:, ~E_mask], rec, opts)
    w = np.zeros(p)
    w[~E_mask] = _gene_weights(s1)[0]
    del s1

    refs = stable_references(data.ranks, data.group, core, opts.reference_bins, opts.references_per_bin)
    cols = select_panel(w, core, refs, opts.panel_size)
    gg = genes[cols]
    F = relative_ranks(data.ranks, refs, cols)
    ei = np.isin(gg, E)
    mp, mc = np.isin(gg, PEMT15), np.isin(gg, CAF7)
    if mp.sum() < MIN_PEMT or mc.sum() < MIN_CAF:
        raise InputContractError("the panel lost required programme genes")

    # stage 2: relative-rank panel
    X2, cx, design_meta, em, es = _baseline_design(data.clinical, F[:, mp].mean(axis=1) - .5, F[:, mc].mean(axis=1), F,
                                                 np.flatnonzero(ei), opts)
    s2 = _fit_stage(X2, F[:, ~ei], rec, opts)
    na, rep, L, beta = s2["na"], s2["rep"], s2["L"], s2["beta"]
    gene, _ = _gene_weights(s2)
    Acoef = beta[:na] - (rep["Bres"] @ gene)[1:]
    intercept = float(-(rep["Bres"] @ gene)[0] - rep["mu"] @ gene)
    train_lp = np.c_[X2, L] @ beta
    chk = float(np.max(np.abs(intercept + X2 @ Acoef + F[:, ~ei] @ gene - train_lp)))
    if not chk < 1e-7:
        raise NumericalError(f"back-projection check failed (max difference {chk:.2e})")

    # teacher, affine probability head, baseline
    teacher = s2["off"] + L @ fit_latent_offset(L, s2["off"], rec, s2["ref"], s2["ridge"], opts.temperature)
    shift = float(teacher.mean())
    pw = np.zeros(n)
    for g in np.unique(data.group):
        ix = data.group == g
        pw[ix] = 1.0 / (len(np.unique(data.group)) * ix.sum())
    a, b = pw @ train_lp, pw @ teacher
    slope = float(np.sqrt(pw @ (teacher - b) ** 2) / np.sqrt(pw @ (train_lp - a) ** 2))
    if not (np.isfinite(slope) and slope > 0):
        raise NumericalError("the affine probability head is degenerate")
    times = np.asarray(opts.horizons, float)
    baseline = baseline_hazard(data.time, data.event, teacher, times, shift)
    key = [k for k in cx if not k.startswith(("B_user15", "cafproxy"))]
    cb = fit_beta(cx[key].to_numpy(), rec, np.full(len(key), opts.baseline_penalty))

    meta = dict(development_n=int(n), development_events=int(data.event.sum()), role=opts.role,
                clinical_design=design_meta, ordered_clinical_columns=list(cx.columns), clinical_input_fields=list(CLINICAL_FIELDS),
                clinical_only_columns=key, epi_mean=em, epi_sd=es, affine_slope=slope, affine_intercept=float(b - slope * a),
                teacher_shift=shift, score_intercept=intercept,
                training=dict(options={k: v for k, v in asdict(opts).items() if k not in ("horizons", "role")},
                              source_groups=int(len(np.unique(data.group))), cohorts=int(len(np.unique(data.cohort))),
                              gene_universe=int(p), input_sha256=data.source_hashes),
                software=dict(nilou=__version__))
    meta = json.loads(json.dumps(meta))
    arrays = dict(genes=gg.astype(str), references=genes[refs].astype(str), epi=np.array(E, dtype=str), pemt=np.array(PEMT15),
                  caf=np.array(CAF7), molecular_genes=gg[~ei].astype(str), gene=gene, anchor=Acoef, anchor_only=s2["baseline_beta"],
                  clinical_only_coef=cb, times=times, baseline=baseline)
    return NilouModel(arrays=arrays, meta=meta)
