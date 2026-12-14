"""Synthetic, design-only data for tests and the worked example.

The generator draws every value from simple parametric distributions with a fixed seed. It contains no patient-level
information, no real expression profile and no coefficient of any fitted model; gene symbols of the three programmes are
used so that the programme-based features can be exercised, filler genes are named GENE0001, GENE0002, ...
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from .programmes import CAF7, EPIDEV19, PEMT15

# (source_group, cohort, n)
DEFAULT_DESIGN = (("SRC_A", "COH_A1", 90), ("SRC_A", "COH_A2", 70), ("SRC_B", "COH_B", 110), ("SRC_C", "COH_C", 100),
                  ("SRC_D", "COH_D", 90))


def make_synthetic(design=DEFAULT_DESIGN, genes=520, seed=7, hpv_unmeasured=()):
    """Return (expression, clinical, outcomes) as DataFrames indexed by sample_id.

    hpv_unmeasured: cohort names whose `hpvp` is entirely missing (mimics an unmeasured clinical field).
    """
    rng = np.random.default_rng(seed)
    prog = PEMT15 + CAF7 + EPIDEV19
    filler = [f"GENE{i:04d}" for i in range(1, genes - len(prog) + 1)]
    names = prog + filler
    p = len(names)
    # gene baselines at normal quantiles: wide spacing in both tails keeps the extreme rank bins populated (reference genes)
    base = (4.0 * norm.ppf((np.arange(p) + 0.5) / p))[rng.permutation(p)]
    ip, ic, ie = (np.arange(len(PEMT15)), len(PEMT15) + np.arange(len(CAF7)), len(PEMT15) + len(CAF7) + np.arange(len(EPIDEV19)))
    load_mol = np.zeros(p)
    mol_genes = rng.choice(np.arange(len(prog), p), size=60, replace=False)
    load_mol[mol_genes] = rng.normal(0, 0.45, size=60)
    expr, clin, out = [], [], []
    for sgrp, coh, n in design:
        shift = rng.normal(0, 0.6, size=p)
        zp, zc, ze, zm = (rng.normal(size=n) for _ in range(4))
        zp = 0.6 * zp + 0.4 * zc                                                # stromal and mesenchymal programmes correlate
        age = np.clip(rng.normal(62, 10, n), 25, 90)
        male = rng.binomial(1, .72, n).astype(float)
        late = rng.binomial(1, .62, n).astype(float)
        hpv = rng.binomial(1, .12, n).astype(float)
        site = rng.choice(["oral", "oropharynx", "larynx", "hypopharynx", "blank"], size=n, p=[.4, .25, .2, .1, .05])
        lat = np.zeros((n, p))
        lat[:, ip] += 1.1 * zp[:, None]
        lat[:, ic] += 1.1 * zc[:, None]
        lat[:, ie] -= 1.1 * ze[:, None]
        lat += 0.8 * zm[:, None] * load_mol[None, :] / 0.45
        x = base[None, :] + shift[None, :] + lat + rng.normal(0, 1.0, size=(n, p))
        lp = 0.45 * zp + 0.30 * zc - 0.20 * ze + 0.35 * zm + 0.5 * late + 0.012 * (age - 62) - 0.5 * hpv
        t = rng.weibull(1.3, n) * 48.0 * np.exp(-lp / 1.3)
        c = rng.uniform(10, 100, n)
        time = np.minimum(np.minimum(t, c), 72.0)
        event = (t <= np.minimum(c, 72.0)).astype(float)
        late_obs = late.copy()
        hp_obs = hpv.copy()
        if sgrp in ("SRC_A", "SRC_C"):                                           # missingness enough to create unknown indicators
            late_obs[rng.random(n) < .22] = np.nan
            hp_obs[rng.random(n) < .30] = np.nan
        if coh in hpv_unmeasured:
            hp_obs[:] = np.nan
        ids = [f"{coh}_{i:04d}" for i in range(n)]
        expr.append(pd.DataFrame(x, index=ids, columns=names))
        clin.append(pd.DataFrame(dict(age=age.round(1), male=male, late_stage=late_obs, hpvp=hp_obs,
                                      site_oral=(site == "oral") * 1.0, site_oropharynx=(site == "oropharynx") * 1.0,
                                      site_larynx=(site == "larynx") * 1.0, site_hypopharynx=(site == "hypopharynx") * 1.0,
                                      site_blank=(site == "blank") * 1.0), index=ids))
        out.append(pd.DataFrame(dict(time_months=time.round(2), event=event, source_group=sgrp, cohort=coh), index=ids))
    e, c, o = pd.concat(expr), pd.concat(clin), pd.concat(out)
    o["time_months"] = o["time_months"].clip(lower=0.05)
    for d in (e, c, o):
        d.index.name = "sample_id"
    return e, c, o


def write_synthetic(directory, **kw):
    """Write expression.tsv, clinical.tsv and outcomes.tsv; returns the three paths."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    e, c, o = make_synthetic(**kw)
    paths = dict(expression=d / "expression.tsv", clinical=d / "clinical.tsv", outcomes=d / "outcomes.tsv")
    e.to_csv(paths["expression"], sep="\t", float_format="%.6g")
    c.to_csv(paths["clinical"], sep="\t")
    o.to_csv(paths["outcomes"], sep="\t")
    return paths
