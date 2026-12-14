"""Independent, loop-based implementation of the documented scoring formula (used only to check `nilou.predict.score`).

It follows the formulas in the docstring of nilou.predict and shares no code with it. Ranks are rounded to float32 once, as the
model stores them; every other quantity is float64.
"""
import numpy as np


def reference_score(model, expression, clinical):
    z, m = model.arrays, model.meta
    genes = [str(g) for g in z["genes"]]
    pos = {g: i for i, g in enumerate(genes)}
    design = m["clinical_design"]
    cols = m["ordered_clinical_columns"]
    risk, anchor_only, clin_only, surv = [], [], [], []
    for sid in expression.index:
        x = expression.loc[sid, genes].to_numpy(float)
        y = np.sort([x[pos[g]] for g in z["references"]])
        R = len(y)
        rank = np.array([(sum(y < v) + sum(y <= v) + 1) / (2 * (R + 1)) for v in x], dtype=np.float32).astype(float)
        pemt = np.mean([rank[pos[g]] for g in z["pemt"] if g in pos]) - 0.5
        caf = np.mean([rank[pos[g]] for g in z["caf"] if g in pos])
        epi = np.mean([rank[pos[g]] for g in z["epi"] if g in pos])
        row = clinical.loc[sid]
        raw = {f: row[f] for f in m["clinical_input_fields"]}
        raw["B_user15"], raw["cafproxy"] = pemt, caf
        d = []
        for c in cols:
            if c.endswith("_unknown"):
                v = float(np.isnan(raw[c[:-8]]))
            else:
                v = raw[c]
                v = design["medians"][c] if np.isnan(v) else v
            d.append((v - design["mean"][c]) / design["sd"][c])
        d = np.array(d)
        a = np.r_[d, (epi - m["epi_mean"]) / m["epi_sd"]]
        mol = np.array([rank[pos[g]] for g in z["molecular_genes"]])
        lp = m["score_intercept"] + a @ z["anchor"] + mol @ z["gene"]
        u = m["affine_intercept"] + m["affine_slope"] * lp - m["teacher_shift"]
        risk.append(lp)
        surv.append(np.exp(-np.asarray(z["baseline"]) * np.exp(u)))
        anchor_only.append(a @ z["anchor_only"])
        clin_only.append(np.array([d[cols.index(c)] for c in m["clinical_only_columns"]]) @ z["clinical_only_coef"])
    return dict(risk=np.array(risk), survival=np.array(surv).T, clinical_and_biology=np.array(anchor_only),
                clinical_only=np.array(clin_only))
