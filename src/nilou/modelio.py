"""Model container and deterministic (byte-reproducible) serialisation.

A model file is an .npz archive with the arrays listed in REQUIRED and a JSON string `meta`. Files written by the first
release of the scoring interface (without a `format` entry in `meta`) load unchanged as format 'legacy/1'.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .errors import ModelFormatError

FORMAT = "nilou-model/1"
LEGACY = "legacy/1"
# SHA-256 of the model file of the primary NILOU configuration (fitted once on the six development cohorts). The file itself is
# not part of this package; `nilou predict` accepts a model only if its checksum equals this value unless told otherwise.
FROZEN_SHA256 = "375de0fcb57b7982d7990e81997f46db727292b3c2ca4e6e658431982f45965b"
REQUIRED = ("genes", "references", "epi", "pemt", "caf", "molecular_genes", "gene", "anchor", "anchor_only",
            "clinical_only_coef", "times", "baseline", "meta")
META_REQUIRED = ("clinical_design", "ordered_clinical_columns", "clinical_input_fields", "clinical_only_columns", "epi_mean",
                 "epi_sd", "affine_slope", "affine_intercept", "teacher_shift", "score_intercept")


@dataclass
class NilouModel:
    arrays: dict
    meta: dict
    sha256: str = ""

    @property
    def format(self):
        return self.meta.get("format", LEGACY)

    def __getitem__(self, key):
        return self.arrays[key]

    @property
    def panel_genes(self):
        return [str(g) for g in self.arrays["genes"]]

    def card(self):
        """Non-sensitive summary of the model (no coefficients, no patient-level data)."""
        m = self.meta
        return dict(format=self.format, sha256=self.sha256, primary_configuration=self.sha256 == FROZEN_SHA256,
                    panel_genes=int(len(self.arrays["genes"])),
                    reference_genes=int(len(self.arrays["references"])), molecular_genes=int(len(self.arrays["molecular_genes"])),
                    clinical_input_fields=list(m["clinical_input_fields"]), horizons_months=[float(t) for t in self.arrays["times"][[0, -1]]],
                    development_n=m.get("development_n"), development_events=m.get("development_events"),
                    role=m.get("role"), training=m.get("training"), software=m.get("software"))


def _npy_bytes(arr):
    buf = io.BytesIO()
    np.lib.format.write_array(buf, np.ascontiguousarray(arr), allow_pickle=False)
    return buf.getvalue()


def save_model(path, arrays: dict, meta: dict) -> str:
    """Write a deterministic archive (sorted entries, fixed timestamps, fixed compression). Returns the file SHA-256."""
    miss = [k for k in REQUIRED if k != "meta" and k not in arrays]
    if miss:
        raise ModelFormatError(f"cannot save: missing arrays {miss}")
    meta = dict(meta)
    meta["format"] = FORMAT
    items = {k: np.asarray(v) for k, v in arrays.items() if k != "meta"}
    items["meta"] = np.array(json.dumps(meta, sort_keys=True))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(p, "w") as zf:
        for key in sorted(items):
            info = zipfile.ZipInfo(key + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            zf.writestr(info, _npy_bytes(items[key]), compresslevel=6)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_model(path) -> NilouModel:
    p = Path(path)
    if not p.is_file():
        raise ModelFormatError(f"model file not found: {p.name}")
    raw = p.read_bytes()
    try:
        z = np.load(io.BytesIO(raw), allow_pickle=False)
        arrays = {k: z[k] for k in z.files}
    except Exception as exc:                                     # noqa: BLE001
        raise ModelFormatError(f"{p.name} is not a readable model archive ({exc})") from exc
    miss = [k for k in REQUIRED if k not in arrays]
    if miss:
        raise ModelFormatError(f"{p.name}: missing entries {miss}")
    try:
        meta = json.loads(arrays.pop("meta").item())
    except Exception as exc:                                     # noqa: BLE001
        raise ModelFormatError(f"{p.name}: unreadable meta entry ({exc})") from exc
    missm = [k for k in META_REQUIRED if k not in meta]
    if missm:
        raise ModelFormatError(f"{p.name}: meta lacks {missm}")
    fmt = meta.get("format", LEGACY)
    if fmt not in (FORMAT, LEGACY):
        raise ModelFormatError(f"{p.name}: unsupported model format {fmt!r}")
    _check(arrays, meta, p.name)
    return NilouModel(arrays=arrays, meta=meta, sha256=hashlib.sha256(raw).hexdigest())


def _check(a, meta, name):
    na = len(meta["ordered_clinical_columns"]) + 1
    shapes = {"anchor": (na,), "anchor_only": (na,), "gene": (len(a["molecular_genes"]),), "baseline": (len(a["times"]),),
              "clinical_only_coef": (len(meta["clinical_only_columns"]),)}
    for k, s in shapes.items():
        if a[k].shape != s:
            raise ModelFormatError(f"{name}: array '{k}' has shape {a[k].shape}, expected {s}")
    for k in ("gene", "anchor", "anchor_only", "clinical_only_coef", "baseline", "times"):
        if not np.isfinite(a[k]).all():
            raise ModelFormatError(f"{name}: array '{k}' contains non-finite values")
    if len(set(a["genes"].tolist())) != len(a["genes"]):
        raise ModelFormatError(f"{name}: duplicated panel genes")
    panel = set(a["genes"].tolist())
    for k in ("references", "epi", "molecular_genes"):
        if not set(a[k].tolist()) <= panel:
            raise ModelFormatError(f"{name}: '{k}' contains genes outside the panel")
    for k in ("epi_mean", "epi_sd", "affine_slope", "affine_intercept", "teacher_shift", "score_intercept"):
        if not np.isfinite(meta[k]):
            raise ModelFormatError(f"{name}: meta['{k}'] is not finite")
    if meta["epi_sd"] <= 0 or meta["affine_slope"] <= 0:
        raise ModelFormatError(f"{name}: non-positive scale parameter")
