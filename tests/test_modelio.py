import json
import zipfile

import numpy as np
import pytest

from nilou.errors import ModelFormatError
from nilou.modelio import FORMAT, FROZEN_SHA256, LEGACY, load_model, save_model


def test_frozen_checksum_constant_is_a_sha256():
    assert len(FROZEN_SHA256) == 64 and int(FROZEN_SHA256, 16) >= 0


def test_roundtrip_and_deterministic_bytes(model, tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    sha_a = save_model(a, model.arrays, model.meta)
    sha_b = save_model(b, model.arrays, model.meta)
    assert sha_a == sha_b and a.read_bytes() == b.read_bytes()
    back = load_model(a)
    assert back.sha256 == sha_a and back.format == FORMAT
    for k, v in model.arrays.items():
        np.testing.assert_array_equal(back.arrays[k], v)
    assert back.meta["score_intercept"] == model.meta["score_intercept"]


def test_a_changed_coefficient_changes_the_checksum(model, tmp_path):
    arrays = {k: v.copy() for k, v in model.arrays.items()}
    arrays["gene"][0] += 1e-9
    assert save_model(tmp_path / "x.npz", arrays, model.meta) != save_model(tmp_path / "y.npz", model.arrays, model.meta)


def test_card_has_no_coefficients(model):
    card = model.card()
    assert card["primary_configuration"] is False and card["sha256"] == model.sha256
    text = json.dumps(card, default=str)
    assert not any(k in card for k in ("gene", "anchor", "baseline", "anchor_only", "clinical_only_coef"))
    assert str(model.arrays["gene"][0]) not in text
    assert card["panel_genes"] == len(model.panel_genes) == 300


def test_unreadable_and_missing_files(tmp_path):
    with pytest.raises(ModelFormatError, match="not found"):
        load_model(tmp_path / "none.npz")
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not an archive")
    with pytest.raises(ModelFormatError, match="not a readable"):
        load_model(bad)


def _rewrite(src, dst, drop=None, replace=None):
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w") as zo:
        for item in zi.infolist():
            name = item.filename[:-4]
            if name == drop:
                continue
            data = zi.read(item.filename)
            if replace and name in replace:
                data = replace[name](data)
            zo.writestr(item, data)


def test_missing_array_is_detected(model, tmp_path):
    src = tmp_path / "m.npz"
    save_model(src, model.arrays, model.meta)
    _rewrite(src, tmp_path / "m2.npz", drop="baseline")
    with pytest.raises(ModelFormatError, match="missing entries"):
        load_model(tmp_path / "m2.npz")


def test_inconsistent_arrays_are_detected(model, tmp_path):
    for key, mutate, message in (("gene", lambda a: a[:-1], "shape"), ("baseline", lambda a: np.r_[a[:-1], np.nan], "non-finite"),
                                 ("references", lambda a: np.append(a[:-1], "NOT_A_PANEL_GENE"), "outside the panel")):
        arrays = {k: v.copy() for k, v in model.arrays.items()}
        arrays[key] = mutate(arrays[key])
        path = tmp_path / f"{key}.npz"
        save_model(path, arrays, model.meta)
        with pytest.raises(ModelFormatError, match=message):
            load_model(path)


def test_scale_parameters_must_be_positive(model, tmp_path):
    meta = dict(model.meta, affine_slope=-1.0)
    save_model(tmp_path / "s.npz", model.arrays, meta)
    with pytest.raises(ModelFormatError, match="non-positive"):
        load_model(tmp_path / "s.npz")


def test_files_without_a_format_entry_load_as_legacy(model, tmp_path):
    src = tmp_path / "m.npz"
    save_model(src, model.arrays, model.meta)

    def strip(data):
        import io
        arr = np.lib.format.read_array(io.BytesIO(data), allow_pickle=False)
        meta = json.loads(arr.item())
        meta.pop("format")
        out = io.BytesIO()
        np.lib.format.write_array(out, np.array(json.dumps(meta, sort_keys=True)), allow_pickle=False)
        return out.getvalue()

    _rewrite(src, tmp_path / "legacy.npz", replace={"meta": strip})
    legacy = load_model(tmp_path / "legacy.npz")
    assert legacy.format == LEGACY
    np.testing.assert_array_equal(legacy.arrays["gene"], model.arrays["gene"])


def test_unsupported_format_is_rejected(model, tmp_path):
    src = tmp_path / "m.npz"
    save_model(src, model.arrays, model.meta)

    def other(data):
        import io
        arr = np.lib.format.read_array(io.BytesIO(data), allow_pickle=False)
        meta = json.loads(arr.item())
        meta["format"] = "nilou-model/99"
        out = io.BytesIO()
        np.lib.format.write_array(out, np.array(json.dumps(meta)), allow_pickle=False)
        return out.getvalue()

    _rewrite(src, tmp_path / "v99.npz", replace={"meta": other})
    with pytest.raises(ModelFormatError, match="unsupported model format"):
        load_model(tmp_path / "v99.npz")
