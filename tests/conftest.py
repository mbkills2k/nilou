"""Shared fixtures. Every test uses the deterministic synthetic tables of `nilou.synthetic` (no real data)."""
import numpy as np
import pandas as pd
import pytest

from nilou import Options, fit, load_model, prepare_training, save_model
from nilou.synthetic import make_synthetic

PANEL = 300                                    # small panel keeps the fits fast (the primary configuration uses 3,000 genes)


@pytest.fixture(scope="session")
def synth():
    return make_synthetic()


@pytest.fixture(scope="session")
def options():
    return Options(panel_size=PANEL)


@pytest.fixture(scope="session")
def training_data(synth):
    e, c, o = synth
    return prepare_training(e, c, o)


@pytest.fixture(scope="session")
def model(training_data, options, tmp_path_factory):
    fitted = fit(training_data, options)
    path = tmp_path_factory.mktemp("model") / "model.npz"
    save_model(path, fitted.arrays, fitted.meta)
    return load_model(path)


@pytest.fixture()
def tables(tmp_path):
    """Synthetic tables written as TSV files; returns the three paths in a dict."""
    from nilou.synthetic import write_synthetic
    return write_synthetic(tmp_path / "data")


def write_tsv(df, path):
    df.to_csv(path, sep="\t", lineterminator="\n")
    return path


@pytest.fixture()
def small_tables():
    """A tiny, hand-made set of tables for contract tests."""
    ids = ["s1", "s2", "s3", "s4"]
    expr = pd.DataFrame(np.arange(12, dtype=float).reshape(4, 3), index=pd.Index(ids, name="sample_id"), columns=["G1", "G2", "G3"])
    clin = pd.DataFrame(dict(age=[50., 60., 70., 80.], male=[1., 0., 1., 0.], late_stage=[0., 1., np.nan, 1.], hpvp=[np.nan] * 4,
                             site_oral=[1., 0., 0., 0.], site_oropharynx=[0., 1., 0., 0.], site_larynx=[0., 0., 1., 0.],
                             site_hypopharynx=[0., 0., 0., 1.], site_blank=[0., 0., 0., 0.]), index=expr.index)
    outc = pd.DataFrame(dict(time_months=[10., 20., 30., 40.], event=[1., 0., 1., 1.], source_group=["A", "A", "B", "B"],
                             cohort=["a1", "a1", "b1", "b1"]), index=expr.index)
    return expr, clin, outc
