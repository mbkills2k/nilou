"""Deterministic end-to-end run of the nilou command-line tool on synthetic data.

The sequence is: synthetic, validate-input, preprocess, train, model-info, predict (refused without a flag, then accepted for
a model trained here), evaluate and benchmark. It is executed twice in separate directories; the two runs must give
byte-identical files. The script prints the SHA-256 checksum of every output so that a run can be compared with the
reproducibility manifest (checksums depend on the versions of NumPy, SciPy and pandas; the manifest records them).

    python examples/run_synthetic_example.py [--manifest-out FILE]

The synthetic tables are random numbers and bear no relation to any patient.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

PANEL = "300"
BOOTSTRAP = "100"


def nilou(*args: str, expect: int = 0) -> subprocess.CompletedProcess:
    proc = subprocess.run([sys.executable, "-m", "nilou", "--quiet", *args], capture_output=True, text=True)
    if proc.returncode != expect:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise SystemExit(f"nilou {args[0]} returned {proc.returncode}, expected {expect}")
    return proc


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pipeline(work: Path) -> dict:
    data, model, out = work / "data", work / "model", work / "out"
    tables = ["--expression", str(data / "expression.tsv"), "--clinical", str(data / "clinical.tsv")]
    outcomes = ["--outcomes", str(data / "outcomes.tsv")]
    nilou("synthetic", "--out", str(data))
    nilou("validate-input", *tables, *outcomes, "--training", "--report", str(out / "validate.json"))
    nilou("preprocess", *tables, *outcomes, "--out", str(work / "preprocessed"))
    nilou("train", *tables, *outcomes, "--panel-size", PANEL, "--out", str(model / "model.npz"))
    info = json.loads(nilou("model-info", str(model / "model.npz")).stdout)
    assert info["primary_configuration"] is False and info["panel_genes"] == int(PANEL)
    predict = ["predict", "--model", str(model / "model.npz"), *tables, "--out", str(out / "predictions.tsv")]
    nilou(*predict, expect=3)                                           # a model other than the primary one is refused
    nilou(*predict, "--survival-out", str(out / "survival.tsv"), "--allow-custom-model")
    nilou("evaluate", "--predictions", str(out / "predictions.tsv"), *outcomes, "--survival", str(out / "survival.tsv"),
          "--baselines", "clinical_and_biology,clinical_only", "--bootstrap", BOOTSTRAP, "--out", str(out / "evaluation"))
    nilou("benchmark", *tables, *outcomes, "--panel-size", PANEL, "--bootstrap", BOOTSTRAP, "--out", str(out / "benchmark"))
    return {str(p.relative_to(work)).replace("\\", "/"): sha256(p) for p in sorted(work.rglob("*")) if p.is_file()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest-out", help="write the checksums of the outputs as JSON")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        first, second = pipeline(Path(a)), pipeline(Path(b))
        study = (Path(a) / "out" / "benchmark" / "study_equal_metrics.tsv").read_text().splitlines()
    if first != second:
        for k in sorted(set(first) | set(second)):
            if first.get(k) != second.get(k):
                print(f"DIFFERENT: {k}")
        raise SystemExit("the two runs differ")
    for k, v in first.items():
        print(f"{v}  {k}")
    print("\nstudy-equal metrics of the synthetic benchmark:")
    print("\n".join("  " + line.replace("\t", "  ") for line in study))
    print(f"\n{len(first)} files; two runs in separate directories gave identical files")
    if args.manifest_out:
        Path(args.manifest_out).write_text(json.dumps(first, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
