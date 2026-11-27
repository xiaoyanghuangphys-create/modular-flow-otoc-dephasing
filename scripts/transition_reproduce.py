"""Regenerate the follow-up release in a new directory, optionally comparing all saved data and figures."""
import argparse
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from itertools import zip_longest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results" / "transition"
# The comparison driver records independent static brackets before its dynamical step.
# Plotting and spectrum export consume only finished upstream tables.
STEPS = (
    "transition_nn", "transition_endpoint", "transition_static", "transition_comparison",
    "transition_bounds", "transition_pl", "transition_pl_sizes", "transition_pl_fits",
    "transition_static_plot", "transition_pl_plot", "transition_spectra", "transition_manifest",
)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def same_cell(actual, expected):
    if actual == expected:
        return True
    try:
        a, b = Decimal(actual), Decimal(expected)
    except InvalidOperation:
        return False
    if a.is_nan() or b.is_nan():
        return a.is_nan() and b.is_nan()
    return a == b


def compare_file(actual, expected):
    if digest(actual) == digest(expected):
        return "byte-identical"
    if actual.suffix == ".csv":
        with actual.open(newline="") as f, expected.open(newline="") as ref:
            for idx, (row, other) in enumerate(zip_longest(csv.reader(f), csv.reader(ref)), 1):
                if row is None or other is None or len(row) != len(other):
                    raise ValueError(f"CSV structure differs at record {idx}")
                for j, (a, b) in enumerate(zip(row, other), 1):
                    if not same_cell(a, b):
                        raise ValueError(f"CSV record {idx}, column {j}: {a!r} vs {b!r}")
        return "equal CSV values; encoding, record endings or numeric spelling differs"
    if actual.suffix == ".npz":
        with np.load(actual, allow_pickle=False) as new, np.load(expected, allow_pickle=False) as ref:
            if set(new.files) != set(ref.files):
                raise ValueError("NPZ member names differ")
            for key in sorted(ref.files):
                a, b = new[key], ref[key]
                if a.shape != b.shape or a.dtype != b.dtype:
                    raise ValueError(f"NPZ member shape or dtype differs: {key}")
                np.testing.assert_array_equal(a, b, err_msg=f"NPZ member {key}")
        return "equal NPZ members; container encoding differs"
    if actual.suffix == ".png":
        with Image.open(actual) as new, Image.open(expected) as ref:
            a, b = new.convert("RGBA"), ref.convert("RGBA")
            if a.size != b.size or a.tobytes() != b.tobytes():
                raise ValueError("rendered PNG pixels or dimensions differ")
        return "identical rendered pixels; PNG metadata or encoding differs"
    if actual.suffix == ".pdf":
        a, b = actual.read_bytes(), expected.read_bytes()
        dates = rb"/(?:CreationDate|ModDate)\s*\([^)]*\)"
        if re.sub(dates, b"", a) == re.sub(dates, b"", b):
            return "equal PDF streams after removing creation/modification timestamps"
        metadata = rb"/(?:CreationDate|ModDate|Producer|Creator)\s*\([^)]*\)"
        details = [(tag, re.findall(metadata, val)) for tag, val in (("new", a), ("reference", b))]
        raise ValueError(f"PDF content differs beyond date metadata; rendering metadata {details}")
    raise ValueError("file bytes differ")


def compare_output(out, reference):
    checks = {}
    for folder, suffixes in (("data", {".csv", ".npz"}), ("figures", {".pdf", ".png"})):
        expected = {f.name for f in (reference / folder).iterdir() if f.is_file() and f.suffix in suffixes}
        actual = {f.name for f in (out / folder).iterdir() if f.is_file() and f.suffix in suffixes}
        if actual != expected:
            raise ValueError(f"{folder}: missing {sorted(expected-actual)}, unexpected {sorted(actual-expected)}")
        for name in sorted(expected):
            try:
                checks[f"{folder}/{name}"] = compare_file(out / folder / name, reference / folder / name)
            except (ValueError, AssertionError) as exc:
                raise ValueError(f"{folder}/{name}: {exc}") from exc
    return checks


def reproduce(out, check_reference=False):
    out = out.resolve()
    if out == REFERENCE or REFERENCE in out.parents:
        raise ValueError("Choose a new directory outside the saved reference results.")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("The output directory must be new or empty.")
    (out / "logs").mkdir()
    env = os.environ.copy()
    env.update(PYTHONPATH=str(ROOT / "src"), MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    env.setdefault("MPLCONFIGDIR", str(out / ".mplconfig"))
    audit = dict(python=platform.python_version(), platform=platform.system()+" "+platform.machine(),
                 stochastic_seed=None, steps=[])
    try:
        for script in STEPS:
            print(f"Running {script}", flush=True)
            start = time.perf_counter()
            subprocess.run([sys.executable, str(ROOT / "scripts" / (script + ".py")), "--out", str(out)],
                           cwd=ROOT, env=env, check=True)
            audit["steps"].append(dict(script=script, seconds=time.perf_counter()-start))
        if check_reference:
            checks = compare_output(out, REFERENCE)
            audit["comparisons"] = checks
            exact = sum(s=="byte-identical" for s in checks.values())
            print(f"Compared {len(checks)} data and figure files: {exact} byte-identical, "
                  f"{len(checks)-exact} with equivalent contents.")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        audit["error"] = str(exc)
        raise
    finally:
        (out / "logs/reproduction_report.json").write_text(json.dumps(audit, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New or empty destination")
    parser.add_argument("--check-reference", action="store_true",
                        help="Compare data and figures to the saved release, excluding timing logs")
    args = parser.parse_args()
    reproduce(args.out, args.check_reference)
