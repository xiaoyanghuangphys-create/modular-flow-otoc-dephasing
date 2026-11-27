"""Verify saved numerical consistency, figure provenance and report links."""
import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]


def check_curves(data):
    by_size = defaultdict(list)
    with (data/"dyn_summary.csv").open() as f:
        for row in csv.DictReader(f):
            by_size[int(row["L"])].append(row)
    total = 0
    for size, rows in by_size.items():
        with np.load(data/f"dyn_curves_L{size}.npz", allow_pickle=False) as bundle:
            obs = list(bundle["observables"])
            curves = bundle["curves"]
            times = bundle["times"]
        assert times[0] == 0 and np.all(np.diff(times)>0)
        assert curves.shape == (len(rows),len(obs),len(times))
        assert np.isfinite(curves).all()
        for i, row in enumerate(rows):
            assert int(row["curve_row"])==i
            c,d,raw,conn = [curves[i,obs.index(k)] for k in ("C","D","raw","connected")]
            assert c[0] == d[0] == 0 and np.min([c,d]) >= 0 and np.max([c,d]) <= 2+1e-12
            np.testing.assert_allclose(raw,float(row["baseline"])*(1-d),atol=2e-14,rtol=1e-14)
            np.testing.assert_allclose(conn,raw-float(row["a_w"])*float(row["a_v"]),atol=2e-14,rtol=1e-14)
            if row["frozen_theorem"] == "1":
                assert np.count_nonzero(c)+np.count_nonzero(d) == 0
        total += len(rows)
    assert total
    print(f"{total} curve rows verified against baselines, subtractions, and proven zeros")
    with (data/"static_information.csv").open() as f:
        infos = list(csv.DictReader(f))
    for row in infos:
        L,left,a,b,c,right = [int(row[k]) for k in ("L","left","a","b","c","right")]
        assert L == left + a + b + c + right and min(a,b,c)>=1
        assert (left==right==0) if row["geometry"]=="G1" else (min(left,right)>=1)
        for k in ("mi","cmi"):
            val=float(row[k])
            assert np.isfinite(val) and val >= -1e-25
            assert abs(val-float(row[k+"_entropy"])) < 2e-11
            if row[k+"_exact_zero"] == "1":
                assert abs(val) < 1e-20
    print(f"{len(infos)} matched information rows verified")


def check_release():
    manifest = json.loads((root/"results/manifest.json").read_text())
    for name, spec in manifest["datasets"].items():
        assert hashlib.sha256((root/"results/data"/name).read_bytes()).hexdigest()==spec["sha256"], name
    for spec in manifest["figures"].values():
        for name, digest in spec["files"].items():
            assert hashlib.sha256((root/"results/figures"/name).read_bytes()).hexdigest()==digest, name
    counted = 0
    for doc in [root/"README.md", root/"report/report.md"]:
        doc_text = doc.read_text()
        for link in re.findall(r'\[[^\]\n]*\]\(([^)\n]+)\)', doc_text):
            if not link.startswith(("https://", "http://", "#")):
                assert (doc.parent/link.split("#")[0]).exists(), (doc,link)
                counted += 1
        assert sum(line.strip()=="$$" for line in doc_text.splitlines()) % 2 == 0
        assert sum(line.startswith(chr(96)*3) for line in doc_text.splitlines()) % 2 == 0
    report = (root/"report/report.md").read_text()
    for figure in manifest["figures"]:
        assert f"../results/figures/{figure}.png" in report, figure
    print(f"{len(manifest['datasets'])} dataset hashes, {len(manifest['figures'])} figure families and {counted} local document links verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=root/"results")
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    check_curves(args.results/"data")
    if not args.data_only:
        check_release()
