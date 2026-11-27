"""Inventory or export exact, signed, unbinned global PL phase distributions.

Digest format v1. Three concatenated C-contiguous little-endian float64 arrays
in the order phase, state_weight, regulated_weight. For each field, orbit
representatives occur first in ascending integer order, followed by their
opposite orientations in the same order. Each quartet contributes masses
p_plus/p_minus for the state and reg_mass/2 for either regulated orientation.
Repeated, tied and signed-zero frequencies are retained. Degenerate masks use
the multiplicities corrected in PairSpectrum. The two halves have n_orbits
entries each. SHA-256 covers only the three arrays, with no archive header.

The census regenerates all cases while retaining only one state vector. A
selected row can be written as an ordinary .npz containing those three arrays.
"""
import argparse
import csv
import hashlib
import json
import platform
import resource
import sys
import time
import warnings
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from modular_otoc.dynamics import PairSpectrum
from modular_otoc.probabilities import probabilities

FILES = {"main":"pl_summary.csv","extension":"pl_size_extension.csv"}
FIELDS = ("phase","state_weight","regulated_weight")
FORMAT = "signed-orbits-f64le-v1"


def signed_fields(delta, plus, minus, regulated):
    """Yield a name and its two orientation blocks, without stacking a large table."""
    yield "phase", delta, -delta
    yield "state_weight", plus, minus
    half = regulated*.5
    yield "regulated_weight", half, half


def digest(fields):
    total=hashlib.sha256()
    for _, first, second in fields:
        for block in (first,second):
            total.update(np.ascontiguousarray(block,dtype="<f8"))
    return total.hexdigest()


def blocks(spec):
    return signed_fields(spec.delta,spec.p_plus,spec.p_minus,spec.reg_mass)


def state_key(item):
    _,row=item
    return int(row["L"]),float(row["alpha"]),float(row["p"])


def input_rows(root, source):
    with (root/"data"/FILES[source]).open(newline="") as f:
        for n,row in enumerate(csv.DictReader(f)):
            if source == "main" and int(row["row"]) != n:
                raise ValueError(f"Unexpected primary row number {n}")
            yield n,row


def measure(prob, a, b):
    spec=PairSpectrum.from_probabilities(prob,a,b)
    return dict(n_orbits=spec.delta.size, signed_atoms=2*spec.delta.size,
                sha256=digest(blocks(spec))),spec


def check_observables(values, row, label):
    """Compare the baseline and RMS phase scales, including near-uniform states."""
    base,chi,chi_reg=values
    np.testing.assert_allclose(base,float(row["baseline"]),rtol=4e-12,atol=1e-15,err_msg=label)
    np.testing.assert_allclose(np.sqrt([chi,chi_reg]),
            np.sqrt([float(row["chi"]),float(row["chi_reg"])]),rtol=4e-12,atol=2e-13,err_msg=label)


def census(out):
    directory=out/"data"
    log_dir=out/"logs"
    log_dir.mkdir(parents=True,exist_ok=True)
    path=directory/"pl_spectrum_index.csv"
    start=time.perf_counter()
    states,atoms,by_source,checked,unique=0,0,{},0,0
    archive_differences=0
    with ExitStack() as files:
        handle=files.enter_context(path.with_suffix(".tmp").open("w",newline=""))
        archive=files.enter_context(np.load(directory/"pl_spectra.npz",allow_pickle=False))
        labels=archive["labels"].tolist()
        channels=[labels.index(k) for k in ("delta","p_plus","p_minus","reg_mass")]
        writer=csv.DictWriter(handle,["source","row","L","alpha","p","mask_w","mask_v","family",
                                     "placement","r","n_orbits","signed_atoms","sha256"],lineterminator="\n")
        writer.writeheader()
        for source, filename in FILES.items():
            if source=="extension" and not (directory/filename).is_file():
                continue
            count=0
            for (L,alpha,p),group in groupby(input_rows(out,source),state_key):
                prob=probabilities(L,p,alpha)
                states+=1
                cache={}
                for n,row in group:
                    a,b=int(row["mask_w"]),int(row["mask_v"])
                    if (a,b) not in cache:
                        info,spec=measure(prob,a,b)
                        cache[a,b]=info,spec.baseline,spec.chi,spec.chi_reg
                        del spec
                        unique+=1
                    info,*observables=cache[a,b]
                    check_observables(observables,row,f"phase mismatch at {source}:{n}")
                    if source=="main" and int(row["full_spectrum_saved"]):
                        stored=archive[f"row_{n}"]
                        if digest(signed_fields(*(stored[i] for i in channels))) != info["sha256"]:
                            # Different numerical libraries can shift last bits while
                            # retaining the same physical law. Record such cases.
                            fresh=PairSpectrum.from_probabilities(prob,a,b)
                            for i,values in zip(channels,(fresh.delta,fresh.p_plus,fresh.p_minus,fresh.reg_mass)):
                                atol=2e-13 if i==channels[0] else 1e-300
                                np.testing.assert_allclose(stored[i],values,rtol=4e-12,atol=atol)
                            del fresh
                            archive_differences+=1
                        checked+=1
                    writer.writerow(dict(source=source,row=n,L=L,alpha=alpha,p=p,mask_w=a,mask_v=b,
                                         family=row["family"],placement=row.get("placement","center"),
                                         r=row["r"],**info))
                    count+=1
                    atoms+=info["signed_atoms"]
            by_source[source]=count
    path.with_suffix(".tmp").replace(path)
    meta=dict(format=FORMAT,field_order=FIELDS,float_format="IEEE754 binary64 little endian",
              orientation_order="all ascending orbit representatives, then opposite orientations in same order",
              hash="sha256 of concatenated fields; exact float bits including signed zero",
              rows=by_source,states=states,distinct_state_mask_pairs=unique,
              signed_atoms_including_duplicate_cases=atoms,uncompressed_field_bytes=24*atoms,
              verified_detailed_archives=checked,non_bitwise_archives=archive_differences,elapsed_seconds=time.perf_counter()-start,
              peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=="darwin" else 1024),
              python=platform.python_version(),numpy=np.__version__,platform=platform.system()+" "+platform.machine(),
              seed=None)
    (log_dir/"pl_spectrum_index.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps(meta))


def export(out, selector, save_path):
    source,number=selector.split(":")
    if source not in FILES:
        raise ValueError("select main:<row> or extension:<row>")
    n=int(number)
    row=next((row for i,row in input_rows(out,source) if i==n),None)
    if row is None:
        raise ValueError(f"row out of range: {selector}")
    key=state_key((n,row))
    prob=probabilities(key[0],key[2],key[1])
    info,spec=measure(prob,int(row["mask_w"]),int(row["mask_v"]))
    index=out/"data/pl_spectrum_index.csv"
    if index.is_file():
        with index.open(newline="") as f:
            ref=next((r for r in csv.DictReader(f) if r["source"]==source and int(r["row"])==n),None)
        if ref is None:
            raise ValueError(f"missing census entry for {selector}")
        if ref["sha256"] != info["sha256"]:
            check_observables((spec.baseline,spec.chi,spec.chi_reg),row,selector)
            warnings.warn(f"{selector}: expected {ref['sha256']}, recomputed {info['sha256']}; "
                          "export uses local floating-point values. Check the platform and backend.")
    arrays={k:np.ascontiguousarray(np.concatenate((a,b)),dtype="<f8") for k,a,b in blocks(spec)}
    with save_path.open("wb") as f:
        np.savez_compressed(f,**arrays)
    print(selector,info["sha256"],info["signed_atoms"],"signed atoms")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out",type=Path,default=ROOT/"results/transition")
    parser.add_argument("--export",metavar="SOURCE:ROW")
    parser.add_argument("--file",type=Path)
    args=parser.parse_args()
    if args.export is None:
        if args.file is not None: parser.error("--file requires --export")
        census(args.out)
    else:
        if args.file is None: parser.error("--export requires --file")
        export(args.out,args.export,args.file)
