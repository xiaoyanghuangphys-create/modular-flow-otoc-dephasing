"""Probe the global dynamics at the independent static finite-size crossings."""
import argparse
import csv
import hashlib
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from modular_otoc.dynamics import PairSpectrum
from modular_otoc.probabilities import probabilities


def first_arrival(spec, eta, max_time):
    # Begin at the rigorous quadratic lower bound. Refine all candidate intervals.
    t = min(np.sqrt(2 * eta / spec.chi), max_time)
    times, cs = [0.], [0.]
    while True:
        c = spec.evaluate([t])["C"][0]
        times.append(t)
        cs.append(c)
        if c >= eta or t >= max_time:
            break
        t = min(1.35 * t, max_time)
    return spec.arrival(eta, "C", np.array(times), np.array(cs))


def run_case(L, p, alpha, cfg):
    prob = probabilities(L, p, alpha)
    records = []
    for r in cfg["separations"]:
        i = (L - 2 - r) // 2
        spec = PairSpectrum.from_probabilities(prob, 1 << (i+r), 1 << i)
        low, high, status = first_arrival(spec, cfg["threshold"], cfg["max_time"])
        records.append(dict(L=L, alpha=alpha, p=p, r=r, i=i, j=i+r,
                            chi=spec.chi, chi_reg=spec.chi_reg,
                            omega_w=spec.omega_w, threshold=cfg["threshold"],
                            lo=low, hi=high, status=status))
    return records


def compute(cfg, results):
    start = time.perf_counter()
    cache = results / ".crossover-cache"
    cache.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    rows = []
    for alpha, noise in cfg["noise_by_alpha"].items():
        for L in cfg["sizes"]:
            for p in noise:
                path = cache / f"{digest}-{alpha}-{L}-{p}.json"
                if not path.exists():
                    data = run_case(L, p, float(alpha), cfg)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(data))
                    tmp.replace(path)
                rows.extend(json.loads(path.read_text()))
    (results/"data").mkdir(exist_ok=True)
    with (results / "data/crossover.csv").open("w") as handle:
        writer = csv.DictWriter(handle, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    meta = dict(cases=len(rows)//len(cfg["separations"]), rows=len(rows), elapsed_s=time.perf_counter()-start,
                peak_rss_mib=rss/(1024**2 if platform.system()=="Darwin" else 1024))
    (results/"logs").mkdir(exist_ok=True)
    (results/"logs/crossover.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (results / "data/crossover.csv").open() as handle:
        dyn = list(csv.DictReader(handle))
    with (results / "data/static_spin.csv").open() as handle:
        static = list(csv.DictReader(handle))
    with (results / "data/static_crossings.csv").open() as handle:
        crossings = list(csv.DictReader(handle))
    fig, axes = plt.subplots(2, 3, figsize=(11.5,6.4), constrained_layout=True)
    for row, alpha in enumerate(["1.25", "1.75"]):
        for L, col in zip([12,16,20], ["#677990","#16735c","#aa453a"]):
            pair = {int(r): sorted([x for x in dyn if x["alpha"] == alpha and int(x["L"]) == L and int(x["r"])==r],
                                   key=lambda x:float(x["p"])) for r in [2,6]}
            noise = [float(x["p"]) for x in pair[6]]
            matched = {float(x["p"]):x for x in static if x["alpha"]==alpha and int(x["L"])==L and int(x["r"])==L//2}
            axes[row,0].plot(noise,[float(matched[p]["root_fidelity"]) for p in noise], ".-", color=col,label=f"L = {L}")
            axes[row,0].plot(noise,[float(matched[p]["renyi2"]) for p in noise], ".--", color=col)
            axes[row,1].plot(noise, [float(y["chi"])/float(x["chi"]) for x,y in zip(pair[2],pair[6])],".-",color=col)
            times = [0.5*(float(x["hi"])+float(x["lo"])) if x["status"]=="bracket" else np.nan for x in pair[6]]
            axes[row,2].plot(noise,times,".-",color=col)
        for band in crossings:
            if band["alpha"] == alpha and int(band["L_large"]) == 20:
                for ax in axes[row]:
                    ax.axvspan(float(band["bracket_lo"]), float(band["bracket_hi"]), color="gray", alpha=.14, lw=0)
        for ax in axes[row]:
            ax.set_xlabel(f"Noise probability p  (α = {alpha})")
            ax.grid(alpha=.2)
        axes[row,0].set_ylabel("Correlator at r = L/2")
        axes[row,1].set_ylabel(r"$\chi(r=6)/\chi(r=2)$")
        axes[row,2].set_ylabel(r"$s_{0.1}$ at $r=6$")
        axes[row,1].set_yscale("log")
        axes[row,2].set_yscale("log")
    axes[0,0].set_title("Root fidelity (solid), Rényi-2 (dashed)")
    axes[0,1].set_title("Relative curvature")
    axes[0,2].set_title("First commutator crossing")
    axes[0,0].legend(fontsize=8)
    (results/"figures").mkdir(exist_ok=True)
    for ext in ["png","pdf"]:
        fig.savefig(results/"figures"/("crossover."+ext), dpi=180, metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=["data","plot","all"], default="all")
    parser.add_argument("--config", type=Path, default=ROOT/"configs/crossover.json")
    parser.add_argument("--out", type=Path, default=ROOT/"results")
    args = parser.parse_args()
    if args.action in ("data","all"):
        compute(json.loads(args.config.read_text()), args.out)
    if args.action in ("plot","all"):
        plot(args.out)
