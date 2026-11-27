"""Generate or replot the polynomial-size nearest-neighbor window benchmark."""
import argparse
import csv
import json
import platform
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from modular_otoc.windows import window_pair


def compute(cfg, outfile):
    start = perf_counter()
    rows = []
    for p in cfg["noise"]:
        for width in cfg["widths"]:
            r = cfg["separation"]
            for label, left in (("center", (width - 1 - r) // 2), ("pinned", cfg["pinned_site"])):
                s = cfg["scaled_time"] / width
                values = window_pair(width, left, left + r, p, s)
                rows.append(dict(p=p, m=width, geometry=label, u=left, v=left+r, s=s, **values))
    outfile.parent.mkdir(exist_ok=True, parents=True)
    with outfile.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(rows=len(rows), seconds=perf_counter()-start,
                peak_rss_mib=rss/(1024**2 if platform.system()=="Darwin" else 1024),
                max_mass_error=max(abs(row["mass_error"]) for row in rows))


def plot(cfg, outfile, figures):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = np.genfromtxt(outfile, delimiter=",", names=True, encoding="utf-8", dtype=None)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True)
    for p, color in zip([0.1, 0.2, 0.3, 0.4], ["#225da1", "#b33e39", "#197458", "#8b62a1"]):
        center = data[(data["p"] == p) & (data["geometry"] == "center")]
        pinned = data[(data["p"] == p) & (data["geometry"] == "pinned")]
        m = center["m"]
        h, mu = 0.5*np.log((1-p)/p), 1-2*p
        ax[0].plot(m, np.sqrt(center["chi"])/m, ".-", color=color, label=f"p = {p:g}")
        ax[0].axhline(2*h*mu, color=color, ls=":", lw=1)
        ax[1].plot(m, np.sqrt(pinned["chi"]), ".-", color=color)
        length = cfg["pinned_site"] + 1
        ax[1].axhline(4*h*np.sqrt(length*(1-mu**2)+(length*mu)**2), color=color, ls=":", lw=1)
        ax[2].plot(m, center["C"], ".-", color=color)
        ax[2].axhline(1-np.cos(2*h*mu*cfg["scaled_time"]), color=color, ls=":", lw=1)
    ax[0].set_ylabel(r"$\sqrt{\chi}/m$")
    ax[1].set_ylabel(r"$\sqrt{\chi}$")
    ax[2].set_ylabel(r"$C(s=1/m)$")
    ax[0].set_title("Probes at window center")
    ax[1].set_title("Sites 1 and 3 from left")
    ax[2].set_title("Centered, scaled time")
    ax[0].legend(fontsize=8)
    for panel in ax:
        panel.set(xscale="log", xlabel="Window width $m$ (sites)")
        panel.grid(alpha=.18)
    figures.mkdir(exist_ok=True, parents=True)
    for ext in ("png","pdf"):
        fig.savefig(figures / ("window_scaling."+ext), dpi=180, metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=["data","plot","all"], default="all")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/windows.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    out = args.out / "data/window_scaling.csv"
    if args.action in ("data", "all"):
        log = compute(cfg, out)
        (args.out / "logs").mkdir(exist_ok=True, parents=True)
        (args.out / "logs/window_scaling.json").write_text(json.dumps(log, indent=2)+"\n")
        print(log)
    if args.action in ("plot", "all"):
        plot(cfg, out, args.out / "figures")
