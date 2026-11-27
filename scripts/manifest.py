"""Record exact plot inputs, generation commands and SHA-256 hashes for this release."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
data = root / "results/data"
figures = root / "results/figures"
static = "python scripts/run_static.py"
static_plot = "python scripts/plot_static.py"
dynamic = "PYTHONPATH=src python scripts/run_dynamics.py"
dynamic_fit = "PYTHONPATH=src python scripts/analyze_dynamics.py"
dynamic_plot = "PYTHONPATH=src python scripts/plot_dynamics.py"
base_d, base_s = "configs/dynamics.json", "configs/static.json"
# Input filenames identify the exact tables consumed to draw each panel.
groups = {
    "static_asymptotics": ["static_benchmark.csv", "static_bulk.csv"],
    "static_order": ["static_spin.csv"],
    "static_crossings": ["static_spin.csv"],
    "static_information_nn": ["static_information.csv"],
    "static_information_power": ["static_information.csv"],
    "static_padding": ["static_information.csv"],
    "dyn_curvature": ["dyn_summary.csv"],
    "dyn_phases": ["dyn_histograms.csv", "dyn_summary.csv"],
    "dyn_maps": ["dyn_curves_L16.npz", "dyn_summary.csv"],
    "dyn_profiles": ["dyn_curves_L16.npz", "dyn_summary.csv"],
    "dyn_clocks": ["dyn_curves_L16.npz", "dyn_summary.csv"],
    "dyn_fronts": ["dyn_curves_L16.npz", "dyn_thresholds.csv", "dyn_summary.csv"],
    "dyn_subsystem": ["dyn_curves_L16.npz", "dyn_summary.csv"],
    "dyn_joint": ["dyn_summary.csv", "dyn_thresholds.csv", "static_spin.csv", "static_information.csv"],
    "crossover": ["crossover.csv", "static_spin.csv", "static_crossings.csv"],
    "window_scaling": ["window_scaling.csv"],
    "bulk_windows": ["bulk_windows.csv"],
}
if set(groups) != {f.stem for f in figures.glob("*.png")}:
    raise ValueError("Figure manifest does not match the rendered PNGs.")


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def generated_by(f):
    if f.name.startswith("static_"):
        return ([base_s], static_plot if f.stem in {"static_bulk_fits","static_crossings"} else static)
    if f.name.startswith("dyn_"):
        return ([base_d], dynamic_fit if f.stem == "dyn_fits" else dynamic)
    if f.stem == "bulk_windows":
        return (["configs/bulk.json"], "python scripts/bulk.py data")
    if f.stem == "crossover":
        return (["configs/crossover.json"], "python scripts/crossover.py data")
    if f.stem == "window_scaling":
        return (["configs/windows.json"], "python scripts/window_scaling.py data")
    raise ValueError(f)


datasets = {}
for file in sorted(data.iterdir()):
    cfg, cmd = generated_by(file)
    datasets[file.name] = dict(config=cfg, command=cmd, sha256=sha(file))
for name, source_names in {
    "static_crossings.csv": ["static_spin.csv"],
    "static_bulk_fits.csv": ["static_bulk.csv"],
    "dyn_fits.csv": ["dyn_summary.csv", "dyn_thresholds.csv"],
}.items():
    datasets[name]["input_datasets"] = source_names
plot_map = {}
for stem, inputs in groups.items():
    cfg = sorted({conf for f in inputs for conf in datasets[f]["config"]})
    if stem == "bulk_windows":
        plot = "python scripts/bulk.py plot"
    elif stem == "crossover":
        plot = "python scripts/crossover.py plot"
    elif stem == "window_scaling":
        plot = "python scripts/window_scaling.py plot"
    else:
        plot = static_plot if stem.startswith("static_") else dynamic_plot
    plot_map[stem] = dict(datasets=inputs, configs=cfg, plot_command=plot,
                         files={f.name:sha(f) for f in sorted(figures.glob(stem+".*"))})
tables = {
    "Unscaled symmetry-probe crossings": ["static_crossings.csv"],
    "Crossing brackets, curvature ratios and first arrival": ["static_crossings.csv","crossover.csv"],
    "Finite exterior versus infinite exterior": ["bulk_windows.csv"],
    "Charged raw and connected OTOCs at unit time": ["dyn_summary.csv", "dyn_curves_L16.npz"],
    "Large-window examples": ["window_scaling.csv"],
    "Bulk exponent fits": ["static_bulk_fits.csv"],
    "Front and curvature fit-window comparisons": ["dyn_fits.csv","dyn_thresholds.csv"],
    "Exact statements, observations and open limits": ["static_benchmark.csv","static_spin.csv","static_information.csv","dyn_summary.csv","dyn_thresholds.csv","crossover.csv","window_scaling.csv"],
}
manifest = dict(format_version=1, precision="float64 except explicit decimal tests", stochastic_seeds=[],
                data_root="results/data", figure_root="results/figures", datasets=datasets,
                figures=plot_map, report_tables=tables,
                validation={"command":"python -m pytest -q", "matrix_and_endpoint_log":"results/logs/backend_validation.txt",
                            "front_precision":"results/logs/dyn_precision.json", "clean_reproduction":"results/logs/reproduction.txt"})
manifest["follow_up"] = {
    "report": "report/modular_otoc_phase_transitions.md",
    "manifest": "results/transition/manifest.json",
    "verify": "python3 scripts/transition_manifest.py --check",
}
(root/"results/manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
print(f"{len(datasets)} datasets, {len(plot_map)} figure families")
