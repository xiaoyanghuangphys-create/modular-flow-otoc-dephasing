"""Build or check the follow-up release's artifact and provenance manifest."""
import argparse
import ast
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "results/transition"
LEGACY = "results/data/static_crossings.csv"
REPORT = ROOT / "report/modular_otoc_phase_transitions.md"


def datasets(names):
    """Whitespace-separated data stems may specify the NPZ extension explicitly."""
    return ["data/" + (name if "." in name else name+".csv") for name in names.split()]


def inventory():
    """Declare computation order and direct numerical inputs, including in-memory tables."""
    steps, artifacts = {}, {}

    def step(name, driver, args="", configs=(), prerequisites=""):
        path = f"scripts/transition_{driver}.py"
        steps[name] = dict(command=f"python3 {path} {args}".rstrip(), driver=path,
                           configs=[f"configs/{cfg}.json" for cfg in configs],
                           prerequisites=datasets(prerequisites))

    def data(step_name, names, parents=""):
        for path in datasets(names):
            artifacts[path] = dict(step=step_name, inputs=datasets(parents))

    def fig(step_name, name, parents, external=()):
        for suffix in ["png","pdf"]:
            artifacts[f"figures/{name}.{suffix}"] = dict(step=step_name, inputs=datasets(parents)+list(external))

    step("nn_data","nn","data",["transition_nn"])
    data("nn_data","nn_geometry nn_time nn_space nn_lengths nn_thresholds nn_cmi")
    step("nn_plot","nn","plot",["transition_nn"])
    for name, parents in {
        "nn_geometry":"nn_geometry", "nn_signals":"nn_time nn_space",
        "nn_scales":"nn_lengths nn_thresholds", "nn_collapse":"nn_space", "nn_cmi":"nn_cmi"
    }.items():
        fig("nn_plot",name,parents)

    step("static","static",configs=["transition_static"])
    data("static","static_order static_information static_flow_control")
    data("static","static_tail_fits","static_information")
    step("crossings","comparison","static",["transition_comparison"])
    data("crossings","comparison_order")
    data("crossings","comparison_brackets","comparison_order")
    step("matched_flow","comparison","dynamic",["transition_comparison"],
         prerequisites="comparison_brackets")
    data("matched_flow","comparison_flow")
    step("static_plot","static_plot",configs=["transition_static"])
    fig("static_plot","static_information","static_information")
    fig("static_plot","static_flow_control","static_flow_control")
    fig("static_plot","comparison_crossings","comparison_order comparison_brackets comparison_flow")

    step("endpoint","endpoint","data",["transition_endpoint"])
    data("endpoint","endpoint_overlap endpoint_disjoint endpoint_precision")
    step("endpoint_plot","endpoint","plot",["transition_endpoint"])
    fig("endpoint_plot","endpoint_scaling","endpoint_overlap endpoint_disjoint endpoint_precision")

    step("bounds","bounds",configs=["transition_bounds"])
    data("bounds","bounds_counterexample bounds_physical")
    step("pl","pl",configs=["transition_pl"])
    data("pl","pl_summary pl_arrivals pl_curves.npz pl_spectra.npz")
    step("pl_sizes","pl_sizes",configs=["transition_pl_sizes"])
    data("pl_sizes","pl_size_extension")
    step("pl_fits","pl_fits")
    data("pl_fits","pl_spatial_fits","pl_summary pl_size_extension pl_curves.npz")
    step("pl_plot","pl_plot")
    data("pl_plot","pl_prediction_errors","pl_summary pl_curves.npz")
    fig("pl_plot","pl_geometry","pl_summary pl_curves.npz")
    fig("pl_plot","pl_clock","pl_summary",external=[LEGACY])
    fig("pl_plot","pl_fixed","pl_summary pl_curves.npz")
    fig("pl_plot","pl_sizes","pl_summary pl_size_extension")
    fig("pl_plot","pl_spectra","pl_summary pl_curves.npz pl_spectra.npz")
    fig("pl_plot","pl_thresholds","pl_summary pl_arrivals pl_curves.npz")
    step("pl_spectrum_index","spectra")
    data("pl_spectrum_index","pl_spectrum_index","pl_summary pl_spectra.npz pl_size_extension")
    return steps, artifacts


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1<<20),b""):
            digest.update(block)
    return digest.hexdigest()


def check_report_links(report):
    """Resolve local inline, image and reference-definition targets in the release manuscript."""
    doc = report.read_text()
    # The manuscript uses standard inline Markdown links, with relative paths
    # and optional fragments. Also accept angle delimiters and reference links.
    destination = r'(?P<target><[^>\n]+>|(?:[^\s()\\]|\\.|\([^()\s]*\))+)'
    inline = r'\]\(\s*' + destination + r'(?:\s+(?:"[^"]*"|\x27[^\x27]*\x27))?\s*\)'
    reference = r'^\s{0,3}\[[^\]\n]+\]:\s*' + destination
    links = [match.group("target").strip("<>") for pattern in (inline, reference)
             for match in re.finditer(pattern, doc, re.MULTILINE)]
    checked = 0
    missing = []
    for link in links:
        url = urlsplit(link)
        if url.scheme or url.netloc or not url.path:
            continue
        target = report.parent / unquote(re.sub(r"\\([^\w])", r"\1", url.path))
        if not target.exists():
            missing.append(link)
        checked += 1
    if missing:
        raise ValueError(f"Broken local links in {report.name}: {', '.join(missing)}")
    return checked


@lru_cache(maxsize=None)
def local_sources(script):
    """Recursively include repository Python imports (scripts and src layout)."""
    path = ROOT/script
    sources = {script}
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.level == 1:
                candidate = path.parent / (node.module.replace(".","/")+".py")
            elif node.module.startswith("modular_otoc."):
                candidate = ROOT/"src"/(node.module.replace(".","/")+".py")
            else:
                candidate = ROOT/"scripts"/(node.module+".py")
            if candidate.is_file():
                sources.update(local_sources(str(candidate.relative_to(ROOT))))
    return tuple(sorted(sources))


def build(out):
    steps, definitions = inventory()
    actual = {str(p.relative_to(out)) for sub,extensions in [
              ("data",{".csv",".npz"}),("figures",{".pdf",".png"})]
              for p in (out/sub).rglob("*") if p.is_file() and p.suffix in extensions}
    missing, extra = set(definitions)-actual, actual-set(definitions)
    if missing or extra:
        raise ValueError(f"Artifact inventory mismatch. Missing {sorted(missing)}. Unregistered {sorted(extra)}.")
    artifacts, dependencies = {}, {"requirements.txt",LEGACY,"configs/static.json"}
    for name, step in steps.items():
        step["sources"] = list(local_sources(step["driver"]))
        dependencies.update(step["sources"])
        dependencies.update(step["configs"])
        # A single invocation can render several panels; record all files needed
        # to run that command in addition to each output's own plotted inputs.
        generated = {key for key,info in definitions.items() if info["step"]==name}
        required = {parent for key in generated for parent in definitions[key]["inputs"]}
        step["requires"] = sorted((required-generated) | set(step["prerequisites"]))
    for name, spec in definitions.items():
        step = steps[spec["step"]]
        cfg = set(step["configs"])
        for key in spec["inputs"]:
            if key == LEGACY:
                cfg.add("configs/static.json")
            else:
                cfg.update(artifacts[key]["configs"])
        path = out/name
        artifacts[name] = dict(step=spec["step"], command=step["command"], inputs=spec["inputs"],
                               configs=sorted(cfg), bytes=path.stat().st_size, sha256=sha256(path))
    return dict(format_version=1, release_root="results/transition",
                path_convention="Artifact paths are relative to the release root. Configurations, Python sources, requirements.txt and results/data/static_crossings.csv are repository-relative.",
                environment="Use requirements.txt and run each command from the repository root. Commands use their default committed configurations.",
                legacy_input_manifest={LEGACY: "results/manifest.json#/datasets/static_crossings.csv"},
                processing_order=list(steps), steps=steps, artifacts=artifacts,
                dependency_sha256={name:sha256(ROOT/name) for name in sorted(dependencies)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=RELEASE,help="Release directory containing data and figures")
    parser.add_argument("--check",action="store_true",help="Verify the recorded manifest without changing it")
    args=parser.parse_args()
    path=args.out/"manifest.json"
    current=build(args.out)
    if args.check:
        recorded=json.loads(path.read_text())
        if recorded != current:
            wrong=[]
            for key in ["artifacts","dependency_sha256","steps"]:
                left, right = recorded.get(key,{}),current[key]
                wrong.extend(f"{key}/{name}" for name in sorted(left.keys()|right.keys()) if left.get(name)!=right.get(name))
            raise SystemExit("Manifest mismatch: "+", ".join(wrong or ["release metadata"]))
        count = check_report_links(REPORT)
        print(f"Verified {count} local manuscript links.")
    else:
        new=path.with_suffix(".json.tmp")
        new.write_text(json.dumps(current,indent=2)+"\n")
        new.replace(path)
    print(f"{'Verified' if args.check else 'Recorded'} {len(current['artifacts'])} data/figure files and {len(current['dependency_sha256'])} provenance hashes.")


if __name__ == "__main__":
    main()
