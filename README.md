# Modular-flow OTOCs in decohered paramagnets

[Read the research report](report/report.md) · [Figure and data manifest](results/manifest.json) · [Numerical results](results/data)

How far can modular flow spread an operator in a mixed state with long conditional correlations? This project answers the question for two open spin chains prepared by independent pair-dephasing channels on a product paramagnet. It compares ordinary and conditional mutual information, fidelity and Rényi-2 symmetry probes, and two out-of-time-order diagnostics of modular evolution.

- **Nearest-neighbor noise.** The squared commutator of any two distinct neutral bond probes vanishes at every modular time. Ordinary mutual information across a nonempty buffer also vanishes. In a full-chain partition the conditional-information length reaches 4,999 sites at $p=0.49$ and diverges at maximal noise. The same state gives a nonzero charged-probe response under proper-window modular flow.
- **Power-law noise.** At $\alpha=1.75$, the $L=16,20$ size trends at $r=L/2$ change sign in $p=0.080$–$0.085$ for root fidelity and $0.200$–$0.205$ for normalized Rényi-2. The measured bond-probe delays come from a calculable distribution of commuting phases. Their evolution across the two static intervals provides no evidence of a unique critical velocity.
- **Boundary dependence.** Directly tracing the exterior gives infinite-chain results for finite windows. At $p=.20,\alpha=1.75$ the CMI of centered blocks of widths $(2,4,2)$ is $0.001049$ nats on 20 sites and $0.00006764$ nats in the infinite chain.

![Static crossings, relative modular curvature and threshold delay](results/figures/crossover.png)

### Can bilocal probes detect a phase transition?

Under nearest-neighbor noise, the coherence length of two interlaced pairs diverges with the Markov length at fixed modular time. A single local modular frequency and the number of overlapping cuts predict the entire normalized response. Under power-law noise, changing the pairing of the same four sites reveals modular interactions, even for disjoint strings. Exact calculations through 24 sites show substantial size dependence, leaving the thermodynamic transition unresolved. [Follow-up report](report/modular_otoc_phase_transitions.md) · [Data and figure manifest](results/transition/manifest.json)

To repeat the follow-up with the dependencies below, run `python scripts/transition_reproduce.py --out /tmp/modular-otoc-reproduction --check-reference` from the repository root. Use a new or empty destination. The reference run reproduced every dataset and figure byte for byte. [Clean reproduction log](results/transition/logs/reproduction.txt)

### Does the Markov length bound an exponential modular OTOC front?

Tests with local probes in dephased paramagnets, quantum Ising Gibbs states and a noisy entangled chain found no physical front that passed the joint time-and-distance exponential criteria. For the transverse Ising Gibbs state, the spatial CMI has an exact decay rate, yet a local transverse-spin front weakens enough that every fixed positive threshold eventually disappears. The proposed inequality for a genuine growth front remains open. A separate Gibbs construction violates an unconditional spatial envelope through its static connected signal. [Research report](report/modular_otoc_markov_length_bound.md) · [Machine-readable findings](results/markov_bound/summary.json) · [Data and figure manifest](results/markov_bound/manifest.json)

From the repository root with the dependencies below installed, run the smoke test, reproduce the full study against the reference files, or verify the saved release.

```sh
python scripts/markov_bound_reproduce.py --smoke --out "$(mktemp -d)"
python scripts/markov_bound_reproduce.py --out "$(mktemp -d)" --check-reference
python scripts/markov_bound_verify.py --check
```

### How does the OTOC length change with temperature?

A 34-temperature study follows the tilted-field Ising Gibbs chain at fixed physical time, fixed modular time and fixed rays. At high temperature a finite-window physical-time OTOC length can approach a positive limit while the fixed-buffer Markov length shrinks as the inverse of four times the logarithm of temperature. This makes their descriptive ratio grow. A separate temperature-dependent bound proves that the uniform Markov length also shrinks. The original conjecture still requires a genuine growth front. [Temperature-ratio report](report/modular_otoc_markov_length_ratio.md) · [Machine-readable summary](results/markov_ratio/summary.json) · [Data and figure manifest](results/markov_ratio/manifest.json)

With the dependencies below installed, the following commands verify the saved calculations and regenerate the reduced or full experiment into a new directory.

~~~sh
python3 scripts/markov_ratio_verify.py --check
python3 scripts/markov_ratio_reproduce.py --smoke --out /tmp/modular-ratio-smoke
python3 scripts/markov_ratio_reproduce.py --out /tmp/modular-ratio-full --check-reference
~~~

### Reproduce the calculations

Run the following from the repository root. The tested environment used Python 3.9.6 on arm64 macOS. The exact dependency versions are in [requirements.txt](requirements.txt). All calculations use CPU enumeration or the analytic reductions described in the report.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=src
python -m pytest -q
```

The smoke run writes to a fresh temporary directory. It exercises both noise models, both flow definitions, both information measures and the pure and maximal-noise static endpoints.

```sh
smoke_dir=$(mktemp -d)
python scripts/run_static.py --config configs/static_smoke.json --output "$smoke_dir"
python scripts/run_dynamics.py --config configs/dynamics_smoke.json --out "$smoke_dir"
python scripts/verify.py --results "$smoke_dir" --data-only
```

For the full release, collect the numerical data, make the fit tables and then plot them. The targeted crossover plot reads the independent static crossing table created by the static plotting script. The final two commands rebuild and verify the manifest against the files on disk.

```sh
python scripts/run_static.py
python scripts/run_dynamics.py
python scripts/analyze_dynamics.py
python scripts/window_scaling.py data
python scripts/crossover.py data
python scripts/bulk.py data
python scripts/plot_static.py
python scripts/plot_dynamics.py
python scripts/window_scaling.py plot
python scripts/crossover.py plot
python scripts/bulk.py plot
python scripts/manifest.py
python scripts/verify.py
```

To regenerate just the figures from the committed data, run the five plotting commands above. A checkout can also be verified immediately with `python scripts/verify.py`. Exact CSV and archive comparisons and the clean smoke run are recorded in the [reproduction log](results/logs/reproduction.txt). A typical full run on the reference machine takes a few minutes. Static and dynamical drivers maintain local checkpoints for completed state points. Changing a configuration selects a different checkpoint set. To start from the committed data in another location, each driver accepts an output-directory option shown by `--help`.

### Data conventions

Both physical sites and dual cuts start at zero. In the saved dynamical rows `i` and `j` are absolute chain positions, `r=j-i`, and `window_start` locates a proper marginal. `curve_row` indexes the first axis of the NPZ file for that row’s chain size. Each archive stores `times`, `observables` and a `curves[pair, observable, time]` array. The four observables are the squared commutator, baseline-normalized decay, raw regulated OTOC and connected OTOC. Static entropy rows record the exterior and all three block widths. There are exact-zero flags and both direct relative-entropy and entropy-subtraction estimates. Use unsquared root fidelity and purity-normalized Rényi-2 when comparing the symmetry diagnostics.

The full-state, projected-window and large-buffer calculations have different size limits. Parameter files specify which points used each algorithm. The report includes all derivations and describes how to interpret censored arrival times, weak signals and finite-size crossings. [Configurations](configs) · [Core code](src/modular_otoc) · [Reference tests](tests) · [Original project brief](prompt.md)
