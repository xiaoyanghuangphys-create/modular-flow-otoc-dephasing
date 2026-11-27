# Research task for Codex GPT-6.2 Astra
## Modular-flow OTOCs, strong-to-weak symmetry breaking, and information lengths in 1D decohered paramagnets

### 0. Mission and required deliverables

Act as an autonomous theoretical and computational condensed-matter physicist. Carry out the research project below end to end: develop and verify the analytical theory, implement reproducible numerical algorithms, run meaningful parameter and size sweeps, analyze the data, and write a self-contained research report. Do not stop at a proposal, pseudocode, or a code skeleton. Negative results and exact no-spreading results are scientifically valuable; do not manufacture a transition or chaos signature.

Create a **new** GitHub repository under `xiaoyanghuangphys-create` (https://github.com/xiaoyanghuangphys-create). Suggested name: `modular-flow-otoc-dephasing`. Default to a private repository because this is unpublished research unless the user has explicitly specified otherwise. Check authentication, repository ownership, and name availability; use the authorized GitHub CLI or other available repository-creation capability. Never overwrite an existing repository or modify unrelated repositories. If the name is taken, choose a clear unused variant and record it. If remote creation or push is blocked, finish the local project, commit the work locally, and state the precise blocker and commands needed to publish it. Never expose credentials.

The main deliverable is `report/report.md`, readable directly on GitHub, containing the **theory, algorithm, actual numerical results, figures, interpretation, limitations, and conclusions**. Include all code, tests, numerical data needed to reproduce the plots, run configurations, and instructions. Commit and push the completed work to the new repository. Return the repository URL, report URL, commit SHA, concise summary of the main findings, and exact list of completed versus incomplete tasks. Do not claim successful runs, tests, or pushes without evidence.

### 1. Scientific question

Investigate how modular dynamics of mixed states encode ordinary and conditional correlations and strong-to-weak spontaneous symmetry breaking (SWSSB). Use two controlled 1D quantum channel models: the nearest-neighbor decohered paramagnet and the power-law dephased paramagnet. The primary objective is to understand the relation, if any, between:

- static mutual information (MI), conditional mutual information (CMI), and SWSSB diagnostics;
- modular interaction range, measured by the early-time curvature of modular OTOCs;
- modular-time dephasing and spatial propagation fronts, including possible changes near SWSSB transitions;
- the distinction between modular nonlocality, operator spreading, and genuine chaotic scrambling.

The models below have commuting modular Hamiltonians. Treat this as a feature of the controlled benchmark, not something to conceal. Nonzero OTOC decay, a front, or a fitted exponent alone is not evidence of chaos. In particular, determine whether divergent static length scales can coexist with trivial or integrable modular dynamics. Do not assume a universal relation between MI length, Markov length, fidelity length, modular interaction length, or butterfly velocity.

### 2. Models and conventions

Use an open spin-1/2 chain of length $L$ initially in

$$
\rho_0=|+\rangle\langle+|^{\otimes L},\qquad G=\prod_{i=1}^L X_i.
$$

Apply independent commuting pair-dephasing channels

$$
\mathcal E_{ij}(\rho)=(1-p_{ij})\rho+p_{ij}Z_iZ_j\rho Z_iZ_j,\qquad
\rho_p=\prod_{i<j}\mathcal E_{ij}(\rho_0).
$$

- **Model I (nearest-neighbor):** $p_{i,i+1}=p$, all other $p_{ij}=0$.
- **Model II (power-law):** $p_{ij}=p/|i-j|^\alpha$, with $\alpha>1$ and $0\le p\le 1/2$. Include short-range-like and long-range regimes on both sides of $\alpha=2$. Verify the precise convention against the literature; do not silently change the noise parameter or distance normalization. Any alternate convention must be separately labeled.

Both models are diagonal in the $X$ basis, with even global parity:

$$
\rho_p=\sum_{\boldsymbol\sigma:\prod_i\sigma_i=+1}P_p(\boldsymbol\sigma)|\boldsymbol\sigma\rangle_X\langle\boldsymbol\sigma|,\qquad P_+=\frac{I+G}{2}.
$$

For $0<p\le 1/2$ all even configurations have positive probability, since all nearest-neighbor errors have nonzero probability and generate the even sector. Define $K_p=-\log\rho_p$ on this support and use the convention

$$
O(s)=\rho_p^{is}O\rho_p^{-is}=e^{-isK_p}Oe^{isK_p}.
$$

All logs are natural, so entropies are in nats and modular time is dimensionless. Document site indexing, bit encoding, parity convention, and probe separation. Use $r$ for distance between probe positions and $b$ for buffer size; do not confuse them.

### 3. Analytical theory: establish before interpreting numerics

#### 3.1 Charged-probe support obstruction and choice of OTOC

The original proposed observable is

$$
F_Z(s,r)=\operatorname{Tr}\!\left[\rho_p^{1/4}Z_{i+r}(s)\rho_p^{1/4}Z_i\rho_p^{1/4}Z_{i+r}(s)\rho_p^{1/4}Z_i\right]-a_{i+r}a_i,
$$

where $a_i=\operatorname{Tr}(\rho_p^{1/2}Z_i\rho_p^{1/2}Z_i)$. Show why this is not a useful global fixed-sector probe: $P_+Z_iP_+=0$, hence $\rho_p^a Z_i\rho_p^b=0$ for $a,b>0$. The regulated correlator is identically zero under any sector-preserving extension of the flow, and a charged global flow is not canonically specified by the singular state. Also show $[X_i,\rho_p]=0$; the conservation of $X_i$ is a consequence of the specific diagonal models, not of its symmetry charge alone.

The primary probes are local neutral bond operators $B_j=Z_jZ_{j+1}$. For distinct bonds, set $W=B_{i+r}$ and $V=B_i$ (prefer disjoint bonds for spatial-front fits, but allow adjacent bonds in exact checks). Define

$$
\begin{aligned}
\mathcal O_p(s,r)&=\operatorname{Tr}(\rho_p^{1/4}W(s)\rho_p^{1/4}V\rho_p^{1/4}W(s)\rho_p^{1/4}V),\\
a_W&=\operatorname{Tr}(\rho_p^{1/2}W\rho_p^{1/2}W),\quad a_V=\operatorname{Tr}(\rho_p^{1/2}V\rho_p^{1/2}V),\\
F_p^{\rm conn}(s,r)&=\mathcal O_p(s,r)-a_W a_V,\\
D_p(s,r)&=1-\frac{\operatorname{Re}\mathcal O_p(s,r)}{\mathcal O_p(0,r)},\\
C_p(s,r)&=\frac12\operatorname{Tr}\!\left(\rho_p[W(s),V]^\dagger[W(s),V]\right).
\end{aligned}
$$

Compute all of these (including the raw OTOC, its static baseline, and the connected subtraction). The connected correlator can be nonzero already at $s=0$; do not interpret that as spreading. The baseline-normalized decay $D_p$ and squared commutator $C_p$ are the main dynamical measures. Flag ill-conditioned normalizations and retain raw data. Do not assume $C_p=D_p$.

#### 3.2 Exact classical probability representation

For neutral products of $Z$ acting by bit flips $A$ and $B$, denote the flipped configuration by $\sigma^A$, $\sigma^B$, and $\sigma^{AB}$. The labels $A,B$ in this subsection are flip sets, not the entropy partitions below. Define

$$
\begin{aligned}
K(\sigma)&=-\log P_p(\sigma),\\
\Delta_{AB}K(\sigma)&=K(\sigma)+K(\sigma^{AB})-K(\sigma^A)-K(\sigma^B),\\
w_{AB}(\sigma)&=[P_p(\sigma)P_p(\sigma^A)P_p(\sigma^B)P_p(\sigma^{AB})]^{1/4}.
\end{aligned}
$$

Independently derive and validate the identities

$$
\begin{aligned}
\mathcal O_{AB}(s)&=\sum_\sigma w_{AB}(\sigma)\cos[s\Delta_{AB}K(\sigma)],\\
C_{AB}(s)&=\sum_\sigma P_p(\sigma)[1-\cos(s\Delta_{AB}K(\sigma))],\\
a_A&=\sum_\sigma\sqrt{P_p(\sigma)P_p(\sigma^A)}.
\end{aligned}
$$

All sums are over the relevant support. Show the reality of the regulated OTOC by pairing flipped configurations and check the commutator normalization. For the initial curvature, derive

$$
\chi_p(r)=C_p''(0,r)=\mathbb E_{P_p}[(\Delta K)^2],\qquad C_p(s,r)=\tfrac12 s^2\chi_p(r)+O(s^4).
$$

Similarly derive $D_p''(0,r)$ using weights $w/\sum w$. Compare typical and rare-event contributions: signed and absolute $\Delta K$ distributions, weighted quantiles, RMS, and tails. In dual variables $Q_j=\prod_{k=1}^j X_k$, show that the mixed difference for bond flips is (up to a configuration-dependent sign) the log conditional odds ratio of two dual variables given all the remaining dual variables. Explain why this is not identical to physical-space CMI or MI.

Investigate a dephasing interpretation of fronts directly from the characteristic functions of $\Delta K$. For example, compare threshold times with $1/\sqrt{\chi}$ and typical inverse modular-energy differences; if appropriate, derive an upper bound using $1-\cos u\le u^2/2$. Optional: compute finite-system Cesàro long-time averages from zero mixed differences, distinguishing exact zero from numerically unresolved small values. Do not equate dephasing with thermalization.

#### 3.3 Exact nearest-neighbor benchmark

Let $e_j\in\{0,1\}$ be independent Bernoulli($p$) bond errors, with $e_0=e_L=0$. Then $\sigma_j=(-1)^{e_{j-1}\oplus e_j}$ and $Q_j=(-1)^{e_j}$. Show that the map from bond errors to even spin configurations is bijective. For $0<p<1/2$,

$$
\rho_p=\frac{P_+\exp[h(p)\sum_{j=1}^{L-1}Q_j]}{[2\cosh h(p)]^{L-1}},\qquad h(p)=\tfrac12\log\frac{1-p}{p}.
$$

Derive $B_j(s)=e^{2ish(p)Q_j}B_j$, $[B_j(s),B_k]=0$ for $j\ne k$, and the exact benchmarks

$$
\mathcal O_p(s,j-k)=4p(1-p),\qquad a_j=2\sqrt{p(1-p)},\qquad F_p^{\rm conn}=C_p=D_p=\chi_p=0.
$$

Explain the difference between physical string support and spreading detectable in the local symmetry-preserving algebra. Derive the root-fidelity SWSSB correlator

$$
\mathcal F_{\rm root}(i,j)=[2\sqrt{p(1-p)}]^{|i-j|},\qquad
\xi_F=-1/\log[2\sqrt{p(1-p)}].
$$

For a full-chain consecutive nonempty tripartition $ABC$, derive the exact CMI formula $I(A:C\mid B)=H(e_a\mid x_B)$, where $a=|A|$, $x_j=e_{j-1}\oplus e_j$, and $x_B$ is the spin-flip pattern on the buffer. Equivalently, the $b+1$ independent bond bits across the buffer are determined by $x_B$ up to global complementation. Use this to implement an exact stable binomial-sum formula for CMI at very large $b$ (combine complementary error patterns, compute in log space), and derive or verify its asymptotic exponential rate for fixed $0<p<1/2$. Test whether $\xi_M=\xi_F$ for this geometry and whether $\xi_M\sim[2(1/2-p)^2]^{-1}$ near the endpoint; specify algebraic prefactors and limit order if available.

Show that the ordinary MI $I(A:C)$ is identically zero for the nearest-neighbor model whenever the nonempty buffer has $b\ge1$, because $A$ and $C$ depend on disjoint sets of independent bond errors. This should be true for full-chain and interior-block geometries. Check it numerically. This provides a sharp example of vanishing MI, long conditional correlations, and absent neutral OTOC spreading.

For both models at $p=1/2$, verify $\rho_{1/2}=P_+/2^{L-1}$ and a scalar modular Hamiltonian on the support. All neutral modular dynamics freeze. For any full-chain nonempty tripartition, $I(A:C\mid B)=\log 2$, whereas any proper marginal is maximally mixed and its CMI is zero. Ordinary MI is zero for disjoint $A,C$ with a nonempty buffer. Root fidelity of a neutral flip is one. At $p=0$ the state is pure and generic flip probes no longer preserve support; use it only as a static endpoint, or report well-defined one-sided limits, not an arbitrarily extended dynamical flow.

#### 3.4 Power-law model and a possible analytical MI baseline

Show that a pair error $(i,j)$ flips the interval of dual variables $Q_i,\ldots,Q_{j-1}$, so the dual probability distribution is generally correlated even though the physical density matrix stays diagonal. Investigate perturbative limits and the origin of modular interactions, without assuming a simple pairwise form for $K$.

For $p<1/2$, derive/check the exact physical-basis moments

$$
\langle X_i\rangle=\prod_{k\ne i}(1-2p_{ik}),\qquad
\langle X_iX_j\rangle=\prod_{e\in\partial\{i,j\}}(1-2p_e),
$$

where $\partial S$ contains edges with exactly one endpoint in $S$. More generally the same formula holds for $\langle\prod_{i\in S}X_i\rangle$. For fixed $p\in(0,1/2)$ and $\alpha>1$, investigate the large-distance bulk covariance, expected to scale as $r^{-\alpha}$, and the corresponding exact two-site MI and/or Pinsker lower bound $I(i:j)\ge\tfrac12|\langle X_iX_j\rangle-\langle X_i\rangle\langle X_j\rangle|^2$. This is a useful check for explicit long-range MI tails away from criticality, not a claim about the CMI exponent. Use stable log products. Distinguish exact statements from conjectures throughout.

### 4. Static diagnostics (mandatory: MI AND CMI versus buffer size)

For the same state and noise parameters as the dynamical calculation, measure:

1. **Ordinary mutual information**

   $$I(A:C)=S(A)+S(C)-S(AC).$$

2. **Conditional mutual information**

   $$I(A:C\mid B)=S(AB)+S(BC)-S(B)-S(ABC).$$

3. Root-fidelity SWSSB correlator (explicitly distinguish root fidelity from its square):

   $$\mathcal F_{\rm root}(r)=\sum_\sigma\sqrt{P_p(\sigma)P_p(\sigma^{\{i,i+r\}})}.$$

4. Rényi-2 SWSSB correlator for comparison with prior work:

   $$C^{(2)}(r)=\frac{\operatorname{Tr}(\rho_p Z_i Z_{i+r}\rho_p Z_{i+r}Z_i)}{\operatorname{Tr}(\rho_p^2)}=\frac{\sum_\sigma P_p(\sigma)P_p(\sigma^{\{i,i+r\}})}{\sum_\sigma P_p(\sigma)^2}.$$

5. Ordinary $Z_iZ_j$ correlation (zero for distinct sites in the diagonal states), and connected $X_iX_j$ correlation to characterize classical physical correlations.

All von Neumann entropies are classical Shannon entropies of the corresponding marginals, including disconnected $AC$. Use a marginalization routine that supports arbitrary subsets. Do not replace CMI or MI by a Rényi-2 entropy. Keep the normalization and fidelity convention explicit in every plot and table.

**Partition geometries:** use contiguous nonempty $A,B,C$, in that order, where $b=|B|$ separates $A$ and $C$. For MI, discard $B$ (and any exterior); for CMI, condition on exactly $B$ after tracing out the exterior. Use identical physical regions for MI and CMI. Study at least:

- G1: $ABC$ exhausts the open chain, $A,C$ approximately balanced; vary $b$ at several $L$, retaining the explicit dependence on $|A|,|C|$. Also take fixed-$b$ increasing-size comparisons when possible.
- G2: fixed-width $A,C$ (e.g. 1, 2, and 4 sites), variable $b$, with $ABC$ a proper interval centered inside a larger chain; vary exterior padding and total size to test boundary effects. For large separations maintain the intended geometry instead of silently setting padding to zero.
- G3 (if resources permit): balanced block scaling with exterior padding, e.g. $|A|,|C|\propto b$, to distinguish fixed-probe decay from block-scale conditional correlations.

At minimum produce paired MI and CMI plots versus $b$ on linear, semilog, and log-log axes, for matched $p,\alpha,L$ and partition geometries. Show raw exact zeros separately rather than hiding them on log axes or inventing a floor. Diagnose exponential decay, power-law tails, plateau, and crossover; where justified report an effective $\xi_{\rm MI}$ and Markov length $\xi_M$ with fit windows, errors and finite-size limitations. For explicit power-law noise, exponential decay may fail even away from a transition; do not automatically identify such failure with a critical Markov-length divergence. Explicitly discuss global parity, exterior tracing, and the order of thermodynamic and large-buffer limits.

Locate any candidate SWSSB transition or crossover **independently of OTOCs** using fidelity and Rényi-2 data, long-distance values and finite-size trends. Use finite-size scaling and compare candidate crossing points only if justified. Do not identify a Rényi-2 transition with a fidelity or CMI transition without supporting evidence. For the nearest-neighbor model use the known endpoint rather than searching for an artificial finite-$p$ transition.

### 5. Dynamical numerical experiments

#### 5.1 Global modular flow (primary study)

For each model and parameter point, calculate $\mathcal O_p(s,r)$, $F_p^{\rm conn}(s,r)$, $D_p(s,r)$, $C_p(s,r)$, and both curvatures. Place probe pairs symmetrically about the chain center whenever possible; record positions, and check boundary dependence. Produce the following plots:

- Spatial profiles of $\chi_p(r)$ and the regulated-OTOC curvature, on linear, semilog, and log-log axes; compare effective exponential lengths and power-law exponents only where the data support them.
- Representative weighted distributions of $\Delta K$ versus distance and noise, including quantiles and contributions from rare configurations. Compare regulated weights with the original probability weights.
- Time traces at several fixed separations; spatial profiles at several fixed modular times; heat maps in $(s,r)$ of both $D_p$ and $C_p$, and representative raw/connected OTOCs. Plot the static baseline $\mathcal O_p(0,r)$ and the disconnected product separately.
- Threshold arrival times $s_\eta(r)=\inf\{s>0:C_p(s,r)\ge\eta\}$ (and analogous $D_p$ thresholds), at several small and moderate values of $\eta$. Use a sufficiently fine or adaptive time grid, test convergence, and distinguish no observed crossing within the simulated time window from proven non-crossing. Do not require monotonic evolution. Compare ballistic, power-law, and other fits only when a stable front is evident. A finite butterfly velocity is meaningful only if a ballistic regime is supported; direct power-law couplings can cause long-distance tails. Report uncertainty, fit quality, and dependence on thresholds and finite size.
- Compare short-time data with $C_p(s,r)=s^2\chi_p(r)/2+O(s^4)$, and test whether curves collapse using $s\sqrt{\chi_p(r)}$ or a more informative quantile-based scale. Determine whether fronts are simply attributable to accumulated commuting modular phases.
- Plot $p$ and $\alpha$ dependence of modular spatial decay and threshold times alongside the independent static SWSSB, MI, and CMI results. Look for enhanced spreading, suppression, smooth changes, nonmonotonicity, or no special feature near the static crossover/transition. Do not select only favorable data.

Changing noise strength changes the overall modular clock. For a local flip $B_j$, compute

$$\Omega_j^2(p)=\mathbb E_{P_p}\big[(K(\sigma^{B_j})-K(\sigma))^2\big].$$

Use raw modular time $s$ as primary, and additionally compare plots using $\tilde s=s\Omega_j(p)$ (specify the reference probe or averaging convention; optionally use a symmetric scale for the two probes). Skip the rescaling if the scale vanishes. This distinguishes changing interaction range from overall spectral compression or expansion. In particular, both global models freeze at $p=1/2$ even though SWSSB is maximal.

Exponential growth is not expected by default. If an intermediate exponential fit is attempted, separate the exact quadratic onset from the candidate window, compare against nonexponential alternatives, test robustness across sizes/separations, and discuss factorization conditions behind the MSS bound in dimensionless modular time. Do not report a Lyapunov exponent or MSS saturation claim without supporting evidence. The known complete commuting conserved quantities preclude interpreting the model as generic nonintegrable chaotic dynamics.

#### 5.2 Subsystem modular flow with the original charged probes (required complementary study)

To retain the original single-site $Z_i$ probes, take a proper interval $R$ of the full chain and define $\sigma_{p,R}=\operatorname{Tr}_{\bar R}\rho_p$. For $0<p\le1/2$ this proper marginal is full rank. Use

$$Z_i^{(R)}(s)=\sigma_{p,R}^{is}Z_i\sigma_{p,R}^{-is}.$$

Evaluate the original regulated connected $Z$-OTOC, the raw OTOC, baseline-subtracted/normalized dynamics, commutator and curvatures, now with $\sigma_{p,R}$ replacing $\rho_p$. Apply the same probability formulas to the marginal probability distribution and single-bit flips. These are distinct observables from the global neutral OTOCs; label them accordingly and never mix them on an unlabeled curve.

Study both models and vary $|R|$, the full chain size $L$, and distance from the ends of $R$. Include both fixed probe locations relative to the center of $R$ and fixed distance from a boundary. Test whether interior dynamics stabilizes as the exterior and window sizes increase. In particular, investigate whether the nearest-neighbor model, which has exactly zero global bond-to-bond spreading, nevertheless exhibits nontrivial reduced-state charged dynamics. Derive analytical formulas for the nearest-neighbor reduced distribution if feasible (a two-boundary hidden Bernoulli process). At $p=1/2$, all proper marginals are maximally mixed, hence charged subsystem dynamics freezes too.

No arbitrary eigenvalue floor, artificial odd-sector occupation, or extension of $\log\rho_p$ is allowed in the primary calculations. Do not equate the reduced-state flow with the restriction of global flow. Explicit weak symmetry-breaking noise would define a different project; do not add it without clearly labeling and motivating it.

### 6. Algorithms and implementation

Use an efficient exact classical probability backend, not dense matrix diagonalization for production calculations. Python with NumPy/SciPy and optional Numba or compiled acceleration is a reasonable default; justify any alternative.

**Probability construction.** Encode physical spin-flip patterns as bitstrings, or preferably store $2^{L-1}$ dual configurations. Start with a delta probability at the all-zero error pattern. For each pair $(i,j)$ apply the XOR convolution

```text
P = delta_at_zero
for (i, j, p_ij) in channel_edges:
    m = flip_mask(i, j)           # physical pair or dual interval
    P_new[q] = (1-p_ij)*P[q] + p_ij*P[q XOR m]
    P = P_new                    # simultaneous update, not sequential in-place corruption
return P
```

Use the dual interval mask $[i,j-1]$ in the compact representation, with $x_i=e_{i-1}\oplus e_i$ mapping dual bits to physical spins (where $e$ now denotes cumulative parity, not independent edge errors for the power-law model). A neutral bond flip is one XOR bit in this representation. A long-distance fidelity probe flips a contiguous dual interval. Derive the exact Walsh–Hadamard characteristic function as an independent cross-check; use positive convolutions as the baseline, since inversion can suffer cancellation for small probabilities. The direct algorithm costs $O(L^2 2^{L-1})$ time in the dense power-law case and $O(2^{L-1})$ working memory, before observables. Check normalization, positivity, and parity support.

**Entropies.** Map configurations to the selected physical-subset bit pattern, sum probabilities using an efficient histogram or tensor reduction, and compute $S=-\sum_{P>0}P\log P$. Support contiguous and disconnected subsets, and cache/reuse marginals. Explicitly verify that G1 and G2 condition on the correct region. Include roundoff/error diagnostics for small MI/CMI from entropy subtraction; where needed use direct KL or conditional KL formulations as independent, nonnegative-in-exact-arithmetic checks. Never replace exact zeros with a plotting floor presented as data.

**Dynamics.** Precompute $K$ and each pair's $\Delta K$ and regulated weights by XOR indexing. Compute weighted cosine averages in batches over time to avoid materializing unbounded time-by-configuration arrays. Use log-space weights when needed. For small $s\Delta K$, use $1-\cos u=2\sin^2(u/2)$ to control cancellation. Store the time-independent curvature, static baseline, quantiles, and dynamic curves. Support exact enumeration first; do not replace it with Monte Carlo unless validated, since calculating probability ratios in rare configurations is nontrivial. If adding sampling or tensor-network approximations, benchmark them against exact small sizes, state truncation/certification methods, and estimate uncertainties.

**Validation (mandatory).** Implement unit and integration tests for:

- probability normalization, even parity, moment identities, agreement of physical/dual representations and independent methods at small $L$;
- dense Hilbert-space channel application and direct matrix OTOC evaluation for small systems (e.g. $L=4,5,6,7$), explicitly restricting inverses and logarithms to support for global neutral probes; test the charged global support obstruction and full-rank reduced-state calculations;
- all nearest-neighbor analytical formulas, including exact fidelity, MI $=0$ for $b\ge1$, full-chain CMI via the binary entropy ambiguity, and vanishing distinct-bond dynamics;
- $p=0$ static and $p=1/2$ static/dynamical endpoints; exact support; positivity and expected bounds, $C,D\in[0,2]$ where defined, $D(0)=C(0)=0$, and time reversal of cosine expressions;
- numerical curvature versus finite differences/short-time asymptotics; stability at small $p$ and near maximal noise, precision and time-step checks; correct marginalized distribution and independent entropy calculations.

For floating point zero, distinguish exact theoretical zero, values at the error floor, and genuinely small positive values. Record tolerances and justify them; do not clip or conceal serious numerical discrepancies.

### 7. Parameter sweeps and execution priorities

First inspect available CPU, memory, disk and runtime. Run a small smoke test, then exact validations, then production sweeps. Scale the grids to available resources rather than claiming an unexecuted large scan. Suggested initial settings:

| Parameter | Baseline |
|---|---|
| Chain sizes | $L=8,10,12,14,16,18,20$ as feasible; try larger exact sizes for selected parameters after profiling |
| Nearest-neighbor static benchmark | Use the analytic CMI/fidelity formula to reach buffer sizes well beyond exact enumeration, especially near $p=1/2$ |
| Power-law exponents | $\alpha=1.25,1.5,1.75,2.0,2.5,3.0$ plus nearest-neighbor control; start with 1.25, 1.75, 2.5 if needed |
| Noise strengths | Static endpoints 0, 1/2; sample interior e.g. 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.48, 0.49; refine around candidate crossovers |
| Separations | All feasible centered bond separations, with disjoint bonds primary for front scaling; single-site charged separations for the subsystem study |
| Time | Include 0, a dense small-time grid, and logarithmically spaced/adaptively refined times spanning the observed phase scales; specify range and convergence |
| Entropy geometry | G1 and G2 at minimum; use the same parameters for MI/CMI and dynamics |

Avoid a wasteful Cartesian product if it makes the project impractical. Use a coarse grid to locate features, targeted finite-size sweeps to confirm them, and selected detailed OTOC maps/distributions. Prioritize actual data across several sizes for each of the three representative exponents over an enormous incomplete grid. Log wall time, peak memory, hardware, numerical precision, package versions, configurations and any random seeds. Use resumable/checkpointed sweeps and save intermediate outputs. Do not submit cluster jobs or incur paid compute charges without authorization; optional scripts for larger HPC runs are fine. If the largest calculations are infeasible, report what actually ran and provide reproducible configurations for extending them.

### 8. Repository structure and report

Suggested repository structure (adapt if justified):

```text
README.md
prompt.md
pyproject.toml              # or pinned requirements and environment instructions
.gitignore
src/modular_otoc/
    probabilities.py
    static.py
    dynamics.py
    benchmarks.py
    ...
tests/
configs/
    smoke.yaml
    production.yaml
    ...
scripts/
    run_benchmarks.py
    run_sweep.py
    make_figures.py
    ...
results/
    manifest.json
    data/                  # compact CSV/NPZ/Parquet and metadata for plotted results
    figures/               # publication-quality PNG + vector format where appropriate
    logs/                  # selected run/test logs, timings and fit summaries
report/
    report.md
    ...
```

The README should explain the physical motivation, summarize the main findings without hype, link to the report and figures, and provide exact install/test/smoke/production/plot regeneration commands. Use relative links and GitHub-compatible Markdown math (`$...$`, `$$...$$`), not unsupported LaTeX environments outside math blocks. Verify displayed equations and figure links. Do not commit huge intermediate probability arrays, secrets, virtual environments, or machine-specific paths; store compact processed data sufficient for every figure, and scripts/configurations for regenerating raw states. Use a manifest mapping each figure/table to its configuration, dataset and generation command.

The **self-contained research report** must contain:

1. Abstract and executive summary of actual findings, including null results.
2. Motivation and literature context: SWSSB, finite Markov length, MI versus CMI, regulated OTOCs, modular time, and the distinction between modular dephasing and chaotic scrambling.
3. Precise channel/state models and probe definitions; the support obstruction of the original $Z$-OTOC; why $X_i$ is conserved; why the two models are commuting.
4. Analytical derivations: exact nearest-neighbor dynamics and static results; general probability representation of modular OTOCs and commutators, curvature and conditional odds ratio; endpoint and geometry effects; power-law moment/MI baseline. Include sufficient derivation steps to reproduce the arguments, not just final formulas.
5. Numerical algorithms: bit/dual encoding, probability convolution, marginal entropies, fidelity, OTOCs, pseudocode, computational scaling, stability and validation against direct small-system matrix calculations.
6. Numerical results: static fidelity/Rényi-2 and ordinary correlations; **matched MI and CMI versus buffer size** with clearly drawn/labeled geometries and finite-size analysis; modular curvatures and $\Delta K$ distributions; time traces, heatmaps and any justified front analysis; raw and rescaled clocks; original charged subsystem OTOCs versus global neutral OTOCs. Figures must be generated from actual data with parameter labels, units, captions, and uncertainties or accuracy estimates.
7. Synthesis: side-by-side comparison of static and dynamic scales; whether static ordering or long CMI has any detectable dynamical signature; how much is explained by explicit long-range noise, global parity, conditioning geometry, and commuting dephasing; distinguish observed evidence from conjecture. Include a table of exact statements, numerical observations, unresolved issues, and limits of interpretation.
8. Conclusions, limitations, and next steps. In particular, discuss whether noncommuting symmetric entangled inputs before applying the same channels would be needed for a future genuine chaos study (optional future direction, not a substitute for completing the current two-model project).
9. Appendix with detailed proofs, numerical tolerances, fit-window sensitivity, parameters, reproducibility instructions and references.

Literature starting points (verify bibliographic metadata and exact claims before citing):

- SWSSB fidelity diagnostics: https://arxiv.org/abs/2405.03639
- Quantum channels, mixed-state phases and Markov length: https://arxiv.org/abs/2404.07251
- Mixed-state phases induced by power-law quantum channels: https://arxiv.org/abs/2610.00480
- Strong-to-weak spontaneous symmetry breaking transitions on a quantum processor: https://arxiv.org/abs/2610.26229
- Regulated OTOCs and the chaos bound: https://arxiv.org/abs/1503.01409

Verify which noise parameterizations, initial states, definitions and finite-size diagnostics the papers actually use. Explain differences rather than importing critical noise values from a different model or fidelity convention. If a reference is inaccessible, mark that explicitly; do not invent results or citations.

### 9. Definition of done and final response

Complete the work in the following order: (i) repository setup and derivations, (ii) implementation and verified benchmarks, (iii) static sweeps including MI and CMI, (iv) global and subsystem modular OTOC sweeps, (v) scaling analysis and figure generation, (vi) self-contained report, (vii) reproducibility audit and commit/push. Revise the theory if tests expose an error. Run the tests and reproduce at least the smoke workflow from a clean checkout or clean environment. Check that report figures are present and correspond to the saved datasets, and that no placeholders or invented numerical results remain.

The research should answer, as far as the actual data allow:

- Can Markov length become large or infinite while MI remains zero and modular neutral OTOCs show no spreading? (Analytically yes for the specified full-chain nearest-neighbor geometry; clarify the thermodynamic-limit issue.)
- In the power-law model, does the spatial distribution of modular interaction strengths change near independently diagnosed SWSSB features? What is the role of ordinary MI tails compared with CMI?
- Are observed fronts explained by commuting modular dephasing and the distribution of mixed energy differences, or is there evidence for a different mechanism? Does an effective velocity or scaling exponent exist in the accessible regime?
- How do original single-site $Z$ probes under subsystem modular flow compare with global neutral probes, and how do they depend on the window and boundaries?

Return the new repository's verified URL and commit SHA, a direct link to `report/report.md`, the actual tested sizes/parameters, test outcomes, a concise summary of quantitative and qualitative findings, and any remaining blockers or scientific uncertainties. If the GitHub operation is unavailable, return the local repository/report path and explain what was not published. Never present a plan alone as the completed research project.
