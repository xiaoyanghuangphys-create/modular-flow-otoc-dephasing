# Research task: Modular OTOCs as diagnostics of mixed-state phase transitions

## Role and research objective

You are GPT-6.2 Astra Codex acting as a theoretical and computational physicist specializing in quantum information, mixed-state phases, statistical mechanics, and modular dynamics. Carry out a research project, not merely a literature review or a proposed numerical experiment. Derive results, implement and execute calculations, test them, interpret the evidence, and write a self-contained research report.

Work in the existing repository:

- https://github.com/xiaoyanghuangphys-create/modular-flow-otoc-dephasing
- Existing report: https://github.com/xiaoyanghuangphys-create/modular-flow-otoc-dephasing/blob/main/report/report.md

Read the existing report, README, source, configurations, tests, results manifest, and relevant saved data before modifying the project. Reuse the validated probability-convolution and modular-phase backends where possible. Extend the repository rather than starting another unrelated project. Preserve previous results and maintain reproducibility.

### Central scientific question

**Can the spatial and modular-time dependence of a suitably chosen regulated out-of-time-order correlator (OTOC) diagnose a mixed-state phase transition, especially a strong-to-weak spontaneous symmetry breaking (SWSSB) transition or a divergence of the Markov length?**

The objective is not to demonstrate quantum chaos. The models in the existing repository are diagonal in a common product basis and possess extensive local conservation laws. Coherent oscillations, Gaussian dephasing, and phase accumulation are interesting even without Lyapunov growth. Focus on the relation between static mixed-state correlation scales and modular dynamics.

A central hypothesis to test is that symmetry-neutral observables consisting of spatially separated charged endpoints can reveal phase-transition signatures that are exactly invisible to ordinary local symmetry-neutral probes. The nearest-neighbor model provides an exact benchmark. Determine whether a useful version of the diagnostic survives in the power-law model, where the dual modular Hamiltonian contains interactions.

Do not assume that the hypothesis is true. A well-supported no-go theorem, a counterexample, or a demonstration that the OTOC carries only redundant static information would also be a valuable outcome.

## 1. Models and conventions

Start from the open spin chain in |+>^⊗L. Independently apply the Pauli error Z_i Z_j with Bernoulli probability p_ij. The density matrix is diagonal in the X product basis and supported on the even sector of G = ∏_i X_i for p > 0.

Study both models:

1. **Nearest-neighbor (NN):** p_{i,i+1} = p and all other rates vanish.
2. **Power-law (PL):** p_ij = p / |i-j|^α, with α > 1 and 0 < p ≤ 1/2.

Use zero-based physical sites, cuts j = 0,...,L−2, natural logarithms, and dimensionless modular time s. Define on the support of the state

$$
K=-\log\rho_p,\qquad W(s)=\rho_p^{is}W\rho_p^{-is}=e^{-isK}We^{isK}.
$$

Use the regulated OTOC proposed in the original project as the primary observable:

$$
\mathcal O(s;W,V)=\operatorname{Tr}\left[\rho_p^{1/4}W(s)\rho_p^{1/4}V\rho_p^{1/4}W(s)\rho_p^{1/4}V\right],
$$

$$
a_W=\operatorname{Tr}(\sqrt{\rho_p}W\sqrt{\rho_p}W),\qquad
F^{\rm conn}(s)=\mathcal O(s)-a_Wa_V.
$$

Also calculate, and distinguish clearly,

$$
\Delta F(s)=F^{\rm conn}(0)-F^{\rm conn}(s)=\mathcal O(0)-\mathcal O(s),
$$

$$
D(s)=1-\frac{\mathcal O(s)}{\mathcal O(0)},\qquad
C(s)=\frac12\operatorname{Tr}\left(\rho_p[W(s),V]^\dagger[W(s),V]\right).
$$

Report the baseline O(0), the two affinities, raw and connected OTOCs, unnormalized loss, normalized loss, state-weighted squared commutator, and both curvatures. Normalize only when the baseline is strictly positive; evaluate normalized quantities using stable weights in the log domain where necessary. Flag physically negligible baselines even if the normalized quantity is numerically accurate. Do not extend log ρ arbitrarily outside its support or assign physical meaning to a null-sector modular evolution. Treat p=0 separately as a singular static endpoint. At p=1/2, the global modular flow is trivial on its support.

## 2. Analytical benchmark: nearest-neighbor model

### 2.1 Dual product structure and a local-probe no-go theorem

Introduce the dual Pauli operators

$$
\tau_j^z=Q_j=\prod_{k=0}^{j}X_k,\qquad \tau_j^x=Z_jZ_{j+1}.
$$

Within the even sector, the NN state is a product state of L−1 dual spins:

$$
\rho_p=\bigotimes_{j=0}^{L-2}\frac{e^{h\tau_j^z}}{2\cosh h},\qquad
h=\frac12\log\frac{1-p}{p},\qquad K=-h\sum_j\tau_j^z+\mathrm{const}.
$$

Prove that every physical symmetry-neutral operator supported on a connected interval [a,b] maps to an operator supported on dual cuts [a−1,b] intersected with the available cuts. Use X_i = τ_{i−1}^z τ_i^z (exterior factors equal identity) and the representation of even products of Z operators. Show that two local neutral observables with disjoint dual support, in particular physical intervals separated by at least one intervening site, have a vanishing modular commutator and exactly factorized regulated OTOC. Also prove that the odd components of local observables are projected out by the global positive density-matrix powers. Formulate the no-go statement carefully: it does not apply to disconnected physical supports whose convex hulls overlap, to adjacent supports with common dual cuts, to arbitrary null-sector extensions, or automatically to reduced-state modular flow.

### 2.2 Exact OTOC for arbitrary dual flip strings

Let A and B be subsets of cuts and write T_A = ∏_{j∈A} τ_j^x, T_B = ∏_{j∈B} τ_j^x. Define

$$
q=\operatorname{sech}h=2\sqrt{p(1-p)},\quad
\mu=\tanh h=1-2p,\quad
n=|A\cup B|,\quad k=|A\cap B|.
$$

Derive and independently verify the general identities

$$
\mathcal O(s)=q^n\cos^k(4hs),\qquad a_Aa_B=q^{n+k},
$$

$$
F^{\rm conn}(s)=q^n[\cos^k(4hs)-q^k],\qquad
\Delta F(s)=q^n[1-\cos^k(4hs)],\qquad
D(s)=1-\cos^k(4hs).
$$

For the state-weighted squared commutator, verify

$$
C(s)=1-\operatorname{Re}[\cos(4hs)+i\mu\sin(4hs)]^k.
$$

The sign of the imaginary part is convention-dependent and irrelevant after taking the real part. Derive the two distinct normalized curvatures

$$
\chi_{\rm reg}=D''(0)=16h^2k,\qquad
\chi=C''(0)=16h^2[k(1-\mu^2)+k^2\mu^2].
$$

Derive these formulas from the factorized dual trace and from the four-corner phase formula in the existing report. Validate the identities against the existing exact backend and an independent dense-matrix implementation at small L. Include arbitrary noncontiguous masks, zero overlap, identical strings, partial overlap, nested strings, and boundary cases. This general theorem should be a central analytical contribution of the follow-up.

### 2.3 Two concrete physical observables

**Geometry I: local bond inside a bilocal pair.**

Take W = Z_x Z_{x+1}, V = Z_0 Z_r with 0 < x < x+1 < r. The physical supports are disjoint, but one dual cut overlaps. Show

$$
\mathcal O=q^r\cos(4hs),\qquad
\Delta F=q^r[1-\cos(4hs)].
$$

The amplitude probes the static length while D(s) has no r dependence. This is a control case: it demonstrates a dynamical signal modulated by a static fidelity factor, rather than a spatially varying modular timescale.

**Geometry II: two interlaced bilocal pairs.**

Take W = Z_0 Z_{2r}, V = Z_r Z_{3r}. Translate the four endpoints into the bulk for numerical comparisons. All four physical endpoints are separated, but the dual supports overlap over r cuts and have a union of 3r cuts. Hence

$$
\mathcal O(s,r)=q^{3r}\cos^r(4hs),\qquad
F^{\rm conn}(s,r)=q^{3r}\cos^r(4hs)-q^{4r},\qquad
D(s,r)=1-\cos^r(4hs).
$$

Include the geometrical picture of the physical endpoint arrangement and the corresponding overlapping dual strings in the report. Explain why this does not contradict the local-probe theorem. The operator weight on physical sites is small, but the diameter grows with r; these are nonlocal probes, not two bounded-support local operators separated by distance r.

### 2.4 Relation to the Markov length and SWSSB

Use and verify the NN result of the existing report:

$$
\xi_M=\xi_F=-\frac{1}{\log q}=\frac{1}{\log\cosh h}
\sim\frac{2}{h^2}\sim\frac{1}{2(1/2-p)^2},
$$

with full-chain CMI J_b asymptotic to a parity-dependent positive constant times q^b/√b at fixed 0<p<1/2. The unsquared Uhlmann fidelity of ρ with its conjugate by Z_i Z_j is q^{|i−j|}.

Also distinguish full-chain and proper-interior CMI. For a=b-independent end-block widths a=c=2 and a strictly interior observation window, use

$$
I(A:C|B)=J_b-2J_{b+2}+J_{b+4}\sim(1-q^2)^2J_b.
$$

This proves the same decay length for that reduced-state geometry at fixed p<1/2. At p=1/2, every proper marginal is maximally mixed and has zero CMI, while the full-chain CMI is log 2. Explain the nonuniformity of these limits. Do not claim the asymptotic prefactor relation holds uniformly as p approaches 1/2. Distinguish a decay length that diverges on approach from a nonzero long-range signal at the endpoint itself.

### 2.5 Critical modular scaling and time dependence

For geometry II and fixed s with 0 < cos(4hs) < 1, define the normalized spatial decay length of 1−D by

$$
\xi_D(s,p)=-\frac1{\log\cos(4hs)}.
$$

Show at fixed nonzero s as p increases toward 1/2,

$$
\xi_D(s,p)\sim\frac{\xi_M}{16s^2}.
$$

With u=r/ξ_M held fixed, derive the double-scaling limits

$$
1-D(s,r)\to e^{-16s^2u},
$$

$$
\mathcal O(s,r)\to e^{-(3+16s^2)u},\qquad
F^{\rm conn}(s,r)\to e^{-(3+16s^2)u}-e^{-4u},
$$

$$
\Delta F(s,r)\to e^{-3u}(1-e^{-16s^2u}).
$$

Verify the predicted state-weighted commutator limit independently:

$$
C(s,r)\to1-e^{-16s^2u}\cos(8su).
$$

Derive the exact first threshold time for 0<η<1 and r≥1 in the first positive-cosine lobe:

$$
s_\eta(r,p)=\frac{\arccos[(1-\eta)^{1/r}]}{4h}
\sim\frac{\sqrt{-\log(1-\eta)}}{4}\sqrt{\frac{\xi_M}{r}}.
$$

The last asymptotic expression requires large r and h→0; at fixed r retain the exact coefficient. Derive the revival periods (odd vs even r), initial quadratic growth, Gaussian dephasing at small hs and large r, and freezing at p=1/2. The quantity D increases with overlap length in this initial regime, so the arrival time can *decrease* with r. This is not a propagation front. Never interpret it as a butterfly velocity.

Calculate separate lengths for the raw OTOC, the static baseline, the normalized coherence O(s)/O(0), and, if a meaningful definition exists, the connected or unnormalized loss. For example the raw OTOC in the positive-cosine regime has inverse decay length 3/ξ_M + 1/ξ_D. Connected functions may cross zero; avoid misleading single exponential fits to cancellation points. At exact revivals, the normalized loss vanishes. State precisely what is being fitted.

**Crucial null hypothesis:** in this NN model the shared exponent is explained entirely by the single on-site field h and the number k of overlapping independent dual spins. Show how the apparent divergent length disappears at fixed rescaled time 4hs. Compare OTOCs against fidelity, the local field or local modular frequency, and overlap k. Determine exactly what information the dynamical quantity contains beyond the static order parameter in the solvable model (possibly none). Do not market the NN identity as evidence of a universal dynamical critical phenomenon.

## 3. Main open problem: extension to power-law dephasing

This is the highest-priority new research component after the exact benchmark. The dual law P(q) is no longer a product. Keep the original physical noise channel; do not substitute the auxiliary Ising model that represents the purity-normalized Rényi-2 diagnostic for the actual modular Hamiltonian K=−log P.

### 3.1 General exact computational representation

For arbitrary dual flip masks A,B use q^A=q⊕A, q^B=q⊕B and

$$
\delta_{A,B}K(q)=K(q)+K(q^{AB})-K(q^A)-K(q^B),
$$

$$
w(q)=[P(q)P(q^A)P(q^B)P(q^{AB})]^{1/4}.
$$

Verify and use

$$
\mathcal O(s)=\sum_q w(q)\cos[s\delta_{A,B}K(q)],\qquad
C(s)=\sum_q P(q)[1-\cos(s\delta_{A,B}K(q))].
$$

The regulated curvature is E_{w/∑w}[(δK)^2]. The state-weighted curvature is E_P[(δK)^2]. Record the entire weighted phase distribution, useful quantiles, fourth moment and the curvature fraction arising from its largest 1% of weighted absolute phases. In cases with degenerate four-corner orbits (e.g. identical masks) handle multiplicities correctly.

For nonzero baseline, analyze the normalized regulated signal as a characteristic function. A broad phase distribution can produce relaxation-like behavior without quantum chaos. Determine when the Gaussian approximation based on the second cumulant is valid, and calculate higher even cumulants or characteristic-function errors rather than inferring Gaussianity from curvature alone.

### 3.2 Systematic observable geometries and controls

At minimum study the following families, matched by distance, dual length, overlap and/or physical placement where possible:

| Geometry | Example | Purpose |
|---|---|---|
| Local control | two distant neutral bonds | Original local-probe dynamical baseline |
| One-overlap | bond strictly inside a long bilocal pair | Separate static envelope from local phase evolution |
| Interlaced | Z_0 Z_{2r}, Z_r Z_{3r} | Principal proposed diagnostic, overlap r |
| Nested | Z_0 Z_{3r}, Z_r Z_{2r} | Same dual union, overlap and symmetric-difference set as interlaced, but different individual masks and endpoint pairing; NN OTOCs must agree |
| Noninterlaced | Z_0 Z_r, Z_{2r} Z_{3r} | No dual overlap; sensitive to actual interactions between the two dual strings |
| Fixed overlap | k fixed, union length varied | Separate geometric accumulation from a diverging static length |
| Fixed union | n fixed, overlap k varied | Test extensive phase accumulation |

Note that the nested and interlaced examples have the same symmetric-difference *set* (the two outer segments), but different individual flip masks and endpoint pairing. This is precisely a useful geometry control. Translate configurations away from the chain ends, and repeat selected data with probes pinned near the boundary.

For the PL model, determine whether the NN geometric factorization in n and k survives, and how the OTOC changes when the endpoint pairing is changed at fixed n and k. Compare relative curvature, connected signals, and characteristic functions. Pay special attention to disjoint dual masks, which have identically zero dynamical response in NN but can detect genuine modular interactions in PL.

As a static comparator, use the operator-product fidelity and four-corner weight ∑w. For pure flip probes, also consider the Cauchy–Schwarz and Hölder relations between ∑w and the affinities a_A, a_B, a_{A⊕B}. Derive useful inequalities if possible. Establish whether a nonvanishing raw OTOC or unnormalized loss requires long-range charged-pair fidelity, rather than introducing another essentially equivalent order parameter. State which directions of any proposed equivalence are actually proved.

### 3.3 Analytical routes to pursue

Attempt at least the following. Report successes, counterexamples and precise obstructions; do not silently replace an unresolved claim by a fit.

**A. Uniform-endpoint expansion for extended flips.** Generalize the report's finite-L expansion using t=1−2p and dual Fourier coefficients

$$
\widehat P(S)=t^{|S|}A_S(p),\qquad
A_S(p)=\prod_{\substack{j-i\ge2\\ |[i,j)\cap S|\ {\rm odd}}}(1-2p_{ij}).
$$

For a monomial Q_S=∏_{j∈S}Q_j in K, show that its mixed discrete derivative contributes only if |S∩A| and |S∩B| are both odd, in which case the coefficient is multiplied by 4. This separates leading one-cut contributions from overlapping masks (order t at fixed L) and genuine cross-interactions between disjoint masks (typically order t²). Analyze the leading regulated and unregulated curvatures for general A,B. Do not assume that a finite-size expansion is uniform in L or r.

For α≤2, bulk single-cut coefficients A_{\{j\}}(1/2) can vanish as both ends recede. The order of the limits t→0, L→∞ and r→∞ is then essential. Derive asymptotics or bounds for these coefficients and compare with the known two-cut endpoint results in the report. Investigate whether extended sums of interactions compensate for vanishing individual coefficients. Explicitly identify which orders of limits are controlled.

**B. Noninteracting null model and modular interaction residuals.** Compare PL with NN and with a product-dual reference chosen to match finite-size single-cut marginals when meaningful. Define K_int = K−K_ref and analyze its mixed derivative directly. For interlaced probes, separate geometric overlap effects from interactions using δK_ref and δK_int under the same phase weights, including their covariance. Test whether normalizing by an independently defined one-cut modular clock, by an additive reference variance, or by overlap k removes the apparent scaling. Avoid fitting a time scale to the very curve it is then claimed to predict. In the ordered or strongly fluctuating dual regime, explain when a product reference is inadequate.

**C. Information-theoretic constraints.** Explore whether spatial CMI, charged-pair fidelity, conditional log-odds, or suitable higher-order conditional divergences bound the regulated modular curvature or its time-dependent loss. Distinguish the conditioning on all dual variables in δK from the physical spatial CMI conditioning only on a buffer. Consider rare events and the distinction between w and P weights; ordinary MI/CMI may control small errors in distribution without controlling logs of tiny probabilities. Seek clean, stated sufficient conditions, not unsupported universal inequalities. If a candidate bound fails, give an explicit finite-state or physical counterexample.

**D. Thermodynamic limits and physically meaningful geometry.** The existing full-chain state has a global parity constraint, and the proper-marginal state has different modular dynamics. A global even-sector modular OTOC can be defined as a sequence of finite open chains with probes well inside, but the limiting observable need not equal the modular OTOC of a large reduced state. Analyze convergence in L at fixed r and fixed p before extrapolating r. For interlaced probes require at least 3r+1 physical sites plus positive padding, preferably padding much larger than r when feasible. If large-system global modular quantities cannot be evaluated in a controlled manner, identify the limitation. Do not call a reduced-window calculation a global thermodynamic-limit OTOC.

## 4. Static comparison and location of phase transitions

Do not assume that the static finite-size crossover points from the existing report are thermodynamic critical points. Root fidelity and normalized Rényi-2 are distinct nonlinear functionals and may yield different finite-size or thermodynamic behavior.

Compute or reuse, for matched p,α,L,r and padding:

- Unsquared Uhlmann fidelity F(i,j)=Tr√(√ρ (Z_iZ_j) ρ (Z_iZ_j) √ρ); in the diagonal model use the equivalent affinity ∑√(P P_shift). State the convention explicitly.
- Purity-normalized Rényi-2 overlap Tr(ρ Z_iZ_j ρ Z_iZ_j)/Trρ². Compare it with the independently derived auxiliary long-range Ising mapping.
- Ordinary charged two-point function ⟨Z_iZ_j⟩, connected XX correlator, two-site MI, and block MI versus buffer size.
- Full-chain CMI and strictly interior CMI versus buffer size, using separate geometries. Use fixed end-block widths and, separately, equal-size or scaling blocks. For interior statics, reuse the exact infinite-exterior projection backend of the existing report where feasible.

For NN reproduce ξ_F=ξ_M, including the vanishing proper-marginal CMI at maximal noise. For PL remember that two-site MI has an algebraic tail r^{-2α}; it does not define a finite exponential MI length. Algebraic MI alone neither proves nor disproves finite exponential CMI length. Test CMI tails without assuming exponential decay, and report which functional forms can actually be distinguished.

For PL use independent static diagnostics to identify candidate transition windows, then inspect the OTOC without moving those windows to match a desired dynamical result. Prioritize α=1.25 and 1.75 (both have candidate static crossovers), α=2 (borderline), and α=2.5 or 3 (shorter-range controls). Check the relevant literature, including the Lessa, Sang–Hsieh, Fechisin, and Wei papers already cited in the report. Verify their observable conventions and actual claims; distinguish SWSSB, fidelity ordering, auxiliary Rényi-2 Ising ordering, and Markov-length divergence. Add other primary sources if useful. Do not invent citations or claim novelty without checking.

## 5. Numerical experiments and finite-size scaling

### NN benchmark

Use the analytical string formulas to access large r without full many-body enumeration. Sample p approaching 1/2 geometrically in 1−2p, including p=0.40, 0.45, 0.48, 0.49, 0.495, 0.499 and closer if numerical conditioning permits. Choose r to span r/ξ_M ≪1, ∼1 and ≫1. Work in log form for q^n and the cosine envelope; treat sign, zeros and odd/even r correctly. Use stable logcosh/log1p formulas near the endpoint.

Produce plots that verify the analytical predictions:

1. F^conn, ΔF, D and C vs modular time at representative r and p, including coherent revivals.
2. Spatial dependence of the raw OTOC, normalized coherence, and connected loss at fixed modular time.
3. ξ_D(s,p), ξ_M(p), and 16s² ξ_D/ξ_M near the transition.
4. Collapse against u=r/ξ_M at several fixed s, for both normalized and unnormalized quantities.
5. Threshold times and both curvatures vs p and r; test the scaling laws and the difference between P and w weighting.
6. Contrast fixed physical modular time s with fixed local-clock time 4hs. Show the NN null result under clock normalization rather than concealing it.
7. Full-chain and proper-interior CMI vs b, with enough range to demonstrate asymptotic ξ_M and nonuniform prefactors.

### PL experiments

Start with the existing validated global exact-enumeration backend, which computes the law in O(L² 2^{L−1}) time and O(2^{L−1}) auxiliary memory. Run small smoke tests first. Use all feasible sizes, including the previous L≤20 range. Extend to larger L only if the actual compute and memory budget permits; avoid exhausting the environment. The bilocal geometries restrict the available independent separations, so assess whether larger systems are scientifically necessary before running large sweeps.

Prioritize a broad p scan at moderate L, then refine near the independent static crossover brackets and toward p=1/2. From the existing report, initial L=16,20 candidate brackets include α=1.25: root fidelity [.010,.015], Rényi-2 [.100,.105]; α=1.75: root fidelity [.080,.085], Rényi-2 [.200,.205]. These are starting grids, not phase boundaries. Use adaptive refinement if the new static or dynamical evidence justifies it.

Compute spatial curves at fixed s, time curves at fixed r, and noise scans with identical geometry. Include p, α, L, all physical endpoint indices, both padding lengths, dual masks or reconstructible descriptions, n,k, the normalizing baseline, and convergence/precision flags in saved data.

Where meaningful, compare the following potential diagnostics:

- Absolute regulated dynamical loss at fixed time or maximized over a *specified* time range.
- Normalized coherence O(s)/O(0) and its decay length (only when sign, geometry and range make the definition meaningful).
- Both initial curvatures and curvature per overlapping dual cut, including subtraction of independent-spin predictions.
- The ratio of dynamical and static lengths, curvature expressed in terms of ξ_F or a defensible CMI scale, and fixed-threshold times.
- Geometry differences, such as interlaced vs nested at fixed (n,k), or disjoint-mask signals. These are zero or exactly predictable for NN and may isolate interactions in PL.
- Phase distribution cumulants, median/RMS scales, and the degree of Gaussian collapse.

Use several thresholds and time windows. When extracting first crossings use the validated bracketing method, not the first sampled point. Report no-crossing cases explicitly. Consider running finite-size scaling fits only after establishing an independently meaningful observable and adequate system-size convergence. Compare exponential, stretched-exponential, power-law, and saturation hypotheses when appropriate; show residuals, fit-window sensitivity and size drift. Regression standard errors on deterministic data are not the full uncertainty. Do not fit a critical exponent or claim a divergent length from two or three separations or from small systems without convergence checks.

Investigate whether a modular dynamical scaling relation near a PL transition of the form

$$
\mathcal D(s,r,p,L)=\Phi\left(r/\xi(p),\ s/\tau(p),\ r/L,\ldots\right)
$$

is supported by the data. This is a hypothesis, not an imposed form. Consider separate hypotheses for geometry-driven dephasing and genuine interaction-sensitive effects. If there is no defensible finite correlation length ξ, analyze algebraic scaling or other appropriate variables instead. Require independent estimates of ξ and τ or use out-of-sample predictions to guard against tautological data collapse.

### Optional large-system methods

If the exact enumeration cannot resolve the main question, investigate one well-motivated scalable route (e.g. exact low-order endpoint expansion, controlled truncation of long edges, transfer matrices for finite-range approximants, tensor-network probability representations, or a sampling method with rigorous control of conditional probability ratios). A small total variation or state approximation error need not bound log probabilities or the modular OTOC. Provide explicit convergence tests and control of rare tails. Do not present an unvalidated approximation as a large-system result. Prioritize a solid analytical result and honest exact data over an ambitious unreliable simulation.

## 6. Research interpretation and success criteria

Answer the following questions explicitly in the final report:

1. Which observables are provably incapable of detecting the NN transition through global modular dynamics? Which bilocal geometries succeed, and in what precise sense?
2. What diverges at the NN endpoint: a spatial decay length, a characteristic modular time, both, or only a geometric length? Which signals vanish or become trivial at p=1/2?
3. Can the proposed NN OTOC diagnose SWSSB or Markov-length divergence independently of measuring the static fidelity or the local modular clock? If not, explain the redundancy precisely.
4. In PL, do interaction-sensitive OTOC quantities exhibit a robust thermodynamic signature at an independently identified static transition? Is the evidence instead consistent with smooth local-clock variation, overlap-driven dephasing, static baseline effects, or finite-size drift?
5. Is there a mathematical or well-supported numerical relationship between modular OTOC scales and physical CMI/Markov length? Does it distinguish the fidelity and Rényi-2 crossovers?
6. What additional assumptions or models would be needed for a general theorem connecting modular OTOCs to mixed-state phase transitions? Separate global even-sector statements from those concerning local marginals.

Classify each conclusion as **proved theorem**, **controlled asymptotic**, **numerical evidence**, **conjecture**, or **unresolved**. Identify the strongest defensible original contribution. If there is no independent dynamical order parameter, state that explicitly rather than equating a changing OTOC with a detected phase transition.

## 7. Repository deliverables and quality standards

Create a self-contained follow-up report, suggested path `report/modular_otoc_phase_transitions.md`, with the following structure:

1. Abstract and key findings (including negative results).
2. Physical motivation, models, strong symmetry, and prior work.
3. Exact NN theorems, no-go theorem, general string formulas, and proof of the scaling limits.
4. PL theoretical development and unresolved analytical issues.
5. Algorithms, pseudocode, numerical precision and resource requirements.
6. Static and dynamical results, with figures and tables at matched parameters.
7. Finite-size, geometry, baseline, local-clock, and thermodynamic-limit controls.
8. Assessment: modular OTOC as a genuine or redundant mixed-state transition diagnostic.
9. Conclusions, next research questions, and references.
10. Appendices with detailed proofs, tests, and fit/uncertainty definitions.

Add a concise summary and link to the follow-up report in `report/report.md` and the README without erasing the original report. Maintain the repository's existing organizational conventions, using a dedicated configuration, test files, data, figures, logs and manifest entries for this follow-up. Prefer isolated filenames/subdirectories to avoid overwriting previous production results.

Every plot must have a reproducible source dataset, plotting script and configuration or command. Include human-readable and machine-readable fit tables. Include static MI and CMI versus buffer size; figures comparing raw versus normalized OTOC; geometry and clock controls; and analytical scaling-collapse plots. Label exact formulas, illustrative curves and numerical points distinctly. Save actual runtimes, memory use where feasible, software versions, and seeds for any stochastic method. Include small dense-matrix checks, high-precision endpoint checks, arbitrary-mask tests and regression tests of the old backend. Test the full pipeline on a clean checkout when feasible.

Work in a dedicated branch such as `research/modular-otoc-phase-diagnostics`. Inspect git status before changes; do not discard unrelated user changes. Commit the code, tests, reports, figures and manageable data (respect existing repository conventions and avoid committing enormous intermediates). If permissions and remote access allow, push the branch to the existing GitHub repository and provide the exact branch/report URL. Do not force-push or overwrite main. If unable to push, leave reproducible local changes and state the precise blocker. Do not claim simulations or tests were executed unless they actually ran.

## 8. Priorities and execution plan

Proceed autonomously, using these priorities if the full program exceeds available resources:

- **P0 (mandatory):** general NN string theorem and no-go theorem, exact regulated and unregulated dynamics, critical double-scaling proof, static/clock null hypotheses, tests and analytical plots.
- **P1 (mandatory):** implement arbitrary bilocal geometries in the PL backend; execute a systematic feasible sweep with independent static comparisons, nested/interlaced/disjoint controls, phase distributions, and careful L/r/padding dependence.
- **P2:** derive endpoint expansions and interaction-sensitive diagnostics; seek a nontrivial analytic bound or a counterexample connecting modular curvature/loss to fidelity or conditional information.
- **P3:** controlled large-system extension and thermodynamic finite-size scaling, only if scientifically and computationally justified.

At completion, give a concise summary of the strongest new results, the extent to which the original hypothesis survived, all major caveats and open problems, paths to the report and data, tests actually executed, and the git commit/branch status. If a claimed relationship cannot be established, explain what concrete obstruction remains and what evidence would be required to settle it. Deliver the best complete research result possible within the execution budget, rather than a speculative promise of future work.
