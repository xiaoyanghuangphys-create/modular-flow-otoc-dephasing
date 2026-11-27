# Can a modular OTOC detect a mixed-state phase transition?

**Abstract.** In an open dephased paramagnet, two neutral observables of bounded, sufficiently separated support have exactly factorized global modular OTOCs under nearest-neighbor noise. A pair of interlaced bilocal observables evades this obstruction. As the noise approaches one half at fixed modular time, its normalized coherence has a spatial length proportional to the full-chain Markov length, and the length loses all noise dependence when time is measured in local modular-clock units. The exact arbitrary-string solution identifies overlap dephasing as the mechanism. With power-law noise, re-pairing the same four physical endpoints at fixed overlap changes the OTOC, and disjoint dual strings develop a measurable response. Exact global state calculations through 24 sites distinguish these effects from the product-dual prediction. They do not locate a thermodynamic transition. We also prove an affinity sum rule that bounds the regulated curvature and the absolute time-dependent signal and obtain a non-Gaussian phase distribution for disjoint strings in a controlled sequence of uniform-endpoint and large-string limits.

**Key findings**

- **Solved NN benchmark.** At fixed $s\ne0$, the coherence length of the interlaced strings approaches $\xi_M/(16s^2)$ as $p\uparrow1/2$. At fixed phase angle $4hs$, all $p$ give the same normalized coherence. One independently measured field and two counts of dual cuts specify the entire family of OTOCs.
- **Interaction-sensitive measurement.** At $L=24,\alpha=1.75,p=.20,r=2$, the regulated curvatures for interlaced, nested and disjoint strings are $0.3511$, $0.3303$ and $0.02088$. The first two share the same union and overlap. The disjoint prediction of *every* independent-cut modular Hamiltonian is zero.
- **Static constraint on the signal.** The analytically continued regulated trace at imaginary modular time $i/4$ equals the root fidelity of the product flip. A persistent raw signal requires persistent individual charged-pair fidelities. The normalized curvature can remain large even when the weight of that signal goes to zero.
- **Finite-size limitation.** All three pairings have coherent, geometry-dependent responses. The sampled fidelity and Rényi-2 size crossings occur at different noise strengths. Neither produces a distinct, size-converged feature in the regulated OTOC. The large-string endpoint results below concern a specified order of limits, separate from fixed-noise thermodynamic scaling.

## Model, observables and prior work

Sites of the open chain are numbered $0,\ldots,L-1$. From $|+\rangle^{\otimes L}$ apply each $Z_iZ_j$ independently with probability $p_{ij}$. Applying the identity has probability $1-p_{ij}$. NN denotes nearest bonds of strength $p$. PL denotes all pairs with $p_{ij}=p/(j-i)^\alpha$, $\alpha>1$. Every error trajectory is an $X$ product eigenvector of $G=\prod_i X_i$ with eigenvalue $+1$. For $0<p\le1/2$ all even configurations occur, since nearest bonds span the even sector. With physical $X=-1$ encoded by a one, cut $j$ stores the parity through site $j$, with its integer bit in position $j$. The positive law $P$ on the $2^{L-1}$ cuts determines $K=-\log P$. Natural logs give entropies in nats. Modular time $s$ is dimensionless. The state at $p=0$ is a singular static endpoint.

The primary observable is the quarter-regulated trace of two Hermitian neutral flips $W=T_A,V=T_B$. With $W(s)=e^{-isK}We^{isK}$ define

$$
\begin{aligned}
\mathcal O(s)&=\mathrm{Tr}[\rho^{1/4}W(s)\rho^{1/4}V\rho^{1/4}W(s)\rho^{1/4}V],\qquad
a_W=\mathrm{Tr}(\sqrt\rho W\sqrt\rho W),\\
F^{\rm conn}&=\mathcal O(s)-a_Wa_V,\qquad B_0=\mathcal O(0),\qquad
\Delta F=B_0-\mathcal O(s),\\
D&=\Delta F/B_0,\qquad C=\tfrac12\mathrm{Tr}(\rho[W(s),V]^\dagger[W(s),V]).
\end{aligned}
$$

We use $D$ wherever $B_0>0$ and retain the absolute baseline and loss. The initial connected signal may already be nonzero. A complete set of conserved $X_i$ exists throughout these models. The dynamic question is whether the spatial dependence of their modular phases diagnoses an ordering or information scale.

**Literature conventions.** Lessa et al. use the unsquared Uhlmann fidelity with a pair of charged endpoints, accompanied by vanishing ordinary charged long-distance order, as a diagnostic of strong-to-weak spontaneous symmetry breaking (SWSSB). The purity-normalized Rényi-2 overlap weights the spectrum differently. Sang and Hsieh relate exponential spatial CMI decay to recoverability under hypotheses on geometry and local dynamics. Our full-chain and proper-window partitions specify two distinct limiting questions. The power-law channels also couple distant sites directly. [Lessa et al., PRX Quantum **6**, 010344](https://arxiv.org/html/2405.03639v3) · [Sang and Hsieh, Phys. Rev. Lett. **134**, 070403](https://arxiv.org/abs/2404.07251)

Fechisin et al., Eqs. (9), (16–17), use the product input at $g=1$ in a broader matrix-product-state family. Their edge probability for $\alpha>1$ is exactly the one above; their size-dependent normalization applies below one. Their ordering analysis uses a classical Ising representation of Rényi-2. Wei et al., Eqs. (3–5), use the same probability convention in this regime, the unsquared fidelity and purity-normalized Rényi-2, and report finite-size estimates in the MPS family. The symmetry crossing estimates here use our own product input and geometries. The quarter regulation follows the thermal correlator used by Maldacena, Shenker and Stanford. With the exact commuting phase representation below there is no need to postulate Lyapunov growth. [Fechisin et al., arXiv:2610.00480](https://arxiv.org/html/2610.00480v1) · [Wei et al., arXiv:2610.26229](https://arxiv.org/html/2610.26229v1) · [Maldacena, Shenker and Stanford, JHEP **08**, 106](https://arxiv.org/abs/1503.01409)

## Exact representation on the support

A physical error $(i,j)$ flips the dual mask $[i,j)$. For any two masks write the translated probabilities as $P_A,P_B,P_{AB}$, where $AB$ in a subscript means XOR. Let

$$
\delta=\log[P_A P_B/(P P_{AB})],\qquad w=(P P_A P_B P_{AB})^{1/4}.
$$

Conjugating a basis flip by $\rho^{is}$ attaches the phase $s[K(q)-K(q^A)]$. The four insertions visit the four corners of the orbit and collect one quarter power at each. Translating by either nontrivial flip reverses $\delta$ while preserving $w$, so $\mathcal O(s)=\sum w\cos(s\delta)$. The two terms in the commutator lead to the same final configuration with relative phase $s\delta$. Their squared difference gives $C=\sum P(1-\cos s\delta)$. Identity masks give $\delta=0$. Repeated masks have two physical corners, each visited twice. These formulas sum once per starting configuration in either case. In particular $\chi=C''(0)=\mathbb E_P\delta^2$ and $\chi_{\rm reg}=D''(0)=\mathbb E_{w/B_0}\delta^2$, whereas $\mathcal O''(0)=-B_0\chi_{\rm reg}$. The signed regulated distribution is symmetric; its characteristic function determines the full trace at every real time.

## A local-probe obstruction and the exact string theorem

Throughout this section $0<p\leq 1/2$, $h=\tfrac12\log[(1-p)/p]$, $\mu=\tanh h=1-2p$ and $q=\operatorname{sech} h=2\sqrt{p(1-p)}$. Each NN bond independently acquires an error bit $e_j$. The physical $X$-basis flip bit at site $i$ is $e_{i-1}\oplus e_i$, where $e_{-1}=e_{L-1}=0$. Prefix parity recovers $e_j$, proving the bijection onto the even sector. The $L-1$ commuting cut signs $Q_j=(-1)^{e_j}$ therefore have independent biased Rademacher distributions. Within the sector $\tau_j^z=Q_j$, $\tau_j^x=Z_jZ_{j+1}$ obey the Pauli algebra, $\rho=\bigotimes_j e^{h\tau_j^z}/(2\cosh h)$, and $K=\mathrm{const}-h\sum_j\tau_j^z$.

**Proved theorem (bounded neutral supports).** A physical neutral operator supported on $[a,b]$ has dual support contained in $[a-1,b]\cap[0,L-2]$. Expand the operator in physical Pauli strings and write each as a product of $X$'s and $Z$'s with a phase. Commutation with $G$ selects terms with an even number of $Z$'s. Pair their ordered positions consecutively. Each pair at $u<v$ equals $\prod_{j=u}^{v-1}\tau_j^x$, while $X_i=\tau_{i-1}^z\tau_i^z$ with identity on exterior cuts. All factors have support in the stated interval. The product modular unitary preserves any dual support. Thus Hermitian probes with disjoint dual supports have zero commutator for all $s$. Their regulated trace factors over the two disjoint support groups. The factor for $W$ is $\operatorname{Tr}[\sqrt{\rho_W}W(s)\sqrt{\rho_W}W(s)]=a_W$ by cyclicity, and similarly for $V$. Hence $\mathcal O(s)=a_Wa_V$, $F^{\rm conn}=\Delta F=C=0$, and $D=0$ wherever defined. One intervening physical site suffices. The raw, static value can still depend on $p$.

For any local operator, decompose it into the $G$-even and $G$-odd components. $P_+O_{\rm odd}P_+=0$, so positive density powers on both sides remove each odd insertion in the regulated trace. The state supplies modular phases on its support only. The argument for the commutator above concerns neutral probes within that support. Adjacent intervals can share dual cuts, disconnected supports can have overlapping convex hulls, and tracing the exterior changes the density operator generating the flow.

**Proved theorem (arbitrary flip strings).** Write $T_A=\prod_{j\in A}\tau^x_j$, $T_B=\prod_{j\in B}\tau^x_j$, $n=|A\cup B|$ and $k=|A\cap B|$. At a cut put $d=e^{h\tau^z}/(2\cosh h)$, $X=\tau^x$ and $\theta=4hs$. The evolved flip is $X(s)=e^{2ish\tau^z}X$. A cut reached by only one string contributes $\operatorname{Tr}(\sqrt d\,X\sqrt d\,X)=q$ to the regulated trace. A cut reached by both contributes $q\cos\theta$: its alternating four factors of $d^{1/4}$ weight either initial sign by $\sqrt{d_+d_-}=q/2$, with phases $e^{\pm i\theta}$. A cut reached by neither contributes one. Multiplication gives

$$
\begin{aligned}
a_A&=q^{|A|}, & a_B&=q^{|B|}, &\mathcal O(0)&=q^n,\\
\mathcal O(s)&=q^n\cos^k\theta, &F^{\rm conn}(s)&=q^n(\cos^k\theta-q^k),\\
D(s)&=1-\cos^k\theta, &\Delta F(s)&=q^n D(s).
\end{aligned}
$$

There is a second proof from the four-corner formula. For $K=-h\sum Q_j+\mathrm{const}$ the mixed difference is $\delta=-4h\sum_{j\in A\cap B}Q_j$. Each sign in the union occurs twice in each orientation across the four corners. The normalized geometric-mean weights make these signs independent and fair. The state weights retain the original bias. This argument counts every initial configuration once, including $A=B$ where a four-corner path revisits two configurations. In the state-weighted characteristic function each shared cut supplies $\cos\theta+i\mu\sin\theta$, giving

$$
 C(s)=1-\operatorname{Re}(\cos\theta+i\mu\sin\theta)^k,\qquad
 \chi_{\rm reg}=16h^2k,\qquad
 \chi=16h^2[k(1-\mu^2)+k^2\mu^2].
$$

Both dynamics start with half the corresponding curvature times $s^2$. The regulated phase variance is $(4h)^2k$, with fourth cumulant $-2(4h)^4k$. Thus $\log(1-D)=-k\theta^2/2+O(k\theta^4)$ near a revival with positive coherence. Gaussian accuracy in the exponent requires $k\theta^4\ll1$ and small $\theta$. At fixed $\theta\sqrt{k}$ the normalized fourth cumulant is $-2/k$. These dephasing intervals recur coherently. For $k>0,h>0$ the period of the real signal is $2\pi/(4h)$ for odd $k$ and $\pi/(4h)$ for even $k$, including $C$ for this biased state. The phase shift $\theta=\pi$ changes the sign of an odd-$k$ coherence and revives an even-$k$ coherence. For $k=0$ or $h=0$ the signals are constant.

![Physical endpoints and the dual cuts flipped in each probe pair](../results/transition/figures/nn_geometry.png)

*Dots mark the physical $Z$ factors. Colored lines show the cuts whose dual signs they flip. The interlaced, nested and noninterlaced examples here have $r=2$. Translation by any allowed number of sites leaves the NN laws unchanged.*

For $W=Z_xZ_{x+1}$ strictly inside $V=Z_0Z_r$, $n=r,k=1$ and $\mathcal O=q^r\cos\theta$. The normalized loss has no spatial dependence. For interlaced $Z_0Z_{2r},Z_rZ_{3r}$ and nested $Z_0Z_{3r},Z_rZ_{2r}$, $n=3r,k=r$. Both give the same raw, connected, normalized and state-weighted signal. Their individual affinities can differ. Noninterlaced $Z_0Z_r,Z_{2r}Z_{3r}$ have $k=0$. These comparisons demonstrate how pairing four separated local endpoints changes the response deeply inside an exactly solvable phase. Each interlaced operator has physical weight two but diameter $2r$.

![Regulated OTOCs and loss signals in time and space](../results/transition/figures/nn_signals.png)

*Exact interlaced NN formulas at $p=.40$. Top, one full odd-overlap period for $r=3,4$. The connected trace can start at a nonzero value, while both losses start at zero. Bottom, spatial cuts at fixed modular time.*

## What the NN spatial and temporal scales measure

In a positive-cosine lobe with $0<c=\cos(4hs)<1$, write $\xi_M=-1/\log q$ and $\xi_D=-1/\log c$. For the interlaced geometry the baseline decays with length $\xi_M/3$. The normalized coherence has length $\xi_D$ and the raw OTOC has inverse length $3/\xi_M+1/\xi_D$. The unnormalized loss is a difference of two exponentials with asymptotic length $\xi_M/3$. At exact positive revivals this loss vanishes. The connected trace is $(q^3c)^r-(q^4)^r$. Where $c\ne q$ its absolute large-$r$ inverse length is the smaller of $3/\xi_M+1/\xi_D$ and $4/\xi_M$. At $c=q$ it cancels identically. When $c<0$, an odd/even oscillation accompanies the envelope. The single-branch length assignments above are restricted to their stated lobe.

**Controlled asymptotic.** For $h\downarrow0$, $\log\cosh h=h^2/2+O(h^4)$ and $\log\cos(4hs)=-8h^2s^2+O(h^4s^4)$ for fixed $s$. Hence $\xi_M=\xi_F\sim2/h^2\sim[2(1/2-p)^2]^{-1}$ and $\xi_D\sim\xi_M/(16s^2)$ at fixed nonzero $s$. Take $r\to\infty$ with $r/\xi_M\to u$. Then $r h^2\to2u$ and the real and imaginary parts of $\log(\cos\theta+i\mu\sin\theta)$ are $-8h^2s^2+O(h^4)$ and $4h^2s+O(h^4)$, respectively. Consequently,

$$
\begin{aligned}
1-D &\longrightarrow e^{-16s^2u},&
C &\longrightarrow 1-e^{-16s^2u}\cos(8su),\\
\mathcal O &\longrightarrow e^{-(3+16s^2)u},&
F^{\rm conn}&\longrightarrow e^{-(3+16s^2)u}-e^{-4u},\\
\Delta F &\longrightarrow e^{-3u}(1-e^{-16s^2u}).
\end{aligned}
$$

![Nearest-neighbor double-scaling curves for six observables](../results/transition/figures/nn_collapse.png)

*Solid lines are the parameter-free limits. Crosses and circles are exact finite-$p$ calculations for the nearest available integer $r$ at each target $u$. The three colors denote distinct fixed modular times. The state-weighted distribution retains the finite oscillatory factor in $C$.*

For example at $s=.35$, taking $r$ nearest to $\xi_M/2$ gives $(r,D,C)=(24,.624669,.933004)$ at $p=.40$ and $(249999,.624689,.936209)$ at $p=.499$. The absolute errors against the predictions evaluated at the actual $u$ fall from $.00751$ to $7.26\times10^{-7}$ for $D$ and from $.00875$ to $8.81\times10^{-7}$ for $C$. At $p=.499999$ the errors are below $9\times10^{-13}$. Such long strings use the analytic law exclusively. They entail no large Hilbert-space enumeration. [Scaled observables and amplitudes](../results/transition/data/nn_space.csv)

The first crossing of $D=\eta$, $0<\eta<1$, occurs monotonically on the first positive lobe:

$$
s_\eta=\frac{\arccos[(1-\eta)^{1/r}]}{4h}
\ \sim\ \frac{\sqrt{-\log(1-\eta)}}{4}\sqrt{\xi_M/r}.
$$

The second expression takes both large $r$ and small $h$. At fixed $r$ the exact numerator remains and the time diverges as $h^{-1}$. At fixed $u>0$ the threshold time instead remains finite. At $p=.49,\eta=.2$, the first-crossing time decreases from 8.043 at $r=1$ to 2.083 at $r=16$ and .522 at $r=256$. Increasing overlap accumulates more independent phases in parallel. Distance traveled by an operator does not enter this calculation.

![Lengths, crossing times and curvatures under the two modular clocks](../results/transition/figures/nn_scales.png)

*Lengths are computed from the exact positive coherence and fidelity laws. The horizontal dotted control evaluates $\xi_D$ at $4hs=.25$. Dashed threshold curves in the lower-left panel use the large-$r$, small-$h$ approximation. The local curvature per overlapping cut is constant for $D$ at fixed $h$. The additional state-weighted term scales quadratically in the overlap.*

**Proved diagnostic redundancy.** The one-cut energy-change RMS of the earlier study is $\Omega=2h$ for NN noise. With phase clock $\theta=2\Omega s$, the function $1-D=(\cos\theta)^r$ has exactly the same spatial length at every $p$ in the positive lobe. For example it is $-1/\log\cos(.25)$ at $\theta=.25$. The field follows either from the nearest-neighbor charged-pair root fidelity $q$ via $h=\operatorname{arcosh}(1/q)$, or from one local modular frequency. These and the cut geometry determine even the bias of the state-weighted measure, $\mu=\sqrt{1-q^2}$. At fixed physical modular time the bilocal probe can recover the endpoint exponent; it supplies no independent transition information in this state family. At $p=1/2$, $K$ is scalar on its support. For these flips both affinities and the raw OTOC equal one, and $C,D,\Delta F,F^{\rm conn}$ vanish. $p=0$ is pure. Its static nonidentity flip affinities vanish and a generic flip leaves its one-dimensional support.

## Conditional-information length of width-two interior blocks

Let $J_b$ denote full-chain $I(A:C\mid B)$ for any nonempty end blocks and $|B|=b$. For NN noise the $b+1$ independent bond signs underlying the buffer are fixed by $B$ up to simultaneous reversal. The left end block determines the sign at one end of the buffer and the right end spins determine the other. The remaining cut bits on each side are independent. Thus $J_b$ is the buffer-conditioned entropy of one orientation. For an interior interval of $m$ spins, $S(m)=(m+1)h_2(p)-J_m$, by subtracting that binary ambiguity from the entropy of the $m+1$ independent signs, where $h_2(p)=-p\log p-(1-p)\log(1-p)$. With width-two end blocks,

$$
I_{\rm int}=J_b-2J_{b+2}+J_{b+4}.
$$

At fixed $0<p<1/2$, binomially grouping the two orientations by their number of negative signs gives $J_b\sim c_{b\bmod 2}(p)\,q^{b+1}/\sqrt{b+1}$, with strictly positive constants. One way to see the prefactor is to put the number at $(b+1)/2+d$, pull out $q^{b+1}$, and use the central-binomial estimate at fixed $d$. The remaining entropy times the likelihood factor is summable in $d$, decaying as $O((1+|d|)e^{-2h|d|})$. The two parity subsequences have different allowed $d$. Both shifts in the interior identity preserve parity, so $I_{\rm int}\sim(1-q^2)^2J_b=\mu^4 J_b$. The same exponential length follows for this geometry. The endpoint gives $J_b=\log 2$ and $I_{\rm int}=0$. Separated blocks have exactly zero ordinary MI at every $p$, since their incident NN error sets are disjoint. [Earlier detailed full-chain proof](report.md)

**Controlled opposite limit and stable algorithm.** At fixed $b$, $I_{\rm int}=2\mu^4+O_b(\mu^6)$ as $\mu\to0$. To see this, condition on the observed buffer and call the posterior weight of the less likely orientation $t$. By taking cumulative signs outwards from each buffer boundary, each width-two end block can be represented as two independent bond signs, both multiplied by a shared latent orientation; a known buffer-dependent sign is absorbed in the right block. The two blocks are conditionally independent given this orientation. If $v_i^+$ and $v_i^-$ are the outcome probabilities for one block in the two orientations, its marginal is $\pi_i=(1-t)v_i^+ +t v_i^-$. The joint differs from $\pi_i\pi_j$ by $\delta_{ij}=t(1-t)(v_i^+-v_i^-)(v_j^+-v_j^-)$. Only the outcomes $++$ and $--$ contribute, with likelihood differences $+\mu,-\mu$. Thus four cells have $|\delta_{ij}|=t(1-t)\mu^2$. At fixed $b$, $t\to1/2$ and $\pi_i\to1/4$. The quadratic KL term $\sum\delta_{ij}^2/(2\pi_i\pi_j)$ gives $2\mu^4$. The evenness under reversal of all hidden signs eliminates odd orders for finite $b$. Numerically we sum $\pi_i\pi_j[(1+x)\log(1+x)-x]$, $x=\delta_{ij}/(\pi_i\pi_j)$, with small-$x$ expansion and logarithmic outer binomial weights. This avoids subtracting three nearly equal conditional entropies. Direct decimal summation of the three entropies at 70 digits independently checks the calculation near maximal noise.

![Nearest-neighbor full-chain and interior CMI and the prefactor's order of limits](../results/transition/figures/nn_cmi.png)

*Exact logarithmic CMI, plotted down to $10^{-21}$ nats for legibility. The table retains smaller logarithms. Right, the ratio tends to one at fixed interior $p$ as $b\to\infty$ (dashed). Taking $\mu\to0$ first gives $2/\log2$ (dotted). The two left panels use odd $b$, fixing the binomial parity.*

At $b=60001$ the ratio $I_{\rm int}/(\mu^4 J_b)$ is 1.00006 at $p=.2$, 1.0202 at $.48$ and 2.3398 at $.499$. At fixed $b=1$ and $p=.499999$ it is 2.88539, consistent with $2/\log2$. The prefactor and the endpoint CMI therefore carry independent limit-order qualifications even though both geometries share the same interior-$p$ length. [Full and interior CMI data](../results/transition/data/nn_cmi.csv)

**Validation.** The analytic sweep uses signs and logarithms of the cosine envelope, a cancellation-free threshold inversion and stable log-affinities. The CSV marks an illustrative physical sensitivity threshold $\mathcal O(0)<10^{-12}$ and retains its logarithm; it introduces no probability floor. The time, space, threshold and CMI curves are deterministic. Tests give 840 comparisons between distinct nonzero masks on four cuts across four noise strengths. Independent computational-basis dense channel traces at $L=4,5,6$ cover repeated masks, the identity, noncontiguous and boundary strings. Additional checks cover arbitrary mixed neutral observables on disjoint dual supports, the vanishing charged projection, revivals, both endpoints and 70-digit calculations of $C,D$ and tiny interior CMI. [Analytic formulas](../src/modular_otoc/nn_strings.py) · [Tests](../tests/test_transition_nn.py) · [Run log](../results/transition/logs/nn_run.json)

## An affinity sum rule and information bounds

**Proved theorem.** Any strictly positive diagonal law on a finite flip-invariant support obeys an exact imaginary-time identity. Put $a_{AB}=\sum\sqrt{P P_{AB}}$ and use $B_0=\sum w$. The identity
$w e^{+\delta/4}=\sqrt{P_A P_B}$ and its opposite-sign version imply

$$
\mathcal O(i/4)=B_0\,\mathbb E_{w/B_0}\cosh(\delta/4)=a_{AB}.
$$

This is an analytic continuation of the finite characteristic function. It gives an independently measurable static moment of the full regulated phase distribution. Rewriting $w$ as the geometric mean of $\sqrt{P P_A}$ and its $B$-translate gives $B_0\le a_A$ by Cauchy–Schwarz. The other two factorizations give $B_0\le a_B,a_{AB}$. Each difference is an exact squared distance, for example $a_A-B_0=\tfrac12\sum[(P P_A)^{1/4}-(P_B P_{AB})^{1/4}]^2$.

Convexity of $v\mapsto\cosh(\sqrt v/4)$ for $v\ge0$ follows termwise from its power series. Jensen's inequality and the quadratic term yield

$$
\begin{aligned}
\chi_{\rm reg}&\le16\,\operatorname{arcosh}^2(a_{AB}/B_0)
\le32(a_{AB}/B_0-1),\\
0\le\Delta F(s)&\le\min\{2B_0,\; C(s),\;16s^2(a_{AB}-B_0)\},\qquad
|\mathcal O(s)|\le B_0\le\min(a_A,a_B,a_{AB}).
\end{aligned}
$$

Indeed $1-\cos u\le u^2/2$. On each orbit, $\cos(s\delta)$ is constant, and the total geometric-mean weight is bounded by the total arithmetic-mean weight. This proves $\Delta F\le C$ and $B_0\chi_{\rm reg}\le\chi$. Moreover $a_{AB}=B_0$ is **equivalent** to absence of all mixed phases on support, hence to an identically flat OTOC. The sum rule also bounds the regulated probability of $|\delta|\ge x>0$ by $(a_{AB}/B_0-1)/[\cosh(x/4)-1]$.

Thus a nonvanishing absolute OTOC or loss along a growing sequence of charged pairs requires nonvanishing root fidelity of **both** probes and of their product. The converse fails: a uniform parity state has all affinities one and no loss at any time. Even a positive lower bound on every affinity alone does not guarantee a positive baseline for general diagonal laws. On a four-point orbit, let three probabilities tend to $1/3$ and the fourth to zero. All three nontrivial affinities tend to $2/3$ while $B_0\to0$. These implications concern the amplitude of the raw signal. Dividing by a tiny baseline discards this constraint. In fact $B_0\chi_{\rm reg}\le16 B_0\operatorname{arcosh}^2(1/B_0)\to0$ whenever $B_0\to0$.

**A conditional-information bound with specified variables.** For two linearly independent masks use their orbit label $Z$ and two flip coordinates $U,V$. On an orbit of mass $m_z$ let $x_{00},x_{01},x_{10},x_{11}$ denote the *conditional* probabilities. Swapping rows or columns leaves the following result invariant. Define $I_{\rm orb}=I(U:V\mid Z)$ in nats. If $X=x_{00}x_{11}$ and $Y=x_{01}x_{10}$, the four differences between the conditional law and its product marginals are $\pm(X-Y)$. Pinsker gives $I_z\ge8(X-Y)^2$. The contribution of this orbit to $a_{AB}-B_0$ is $2m_z(X^{1/4}-Y^{1/4})^2\le2m_z|X-Y|^{1/2}$. Concavity after summing gives the distribution-independent bounds

$$
a_{AB}-B_0\le2(I_{\rm orb}/8)^{1/4},\qquad
B_0\chi_{\rm reg}\le64(I_{\rm orb}/8)^{1/4}.
$$

A lower bound $B_0\ge b_*>0$ consequently suffices to turn this into a bound on normalized curvature. A separate sufficient condition for the **state-weighted** curvature is $x_{uv}\ge m>0$ on every orbit. Every entry of the conditional product reference is then at least $4m^2$. The log is Lipschitz on $[\kappa,1]$ with $\kappa=\min(m,4m^2)$. Its product-law odds ratio equals one, so $|\delta_z|\le\|x-x_U x_V\|_1/\kappa$ and $\chi\le2I_{\rm orb}/\kappa^2$. This lower-weight hypothesis is restrictive in a long chain.

**Counterexamples and scope.** Consider a single orbit with probabilities $(1-2\epsilon-d,\epsilon,\epsilon,d)$, $d=\epsilon\exp(-1/\epsilon)$ as $\epsilon\downarrow0$. Its conditional mutual information tends to zero, bounded above by the entropy of either binary marginal. The log odds magnitude is asymptotic to $1/\epsilon$. Consequently $\chi=\chi_{\rm reg}\sim\epsilon^{-2}$, while the unnormalized curvature tends to zero. At $\epsilon=.0025$, $I_{\rm orb}=6.27\times10^{-6}$, $\chi_{\rm reg}=1.55\times10^5$ and $B_0\chi_{\rm reg}=2.58\times10^{-40}$. This example is a finite positive law, independent of the PL channel. For an example *within* the physical NN model, at fixed $0<p<1/2$ interlaced probes have $\chi_{\rm reg}\propto r$ while full-chain and width-two proper-window CMI at $b=r$ decay exponentially and separated-block MI is zero. Physical spatial CMI traces one exterior and conditions on its buffer. The odds ratio here conditions on the orbit of two chosen flips. An identification of those two conditional distributions would require a separate theorem. [Finite-state counterexample](../results/transition/data/bounds_counterexample.csv) · [Checks on the physical channel](../results/transition/data/bounds_physical.csv)

The three pairings of four endpoints share the *same* product flip in PL. Their individual $B_0$ can differ, so the common $a_{AB}$ offers a direct comparison. At $L=20,\alpha=1.75,p=.20,r=2$, $a_{AB}=.8857314$. The interlaced, nested and disjoint values of $\chi_{\rm reg}$ are respectively .43596, .41542 and .02055. The static Jensen upper bounds are .43749, .41678 and .02055 (rounded). Across all 287,028 primary probe/time combinations the saved raw and normalized curves satisfy the absolute loss inequalities within numerical tolerance. The full tilted sum equals $a_{AB}$ within $7.8\times10^{-16}$ over the targeted grid. Near this point the static gap already predicts most of the available curvature. The identity fixes a single exponential moment; broad spectra with that moment can still have different real-time responses. [Matched sum-rule and dynamics table](../results/transition/data/comparison_flow.csv)

## Endpoint expansion for extended masks

**Proved finite-chain expansion.** Set $t=1-2p$ and let $Q_S=\prod_{i\in S} Q_i$. The Walsh coefficient factorizes over independent edges into $t^{|S|}A_S(p)$, where $A_S$ is the product of $1-2p_{uv}$ over long edges whose interval $[u,v)$ intersects $S$ oddly. Write $a_i=A_{\{i\}}(1/2)$ and $J_{ij}=A_{\{i,j\}}(1/2)-a_i a_j$. A long edge covering both cuts enters $a_i a_j$ twice, so $J_{ij}>0$ for distinct cuts in the finite PL chain. On the uniform dual cube the characters are orthonormal. The logarithm of the Walsh inversion has one-body term $-t A_{\{i\}}(p)Q_i$ and two-body term $-t^2 J_{ij}Q_iQ_j+O(t^3)$.

The mixed derivative multiplies each character by $(1-(-1)^{|S\cap A|})(1-(-1)^{|S\cap B|})$. The multiplier equals four precisely when both intersection parities are odd, and vanishes otherwise. Define $O=A\cap B$. For nonempty overlap the leading frequency is $-4t\sum_{i\in O}a_i Q_i+O(t^2)$. For disjoint nonempty masks it is $-4t^2\sum_{i\in A,j\in B}J_{ij}Q_i Q_j+O(t^3)$. At finite $L$ both phase measures converge to the uniform cube. Consequently, writing $\chi_\star$ for either state or regulated curvature gives

$$
\begin{aligned}
\chi_\star &= 16 t^2\sum_{i\in O}a_i^2+O(t^3), && O\ne\varnothing,\\
\chi_\star &= 16 t^4\sum_{i\in A,j\in B}J_{ij}^2+O(t^5), && O=\varnothing .
\end{aligned}
$$

The remainders can depend on $L$ and both masks. The matched one-cut product reference has fields $\operatorname{arctanh}[t A_{\{i\}}(p)]$, so it predicts the entire leading overlapping frequency. It gives zero for disjoint masks. Interlaced and nested masks have equal leading overlap frequencies. At order $t^2$ the interlaced assignment admits pairs of cuts in opposite outer segments that pass both parity tests; nesting puts those two outer cuts in the same exclusive set.

**Controlled modular-time limits.** For overlap, at fixed $u=st$ and fixed $L$ both coherences $1-D$ and $1-C$ approach $\prod_{i\in O}\cos(4u a_i)$. For disjoint masks use $u=st^2$. The two coherences approach $\mathbb E_\epsilon\prod_{j\in B}\cos[4u\sum_{i\in A}J_{ij}\epsilon_i]$ for independent fair signs $\epsilon_i$. These laws follow directly by conditioning on one set of signs. At $L=9,\alpha=1.75,r=2$ the leading overlap coefficient is 0.5582935 for both interlaced and nested geometries. For disjoint strings it is 0.03691020. At $t=10^{-7}$ a 70-digit physical-basis channel recursion gives $\chi/t^2=0.55829375$ and $\chi/t^4=0.03691022$, respectively. For $u=1$ their normalized coherences are 0.74587974 and 0.98173761, versus limiting predictions 0.74587984 and 0.98173762. The test uses physical probabilities, four fractional powers and the full support sum. [Finite-chain precision data](../results/transition/data/endpoint_precision.csv)

### Can long strings compensate for weak single-cut weights?

**Proved bound in the endpoint coefficient.** For cut $i$ let $l=i+1$, $b=L-i-1$ and depth $d=\min(l,b)$. For each long edge length $e\le d$ precisely $e$ edges cross this cut. Thus $-\log a_i\ge\sum_{e=2}^{d}e^{1-\alpha}$. For $1<\alpha<2$ this suppresses a cut at least as fast as a stretched exponential in its depth. At $\alpha=2$ there is an exact finite-chain expression

$$
a_i=\frac{L}{2lb}=\frac12\left(\frac1l+\frac1b\right).
$$

To see this, index a crossing edge by distances $x=1,\ldots,l$, $y=1,\ldots,b$ and write $e=x+y-1$. The factors $1-e^{-2}=(e-1)(e+1)/e^2$ telescope along each row and then in $x$; omit the nearest bond $e=1$. There are at most two cuts at any specified depth. For $\alpha=2$ the squared weights are bounded by $d^{-2}$. For $1<\alpha<2$ they are bounded by a summable stretched exponential. Hence for **any** sequence of overlaps whose minimum depth tends to infinity, even with unbounded cardinality, $\sum_{i\in O}a_i^2\to0$ when $\alpha\le2$. This conclusion concerns the coefficient obtained by expanding first at fixed $L$. For $\alpha>2$ individual bulk cuts instead approach $a_\infty=\prod_{e\ge2}(1-e^{-\alpha})^e>0$, and a macroscopic bulk overlap retains an extensive coefficient. [Finite-chain cut and overlap products](../results/transition/data/endpoint_overlap.csv)

### Disjoint strings and a non-Gaussian endpoint phase law

**Controlled asymptotic for a different order of limits.** Take the finite-$L$ endpoint derivative, send both boundaries to infinity with the masks fixed, then extend two $r$-cut blocks $A=[0,r)$ and $B=[2r,3r)$, where the origin now fixes their relative positions in the bulk. With $f_e=1-e^{-\alpha}$, the pair coupling at cut separation $d$ is $J(d)=\prod_{e\ge2}f_e^{2\min(e,d)}-a_\infty^2$, with $a_\infty=0$ for $\alpha\le2$. Counting the multiplicity of each separation gives the bulk coefficient $B_r=16\sum_{d=r+1}^{3r-1}(r-|d-2r|)J(d)^2$. This permits an $O(r)$ computation even when the global density matrix is intractable.

| Exponent | Bulk disjoint-string coefficient $B_r$ for large $r$ | Mechanism |
|---|---|---|
| $1<\alpha<2$ | $\log B_r\sim-4r^{2-\alpha}/[(2-\alpha)(\alpha-1)]$ | The smallest separation sets the logarithmic rate. |
| $\alpha=2$ | $B_r\sim (11/108)r^{-2}$ | $J(d)=1/(4d^2)$ exactly in the bulk. |
| $\alpha>2$ | $B_r\sim 16c_\alpha^2 H_{2(\alpha-2)}r^{6-2\alpha}$ | $r^2$ pairs accumulate, despite a decaying per-pair coupling. |

Here $c_\alpha=2a_\infty^2/[(\alpha-1)(\alpha-2)]$ and $H_\nu=\int_0^1\int_0^1(2+y-x)^{-\nu}\,dx\,dy$. For $\alpha<2$, $J(d)$ decreases and its log is asymptotic to $-2d^{2-\alpha}/[(2-\alpha)(\alpha-1)]$, obtained by expanding $\log f_e$ and summing separately at $e\le d$ and $e>d$. The sum for $B_r/16$ lies between $J(r+1)^2$ and $r^2J(r+1)^2$. At $\alpha=2$ telescoping gives $J(d)=1/(4d^2)$ and the Riemann sum gives $H_4=11/108$. For $\alpha>2$, $\log(1+J(d)/a_\infty^2)=-2\sum_{e>d}(e-d)\log f_e\sim2d^{2-\alpha}/[(\alpha-1)(\alpha-2)]$. A Riemann sum now gives the last line of the table. Thus increasing the strings compensates for weak disjoint-cut interactions for $2<\alpha<3$, and produces a finite positive coefficient at $\alpha=3$. These are exact derivatives of a sequence of global states. They provide no uniform finite-$t$ approximation to those states.

![Single-cut attenuation, disjoint interaction accumulation, phase kurtosis and direct endpoint checks](../results/transition/figures/endpoint_scaling.png)

*Top left, the base-10 log of the overlapping curvature coefficient with $r=L/8$. The ordinate uses a symmetric-log scale. Top right, disjoint curvature coefficients and their asymptotes (dotted). Bottom left, the resulting standardized fourth cumulants and their continuum limits (dotted), with the colors of the upper-right panel. Bottom right, state-weighted (solid) and regulated (dashed) curvature errors relative to the leading coefficients; several lines visually coincide. The coefficient calculations reached $L=65{,}536$ and $r=16{,}384$. Actual near-endpoint density matrices in this check have $L=9$.*

**Controlled phase distribution.** The disjoint endpoint frequency is a bilinear form $X=\sum_{ij}M_{ij}\epsilon_i\eta_j$ in two independent sets of fair signs, with $M_{ij}=J_{ij}$. Its variance is $\sigma^2=\sum M_{ij}^2$. In the fourth cumulant only repeated copies of an edge and four distinct edges forming a rectangle survive after subtracting three variance squares. The result is $\kappa_4=-2\sum M_{ij}^4+24\sum_{i<k,j<l} M_{ij}M_{il}M_{kj}M_{kl}$. Edges sharing sign variables therefore need not yield a Gaussian phase, however large the number of terms.

For $\alpha\ge2$ in the ordered limits above, define $T$ on $[0,1]^2$ by $T(x,y)=(2+y-x)^{-\beta}$ with $\beta=2$ at $\alpha=2$ and $\beta=\alpha-2$ otherwise. Let $v_\ell$ be the squared singular values of this integral operator divided by their sum. At RMS-scaled time $z=4s t^2\sigma$, the common limiting coherence is

$$
\mathbb E\cos(zX/\sigma)\ \longrightarrow\
\prod_{\ell}(1+z^2 v_\ell)^{-1/2},\qquad
\frac{\kappa_4}{\sigma^4}\ \longrightarrow\ 6\sum_\ell v_\ell^2>0.
$$

To derive the limit, approximate the continuous kernel uniformly by a fixed step function on finitely many rectangles. For this approximation the normalized sums of left and right signs on subintervals converge by the ordinary central limit theorem to independent Gaussian vectors. A singular-value decomposition gives a sum of products of independent standard Gaussians, whose characteristic functions multiply to the stated answer. The exact mean-square error of replacing the normalized discrete matrix by its approximation is the squared Frobenius difference, using orthogonality of the sign products. This converges to the corresponding squared kernel integral and tends to zero as the step approximation improves. The rectangle expression for $\kappa_4$ gives the fourth-moment limit directly by Riemann sums. The scale $z$ describes the shape of the endpoint phase law, independently of the static transition brackets. At $\alpha=2,z=2$ exact sign averaging at $r=16$ gives coherence 0.43204, approaching the continuum value 0.44583. A Gaussian of the same variance gives 0.13534. The limiting standardized fourth cumulant is 5.9767. At $\alpha=2.5$ the corresponding three non-Gaussian numbers are 0.43755, 0.44711 and 5.9983. The continuum values use 64-point Gauss–Legendre quadrature in each variable. [Disjoint data, continuum predictions and finite-sign checks](../results/transition/data/endpoint_disjoint.csv)

For $1<\alpha<2$ the same limit order leads to a simpler, **rank-one** asymptote. Put $h_r=(\alpha-1)r^{\alpha-1}/2$, the width of the corner nearest the other string. From the product for $J$,
$\log[J(d+1)/J(d)]=2\sum_{e>d}\log(1-e^{-\alpha})\sim-2d^{1-\alpha}/(\alpha-1)$. For cut depths $u,v$ counted outward from that corner, the separation is $d=r+1+u+v$. On scales $u,v=O(h_r)$ the coupling divided by $J(r+1)$ approaches $\exp[-(u+v)/h_r]$ in the rescaled coordinates. This convergence also controls the norm. For $r+1\le d<3r$, the integral test gives $-\sum_{e>d}\log(1-e^{-\alpha})\ge (d+1)^{1-\alpha}/(\alpha-1)$. Each successive coupling ratio is at most $\exp[-3^{1-\alpha}/h_r]$. The squared, rescaled matrices are thus dominated by an integrable exponential tail. Since $h_r\to\infty$ and $h_r/r\to0$, their sums converge to the squared norm of the separable kernel $e^{-x}e^{-y}$ on the positive quadrant, equal to $1/4$. In particular,

$$
 B_r\sim 4h_r^2J(r+1)^2,\qquad
 \mathbb E\cos(zX/\sigma)\longrightarrow(1+z^2)^{-1/2}.
$$

The normalized phase is asymptotically the product of two independent sign sums. The largest normalized term of either linear sum is $O(h_r^{-1/2})$, so each tends to a standard normal by Lindeberg's criterion. Relative Frobenius convergence controls the phase error in mean square; the rectangle formula gives limiting excess kurtosis six. This limit holds for each fixed $1<\alpha<2$. Convergence can be very slow. At $r=16{,}384$ the ratio of $B_r$ to its sharpened asymptote is 3.4913 for $\alpha=1.25$ and 1.0420 for $\alpha=1.75$. A second evaluation bounds the omitted long-edge terms in the logarithmic ratio. It gives 1.003913 at $r=2^{48},\alpha=1.25$ and 1.019334 at $r=2^{18},\alpha=1.75$. These checks involve endpoint coefficients only. [Independent log-ratio tests](../tests/test_transition_endpoint.py)

For reproducibility, finite cut products are advanced one site at a time by adding and removing edges crossing the cut. Bulk products use log weights and a Hurwitz-zeta expansion of their tails. For example, $\sum_{e>R}(e-R)[-\log f_e]=\sum_{m\ge1}[\zeta(m\alpha-1,R+1)-R\zeta(m\alpha,R+1)]/m$ for $\alpha>2$. The ratio of successive positive terms is at most $(R+1)^{-\alpha}$. The code bounds the remaining correction by the geometric tail, then constructs all smaller separations by reverse sums. Very weak interactions stay in log form. The large-string coefficient calculations keep exact multiplicities. They do not extrapolate small-chain phase data or replace $-\log P$ with an auxiliary Ising energy. [Endpoint configuration](../configs/transition_endpoint.json) · [Independent checks](../tests/test_transition_endpoint.py)

## Independent static comparisons

### Ordering observables and the candidate noise intervals

For a charged endpoint pair $U=Z_iZ_j$, let $P_U$ be the probability after translating by its dual interval. Our two static observables are the **unsquared** Uhlmann fidelity $a_U=\sum\sqrt{P P_U}$ and the purity-normalized overlap $R_2=\sum PP_U/\sum P^2$. The ordinary charged correlator $\langle Z_iZ_j\rangle$ vanishes at distinct sites by diagonality in the physical $X$ basis. Thus long-range root fidelity would meet the charged-correlator part of the SWSSB criterion here. Finite-size crossings alone do not establish long-range order.

An independent calculation represents $R_2$ exactly as an auxiliary Ising correlator. In physical variables, the Fourier transform of the error law at a subset $S$ equals $\prod_{e\in\partial S}(1-2p_e)$ by edge independence. Parseval weights its square in the purity. Translation by $Z_iZ_j$ inserts the character $s_i s_j$ with $s_i=(-1)^{1_{i\in S}}$. The squared weight is proportional to $\exp[\sum_{u<v}J_{uv}s_us_v]$, $J_{uv}=-\log(1-2p_{uv})$. Hence $R_2=\langle s_i s_j\rangle_J$. At positive noise the finite couplings are ferromagnetic. At $p=1/2$ the infinite NN couplings align the Ising variables. Direct summation over the independent physical Ising spins checks the probability overlap on small chains. The modular Hamiltonian used for all time evolution remains $-\log P$ on its support. [Implementation and tests](../tests/test_transition_information.py)

For each $L$, center the static pair at separation $L/2$. An interval in the table brackets a sign change of the difference between the $L=20$ and $L=16$ static values. We retained the previous study's intervals at $\alpha=1.25,1.75$, added a static grid with step .005 near the candidate crossings at $\alpha=2$, and ran fixed-$r$ OTOCs on the same noise grid. The table gives the interlaced OTOC at $L=20,r=2,s=1$. The two numbers in each cell follow the increasing noise order. The static and dynamic geometries answer different questions; matching their noise and size tests the location of a putative transition rather than defining one from a dynamical feature.

| $\alpha$ | Static size crossing | $p$ bracket | Baseline $B_0$ | Absolute loss $\Delta F(1)$ | Normalized loss $D(1)$ |
|---:|---|---|---|---|---|
| 1.25 | Root fidelity | .010–.015 | .05190 → .08734 | .03642 → .05413 | .70167 → .61973 |
| 1.25 | Rényi-2 | .100–.105 | .72152 → .74588 | .09029 → .08450 | .12513 → .11328 |
| 1.75 | Root fidelity | .080–.085 | .40676 → .43478 | .27028 → .27736 | .66447 → .63794 |
| 1.75 | Rényi-2 | .200–.205 | .87376 → .88373 | .17365 → .16454 | .19874 → .18619 |
| 2 | Root fidelity | .205–.210 | .81369 → .82564 | .31975 → .30971 | .39297 → .37511 |
| 2 | Rényi-2 | .280–.285 | .94033 → .94536 | .15870 → .14887 | .16877 → .15747 |

There is no sampled sign change for $\alpha=2.5$ through $p=.49$. The normalized loss decreases across all six intervals. The raw loss increases at both lower-$\alpha$ fidelity crossings because their baselines grow sufficiently fast. At $\alpha=2$ it decreases at both crossings. With only two endpoints in each bracket, the curves give neither a singularity test nor an independent classification of the order. The separate $12,16$ comparison measures size drift. [Static values](../results/transition/data/comparison_order.csv) · [Brackets](../results/transition/data/comparison_brackets.csv) · [All three matched OTOCs](../results/transition/data/comparison_flow.csv)

![Static size crossings and global modular response on independently selected noise grids](../results/transition/figures/comparison_crossings.png)

*The static differences and the OTOC use the same noise axis; the static pair spans half the chain and the interlaced probe separation is fixed. Each row uses one decay exponent.*

### Block information, boundary conditions and the meaning of a length

The one-site $X$ mean is $m_i=\prod_{j\ne i}(1-2p_{ij})$. The shared edge drops out of $X_i X_j$, so its connected covariance is $c_{ij}=m_i m_j[(1-2p_{ij})^{-2}-1]$ at interior noise. The four cell differences of the two-site law relative to its product marginals are $\pm c_{ij}/4$. Expanding their relative entropy gives $I(i:j)=c_{ij}^2/[2(1-m_i^2)(1-m_j^2)]+O(c_{ij}^3)$. At fixed $0<p<1/2,\alpha>1$ the bulk mean is finite and positive. Consequently two-site MI has a tail proportional to $r^{-2\alpha}$. This exact statement about ordinary MI leaves open the effect of conditioning on an entire buffer. [675 matched spin-pair measurements](../results/transition/data/static_order.csv)

Write $a,b,c$ for the consecutive block widths. **G1** partitions the entire finite chain with balanced end blocks. **G2** fixes $a=c=2$ in an infinite exterior. **G3** fixes $a=b=c$ in an infinite exterior. A long edge with one end in a window projects to an independent single-site flip there; exact exterior product factors implement all such edges. MI and CMI are evaluated as relative entropies; direct entropy subtractions provide an independent numerical check. Here are measurements in nats at $\alpha=1.75,p=.20$.

| Buffer $b$ | Geometry | Block MI | CMI |
|---:|---|---:|---:|
| 4 | G1, $(8,4,8)$, $L=20$ | .0017230 | .649217 |
| 4 | G2, $(2,4,2)$, infinite exterior | .000002861 | .00006764 |
| 4 | G3, $(4,4,4)$, infinite exterior | .000006902 | .00013088 |
| 16 | G1, $(2,16,2)$, $L=20$ | .000003902 | .500199 |
| 16 | G2, $(2,16,2)$, infinite exterior | .00000005179 | .0000012392 |

At $b=16$ the block widths are identical, isolating the difference between imposing global parity and tracing the exterior. Convexity of the log-tail curves also matters. We fit $Ae^{-cb}$, $Ab^{-c}$, $Ae^{-cb^\beta}$ and $P_0+Ae^{-cb}$ to **log CMI**, then extrapolate to the next two buffers. For the G2 data at the same noise and exponent, entries below are RMS errors on those held-out log values. The archived table includes in-sample residuals, all three window choices, block MI, all noise values and parameter estimates.

| Fit buffer window | Held out | Exponential | Power law | Stretched | Plateau + exponential |
|---|---|---:|---:|---:|---:|
| 3–10 | 11, 12 | .33441 | .19347 | .01271 | .22241 |
| 7–14 | 15, 16 | .17121 | .07737 | .00300 | .09182 |

For the later fit window the signed residuals (predicted minus measured log CMI) at $b=15,16$ are $(-.1293,-.2047)$ for the exponential, $(+.0610,+.0908)$ for the power law, $(-.00190,-.00380)$ for the stretched exponential, and $(+.0531,+.1185)$ for the plateau model. The fitted stretch exponent drifts from .404 to .335 and the power-law fit exponent from 2.51 to 3.11. The held-out log error favors curvature over a single exponential within these windows. Two nearby validation buffers and a maximum of sixteen sites of conditioning cannot determine the asymptotic law or identify a PL Markov length. A ratio of dynamical and Markov lengths would inherit both uncertainties. [Information table](../results/transition/data/static_information.csv) · [Fit windows, parameters and residuals](../results/transition/data/static_tail_fits.csv)

![Global and interior MI and CMI by physical buffer width](../results/transition/figures/static_information.png)

*Finite-chain and exact infinite-exterior block comparisons use the same channel. The columns use different exterior or block-width limits.*

The same distinction changes the modular operator itself. At $\alpha=1.75,p=.20,r=2$ the global interlaced $\chi_{\rm reg}$ at $L=12,16,20$ is $.81872,.57245,.43596$. Trace just the two outermost physical sites while retaining the same physical endpoints and the respective values become $.46254,.37925,.31349$. Taking the infinite exterior first gives $.04657$ and $.05197$ for proper windows of widths 9 and 13. Increasing that window changes its modular Hamiltonian. Taking $L\to\infty$ for a global even-sector flow at fixed $r$, then increasing $r$, is a distinct limiting procedure. [450 global and reduced-flow measurements](../results/transition/data/static_flow_control.csv)

![Global and reduced-state modular curvature at matched physical probes](../results/transition/figures/static_flow_control.png)

*The two finite-chain series share the physical probe positions. Infinite-exterior curves specify a finite subsystem on which the modular Hamiltonian is constructed.*

## Power-law strings in the global even sector

We enumerated 160 states and 4,556 probe choices for $L=8,12,16,20$, $\alpha=1.25,1.75,2,2.5$. At the three smaller lengths the common grid was $p=.01,.025,.08,.10,.15,.20,.30,.40,.48,.50$. At $L=20$ it was $.01,.08,.10,.20,.40,.48$. At each size we included both endpoints of each previously determined crossing bracket for $\alpha=1.25,1.75$. A selected extension added 132 global measurements across five states of length 22 and two of length 24. The latter used $\alpha=1.75$, $p=.08,.20$. Each measurement uses the exact finite-chain error distribution. No spectral fit, sampling noise or auxiliary Rényi-2 Ising dynamics enters these curves. [Primary grid](../configs/transition_pl.json) · [Size extension](../configs/transition_pl_sizes.json)

The three principal families place their endpoints in the same hull of $3r+1$ physical sites. The local control places a bond at each extremity. The one-overlap control puts one inner bond inside a bilocal spanning the hull. A second fixed-overlap family uses two comparable intervals that overlap on just one cut as the union grows. For the fixed-union control, six cuts are distributed between two intervals with $k=0,\ldots,6$. At $k=0$ these intervals touch at a physical endpoint. At $k=6$ they are identical. These controls have a different physical endpoint arrangement from the noninterlaced disjoint pair. The centered series have positive padding. Repeated calculations pin the leftmost endpoint to site zero at $p=.10,.20$. Every record includes the translation, physical endpoints, both masks and both padding lengths.

![Power-law raw and normalized modular dynamics for matched string geometries](../results/transition/figures/pl_geometry.png)

*Centered strings at $L=20$, $\alpha=1.75$, $p=.08$, $s=1$. The same finite-chain probabilities enter all six panels. The connected panel includes the static disconnected subtraction. The loss panel removes the full static OTOC value.*

**Numerical evidence for pairing sensitivity.** At $L=24$, $p=.20$, $\alpha=1.75$, $r=2$, the interlaced and nested strings have the same union, overlap, symmetric-difference set and padding $(8,9)$. Their baselines are nearly equal, $0.88587$ and $0.88645$, while their regulated curvatures are $0.35107$ and $0.33027$. The normalized losses at $s=1$ are $0.16175$ and $0.15299$. The noninterlaced pair, with disjoint dual masks, has $\chi_{\rm reg}=0.02088$ and $D(1)=0.01039$. A product of arbitrary one-cut laws predicts exactly zero for this last signal. The interaction is detectable with four separated physical endpoints.

![Overlap and union controls in the power-law state](../results/transition/figures/pl_fixed.png)

*The first two columns hold one of $n,k$ fixed. In the last column oscillations are sampled on the displayed time grid, which can miss short late-time cycles. The separate threshold algorithm refines candidate intervals.*

For $L=20,p=.20,\alpha=1.75$, keeping $k=1$ and growing $n$ from 3 to 15 reduces the regulated curvature from $0.36535$ to $0.23836$. At fixed $n=6$ the sequence for $k=0,1,2,3,4,5,6$ is $0.6410,0.2595,0.4360,0.7586,1.1050,2.1166,3.1188$. Thus neither a universal per-cut contribution nor monotonicity in overlap alone describes the complete family. In particular the shared physical endpoint at $k=0$ gives a sizeable interaction between adjacent dual intervals.

### Marginal-matched product prediction and phase cancellation

For each finite PL state use $h_j^{\rm ref}=\operatorname{atanh}\langle Q_j\rangle$, where the mean is the product of the sign factors of all edges crossing cut $j$. The product law with these one-cut marginals has mixed phase $d_0=-4\sum_{j\in A\cap B}h_j^{\rm ref}Q_j$. Under the true four-corner weights define $d_1=\delta-d_0$. We compute $\mathbb E d_0^2,\mathbb E d_1^2,\mathbb E d_0d_1$ and the centered covariance under both measures. The exact decomposition of the second moment uses the **uncentered** cross moment. Symmetry makes the means zero under regulated weights. The state means generally remain nonzero. An independent reference prediction instead uses the product law throughout, giving $\chi_{\rm reg}^{\rm prod}=16\sum_{A\cap B}(h_j^{\rm ref})^2$ and coherence $\prod_{A\cap B}\cos(4h_j^{\rm ref}s)$.

At $L=20,\alpha=1.75,p=.20,r=2$ the interlaced regulated curvature decomposes as $0.95917+0.22541+2(-0.37431)=0.43596$. Its product-law curvature is $0.82874$. At weaker noise the cancellation can be much larger. At $L=16,p=.01$ the three contributions before doubling the cross term are $147.05,103.81,-123.38$, yielding $4.095$. Reporting only the residual variance would miss most of this cancellation. At $L=16,p=.48$ the independent prediction is $0.00016087$, close to the measured $0.00016075$, as expected from the fixed-size endpoint expansion.

![Relative roles of geometry, independent clock and interaction near the static brackets](../results/transition/figures/pl_clock.png)

*The clock is the root-mean-square single-flip modular energy of cut $\lfloor(L-2)/2\rfloor$ under the actual state. This is measured independently of the bilocal probes. The right panels show the two nonnegative contributions plus the total. Their discrepancy includes twice the cross moment. The frozen endpoint has no rescaled clock.*

The following comparisons hold the interlaced geometry fixed at $L=20,r=2$. Each interval is the independent static $L=16,20$ size-trend bracket. Arrows connect the two calculated endpoints.

| $\alpha$ | Static diagnostic and $p$ interval | $\chi_{\rm reg}$ | Loss at one independent clock unit $D(1/\Omega_{\rm cut})$ |
|---|---|---:|---:|
| 1.25 | Root fidelity, .010–.015 | 1.797 → 1.562 | .04685 → .05191 |
| 1.25 | Normalized Rényi-2, .100–.105 | .27147 → .24439 | .09436 → .09552 |
| 1.75 | Root fidelity, .080–.085 | 1.791 → 1.701 | .23788 → .24645 |
| 1.75 | Normalized Rényi-2, .200–.205 | .43596 → .40606 | .43403 → .44174 |

Regulated curvature declines and the rescaled response rises through *both* types of bracket. Absolute loss rises through the two fidelity brackets and declines through the two Rényi-2 brackets at this size and time. Its extra envelope is substantial. For $L=20,p=.20,r=2$, increasing $\alpha$ through $1.25,1.75,2,2.5$ gives curvatures $0.02114,0.43596,0.98582,2.73596$. The controls therefore register substantial dependence on the range of the noise even outside the two independently refined exponent slices.

### Phase distributions, characteristic functions and first crossings

![Signed phase distributions and Gaussian/product predictions](../results/transition/figures/pl_spectra.png)

*The upper panels give signed probability mass in bins, with each quartet contributing both orientations. The unsmoothed orbit spectra are stored in the data archive. The lower panels compare regulated coherence with an independent product model and with a Gaussian using the actual second moment.*

At $L=12$, $\alpha=1.75$, $r=2$, the interlaced regulated excess kurtoses at $p=.01,.10,.40$ are $-1.693,-1.244,-0.945$. For $x=s\sqrt{\chi_{\rm reg}}=0.25$, the absolute errors in the loss predicted by $1-e^{-x^2/2}$ are $0.00027,0.00020,0.00015$. At $x=2$ they are $0.413,0.229,0.102$. The Gaussian approximation captures the early-time signal, with visible departures at order-one scaled times. In the same three cases the top 1% of regulated mass in absolute phase contributes $1.92\%,2.51\%,3.13\%$ of curvature. The state-weighted masses have different signed quantiles and tail contributions. The archive reports raw fourth moments and central fourth cumulants for both measures.

At $L=20,\alpha=1.75,s=1$, across all 40 interior $(p,r)$ interlaced cases in the primary grid, the independent marginal-matched product law predicts $D$ with mean absolute error 0.344. The uniform one-cut-clock predictor $1-\cos^k(2s\Omega_{\rm cut})$ gives 0.556. The in-spectrum Gaussian gives 0.0893. This last comparison uses the measured target curvature and consequently tests shape only. The independent predictions use no parameter fitted to the target OTOC. All errors, including absolute maxima, are available for $s=.25,1,4$ and three sizes. [Prediction errors](../results/transition/data/pl_prediction_errors.csv)

![First thresholds for interlaced, nested and disjoint dual strings](../results/transition/figures/pl_thresholds.png)

*The adaptive bracketing search uses the certified chord bound in the primary study. Thresholds are .05, .20 and .50 for the two measures individually. The time window is $[0,256]$. Across 27,336 searches, 24,137 bracket a crossing, 1,711 are censored by the time window, and 1,488 are exactly flat. No unresolved tangencies occurred.*

At $L=20,p=.20,\alpha=1.75$, the regulated .20 arrival for interlaced strings decreases from $1.087$ at $r=1$ to $0.734$ at $r=5$. With the noninterlaced pairing it increases from $3.495$ to $8.126$. Both sequences use the same four endpoint locations at a given $r$. This reversal shows directly how geometry changes the clock of phase accumulation. The stored grid maxima of the absolute loss are lower bounds to a continuous-time maximum on $[0,1],[0,16],[0,256]$.

### Spatial-decay and thermodynamic controls

![Centered and boundary-pinned fixed-separation convergence through 24 sites](../results/transition/figures/pl_sizes.png)

*The centered $L=22,24$ points are selected global exact calculations. At fixed separation they enlarge the exterior. Near each chain's largest available $r$, padding shrinks. For $L=24,r=7$ only one site remains on either side.*

For $\alpha=1.75,p=.20,r=2$, the centered interlaced curvatures are $0.57245,0.43596,0.38898,0.35107$ at $L=16,20,22,24$. The nested curvature at $L=22,24$ changes from $0.36827$ to $0.33027$. The noninterlaced values $0.02076$ and $0.02088$ are closer, while the small absolute signal would require a separate larger-size study before a limit could be assigned. At $p=.08,s=1$, even the sign of the first local spatial log slope of interlaced coherence changes between $L=16$ and 20.

We compared positive-window spatial data at $s=1$ against exponential, power, fixed $\exp(-c\sqrt r)$, and exponential-to-plateau profiles. Fits minimize squared log residuals. We also refit without the last separation and predict that held-out point. The table shows interlaced coherence for $\alpha=1.75,p=.20$.

| $L$ | $r$ window | Exponential inverse length | Exponential log RMSE | Power-law log RMSE | Stretched log RMSE |
|---:|---:|---:|---:|---:|---:|
| 16 | 1–4 | .08884 | .01009 | .02956 | .01988 |
| 20 | 1–4 | .05524 | .00940 | .02145 | .01547 |
| 24 | 1–4 | .03534 | .00876 | .01641 | .01263 |
| 24 | 3–7 | .05265 | .00129 | .01029 | .00566 |

The plateau fits in these four examples push the plateau to negligible amplitude. On the $L=24$, $r=1$–4 window the held-last absolute log errors are 0.0263 (exponential), 0.0441 (power), and 0.0360 (stretched). Despite a reasonable local exponential description, the apparent inverse length changes by a factor of 2.5 across sizes on the same window. Raw signals, baselines and normalized coherences have their own independent fits, and sign-changing windows are explicitly ineligible. The archive contains 336 such model/window comparisons. **Unresolved:** no thermodynamic PL modular length or independent critical scaling function is established. Arbitrarily replacing the needed independent length by a parameter fitted to sparse same-chain data would discard this size uncertainty. [Fit and sensitivity table](../results/transition/data/pl_spatial_fits.csv)

**Numerical methods and scope.** We group the exact four corners by XOR orbits and correct their multiplicities when the masks agree or include the identity. We accumulate squared sine losses near zero time. Subnormal geometric weights use a shifted log normalization. In the primary sweep the smallest regulated baseline was 0.002095 and the largest reconstructed-curvature absolute residual in the regulated decomposition was $1.03\times10^{-12}$. The negligible-baseline flag uses $10^{-8}$. Direct Hilbert-space tests at $L=7$ use the physical channels in the computational basis, then perform the traces on the even support for disjoint, overlapping, identical and identity masks. The principal sweep ran in 226 seconds with 333 MiB peak RSS on the reference machine. The exact $L=22,24$ supplement ran in 31 seconds with 827 MiB peak RSS. The [pair table](../results/transition/data/pl_summary.csv) indexes every time series and records complete phase statistics, endpoints, field clocks, and raw static terms. The [spectra archive](../results/transition/data/pl_spectra.npz) retains all orbit values and masses for 500 representative cases. Every other spectrum is reconstructible via the row-indexed export command. The plots show deterministic sums.

## What can a modular OTOC diagnose?

1. **Which NN probes respond? — Proved theorem.** Separating the dual supports of two bounded, neutral physical operators factorizes their global trace for all modular times. Odd components disappear between positive powers of the global state. A local bond inside a long pair reads the fidelity envelope with a single oscillation. Interlaced and nested pairs produce a spatially varying normalized coherence because their overlap increases. Physical separation of the four endpoints alone does not specify a response.
2. **What diverges? — Controlled asymptotic.** Approaching the NN endpoint at fixed nonzero time, the interlaced coherence length diverges in proportion to the Markov length. At fixed separation its first threshold time diverges like $1/h$; at fixed positive $r/\xi_M$ that time has a finite limit. Directly at the endpoint, $\rho$ is proportional to the identity on its support and every neutral modular evolution freezes. Full-chain CMI is $\log2$, proper-window CMI vanishes, and the charged-pair root fidelity equals one throughout the chain.
3. **Does the NN OTOC give independent transition information? — Proved theorem.** The nearest-pair fidelity fixes $h$ on this branch, as does an independently measured one-cut modular frequency. Given $h$ and the two masks, the entire regulated trace and state-weighted commutator follow. At fixed $4hs$, the noise dependence of the normalized regulated signal disappears. Its shared fixed-time exponent with $\xi_M$ is exact, while its interpretation as an independent diagnostic fails this control.
4. **Does PL pairing diagnose a static phase boundary? — Numerical evidence and unresolved limit.** Re-pairing at fixed overlap changes the phase distribution and disjoint strings respond. This detects interactions in $-\log P$. The growing baseline, covariance with the one-cut reference, and size drift all affect the proposed diagnostics. The branches sampled across the independent static intervals show no size-converged feature from which we could identify either transition. A thermodynamic PL phase diagnostic remains possible but unestablished. Even $L=24$ supports only seven interlaced separations with positive padding.
5. **What connects the scales? — Proved theorem for NN and static affinities; unresolved for PL spatial CMI.** The NN field explains the exact fixed-time length relation. The imaginary-time sum rule bounds every raw signal using charged-pair affinities and constrains the regulated phase variance. It does not select a Rényi-2 size crossing. The finite-state counterexample rules out an unconditional normalized-curvature bound from orbit CMI that tends to zero with that CMI. The exact NN example also rules out a general decaying upper bound by spatial buffer CMI for these growing probes. PL proper-window CMI tails over the measured range do not fix a Markov length.
6. **What might extend the result? — Conjecture and unresolved assumptions.** A candidate sufficient route is to control the conditional log-likelihood ratios of physically local flips, uniformly over increasing volumes and probe positions, while bounding the regulated weight of the excluded rare configurations. A link to a spatial Markov length would also need a theorem comparing these conditional laws with conditioning on the physical buffer, a baseline estimate for normalization, and an independent estimate of the static scale. Such bounds might first be tractable in full-rank, finite-range Gibbs-like marginals. A parity-projected global state requires its own order-of-limits argument. In a model with noncommuting modular terms one would additionally need to control time evolution outside the initially chosen supports. None of these conditions follows simply from small physical MI or CMI.

The strongest model-independent result here is the affinity sum rule together with its signal and curvature bounds. The most discriminating measurement in this channel compares two pairings of the same sites and includes the disjoint pairing as a zero prediction for independent cuts. It isolates modular interactions even in a regime where the available sizes cannot determine their thermodynamic scaling.

## Computational appendix

### Algorithms and precision

The global enumeration begins with exact NN Bernoulli probabilities in the dual basis. Each remaining physical edge acts once by positive XOR convolution. This avoids cancellation when reconstructing small probabilities from Fourier amplitudes. For $N=2^{L-1}$ states the distribution costs $O(L^2N)$ time and $O(N)$ auxiliary space. A single exact probe evaluation is linear in the number of orbits per time. Distribution quantiles additionally require sorting. No Monte Carlo sampling or fitted ensemble enters the global phase sums.

```text
for each open chain and noise:
    construct P by independently applying all nearest bonds
    for each remaining edge (i, j) in increasing length:
        old = P
        P[x] = (1 - p_ij) old[x] + p_ij old[x XOR interval(i, j)]
    for each probe pair A, B:
        enumerate the smallest integer in each orbit of A and B
        read the four translated probabilities, including repeated corners
        compute signed log ratios, their state masses, and normalized geometric masses
        accumulate 2 sin²(s delta / 2) separately against the two measures
        bracket the earliest threshold in time order with the curvature bound
```

All time evolution uses positive supported probabilities. Pairwise log-ratios use a near-equality branch and the four-corner geometric mean uses logarithms. For threshold search $|D''(s)|\le\chi_{\rm reg}$ and $|C''(s)|\le\chi$, so on an interval of width $v$ the deviation above its linear interpolant is bounded by $\chi_\star v^2/8$. The search excludes intervals below the bound and recursively subdivides the others, earliest first. It distinguishes a certified bracket, a flat curve, an unresolved tangency and no crossing by the finite horizon. An alternate 252-point search with fifty-fold tighter tolerance gave identical status and overlapping brackets in 54 spot checks across three noise values and all three principal geometries. Finite-window grid maxima are lower bounds on the continuous maxima. A single identified crossing need not define a propagation velocity. [Threshold implementation](../src/modular_otoc/dynamics.py) · [PL scan configuration](../configs/transition_pl.json)

Matched static scans compute $I(A:C)$ and $I(A:C\mid B)$ directly from normalized physical probabilities using a nonnegative KL summand stable around independence. The measurements sample deterministic channel laws. The hold-out and window tests quantify extrapolation sensitivity, while independent dense matrices, arbitrary masks, direct Ising enumeration, decimal endpoint calculations and analytic identities test computation error. No regression standard error can account for changing $L$, padding, or the choice of global versus marginal generator. [Static controls](../scripts/transition_static.py) · [Independent test suite](../tests)

The grid, datasets, figures and commands are indexed in the follow-up manifest. The measured environment used Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1 and Matplotlib 3.9.4 on arm64 macOS. The principal PL scan took 226 seconds; the $L=22,24$ supplement took 31 seconds and used 827 MiB peak RSS. Static information and crossing comparisons took 17 and 18 seconds respectively. The NN closed-form spatial sweep reached $r=150{,}000{,}000{,}007{,}727$; the finite-channel PL data end at $L=24$. The larger lengths in the endpoint figure are coefficients of a controlled expansion. Per-stage timings are machine-dependent. [Manifest](../results/transition/manifest.json) · [Run logs and clean reproduction](../results/transition/logs) · [Dependency versions](../requirements.txt)

### Reproduction and data access

From the repository root with the pinned dependencies installed, these commands test and regenerate the study. Give the runner a new or empty directory. It reads the committed configurations, evaluates the independent static brackets before the corresponding dynamic scan, rebuilds the figures, and compares numerical outputs to the release. The original study's verifier remains available as `python scripts/verify.py`.

```sh
PYTHONPATH=src python -m pytest -q
python scripts/transition_manifest.py --check
python scripts/transition_reproduce.py --out /tmp/modular-otoc-reproduction --check-reference
python scripts/transition_spectra.py --export main:123 --file /tmp/modular-otoc-spectrum.npz
```

The primary table uses zero-based row IDs to index the time curves. The spectrum inventory covers each configuration and both probability measures at full binary64 precision. For the 4,556 primary cases and 132 larger-size measurements, the inventory covers 657,812,992 signed entries (15.79 GB before compression when written separately). Each digest covers signed phases, state weights and regulated weights in fixed order. All 500 directly archived spectra matched the regenerated digests bit for bit. Export any row by its table and index, e.g. `extension:0` for the larger-size supplement. The archive additionally stores the independent-cut phases for 500 representative cases; the primary exporter `scripts/transition_pl.py --export-row 123 --spectrum-file /tmp/phase-with-reference.npz` reconstructs that extra field. Floating-point digests are exact for the reference environment. [Spectrum inventory](../results/transition/data/pl_spectrum_index.csv) · [Time curves](../results/transition/data/pl_curves.npz) · [All tabular results](../results/transition/data)

Primary references and their observable conventions are linked in the introduction. The original report contains independent physical-basis, marginal-projection and legacy bond-probe validation. [Original study](report.md)
