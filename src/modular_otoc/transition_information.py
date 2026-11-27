"""Static comparison and constraints for pure XOR probes."""
import numpy as np
from scipy.special import logsumexp


def ising_overlap(L, p, alpha, sites):
    """Auxiliary Ising expectation for Rényi-2, on independent physical spin labels."""
    if p == .5:
        return float(len(sites) % 2 == 0)
    states = np.arange(2**L)
    score = np.zeros(len(states))
    sign = np.ones(len(states))
    for i in sites:
        sign *= 1-2*((states >> i)&1)
    for i in range(L-1):
        for j in range(i+1, L):
            rate = p*(j-i)**(-alpha) if alpha is not None else p*(j==i+1)
            cut = ((states>>i)^(states>>j)) & 1
            score += 2*np.log1p(-2*rate)*cut
    return float(np.sum(np.exp(score-logsumexp(score))*sign))


def affinity(prob, mask):
    labels = np.arange(prob.size)
    return float(np.sum(np.sqrt(prob)*np.sqrt(prob[labels^mask])))


def orbit_constraint(prob, A, B):
    """Independently evaluate the imaginary-time affinity and curvature bounds."""
    prob = np.asarray(prob, dtype=float)
    labels = np.arange(prob.size)
    l = np.log(prob)
    lA, lB, lAB = l[labels^A], l[labels^B], l[labels^A^B]
    delta = (lA - l) + (lB - lAB)
    lw = .25*(l+lA+lB+lAB)
    log_base = logsumexp(lw)
    mass = np.exp(lw - log_base)
    affinity_ab = affinity(prob, A^B)
    # e^(+/-delta/4) symmetrizes the opposite square diagonals.
    logcosh = np.logaddexp(delta/4, -delta/4)-np.log(2.)
    imaginary_time = np.exp(logsumexp(lw+logcosh))
    return dict(baseline=float(np.exp(log_base)), affinity_ab=affinity_ab,
                imaginary_time=float(imaginary_time), chi_reg=float(mass @ (delta**2)))


def quotient_information(prob, A, B):
    """I(row:column | XOR orbit) for distinct, independent, nonzero flips."""
    from .dynamics import orbit_representatives
    from .statics import relative_entropy
    if A == B or min(A,B) <= 0 or max(A,B) >= len(prob):
        raise ValueError("A and B must generate a four-point orbit")
    rep=orbit_representatives(len(prob), A, B)
    cells=np.stack([prob[rep],prob[rep^A],prob[rep^B],prob[rep^A^B]],axis=1).reshape(-1,2,2)
    mass=cells.sum(axis=(1,2),keepdims=True)
    product=cells.sum(axis=1,keepdims=True)*cells.sum(axis=2,keepdims=True)/mass
    return relative_entropy(cells,product)
