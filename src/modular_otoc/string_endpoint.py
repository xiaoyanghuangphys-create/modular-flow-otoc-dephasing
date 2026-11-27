"""Leading derivatives at maximal noise for finite or bulk dual flip strings.

Bulk quantities take the endpoint derivative first at fixed L, then send both
physical boundaries to infinity at fixed masks. All logarithms are natural.
"""
import numpy as np
from scipy.special import logsumexp, zeta

from .bulk import log_infinite_product


def cut_log_amplitudes(length, alpha):
    """log A_{i}(p=1/2), computed together in O(L) positive sums."""
    if length < 2 or (alpha is not None and alpha <= 1):
        raise ValueError("Require L >= 2 and a summable power law")
    if alpha is None:
        return np.zeros(length - 1)
    edges = np.arange(2, length, dtype=float)
    cost = np.r_[0., 0., -np.log1p(-edges**(-alpha))]
    suffix = np.r_[np.cumsum(cost[::-1])[::-1], 0.]
    # Advancing from cut i-1 to i inserts all opportunities to its right and
    # removes all to its left. Their difference is a tail of positive costs.
    i = np.arange(1, (length - 2)//2 + 1)
    left_half = np.cumsum(np.r_[suffix[1], suffix[i+1]-suffix[length-i]])
    cuts = np.arange(length-1)
    return -left_half[np.minimum(cuts, length-2-cuts)]


def pair_log_coupling(length, alpha, i, j):
    """log(A_ij - A_i A_j), from counts of long edges at each distance."""
    i, j = sorted((i, j))
    if not 0 <= i < j < length-1:
        raise ValueError("two distinct internal cuts are required")
    if alpha is None:
        return -np.inf
    d = np.arange(2, length)
    logf = np.log1p(-d.astype(float)**(-alpha))

    def covers(left, right):
        first = np.maximum(0, right+1-d)
        last = np.minimum(left, length-1-d)
        return np.maximum(0, last-first+1)

    both = covers(i, j)
    odd = covers(i, i) + covers(j, j) - 2*both
    log_joint = np.dot(odd, logf)
    log_shared = np.dot(both, logf)
    return log_joint + np.log(-np.expm1(2*log_shared))


def leading_curvature(length, alpha, cuts_a, cuts_b):
    """Return exponent and log coefficient common to chi and chi_reg.

    An identically flat pair has exponent 0 and log coefficient -infinity.
    """
    a, b = set(cuts_a), set(cuts_b)
    if any(cut < 0 or cut >= length-1 for cut in a | b):
        raise ValueError("mask contains an unavailable cut")
    if not a or not b:
        return 0, -np.inf
    overlap = sorted(a & b)
    if overlap:
        logs = cut_log_amplitudes(length, alpha)[overlap]
        return 2, np.log(16.) + logsumexp(2*logs)
    if alpha is None:
        return 0, -np.inf
    pairs = [pair_log_coupling(length, alpha, i, j) for i in a for j in b]
    return 4, np.log(16.) + logsumexp(2*np.array(pairs))


def _weighted_tail(start, alpha):
    """Sum (e-start)*[-log(1-e**-alpha)] for e>start, alpha>2."""
    first = start+1
    ratio = first**(-alpha)
    result = 0.
    k = 1
    while True:
        term = (zeta(k*alpha-1, first) - start*zeta(k*alpha, first))/k
        result += term
        if term*ratio/(1-ratio) <= 2e-16*result:
            return result
        k += 1


def bulk_log_couplings(max_distance, alpha):
    """Return log J(d), with entry zero unused, in O(max_distance) work."""
    if max_distance < 1 or alpha <= 1:
        raise ValueError("require positive range and alpha > 1")
    d = np.arange(1, max_distance+1, dtype=float)
    if alpha == 2:
        return np.r_[np.nan, -np.log(4.) - 2*np.log(d)]
    cost = np.r_[0., -np.log1p(-d[1:]**(-alpha))]
    beyond = -log_infinite_product(max_distance+1, .5, alpha)
    # For d=1,...,R, tail[d] sums the costs at lengths strictly larger than d.
    tail = beyond + np.r_[np.cumsum(cost[:0:-1])[::-1], 0.]
    log_joint = -2*(np.cumsum(d*cost) + d*tail)
    if alpha < 2:
        return np.r_[np.nan, log_joint]
    # B(d)=sum_{e>d}(e-d) cost[e] and B(d)-B(d+1)=tail[d].
    shared = _weighted_tail(max_distance, alpha) + np.r_[np.cumsum(tail[-2::-1])[::-1], 0.]
    return np.r_[np.nan, log_joint + np.log(-np.expm1(-2*shared))]


def disjoint_block_log_coefficient(log_j, r):
    """Bulk log(chi/t**4) for cut intervals [0,r) and [2r,3r)."""
    distance = np.arange(r+1, 3*r)
    multiplicity = r - np.abs(distance-2*r)
    return np.log(16.) + logsumexp(2*log_j[distance] + np.log(multiplicity))


def bilinear_excess(matrix):
    """Exact standardized fourth cumulant of sign-vector bilinear form."""
    m = np.asarray(matrix, dtype=float)
    m = m / np.linalg.norm(m)
    squares = m**2
    fourth = np.sum(squares**2)
    row = np.sum(np.sum(squares,axis=1)**2)
    col = np.sum(np.sum(squares,axis=0)**2)
    gram = m @ m.T
    all_rectangles = np.sum(gram**2)
    return 6*(all_rectangles - row - col) + 4*fourth


def continuum_singular_weights(beta, degree=64):
    """Squared singular values of the continuum kernel normalized to sum to one."""
    nodes, weights = np.polynomial.legendre.leggauss(degree)
    x = (nodes+1)/2
    m = (2+x[None,:]-x[:,None])**(-beta)
    weighted = m * np.sqrt(weights[:,None]*weights[None,:])/2
    singular = np.linalg.svd(weighted,compute_uv=False)
    return singular**2 / np.sum(singular**2)


def continuum_excess(beta, degree=64):
    return 6*np.sum(continuum_singular_weights(beta,degree)**2)


def bilinear_characteristic(matrix, z):
    """Exact RMS-scaled sign average. Enumerate one side in bounded batches."""
    matrix = np.asarray(matrix,dtype=float) / np.linalg.norm(matrix)
    if matrix.shape[0] > matrix.shape[1]:
        matrix = matrix.T
    rows = matrix.shape[0]
    count = 1 << rows
    total = 0.
    for first in range(0,count,2048):
        index = np.arange(first,min(count,first+2048))
        signs = 1 - 2*((index[:,None]>>np.arange(rows))&1)
        total += np.sum(np.prod(np.cos(z*(signs@matrix)),axis=1))
    return total/count


def bulk_single_log_amplitude(alpha):
    """Log single-cut endpoint coefficient when both boundaries have receded."""
    if alpha <= 1:
        raise ValueError("alpha must exceed one")
    if alpha <= 2:
        return -np.inf
    return log_infinite_product(2, .5, alpha) - _weighted_tail(1,alpha)
