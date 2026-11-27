"""Exact positive XOR convolutions on the even sector of an open chain.

Site and cut indices start at zero. Bit k of a dual index is the parity
of physical flip bits through site k. Physical bit 1 is X eigenvalue -1.
"""

from functools import lru_cache
from operator import index

import numpy as np


def _length(L):
    L = index(L)
    if not 1 <= L < np.iinfo(np.intp).bits - 1:
        raise ValueError("L must be a positive length addressable by intp")
    return L


def _parameters(L, p, alpha):
    L = _length(L)
    p = float(p)
    if not 0.0 <= p <= 0.5:
        raise ValueError("p must lie in [0, 1/2]")
    if alpha is not None and (not np.isfinite(alpha) or alpha <= 1):
        raise ValueError("use finite alpha > 1, or None for nearest neighbors")
    return L, p


def interval_mask(i, j):
    """Dual XOR mask for a physical pair (i,j), with i < j."""
    i, j = index(i), index(j)
    if not 0 <= i < j:
        raise ValueError("expected 0 <= i < j")
    return ((1 << (j - i)) - 1) << i


def probabilities(L, p, alpha=None):
    """Return float64 P[q] for NN (alpha=None) or p_ij=p/|i-j|**alpha.

    The first L-1 convolutions introduce independent dual bits and can
    be carried out on successively larger active supports. Every remaining
    edge reads the entire previous vector before replacing it.
    """
    L, p = _parameters(L, p, alpha)
    prob = np.ones(1)
    for _ in range(L - 1):
        prob = np.concatenate(((1.0 - p) * prob, p * prob))
    if alpha is None or p == 0:
        return prob
    q = np.arange(prob.size, dtype=np.intp)
    for distance in range(2, L):
        rate = p * distance ** (-alpha)
        for i in range(L - distance):
            mask = interval_mask(i, i + distance)
            prob = (1.0 - rate) * prob + rate * prob[q ^ mask]
    return prob


@lru_cache(maxsize=2)
def physical_indices(L):
    """Physical bitmask for each compact dual index, in dual array order."""
    L = _length(L)
    q = np.arange(1 << (L - 1), dtype=np.intp)
    physical = q ^ (q << 1)
    physical.flags.writeable = False
    return physical


def marginal(P, L, sites):
    """Trace all but sites out of P. Bit 0 labels the first requested site.

    An empty subset returns the total mass in a length-one array. An
    arbitrary ordered subset, including a disconnected set, is supported.
    """
    L = _length(L)
    P = np.asarray(P)
    sites = tuple(index(s) for s in sites)
    if P.shape != (1 << (L - 1),):
        raise ValueError("expected a one-dimensional dual distribution")
    if len(set(sites)) != len(sites) or any(s < 0 or s >= L for s in sites):
        raise ValueError("sites must be distinct members of 0,...,L-1")
    if not sites:
        return np.array([P.sum()])
    physical = physical_indices(L)
    if sites == tuple(range(sites[0], sites[0] + len(sites))):
        labels = (physical >> sites[0]) & ((1 << len(sites)) - 1)
    else:
        labels = np.zeros_like(physical)
        for bit, site in enumerate(sites):
            labels |= ((physical >> site) & 1) << bit
    return np.bincount(labels, weights=P, minlength=1 << len(sites))


def walsh_probabilities(L, p, alpha=None):
    """Independent Walsh characteristic-function inversion for validation.

    Each independent edge contributes factor (1-2*p_ij) to modes that
    have odd parity on its dual interval. Walsh inversion has absolute
    floating-point error and can lose small positive probabilities.
    """
    L, p = _parameters(L, p, alpha)
    modes = np.arange(1 << (L - 1), dtype=np.intp)
    parity = np.array([False])
    for _ in range(L - 1):
        parity = np.concatenate((parity, ~parity))
    transform = np.ones(modes.size)
    for i in range(L):
        stop = min(i + 2, L) if alpha is None else L
        for j in range(i + 1, stop):
            rate = p if alpha is None else p * (j - i) ** (-alpha)
            transform[parity[modes & interval_mask(i, j)]] *= 1.0 - 2.0 * rate
    width = 1
    while width < modes.size:
        pairs = transform.reshape(-1, 2, width)
        left, right = pairs[:, 0].copy(), pairs[:, 1].copy()
        pairs[:, 0] = left + right
        pairs[:, 1] = left - right
        width *= 2
    return transform / modes.size
