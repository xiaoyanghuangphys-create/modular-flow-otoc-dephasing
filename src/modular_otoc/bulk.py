"""Exact physical-interval marginal with finite or semi-infinite exterior."""
from functools import lru_cache

import numpy as np
from scipy.special import zeta

from .probabilities import physical_indices, probabilities


@lru_cache(maxsize=2048)
def log_infinite_product(start, p, alpha):
    """Log of product over d >= start, with a 1e-18 series truncation bound."""
    z = 2*p
    if p == 0:
        return 0.
    if alpha is None:
        return (np.log1p(-z) if z < 1 else -np.inf) if start == 1 else 0.
    if start == 1 and z == 1:
        return -np.inf
    # Sum short distances directly, so the remaining expansion converges
    # geometrically even at p=1/2. Hurwitz zeta performs the distance sum.
    a = max(start, 8)
    near = np.arange(start, a, dtype=float)
    result = np.log1p(-z * near**(-alpha)).sum()
    ratio = z*a**(-alpha)
    k = 1
    while True:
        term = z**k * zeta(k*alpha, a) / k
        if term / (1 - ratio) < 1e-18:
            return float(result)
        result -= term
        k += 1


def _exterior_log(start, count, p, alpha):
    if count is None:
        return log_infinite_product(start, p, alpha)
    if count == 0:
        return 0.
    if count < 64:
        d = np.arange(start, start+count, dtype=float)
        w = (d == 1) if alpha is None else d**(-alpha)
        if p == .5 and np.any(w == 1):
            return -np.inf
        return float(np.log1p(-2*p*w).sum())
    return log_infinite_product(start, p, alpha) - log_infinite_product(start+count, p, alpha)


class ProjectedInterval:
    """Internal even-parity law plus independent effective one-site channels."""
    def __init__(self, width, p, alpha=None):
        dual = probabilities(width, p, alpha)
        self.inside = np.zeros(2**width)
        self.inside[physical_indices(width)] = dual
        self.width, self.p, self.alpha = width, p, alpha

    def marginal(self, left=None, right=None):
        """Return physical probabilities; left/right are exterior site counts or infinity (None)."""
        for count in (left, right):
            if count is not None and (not isinstance(count, (int, np.integer)) or count < 0):
                raise ValueError("padding must be a nonnegative count or None")
        if self.p == .5 and (left != 0 or right != 0):
            return np.full(self.inside.size, 1/self.inside.size)
        out = self.inside.copy()
        labels = np.arange(out.size)
        for site in range(self.width):
            log_factor = (_exterior_log(site+1, left, self.p, self.alpha)
                          + _exterior_log(self.width-site, right, self.p, self.alpha))
            flip_probability = -.5*np.expm1(log_factor)
            if flip_probability > 0:
                out = (1-flip_probability)*out + flip_probability*out[labels ^ (1 << site)]
        return out
