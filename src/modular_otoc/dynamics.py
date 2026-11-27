"""Exact phase spectrum for two XOR involutions on a full support."""
from dataclasses import dataclass
from operator import index
import numpy as np


def _logratio(a, b):
    """log(a/b), retaining small relative differences without overflow."""
    out = np.log(a) - np.log(b)
    near = (a >= 0.5*b) & (a <= 2*b)
    out[near] = np.log1p((a[near]-b[near])/b[near])
    return out


def quantiles(x, weights, levels):
    order = np.argsort(x, kind="stable")
    cumulative = np.cumsum(weights[order])
    ix = np.searchsorted(cumulative, np.asarray(levels)*cumulative[-1])
    return x[order[np.minimum(ix, len(x)-1)]]


def top_curvature_share(magnitude, mass, fraction=0.01):
    """Fraction of the second moment carried by the top fraction of probability mass."""
    order = np.argsort(magnitude)[::-1]
    w, d = mass[order], magnitude[order]
    previous = np.concatenate(([0.0], np.cumsum(w[:-1])))
    selected = np.minimum(w, np.maximum(0.0, fraction*w.sum() - previous))
    total = np.sum(w*d*d)
    return np.sum(selected*d*d)/total if total > 0.0 else np.nan


def orbit_representatives(size, mask_w, mask_v):
    """Smallest index of each orbit, including orbits with repeated corners."""
    q = np.arange(size)
    return q[(q <= (q ^ mask_w)) & (q <= (q ^ mask_v)) & (q <= (q ^ mask_w ^ mask_v))]


@dataclass
class PairSpectrum:
    delta: np.ndarray  # oriented value on one representative of each quartet
    p_plus: np.ndarray  # mass of the two corners with the representative's orientation
    p_minus: np.ndarray
    reg_mass: np.ndarray  # normalized quartet mass
    baseline: float
    a_w: float
    a_v: float
    omega_w: float
    omega_v: float

    @classmethod
    def from_probabilities(cls, probability, mask_w, mask_v):
        p = np.asarray(probability, dtype=float)
        if p.ndim != 1 or len(p) == 0 or len(p) & (len(p)-1):
            raise ValueError("expected a power-of-two state vector")
        if not np.all(np.isfinite(p)) or np.any(p <= 0) or abs(sum_float(p)-1) > 2e-11:
            raise ValueError("flow needs normalized positive probabilities on its support")
        mask_w, mask_v = index(mask_w), index(mask_v)
        if not (0 <= mask_w < len(p) and 0 <= mask_v < len(p)):
            raise ValueError("XOR masks must lie inside the state vector")
        rep = orbit_representatives(len(p), mask_w, mask_v)
        orbit_size = len(p)//len(rep)
        a,b,c,d = p[rep], p[rep ^ mask_w], p[rep ^ mask_v], p[rep ^ mask_w ^ mask_v]
        delta = _logratio(b,a) + _logratio(c,d)
        log_reg = (np.log(a)+np.log(b)+np.log(c)+np.log(d))*.25
        if np.min(log_reg) < -700:
            # Normalize in the shifted log domain before any exponent can underflow.
            largest = float(log_reg.max())
            scaled = np.exp(log_reg-largest)
            reg_mass = scaled/sum_float(scaled)
            baseline = np.exp(largest + np.log(orbit_size*sum_float(scaled)))
        else:
            reg = orbit_size*np.exp(log_reg)
            baseline = sum_float(reg)
            reg_mass = reg/baseline
        if baseline <= 0:
            raise FloatingPointError("regulated baseline underflowed")
        def affinity(u,v):
            return np.sqrt(u)*np.sqrt(v)
        aw = 2*sum_float(affinity(a,b)+affinity(c,d))
        av = 2*sum_float(affinity(a,c)+affinity(b,d))
        omega_w = np.sqrt(sum_float((a+b)*_logratio(a,b)**2 + (c+d)*_logratio(c,d)**2))
        omega_v = np.sqrt(sum_float((a+c)*_logratio(a,c)**2 + (b+d)*_logratio(b,d)**2))
        # These four-corner sums repeat each physical state 4/orbit_size times.
        fraction = orbit_size/4
        return cls(delta, fraction*(a+d), fraction*(b+c), reg_mass, baseline,
                   fraction*aw, fraction*av, np.sqrt(fraction)*omega_w, np.sqrt(fraction)*omega_v)

    @property
    def p_mass(self):
        return self.p_plus + self.p_minus

    @property
    def chi(self):
        return sum_float(self.p_mass*self.delta**2)

    @property
    def chi_reg(self):
        return sum_float(self.reg_mass*self.delta**2)

    def evaluate(self, times):
        times = np.atleast_1d(np.asarray(times,dtype=float))
        if times.ndim != 1 or np.any(~np.isfinite(times)):
            raise ValueError("expected finite one-dimensional times")
        c, d = np.empty_like(times), np.empty_like(times)
        batch = max(1, (1 << 18)//len(self.delta))
        mass = self.p_mass
        for i in range(0,len(times),batch):
            s = times[i:i+batch,None]
            loss = 2*np.sin(0.5*s*self.delta)**2
            c[i:i+batch] = np.einsum("ij,j->i",loss,mass)
            d[i:i+batch] = np.einsum("ij,j->i",loss,self.reg_mass)
        raw = self.baseline*(1-d)
        return {"C":c,"D":d,"raw":raw,"connected":raw-self.a_w*self.a_v}

    def arrival(self, eta, obs, times, curve, rtol=2e-6):
        """Find the earliest crossing up to a time-resolution bracket.

        With |f''| <= chi, the graph lies below its chord plus chi*h^2/8.
        Earlier intervals with two sub-threshold endpoints are considered too.
        An ambiguous tiny interval is reported, never silently discarded.
        """
        if not (0 < eta < 2) or obs not in ("C","D"):
            raise ValueError("threshold or observable is invalid")
        mass = self.p_mass if obs=="C" else self.reg_mass
        chi = self.chi if obs=="C" else self.chi_reg
        if chi==0:
            return np.nan,np.nan,"exactly_flat"
        def value(t):
            return sum_float(mass*(2*np.sin(.5*t*self.delta)**2))
        def visit(left,right,fl,fr):
            if max(fl,fr)+chi*(right-left)**2/8 < eta:
                return None
            if right-left <= rtol*max(1.0,right):
                if fl >= eta or fr >= eta:
                    return left,right,"bracket"
                return left,right,"unresolved_tangency"
            mid = (left+right)*.5
            fm = value(mid)
            return visit(left,mid,fl,fm) or visit(mid,right,fm,fr)
        for j in range(1,len(times)):
            if times[j] < np.sqrt(2*eta/chi):
                continue
            bracket = visit(times[j-1], times[j], curve[j-1], curve[j])
            if bracket is not None:
                return bracket
        return np.nan,np.nan,"no_crossing_in_window"


def sum_float(array):
    return float(np.sum(array, dtype=np.float64))
