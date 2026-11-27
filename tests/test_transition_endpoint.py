"""Independent edge products, sign averages and exact endpoint derivatives."""
import itertools

import numpy as np
import pytest
from scipy.special import zeta

from modular_otoc.dynamics import PairSpectrum
from modular_otoc.probabilities import probabilities
from modular_otoc.string_endpoint import (
    bilinear_characteristic, bilinear_excess, bulk_log_couplings, continuum_excess,
    cut_log_amplitudes, disjoint_block_log_coefficient, leading_curvature,
    pair_log_coupling,
)


def edge_character(length, cuts, alpha):
    return np.prod([1-(j-i)**(-alpha) for i in range(length) for j in range(i+2,length)
                    if sum(i <= c < j for c in cuts)%2])


@pytest.mark.parametrize("L", [3, 4, 7, 12])
@pytest.mark.parametrize("alpha", [1.25, 2., 3.5])
def test_finite_products(L, alpha):
    a = np.exp(cut_log_amplitudes(L, alpha))
    for i in range(L-1):
        np.testing.assert_allclose(a[i], edge_character(L,[i],alpha), rtol=5e-15)
        for j in range(i+1,L-1):
            expected = edge_character(L,[i,j],alpha) - a[i]*a[j]
            np.testing.assert_allclose(np.exp(pair_log_coupling(L,alpha,i,j)),expected,atol=1.5e-15)


def test_telescope_alpha_two():
    L = 2048
    x = np.arange(1,L)
    np.testing.assert_allclose(np.exp(cut_log_amplitudes(L,2.)), L/(2*x*(L-x)), rtol=2e-14)


def test_infinite_bulk_tail():
    # For alpha=3, sum the first 50,000 edge lengths explicitly. Approximate
    # the remaining leading power by its exact zeta tail; omitted log terms
    # contribute <1e-18 to the joint and single-cut logs.
    alpha, end = 3., 50000
    e = np.arange(2,end+1,dtype=float)
    logf = np.log1p(-e**-alpha)
    a = np.exp(np.sum(e*logf)-zeta(alpha-1,end+1))
    vals = bulk_log_couplings(50,alpha)
    for d in [1,5,50]:
        joint = np.exp(2*(np.sum(np.minimum(d,e)*logf)-d*zeta(alpha,end+1)))
        np.testing.assert_allclose(np.exp(vals[d]),joint-a*a,rtol=3e-12)
    vals = bulk_log_couplings(3000,2.)
    np.testing.assert_allclose(1000**2*np.exp(disjoint_block_log_coefficient(vals,1000)),
                               11/108,rtol=2e-6)


@pytest.mark.parametrize("a,b", [([0,2,5],[2,4]), ([1,3,5],[0,4]), ([2],[2,4])])
def test_enumerated_endpoint(a,b):
    t, L, alpha = 1.e-4, 8, 1.75
    prob = probabilities(L,(1-t)/2,alpha)
    A, B = sum(1<<i for i in a), sum(1<<j for j in b)
    sp = PairSpectrum.from_probabilities(prob,A,B)
    exponent, logcoef = leading_curvature(L,alpha,a,b)
    approx = np.exp(logcoef)*t**exponent
    np.testing.assert_allclose([sp.chi,sp.chi_reg],approx,rtol=.001)
    assert leading_curvature(L,None,[1],[3]) == (0,-np.inf)
    assert leading_curvature(L,alpha,[],[3]) == (0,-np.inf)


def test_bilinear_fourth_moment():
    m = np.array([[1.,2.,3.],[-4.,1.,3.]])
    xs = np.array([a@m@b for a in itertools.product([1,-1],repeat=2)
                   for b in itertools.product([1,-1],repeat=3)])
    np.testing.assert_allclose(bilinear_excess(m),np.mean(xs**4)/np.mean(xs**2)**2-3,rtol=2e-14)
    assert bilinear_excess([[1.]]) == -2.
    np.testing.assert_allclose(bilinear_characteristic(m,2.),np.mean(np.cos(2*xs/np.sqrt(np.mean(xs**2)))),atol=1e-15)
    assert 0 < continuum_excess(2.) <= 6


def corner_ratio_bounds(r, alpha):
    """Bounds up to roundoff on B_r / (4 h^2 J(r+1)^2) for 1 < alpha < 2."""
    h = (alpha-1) * r**(alpha-1) / 2
    c = 3**(1-alpha)
    last = min(2*r-2, int(np.ceil(30*h/c + 16)))
    offsets = np.arange(last+1)
    distance = (r+1+offsets[:-1]).astype(float)
    # -log[J(d+1)/J(d)] / 2 equals the sum of independent long-bond costs.
    # Retaining two terms in the log expansion bounds this sum from below.
    lower = zeta(alpha, distance+1) + zeta(2*alpha, distance+1)/2
    upper = lower + zeta(3*alpha, distance+1)/(3*(1-(distance+1)**(-alpha)))
    multiplicity = np.minimum(offsets+1, 2*r-1-offsets)

    def ratio(cost):
        squared_coupling_ratio = np.exp(-4*np.r_[0., np.cumsum(cost)])
        return 4*np.sum(multiplicity*squared_coupling_ratio)/h**2

    tail = 0.
    if last < 2*r-2:
        one_minus_q = -np.expm1(-2*c/h)
        tail = (4/h**2 * np.exp(-2*c*(last+1)/h)
                * (1+(last+1)*one_minus_q)/one_minus_q**2)
    return ratio(upper), ratio(lower)+tail


def test_subquadratic_corner_ratio():
    # Compare independent neighboring-coupling sums against the production
    # products where an O(r) enumeration fits. Exponentially small J cancels.
    for alpha in [1.25, 1.75]:
        r = 16384
        h = (alpha-1) * r**(alpha-1) / 2
        log_j = bulk_log_couplings(3*r,alpha)
        log_b = disjoint_block_log_coefficient(log_j,r)
        exact = np.exp(log_b - np.log(4) - 2*np.log(h) - 2*log_j[r+1])
        np.testing.assert_allclose(corner_ratio_bounds(r,alpha),exact,rtol=1e-10)
    # Only separations near the facing endpoints contribute at these radii.
    np.testing.assert_allclose(corner_ratio_bounds(2**48,1.25),1.003912612797,rtol=1e-10)
    np.testing.assert_allclose(corner_ratio_bounds(2**18,1.75),1.019334294174,rtol=1e-10)
