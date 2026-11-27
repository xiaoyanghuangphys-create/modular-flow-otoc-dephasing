import numpy as np
import pytest
from scipy.special import gammaln

from modular_otoc.bulk import ProjectedInterval, log_infinite_product
from modular_otoc.probabilities import marginal, probabilities


@pytest.mark.parametrize("alpha", [None, 1.25, 1.75, 2.5])
@pytest.mark.parametrize("p", [0., .02, .2, .499, .5])
def test_projected_finite_chain(alpha, p):
    L = 8
    P = probabilities(L, p, alpha)
    for start, width in [(1, 4), (0, 5), (3, 5), (0, 8)]:
        projected = ProjectedInterval(width,p,alpha).marginal(start, L-start-width)
        expected = marginal(P,L,range(start,start+width))
        np.testing.assert_allclose(projected, expected, atol=8e-16, rtol=8e-15)


@pytest.mark.parametrize("p", [.02, .2, .48, .5])
def test_hurwitz_product(p):
    # At alpha=2, Euler's gamma product evaluates the entire infinite product.
    q = np.sqrt(2*p)
    for start in [2, 3, 4, 8, 19]:
        exact = 2*gammaln(start)-gammaln(start+q)-gammaln(start-q)
        np.testing.assert_allclose(log_infinite_product(start,p,2.),exact,atol=2e-14,rtol=0)


def test_finite_long_exterior():
    prob = ProjectedInterval(3,.3,1.25).marginal(100,150)
    for i in range(3):
        x = np.arange(8)
        measured = np.sum(prob*(1-2*((x>>i)&1)))
        d = np.r_[np.arange(1,100+i+1),np.arange(1,150+3-i)]
        expected = np.prod(1-.6*d.astype(float)**(-1.25))
        np.testing.assert_allclose(measured,expected,rtol=1e-13,atol=1e-15)
