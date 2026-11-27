"""Independent physical-coordinate, Walsh, and high-precision checks."""

from decimal import Decimal, localcontext
from itertools import product

import numpy as np
import pytest

from modular_otoc.probabilities import marginal, physical_indices, probabilities, walsh_probabilities


def physical_convolution(L, p, alpha):
    """Independent physical-index update, including odd states."""
    x = np.arange(2**L)
    prob = np.zeros(x.size)
    prob[0] = 1.0
    for i in range(L):
        for j in range(i + 1, L):
            if alpha is None and j != i + 1:
                continue
            rate = p if alpha is None else p / (j - i)**alpha
            prob = (1 - rate) * prob + rate * prob[x ^ (1 << i) ^ (1 << j)]
    return prob


def parity(x):
    return bin(int(x)).count("1") % 2


@pytest.mark.parametrize("L", [1, 4, 7])
@pytest.mark.parametrize("alpha", [None, 1.25, 2.5])
@pytest.mark.parametrize("p", [0, .017, .29, .499, .5])
def test_exact_representation(L, alpha, p):
    P = probabilities(L, p, alpha)
    x = physical_indices(L)
    physical = physical_convolution(L, p, alpha)
    assert len(set(x)) == len(P) == 2**(L-1)
    assert all(parity(v) == 0 for v in x)
    assert np.all(physical[[parity(v) == 1 for v in range(2**L)]] == 0)
    np.testing.assert_allclose(P.sum(), 1, rtol=0, atol=6e-15)
    np.testing.assert_allclose(P, physical[x], atol=5e-16, rtol=4e-15)
    np.testing.assert_allclose(P, walsh_probabilities(L, p, alpha), rtol=0, atol=7e-16)
    if p == 0:
        assert P[0] == 1 and not np.any(P[1:])
    else:
        assert np.all(P > 0)
    if p == .5:
        np.testing.assert_array_equal(P, np.full_like(P, 1 / P.size))


@pytest.mark.parametrize("alpha", [None, 1.5, 2.5])
def test_every_physical_moment(alpha):
    L, p = 6, .234
    P = probabilities(L, p, alpha)
    x = physical_indices(L)
    for S in range(2**L):
        expected = 1.
        for i in range(L):
            for j in range(i + 1, L):
                if ((S >> i) ^ (S >> j)) & 1:
                    if alpha is not None:
                        expected *= 1 - 2 * p / (j-i)**alpha
                    elif j == i + 1:
                        expected *= 1 - 2*p
        signs = np.array([(-1)**parity(S & y) for y in x])
        np.testing.assert_allclose(P @ signs, expected, atol=2e-15, rtol=0)


@pytest.mark.parametrize("sites", [(), (2,), (4, 1, 3), (0, 1, 2, 3, 4), (4, 3, 2, 1, 0)])
@pytest.mark.parametrize("p", [0, .123, .5])
def test_marginal_bit_order(sites, p):
    L = 5
    physical = physical_convolution(L, p, 1.8)
    expected = np.zeros(2**len(sites))
    for x, weight in enumerate(physical):
        label = sum((x // 2**site % 2) * 2**n for n, site in enumerate(sites))
        expected[label] += weight
    out = marginal(probabilities(L, p, 1.8), L, sites)
    np.testing.assert_allclose(out, expected, atol=5e-16)
    if p > 0 and len(sites) < L:
        assert np.all(out > 0)
    if p == .5 and len(sites) < L:
        np.testing.assert_array_equal(out, np.full_like(out, 1 / out.size))


@pytest.mark.parametrize("sites", [(2, 2), (-1,), (5,)])
def test_reject_invalid_subset(sites):
    with pytest.raises(ValueError):
        marginal(probabilities(5, .2), 5, sites)


@pytest.mark.parametrize("start,width", [(0, 3), (1, 4), (4, 3)])
def test_nn_hidden_boundary_marginal(start, width):
    L, p = 7, .214
    P = probabilities(L, p)
    expected = np.zeros(2**width)
    for x in range(2**width):
        for left in (0, 1):
            e = left
            if start == 0:
                weight = float(e == 0)
            else:
                weight = p if e else 1-p
            for k in range(width):
                e ^= (x >> k) & 1
                if start + k == L - 1:
                    weight *= float(e == 0)
                else:
                    weight *= p if e else 1-p
            expected[x] += weight
    out = marginal(P, L, range(start, start + width))
    np.testing.assert_allclose(out, expected, atol=2e-16, rtol=1e-15)


def decimal_probabilities(L, p, power_law):
    """Direct physical convolution at alpha=2 with decimal edge rates."""
    one = Decimal(1)
    d = [Decimal(0)] * (2**L)
    d[0] = one
    for i in range(L):
        for j in range(i+1, L):
            if not power_law and j != i+1:
                continue
            rate = p / Decimal((j-i)**2)
            flip = (1 << i) | (1 << j)
            d = [(one-rate)*v + rate*d[k ^ flip] for k, v in enumerate(d)]
    return [d[int(k)] for k in physical_indices(L)]


def test_positive_precision():
    L = 8
    with localcontext() as ctx:
        ctx.prec = 70
        for rate, long_range in product(("0.0001", "0.499999"), (False, True)):
            alpha = 2.0 if long_range else None
            exact = np.array([float(x) for x in decimal_probabilities(L, Decimal(rate), long_range)])
            P = probabilities(L, float(rate), alpha)
            transform = walsh_probabilities(L, float(rate), alpha)
            rel = np.max(np.abs(P/exact - 1))
            err_walsh = np.max(abs(transform - exact))
            print(f"precision L={L} p={rate} alpha={alpha} min_P={P.min():.3g} "
                  f"positive_max_rel={rel:.2e} Walsh_max_abs={err_walsh:.2e} "
                  f"Walsh_min={transform.min():.2e}")
            assert rel < 5e-15
            assert err_walsh < 2e-15


def test_modular_phase_precision():
    from modular_otoc.dynamics import PairSpectrum

    L, w, v = 8, 1 << 2, 1 << 5
    with localcontext() as ctx:
        ctx.prec = 70
        for rate in ("0.0001", "0.499999"):
            exact = decimal_probabilities(L, Decimal(rate), True)
            spec = PairSpectrum.from_probabilities(probabilities(L, float(rate), 2.), w, v)
            freq, mass = [], []
            for i, a in enumerate(exact):
                if i != min(i, i^w, i^v, i^w^v):
                    continue
                b, c, d = exact[i^w], exact[i^v], exact[i^w^v]
                freq.append((b*c/(a*d)).ln())
                mass.append(a+b+c+d)
            chi = float(sum(t*t*m for t, m in zip(freq, mass)))
            err = np.max(np.abs(spec.delta - np.array(freq, dtype=float)))
            frac = abs(spec.chi / chi - 1)
            print(f"phase L={L} p={rate} alpha=2 r=3 chi70={chi:.5e} "
                  f"chi_rel_err={frac:.2e} max_phase_abs_err={err:.2e}")
            assert err < 2e-14
            # Near p=1/2 the physical differences become much smaller than the
            # probabilities themselves. The absolute phase error controls C.
            if rate == "0.0001":
                assert frac < 5e-13


def test_endpoint_expansion():
    """Use decimal probabilities for the small mixed difference at large p."""
    L, i, j = 8, 2, 5
    w, v = 1 << i, 1 << j
    with localcontext() as ctx:
        ctx.prec = 70
        def A(S):
            factor = Decimal(1)
            for left in range(L):
                for right in range(left+2, L):
                    if sum(left <= k < right for k in S) % 2:
                        factor *= 1 - Decimal(1)/Decimal((right-left)**2)
            return factor
        interaction = A([i, j]) - A([i])*A([j])
        leading = 16 * interaction**2
        previous_error = 1
        for rate in ("0.49", "0.499", "0.4999", "0.499999"):
            p = Decimal(rate)
            t = 1 - 2*p
            d = decimal_probabilities(L, p, True)
            chi, omega2 = Decimal(0), Decimal(0)
            for s, a in enumerate(d):
                freq = (d[s^w]*d[s^v]/(a*d[s^w^v])).ln()
                chi += a*freq*freq
                omega2 += a*(d[s^w]/a).ln()**2
            relative_error = abs(chi/(t**4*leading) - 1)
            clock_error = abs(omega2.sqrt()/(2*t*A([i]))-1)
            print(f"endpoint L={L} alpha=2 cuts=({i},{j}) p={p} "
                  f"J={float(interaction):.8g} chi/t^4={float(chi/t**4):.8g} "
                  f"leading={float(leading):.8g} chi_rel_diff={float(relative_error):.2e} "
                  f"clock_rel_diff={float(clock_error):.2e}")
            assert relative_error < previous_error
            previous_error = relative_error
        assert relative_error < Decimal("0.00002") and clock_error < Decimal("0.00002")


@pytest.mark.parametrize("r", [1, 2, 3, 7, 16, 64])
def test_bulk_endpoint_coefficient_at_alpha_two(r):
    # Product after taking the finite-chain endpoint coefficient to the bulk.
    # For d > M >= r, elementary partial fractions telescope the tail of the
    # one-sided product to (M/(M+1))**r.
    M = max(128, r)
    d = np.arange(2, M + 1, dtype=float)
    log_product = np.log1p(-1 / d**2) @ np.minimum(d, r) - r*np.log1p(1/M)
    J = np.exp(2 * log_product)
    np.testing.assert_allclose(J, 1/(4*r**2), rtol=4e-15, atol=0)
