"""Independent matrix checks in the computational Z basis (L=4 through 7)."""

import numpy as np
import pytest

from modular_otoc.dynamics import PairSpectrum
from modular_otoc.probabilities import marginal, physical_indices, probabilities


def z_string(L, sites):
    labels = np.arange(2**L)
    signs = np.ones(labels.size)
    for site in sites:
        signs *= 1 - 2*((labels >> site) & 1)
    return np.diag(signs)


def x_string(L, sites):
    mask = sum(1 << k for k in sites)
    return np.eye(2**L)[np.arange(2**L) ^ mask]


def dense_channel(L, p, alpha):
    d = 2**L
    rho = np.full((d, d), 1/d)
    for i in range(L):
        for j in range(i+1, L):
            if alpha is None and j != i+1:
                continue
            rate = p if alpha is None else p / (j-i)**alpha
            signs = np.diag(z_string(L, [i, j]))
            rho = (1 - rate)*rho + rate * (signs[:, None]*rho*signs)
    return rho


def hadamard(L):
    H = np.ones((1, 1))
    for _ in range(L):
        H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(2**L)


def even_isometry(L):
    """Even X-product-parity basis built from computational cat states."""
    d = 2**L
    lower = np.arange(d//2)
    S = np.zeros((d, d//2))
    S[lower, lower] = S[(d-1) ^ lower, lower] = 1/np.sqrt(2.)
    return S


def partial_trace(rho, L, keep):
    traced = sorted(set(range(L)).difference(keep))
    def embed(i, sites):
        return sum(((i >> j) & 1) << site for j, site in enumerate(sites))
    keep_labels = np.array([embed(i, keep) for i in range(2**len(keep))])
    reduced = np.zeros((keep_labels.size, keep_labels.size))
    for e in range(2**len(traced)):
        labels = keep_labels | embed(e, traced)
        reduced += rho[np.ix_(labels, labels)]
    return reduced


def comm(A, B):
    return A @ B - B @ A


def matrix_checks(rho, W, V, spec, times):
    eig, U = np.linalg.eigh(rho)
    assert min(eig) > 0  # sector restriction or full-rank marginal already supplied
    def matrix(f):
        return (U*f) @ U.T
    K = matrix(-np.log(eig))
    Q, H = matrix(eig**.25), matrix(np.sqrt(eig))
    aw, av = np.trace(H @ W @ H @ W), np.trace(H @ V @ H @ V)
    freq = comm(K, W)
    omega_w = np.sqrt(np.trace(rho @ (freq.T @ freq)))
    freq = comm(K, V)
    omega_v = np.sqrt(np.trace(rho @ (freq.T @ freq)))
    def dressed(T):
        return Q @ T @ Q @ V
    bare = dressed(W)
    base = np.trace(bare @ bare)
    derivative = -1j * comm(K, W)
    dd = -comm(K, comm(K, W))
    comm_dot = comm(derivative, V)
    chi = np.trace(rho @ comm_dot.conj().T @ comm_dot).real
    chi_reg = -2 * np.trace(dressed(dd) @ bare + dressed(derivative) @ dressed(derivative)).real / base
    predicted = [spec.baseline, spec.a_w, spec.a_v, spec.chi, spec.chi_reg, spec.omega_w, spec.omega_v]
    expected = [base, aw, av, chi, chi_reg, omega_w, omega_v]
    max_err = max(abs(np.array(predicted) - expected))
    np.testing.assert_allclose(predicted, expected, atol=4e-13, rtol=2e-12)
    vals = spec.evaluate(times)
    for i, s in enumerate(times):
        unitary = matrix(np.exp(1j*s*np.log(eig)))
        Wt = unitary @ W @ unitary.conj().T
        dressed_w = dressed(Wt)
        raw = np.trace(dressed_w @ dressed_w)
        assert abs(raw.imag) < 5e-14
        J = comm(Wt, V)
        C = .5*np.trace(rho @ J.conj().T @ J).real
        expected = [C, 1 - raw.real/base, raw.real, raw.real - aw*av]
        observed = [vals[k][i] for k in ("C", "D", "raw", "connected")]
        max_err = max(max_err, max(abs(np.array(observed) - expected)))
        np.testing.assert_allclose(observed, expected, rtol=2e-12, atol=4e-13)
    return max_err


@pytest.mark.parametrize("L", [4, 5, 6, 7])
@pytest.mark.parametrize("alpha", [None, 1.75])
def test_dense_state_and_otocs(L, alpha):
    p = .23
    rho = dense_channel(L, p, alpha)
    P = probabilities(L, p, alpha)
    x = physical_indices(L)
    physical = np.zeros(2**L)
    physical[x] = P
    H = hadamard(L)
    np.testing.assert_allclose(H @ rho @ H, np.diag(physical), atol=7e-16, rtol=3e-15)
    S = even_isometry(L)
    even = S.T @ rho @ S
    np.testing.assert_allclose(S @ even @ S.T, rho, atol=2e-16)
    j = L - 2
    W = S.T @ z_string(L, [j, j + 1]) @ S
    for i in range(L):
        charged = z_string(L, [i])
        np.testing.assert_allclose(S.T @ charged @ S, 0, atol=1e-16)
        np.testing.assert_allclose(comm(x_string(L, [i]), rho), 0, atol=2e-16)
    times = [-1.3, 0., 1e-4, .37, 1.3, 4.1]
    max_err = 0.
    # Include adjacent and disjoint bonds in the same independent comparison.
    for k in sorted({0, j-1}):
        V = S.T @ z_string(L, [k, k + 1]) @ S
        spec = PairSpectrum.from_probabilities(P, 1 << j, 1 << k)
        max_err = max(max_err, matrix_checks(even, W, V, spec, times))
    # Global finite-s separation probe, testing both root and Renyi-2 conventions.
    O = S.T @ z_string(L, [0, L-1]) @ S
    eig, U = np.linalg.eigh(even)
    sqrt_rho = (U * np.sqrt(eig)) @ U.T
    root = np.linalg.svd(sqrt_rho @ O @ sqrt_rho, compute_uv=False).sum()
    renyi = np.trace(even @ O @ even @ O)/np.trace(even @ even)
    flipped = P[np.arange(P.size) ^ (P.size - 1)]
    np.testing.assert_allclose([root, renyi], [sum(np.sqrt(P*flipped)), (P @ flipped)/(P @ P)], atol=6e-15)
    # Partial traces are performed in Z basis before diagonalizing.
    for keep in [list(range(1, L-1)), list(range(L-2))]:
        reduced = partial_trace(rho, L, keep)
        size = len(keep)
        Q = marginal(P, L, keep)
        h = hadamard(size)
        np.testing.assert_allclose(h @ reduced @ h, np.diag(Q), rtol=5e-15, atol=2e-16)
        spec = PairSpectrum.from_probabilities(Q, 1 << (size-1), 1)
        max_err = max(max_err, matrix_checks(reduced, z_string(size, [size-1]),
                                            z_string(size, [0]), spec, times))
    print(f"dense-observables L={L} p={p} alpha={alpha} max_abs_error={max_err:.3e}")


@pytest.mark.parametrize("alpha", [None, 1.25, 2.5])
def test_dense_endpoints(alpha):
    L = 5
    d = 2**L
    pure = dense_channel(L, 0, alpha)
    np.testing.assert_array_equal(pure, np.full_like(pure, 1/d))
    S = even_isometry(L)
    rho = dense_channel(L, .5, alpha)
    np.testing.assert_allclose(rho, S @ S.T * (2/d), atol=8e-17, rtol=0)
    keep = [1, 2, 3]
    reduced = partial_trace(rho, L, keep)
    np.testing.assert_allclose(reduced, np.eye(8)/8, atol=1e-16, rtol=0)
    P = probabilities(L, .5, alpha)
    for Q in [P, marginal(P, L, keep)]:
        spec = PairSpectrum.from_probabilities(Q, 1, 4)
        assert spec.chi == spec.chi_reg == spec.omega_w == 0
        values = spec.evaluate([0, .1, 30])
        for curve in ["C", "D"]:
            np.testing.assert_array_equal(values[curve], np.zeros(3))
