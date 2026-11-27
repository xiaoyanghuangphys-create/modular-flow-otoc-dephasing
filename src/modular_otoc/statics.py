"""Exact classical static diagnostics, with physical indices in little-endian order."""
import numpy as np
from scipy.special import gammaln, logsumexp, xlogy


def entropy(weights):
    """Shannon entropy in nats, including the contribution 0 log 0 = 0."""
    return float(-xlogy(weights, weights).sum())


def divergence_term(t):
    """(1+t)log(1+t)-t for t >= -1, stable at both t=0 and -1."""
    t = np.asarray(t, dtype=float)
    result = np.empty_like(t)
    small = np.abs(t) < 2e-3
    z = t[small]
    result[small] = z*z*(0.5 + z*(-1/6 + z*(1/12 + z*(-1/20 + z/30))))
    z = t[~small]
    result[~small] = xlogy(1 + z, 1 + z) - z
    return result


def relative_entropy(P, Q):
    """KL(P||Q) as a sum of nonnegative terms when both masses sum to one."""
    positive = Q > 0
    if np.any(P[~positive] > 0):
        return np.inf
    q = Q[positive]
    p = P[positive]
    return float(np.sum(q*divergence_term((p-q)/q)))


def information(joint, a, b, c):
    """MI and CMI of A,B,C from the marginal on ABC, plus subtraction checks.

    Physical bits of A, B, C occupy successive groups, from least significant.
    CMI is a KL divergence from the conditional-independent reconstruction.
    """
    P = joint.reshape(1 << c, 1 << b, 1 << a)
    ac = P.sum(axis=1)
    bc = P.sum(axis=2, keepdims=True)
    ab = P.sum(axis=0, keepdims=True)
    pb = bc.sum(axis=0, keepdims=True)
    pa, pc = ac.sum(axis=0), ac.sum(axis=1)
    q_cond = np.zeros_like(P)
    np.divide(ab*bc, pb, out=q_cond, where=pb > 0)
    mi = relative_entropy(ac, pc[:, None]*pa[None, :])
    cmi = relative_entropy(P, q_cond)
    return dict(mi=mi, cmi=cmi, mi_entropy=entropy(pa)+entropy(pc)-entropy(ac),
                cmi_entropy=entropy(ab)+entropy(bc)-entropy(pb)-entropy(P))


def nn_log_cmi(b, p):
    """log I(A:C|B) for full-chain NN geometry. Complement-paired binomial sum."""
    if b < 1 or not 0 <= p <= .5:
        raise ValueError("Require positive buffer and 0 <= p <= 1/2")
    if p == 0:
        return -np.inf
    if p == .5:
        return np.log(np.log(2.))
    n = b+1
    k = np.arange(n//2+1)
    u = (n-2*k)*(np.log1p(-p)-np.log(p))
    log_mass = (gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1)
                + k*np.log(p)+(n-k)*np.log1p(-p)+np.logaddexp(0, -u))
    if n % 2 == 0:
        log_mass[-1] -= np.log(2.)
    # Binary entropy for posterior odds exp(u), kept in log space even at u >> 700.
    log_h = np.log1p(u)-u
    nearby = u < 40.
    v = u[nearby]
    log_h[nearby] = np.log(np.logaddexp(0., -v) + v/(1.+np.exp(v)))
    return float(logsumexp(log_mass + log_h))


def nn_log_root(p):
    if p == 0:
        return -np.inf
    return 0.5*np.log1p(-(1-2*p)**2) if p > .25 else np.log(2.)+.5*(np.log(p)+np.log1p(-p))


def centered_pair(L, r):
    i = (L-1-r)//2
    return i, i+r


def physical_means(L, p, alpha):
    """All one-spin means in an open chain by stable log products."""
    if p == .5:
        return np.zeros(L)
    distance = np.arange(1, L)
    weights = (distance == 1) if alpha is None else distance.astype(float)**(-alpha)
    partial = np.r_[0., np.cumsum(np.log1p(-2*p*weights))]
    return np.exp(partial + partial[::-1])


def two_site_from_moments(mi, mj, edge_noise):
    """Connected covariance and Shannon MI. Preserves tiny power-law signals."""
    cov = mi*mj*np.expm1(-2*np.log1p(-2*edge_noise))
    if cov == 0.:
        return 0., 0.
    signs = np.array([1., -1.])
    q = (1+signs[:, None]*mi)*(1+signs[None, :]*mj)/4
    delta = signs[:, None]*signs[None, :]*cov/4
    return float(cov), float(np.sum(q*divergence_term(delta/q)))


def swssb(P, i, j, indices=None):
    """Root (unsquared) Uhlmann fidelity and purity-normalized Renyi-2 overlap."""
    q = np.arange(P.size) if indices is None else indices
    mask = (1 << j) - (1 << i)
    flipped = P[q ^ mask]
    return float(np.sum(np.sqrt(P)*np.sqrt(flipped))), float(np.sum(P*flipped)/np.sum(P*P))
