"""Exact NN modular string observables and cancellation-free two-site-block CMI."""
import math

import numpy as np
from scipy.special import expit, gammaln, logsumexp

from .statics import divergence_term, nn_log_root


def field(p):
    if not 0 < p <= .5:
        raise ValueError("positive noise p <= 1/2 is required for modular flow")
    if p < .25:
        return .5 * (math.log1p(-p) - math.log(p))
    return np.arctanh(1 - 2*p)


def phase_parts(theta):
    """Reduce by quadrants before computing log |cos|; preserve exact grid revivals."""
    theta = np.asarray(theta, dtype=float)
    quadrant = np.rint(theta / (np.pi/2)).astype(np.int64)
    rem = theta - quadrant * (np.pi/2)
    c, d = np.cos(rem), np.sin(rem)
    j = quadrant % 4
    cos = np.choose(j, [c, -d, -c, d])
    sin = np.choose(j, [d, c, -d, -c])
    with np.errstate(divide="ignore"):
        log_cos = np.where(j % 2 == 0, np.log1p(-2*np.sin(.5*rem)**2), np.log(np.abs(d)))
    return cos, sin, log_cos


def string_values(p, na, nb, k, s):
    """Return all four-point observables for |A|, |B|, |A∩B| at scalar or vector times."""
    if min(na, nb, k) < 0 or k > min(na, nb):
        raise ValueError("invalid support cardinalities")
    h = field(p)
    mu = 1-2*p
    log_q = nn_log_root(p)
    n = na+nb-k
    log_base = n*log_q
    baseline = np.exp(log_base)
    cos, sin, log_abs_cos = phase_parts(4*h*np.asarray(s))
    log_coh = k*log_abs_cos if k else np.zeros_like(cos)
    sign = np.where((cos < 0) & bool(k % 2), -1., 1.)
    coherence = sign*np.exp(log_coh)
    loss = np.where(sign > 0, -np.expm1(log_coh), 1-coherence)

    # Near the endpoint a direct complex power loses the O(h²) radial change.
    # Factor out sign(cos) before multiplying angles to preserve the parity of k.
    damping = np.exp(2*log_q)*sin**2
    with np.errstate(divide="ignore"):
        log_mod = np.where(damping < .5, .5*np.log1p(-np.minimum(1., damping)),
                           np.log(np.hypot(cos, mu*sin)))
    log_amp = k*log_mod if k else np.zeros_like(cos)
    amp = np.exp(log_amp)
    angle = k*np.arctan2(np.where(cos < 0, -1., 1.)*mu*sin, np.abs(cos))
    C = np.where(sign > 0, -np.expm1(log_amp) + 2*amp*np.sin(angle/2)**2,
                 1+amp*np.cos(angle))
    log_disconn = k*log_q
    # Difference of two exponentials, including negative-coherence lobes.
    gap = np.abs(log_coh - log_disconn)
    difference = (np.sign(log_coh-log_disconn) * np.exp(np.maximum(log_coh, log_disconn))
                  * (-np.expm1(-gap)))
    connected = baseline*np.where(sign > 0, difference, coherence-np.exp(log_disconn))
    return dict(log_baseline=log_base, baseline=baseline, negligible_baseline=log_base < np.log(1.e-12),
                a_W=np.exp(na*log_q), a_V=np.exp(nb*log_q), raw=baseline*coherence,
                connected=connected, delta_F=baseline*loss, coherence=coherence, D=loss, C=C,
                chi_reg=16*h*h*k, chi=16*h*h*(k*4*p*(1-p)+(k*mu)**2))


def first_D(p, k, eta):
    """First positive-lobe D crossing. Infinity denotes a provably flat signal."""
    if k < 0 or not 0 < eta < 1:
        raise ValueError("require k >= 0 and 0 < eta < 1")
    h = field(p)
    if h == 0 or k == 0:
        return np.inf
    # arccos(x) = 2 asin(sqrt[(1-x)/2]) avoids rounding x to one.
    return np.arcsin(np.sqrt(-.5*np.expm1(np.log1p(-eta)/k)))/(2*h)


def spatial_lengths(p, s):
    """Interlaced geometry, positive coherence lobe; undefined lengths are NaN."""
    h = field(p)
    qlog = nn_log_root(p)
    c, _, clog = phase_parts(4*h*s)
    xi_m = -1/qlog if qlog else np.inf
    xi_d = (-1/float(clog) if clog else np.inf) if c > 0 else np.nan
    inv_raw = -3*qlog-clog
    xi_raw = (1/inv_raw if inv_raw else np.inf) if c > 0 else np.nan
    return xi_m, xi_d, xi_raw


def log_cmi_two_site_blocks(b, p):
    """Return log full-chain and strictly interior width-2 CMI for NN, nats.

    Exterior-independent conditional KL is evaluated with positive terms even
    when its expression J_b - 2 J_(b+2) + J_(b+4) would cancel.
    """
    if b < 1 or not 0 <= p <= .5:
        raise ValueError("invalid buffer/noise")
    if p == 0:
        return -np.inf, -np.inf
    if p == .5:
        return math.log(math.log(2)), -np.inf
    n = b+1
    j = np.arange(n//2+1)
    u = 2*field(p)*(n-2*j)
    log_pair = (gammaln(n+1) - gammaln(j+1) - gammaln(n-j+1)
                + j*np.log(p)+(n-j)*np.log1p(-p)+np.logaddexp(0.,-u))
    if n % 2 == 0:
        log_pair[-1] -= np.log(2.)
    log_entropy = np.log1p(u)-u
    small_u = u < 40
    y = u[small_u]
    log_entropy[small_u] = np.log(np.logaddexp(0., -y) + y*expit(-y))
    log_full = logsumexp(log_pair+log_entropy)

    minority = expit(-u)
    mu = 1 - 2*p
    # Only the ++ and -- outcomes in each width-two end block distinguish
    # the two latent orientations. Their difference in likelihood is ±mu.
    majority_plus = (1-p)**2 - mu*minority
    majority_minus = p**2 + mu*minority
    log_delta = 2*math.log(mu) - u - 2*np.logaddexp(0., -u)
    scale = np.zeros_like(u)
    for Q, sign, count in ((majority_plus**2,1,1), (majority_minus**2,1,1),
                           (majority_plus*majority_minus,-1,2)):
        x = sign*np.exp(log_delta)/Q
        # phi(x)/x² -> 1/2, retaining meaningful terms even when x² underflows.
        factor = np.full_like(x, .5)
        nz = np.abs(x) > 1e-7
        factor[~nz] -= x[~nz]/6
        factor[nz] = divergence_term(x[nz]) / x[nz]**2
        scale += count*factor/Q
    return float(log_full), float(logsumexp(log_pair + 2*log_delta + np.log(scale)))
