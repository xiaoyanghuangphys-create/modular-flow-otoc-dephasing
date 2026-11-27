"""Charged single-site probes in a strictly interior nearest-neighbor marginal."""
import math

import numpy as np
from scipy.special import gammaln, logsumexp


def _segment(length):
    k = np.arange(length + 1)
    return length - 2 * k, gammaln(length + 1) - gammaln(k + 1) - gammaln(length - k + 1)


def window_pair(width, left, right, p, s):
    """Exact three-binomial sum. Sites are 0-based within the physical window."""
    if not (0 <= left < right < width and 0 < p <= 0.5):
        raise ValueError("Require ordered distinct sites and a positive support-preserving p.")
    h = 0.5 * math.log((1 - p) / p)
    a, ma = _segment(left + 1)
    b, mb = _segment(right - left)
    c, mc = _segment(width - right)
    a, b, c = np.ix_(a, b, c)
    # Each physical pattern occurs twice among all hidden assignments.
    log_mult = ma[:, None, None] + mb[None, :, None] + mc[None, None, :] - math.log(2)
    partition = (width + 1) * np.logaddexp(h, -h)

    def log_mass(total):
        return np.logaddexp(h * total, -h * total) - partition

    original = log_mass(a + b + c)
    flip_left = log_mass(-a + b + c)
    flip_right = log_mass(a + b - c)
    flip_both = log_mass(-a + b - c)
    delta = (flip_left - original) + (flip_right - flip_both)
    log_reg = log_mult + (original + flip_left + flip_right + flip_both) / 4
    log_baseline = logsumexp(log_reg)
    prob = np.exp(log_mult + original)
    reg = np.exp(log_reg - log_baseline)
    phase_loss = 2 * np.sin(0.5 * s * delta) ** 2
    a_left = np.exp(logsumexp(log_mult + 0.5 * (original + flip_left)))
    a_right = np.exp(logsumexp(log_mult + 0.5 * (original + flip_right)))
    baseline = np.exp(log_baseline)
    decay = np.sum(reg * phase_loss)
    raw = np.sum(reg * np.cos(s * delta)) * baseline
    return dict(chi=np.sum(prob * delta ** 2), chi_reg=np.sum(reg * delta ** 2),
                C=np.sum(prob * phase_loss), D=decay, raw=raw, connected=raw-a_left*a_right,
                baseline=baseline, log_baseline=log_baseline, a_left=a_left, a_right=a_right,
                ill_conditioned=bool(baseline < 1e-12), mass_error=prob.sum()-1.)
