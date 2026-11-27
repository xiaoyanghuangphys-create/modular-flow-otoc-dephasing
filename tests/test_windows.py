import numpy as np
import pytest

from modular_otoc.dynamics import PairSpectrum
from modular_otoc.probabilities import probabilities, marginal
from modular_otoc.windows import window_pair


@pytest.mark.parametrize("p", [0.02, 0.2, 0.48, 0.5])
@pytest.mark.parametrize("probes", [(0, 1), (2, 4), (3, 7)])
def test_grouped_window_matches_full_enumeration(p, probes):
    left, right = probes
    prob = marginal(probabilities(12, p), 12, tuple(range(2, 10)))
    spec = PairSpectrum.from_probabilities(prob, 1 << right, 1 << left)
    grouped = window_pair(8, left, right, p, 0.37)
    assert abs(grouped["mass_error"]) < 3e-14
    np.testing.assert_allclose([grouped["chi"], grouped["chi_reg"], grouped["baseline"]],
                               [spec.chi, spec.chi_reg, spec.baseline], atol=1e-12, rtol=1e-12)
    for field in ("C", "D", "raw", "connected"):
        np.testing.assert_allclose(grouped[field], spec.evaluate([0.37])[field][0], atol=1e-13)
