"""Cross-check all published primary time series against static constraints."""
import csv
from pathlib import Path

import numpy as np


def test_all_published_power_law_curves_obey_static_bounds():
    data = Path(__file__).resolve().parents[1] / "results" / "transition" / "data"
    with (data / "pl_summary.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    with np.load(data / "pl_curves.npz", allow_pickle=False) as archive:
        times = archive["times"]
        values = dict(zip(archive["labels"], archive["curves"].transpose(1, 0, 2)))
    assert len(rows) == len(values["raw"])
    assert [int(row["row"]) for row in rows] == list(range(len(rows)))
    base, a_w, a_v, a_xor, curvature = (
        np.array([float(row[name]) for row in rows])[:, None]
        for name in ("baseline", "a_w", "a_v", "a_xor", "chi_reg")
    )
    tol = 8e-13
    assert np.all(base > 0)
    assert np.all(base <= np.minimum(np.minimum(a_w, a_v), a_xor) + tol)
    np.testing.assert_allclose(values["raw"], base * values["coherence"], rtol=0, atol=tol)
    np.testing.assert_allclose(values["loss"], base * values["D"], rtol=0, atol=tol)
    np.testing.assert_allclose(values["connected"], values["raw"] - a_w*a_v, rtol=0, atol=tol)
    np.testing.assert_allclose(values["raw"] + values["loss"], np.broadcast_to(base, values["raw"].shape),
                               rtol=0, atol=tol)
    upper_curvature = 16*np.arccosh(np.maximum(1., a_xor/base))**2
    assert np.all(curvature <= upper_curvature + tol)
    assert np.all(values["loss"] >= -tol)
    assert np.all(values["loss"] <= np.minimum(2*base, values["C"]) + tol)
    # Enlarge the small gap by the absolute tolerance before multiplying by time squared.
    # Its subtraction error grows proportionally to s^2 in this particular upper bound.
    assert np.all(values["loss"] <= 16*times**2*(a_xor-base+tol) + tol)
