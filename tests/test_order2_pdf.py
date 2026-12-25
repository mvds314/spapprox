"""The second-order density where its correction is not small."""

import numpy as np
import pytest
from scipy.integrate import trapezoid

import spapprox as spa


def samples():
    rng = np.random.default_rng(3)
    return {"exponential": rng.exponential(size=50), "normal": rng.normal(size=20)}


@pytest.mark.parametrize("name", ["exponential", "normal"])
@pytest.mark.parametrize("n", [5, 20])
def test_normalized_sample_mean(name, n):
    """
    The correction diverges towards the atoms at the ends of the support: the integral of the
    density was infinite for the exponential sample, and -2.3e13 for the normal one, with n=5.
    """
    x = samples()[name]
    approx = spa.UnivariateSaddlePointApproxMean(spa.univariate_empirical(x), n)
    v = np.mean(x) + np.std(x) / np.sqrt(n) * np.linspace(-4.5, 4.5, 401)
    v = v[(v > x.min()) & (v < x.max())]
    f = approx.pdf(v, order=2)
    assert np.all(f > 0)
    assert trapezoid(f, v) == pytest.approx(1, abs=2e-3)
    assert approx._pdf_normalization_order2 == pytest.approx(1, abs=3e-3)
    # In the bulk nothing but the constant changed
    raw = approx.pdf(v, order=2, normalize_pdf=False)
    np.testing.assert_allclose(raw / f, approx._pdf_normalization_order2)


def test_large_correction_is_left_out():
    x = samples()["exponential"]
    approx = spa.UnivariateSaddlePointApproxMean(spa.univariate_empirical(x), 5)
    t = np.array([0.0, 50.0])
    kappa = approx._second_order_terms(t)[1]
    assert abs(kappa[0]) < 0.5 < abs(kappa[1])
    first = approx.pdf(t=t, normalize_pdf=False)
    second = approx.pdf(t=t, normalize_pdf=False, order=2)
    np.testing.assert_allclose(second / first, [1 + kappa[0], 1.0])
