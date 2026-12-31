"""The expected excess over a threshold, ``E[(X - x)^+]``, and the shortage ``E[(x - X)^+]``."""

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps
import spapprox as spa
from numpy.polynomial.hermite_e import hermegauss

Approx = spa.UnivariateSaddlePointApprox


def gamma_excess(a, x):
    return a * sps.gamma(a + 1).sf(x) - x * sps.gamma(a).sf(x)


def lattice_excess(pmf, x):
    k = np.arange(len(pmf))
    return np.array([np.maximum(k - v, 0) @ pmf for v in np.atleast_1d(x)])


@pytest.mark.parametrize("order", [1, 2])
def test_normal_is_exact(order):
    x = np.array([-9.0, 0.5, 1.0, 1.0001, 3.0, 9.0])
    z = (x - 1) / 2
    exact = 2 * (sps.norm.pdf(z) - z * sps.norm.sf(z))
    approx = Approx(spa.norm(1, 2))
    np.testing.assert_allclose(approx.expected_excess(x, order=order), exact, rtol=1e-7)
    lower = approx.expected_excess(x, tail="lower", order=order)
    np.testing.assert_allclose(lower, exact + x - 1, rtol=1e-7)


@pytest.mark.parametrize("scale", [1e-8, 1.0, 1e8])
@pytest.mark.parametrize("a, rtol", [(3, 7e-4), (50, 1.2e-5)])
def test_gamma(a, rtol, scale):
    x = a * np.array([0.3, 0.98, 1.0, 1.001, 1.05, 1.5, 2.5])
    y = Approx(spa.gamma(a, scale=scale)).expected_excess(x * scale)
    np.testing.assert_allclose(y / scale, gamma_excess(a, x), rtol=rtol)


def test_equals_partial_expectation():
    approx = Approx(spa.gamma(3))
    x = np.array([1.0, 2.9, 6.0, 20.0])
    for order in (1, 2):
        parts = [f(x, tail="upper", order=order) for f in (approx.partial_expectation, approx.cdf)]
        y = approx.expected_excess(x, order=order)
        np.testing.assert_allclose(y, parts[0] - x * parts[1], rtol=1e-8, atol=1e-9)


def test_smooth_around_mean():
    approx = Approx(spa.gamma(3))
    t = np.linspace(-0.3, 0.3, 61)
    x = approx.cgf.dK(t)
    error = np.asarray(approx.expected_excess(t=t)) / gamma_excess(3, x) - 1
    assert np.abs(np.diff(error)).max() < 1e-5


@pytest.mark.parametrize("span", [1, 1000])
def test_binomial(span):
    # Huang and Oosterlee (2011), Section 7.1: 100 Bernoulli variables, p = 0.15
    x = np.array([0, 5, 10, 14, 15, 16, 20, 30])
    exact = lattice_excess(sps.binom(100, 0.15).pmf(np.arange(101)), x)
    approx = Approx(span * spa.binomial(100, 0.15))
    y = approx.expected_excess(span * x, delta=span) / span
    np.testing.assert_allclose(y, exact, rtol=2e-4)
    np.testing.assert_allclose(y[1:4] / exact[1:4] - 1, [-5e-9, -1.7e-6, -1.2e-5], rtol=0.05)
    lower = approx.expected_excess(span * x, tail="lower", delta=span) / span
    np.testing.assert_allclose(lower, exact + x - 15, rtol=2e-4, atol=1e-12)


def test_bounded_support():
    approx = Approx(spa.beta(0.5, 0.5))
    x = np.array([-1.0, 0.0, 0.01, 0.3, 0.7, 0.99, 1.0, 2.0])
    y = np.asarray(approx.expected_excess(x))
    np.testing.assert_allclose(y[[0, 1, -2, -1]], [1.5, 0.5, 0, 0], rtol=1e-14)
    assert np.all((y >= 0.5 - x - 1e-14) & (y >= 0))
    assert np.all(np.diff(y) <= 0)
    np.testing.assert_allclose(y[2:-2], approx.expected_excess(1 - x[2:-2], tail="lower"))


def test_compound_poisson():
    x, n = np.array([-1, 0, 0.1, 1, 3, 10]), np.arange(1, 80)[:, None]
    exact = sps.poisson(1).pmf(n[:, 0]) @ gamma_excess(n, np.maximum(x, 0)) - np.minimum(x, 0)
    split = spa.MixtureSaddlePointApprox.from_compound(spa.poisson(1), spa.exponential())
    np.testing.assert_allclose(split.expected_excess(x), exact, rtol=0.02)
    np.testing.assert_allclose(split.expected_excess(x, tail="lower"), exact + x - 1, atol=0.01)
    plain = Approx(spa.compound_poisson(1, spa.exponential()))
    np.testing.assert_allclose(plain.expected_excess(x), exact, rtol=0.02)


def test_cdo_tranches():
    # 125 equal names in the Vasicek model, as Huang and Oosterlee (2011), Table 1
    n, pd_, rho = 125, 0.03, 0.3
    approx = spa.MixtureSaddlePointApprox.from_vasicek(np.ones(n), np.full(n, pd_), rho)
    z, w = hermegauss(64)
    p = sps.norm.cdf((sps.norm.ppf(pd_) - np.sqrt(rho) * z) / np.sqrt(1 - rho))
    pmf = (w / w.sum()) @ sps.binom(n, p[:, None]).pmf(np.arange(n + 1))
    x = np.array([0, 4, 8, 12, 15, 28, 60])
    exact = lattice_excess(pmf, x)
    np.testing.assert_allclose(approx.expected_excess(x, delta=1), exact, rtol=5e-5)
    # The continuous formula is off by more than 0.1% on a lattice
    assert np.abs(approx.expected_excess(4) / exact[1] - 1) > 1e-3


def test_containers():
    for approx in (Approx(spa.gamma(3)), spa.MixtureSaddlePointApprox([spa.gamma(3)], [1.0])):
        assert isinstance(approx.expected_excess(3.0), float)
        assert np.isnan(approx.expected_excess(np.nan))
        assert approx.expected_excess(np.nan, fillna=0) == 0
        x = pd.Series([1.0, 2.0], index=["a", "b"])
        assert approx.expected_excess(x).index.equals(x.index)
        with pytest.raises(ValueError, match="tail"):
            approx.expected_excess(1.0, tail="both")
    assert np.shape(approx.expected_excess(np.ones((2, 3)))) == (2, 3)  # only the mixture
    with pytest.raises(ValueError, match="x or t"):
        Approx(spa.gamma(3)).expected_excess()
    with pytest.raises(ValueError, match="delta"):
        Approx(spa.gamma(3)).expected_excess(1.0, delta=0)
