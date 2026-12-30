"""
Tests for the cgf of a gamma variable restricted to an interval, `truncated_gamma`.
"""

import numpy as np
import pytest
import scipy.stats as sps
from scipy.integrate import quad
from scipy.special import gammainc

from spapprox import (
    UnivariateCumulantGeneratingFunction,
    UnivariateSaddlePointApprox,
    gamma,
    truncated_gamma,
)

INTERVALS = [(0, 1), (0, 40), (1, 3), (0.01, np.inf), (2, np.inf)]


@pytest.mark.parametrize("a", [0.001, 0.5, 1, 2, 30])
@pytest.mark.parametrize("lower, upper", [(0, 1), (0, 40), (1, 3), (0.01, 2)])
def test_cgf_and_mean_from_incomplete_gamma(a, lower, upper):
    """For t < 1 the integrals are incomplete gamma functions."""
    t = np.array([-20, -3, -0.5, 0, 0.5, 0.9])
    theta = 1 - t

    def mass(b, th):
        return gammainc(b, th * upper) - gammainc(b, th * lower)

    keep = np.minimum(mass(a, theta), mass(a + 1, theta)) > 1e-5  # the difference cancels
    t, theta = t[keep], theta[keep]
    assert t.size or a == 30
    cgf = truncated_gamma(a, lower, upper)
    if mass(a, 1) > 1e-5:
        expected = np.log(mass(a, theta) / mass(a, 1)) - a * np.log(theta)
        assert np.allclose(cgf.K(t), expected, rtol=1e-9, atol=1e-10)
    mean = a / theta * mass(a + 1, theta) / mass(a, theta)
    assert np.allclose(cgf.dK(t), mean, rtol=1e-9)


@pytest.mark.parametrize("t", [-50, -1, 0, 0.9, 1, 1.1, 3, 50])
@pytest.mark.parametrize("lower, upper", [(0, 2), (1, 3), (1, 1.001)])
def test_truncated_exponential(t, lower, upper):
    """For a = 1 the tilted density is exponential, with closed-form cumulants."""
    width = upper - lower
    v = (t - 1) * width / 2
    if abs(v) < 0.3:  # series of log(sinh(v) / v)
        k1 = v / 3 - v**3 / 45 + 2 * v**5 / 945 - v**7 / 4725 + 2 * v**9 / 93555
        k2 = 1 / 3 - v**2 / 15 + 2 * v**4 / 189 - v**6 / 675 + 2 * v**8 / 10395
        rtol = 1e-7
    else:
        k1, k2 = 1 / np.tanh(v) - 1 / v, 1 / v**2 - 1 / np.sinh(v) ** 2
        rtol = 1e-10
    cgf = truncated_gamma(1, lower, upper)
    assert np.isclose(cgf.dK(t), (lower + upper) / 2 + width / 2 * k1, rtol=rtol)
    assert np.isclose(cgf.d2K(t), (width / 2) ** 2 * k2, rtol=rtol)


@pytest.mark.parametrize("a", [0.3, 2, 30])
@pytest.mark.parametrize("lower, upper", INTERVALS)
def test_derivatives_are_consistent(a, lower, upper):
    """Each derivative is the slope of the one before."""
    cgf = truncated_gamma(a, lower, upper)
    t = np.array([-10, -1, 0, 0.5] + ([1, 2, 10] if np.isfinite(upper) else []))
    h = 1e-4
    sd = np.sqrt(cgf.d2K(t))
    for k, (f, df) in enumerate(zip("K dK d2K d3K".split(), "dK d2K d3K d4K".split())):
        f = getattr(cgf, f)
        slope = (8 * (f(t + h) - f(t - h)) - f(t + 2 * h) + f(t - 2 * h)) / (12 * h)
        size = np.maximum(sd ** (k + 1), np.abs(slope))
        assert np.all(np.abs(getattr(cgf, df)(t) - slope) < 1e-6 * size + 1e-10)


def test_scale_and_no_truncation():
    """The ends are those of the scaled variable."""
    t = np.array([-1, 0, 0.1])
    scaled, unit = truncated_gamma(2, 3, 12, scale=3), 3 * truncated_gamma(2, 1, 4)
    for name in ("K", "dK", "d2K", "d3K", "d4K"):
        assert np.allclose(getattr(scaled, name)(t), getattr(unit, name)(t))
        full = getattr(truncated_gamma(2, scale=3), name)(t)
        assert np.allclose(full, getattr(gamma(2, scale=3), name)(t))
        nearly = getattr(truncated_gamma(2, 0, 1e3, scale=3), name)(t)
        assert np.allclose(nearly, full)
    assert np.isnan(truncated_gamma(2, 1).K(1.0))
    assert np.isfinite(truncated_gamma(2, 0, 1).K(1.0))


@pytest.mark.parametrize("a", [0.3, 2, 30])
@pytest.mark.parametrize("lower, upper", INTERVALS)
def test_support_and_inverse(a, lower, upper):
    cgf = truncated_gamma(a, lower, upper)
    assert np.allclose(UnivariateSaddlePointApprox(cgf).support(), (lower, upper), atol=1e-9)
    t = np.array([-100, -1, 0, 0.9])
    assert np.allclose(cgf.dK_inv(cgf.dK(t)), t, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("a, lower, upper", [(2, 0, 3), (2, 1, 5), (0.5, 0.5, np.inf)])
def test_cdf_of_a_sum(a, lower, upper):
    """The sum of two, against its convolution integral."""
    dist = sps.gamma(a)
    total = dist.cdf(upper) - dist.cdf(lower)

    def cdf(x):
        return np.clip((dist.cdf(x) - dist.cdf(lower)) / total, 0, None) if x < upper else 1.0

    def exact(x):
        lo, hi = lower, min(upper, x - lower)
        points = [x - upper] if lo < x - upper < hi else None
        return quad(lambda y: dist.pdf(y) / total * cdf(x - y), lo, hi, points=points)[0]

    cgf = truncated_gamma(a, lower, upper)
    approx = UnivariateSaddlePointApprox(cgf + cgf)
    mean, sd = 2 * cgf.dK0, np.sqrt(2 * cgf.d2K0)
    x = mean + sd * np.array([-1, -0.5, 0.5, 1, 1.5])
    expected = [exact(xx) for xx in x]
    assert np.allclose(approx.cdf(x), expected, atol=0.015)
    assert np.allclose(approx.cdf([2 * lower - 0.1]), 0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"a": 0},
        {"a": np.inf},
        {"scale": 0},
        {"lower": -1},
        {"lower": 2, "upper": 2},
        {"upper": np.nan},
        {"lower": np.inf},
    ],
)
def test_invalid_input(kwargs):
    with pytest.raises(ValueError):
        truncated_gamma(**kwargs)


def test_support_search_stops_at_nan():
    """
    A special function can take forever at a huge t, as scipy's hyp1f1 does, so the search for
    the support should not go on beyond the first NaN.
    """
    largest = 0

    def dK(t):
        nonlocal largest
        largest = max(largest, np.max(np.abs(t)))
        return np.where(np.abs(t) > 500, np.nan, np.tanh(t))

    cgf = UnivariateCumulantGeneratingFunction(
        K=lambda t: np.log(np.cosh(t)), dK=dK, d2K=lambda t: 1 / np.cosh(t) ** 2
    )
    assert np.allclose(UnivariateSaddlePointApprox(cgf).support(), (-1, 1))
    assert largest < 2**21
