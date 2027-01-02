"""
The far tail of a very skewed variable: the Lugannani-Rice formula gives a possible probability that
is far too small, and the one with a nonnormal base replaces it (TODO item 94).
"""

import numpy as np
import pytest
import scipy.integrate as spi
import scipy.stats as sps

from spapprox import (
    MixtureSaddlePointApprox,
    UnivariateSaddlePointApprox,
    gamma,
    inverse_gaussian,
    norm,
    univariate_empirical,
)
from spapprox.spa.base import _barndorff_nielsen, _lr_too_small, _lugannani_rice

TAILS = np.array([1e-2, 1e-3, 1e-5, 3e-7, 1e-12])


def _inverse_gaussian(phi):
    """With mean 1 and ratio ``phi`` of shape to mean."""
    return UnivariateSaddlePointApprox(inverse_gaussian(1 / phi, phi)), sps.invgauss(
        1 / phi, scale=phi
    )


@pytest.mark.parametrize("phi", [0.3, 0.45, 0.5, 0.51, 0.55, 0.6, 0.8, 1, 2])
def test_upper_tail_of_inverse_gaussian(phi):
    """At phi = 0.51 the default was 0.086 times the exact tail of 3e-7."""
    approx, dist = _inverse_gaussian(phi)
    ratio = approx.cdf(x=dist.isf(TAILS), tail="upper") / TAILS
    assert np.all((ratio > 0.5) & (ratio < 1 + 1e-9)), ratio


@pytest.mark.parametrize("phi, p", [(0.51, 1e-3), (0.51, 3e-7)])
def test_upper_tail_has_nonnormal_base(phi, p):
    """Exact for an inverse Gaussian variable; Barndorff-Nielsen gives 0.68 and 0.75 times it."""
    approx, dist = _inverse_gaussian(phi)
    x = dist.isf(p)
    y = approx.cdf(x=x, tail="upper")
    assert y == approx.cdf(x=x, tail="upper", backend="auto")
    assert y == pytest.approx(p, rel=1e-9)


@pytest.mark.parametrize("sign", [1, -1])
def test_tails_and_reflection(sign):
    """The two tails add up to 1, and those of -X are those of X."""
    approx, dist = _inverse_gaussian(0.6)
    reflected = UnivariateSaddlePointApprox(sign * inverse_gaussian(1 / 0.6, 0.6))
    x = np.concatenate([dist.isf(TAILS), dist.ppf([0.01, 0.3, 0.6, 0.9])])
    upper, lower = (approx.cdf(x=x, tail=tail) for tail in ("upper", "lower"))
    np.testing.assert_allclose(lower + upper, 1, atol=1e-10)
    tail = "upper" if sign == 1 else "lower"
    np.testing.assert_allclose(reflected.cdf(x=sign * x, tail=tail), upper, rtol=1e-8)


@pytest.mark.parametrize("cgf", [inverse_gaussian(0.2), gamma(0.5), gamma(3), norm()])
def test_milder_variables_do_not_change(cgf):
    approx = UnivariateSaddlePointApprox(cgf)
    t = np.array([-20.0, -1, -0.1, 0, 0.1, 0.4, 0.9, 0.999])
    for tail in ("lower", "upper"):
        y = approx.cdf(t=t, tail=tail, backend="LR")
        np.testing.assert_array_equal(y, approx._smooth_cdf(t, tail=tail))


@pytest.mark.parametrize("phi", [0.51, 0.6, 0.8, 1])
def test_quantiles_invert_the_cdf(phi):
    approx, dist = _inverse_gaussian(phi)
    p = np.concatenate([[0.9, 0.5, 0.1], np.geomspace(0.05, 1e-10, 40)])
    x = approx.ppf(p, tail="upper")
    assert np.all(np.diff(x) > 0)
    np.testing.assert_allclose(approx.cdf(x=x, tail="upper"), p, rtol=1e-6)
    assert approx.ppf(p[10], tail="upper") == pytest.approx(x[10], rel=1e-9)
    # The lower tail has the same quantiles, for an array, a scalar and after a fit
    q = 1 - np.array([0.5, 0.1, 1e-2, 1e-3])
    expected = approx.ppf(1 - q, tail="upper")
    np.testing.assert_allclose(approx.ppf(q), expected, rtol=0.02)
    np.testing.assert_allclose([approx.ppf(qq) for qq in q], expected, rtol=0.02)
    approx.fit_ppf()
    np.testing.assert_allclose(approx.ppf(q), expected, rtol=0.02)
    far = dist.isf(TAILS[-2:])
    np.testing.assert_allclose(approx.ppf(TAILS[-2:], tail="upper"), far, rtol=0.05)


@pytest.mark.parametrize("backend", ["Martin", "BW"])
@pytest.mark.parametrize("phi", [0.51, 0.6, 0.8])
def test_expected_shortfall(phi, backend):
    """At phi = 0.51 and level 1 - 1e-5 it was 6 times too large."""
    approx, dist = _inverse_gaussian(phi)
    p = 1e-5
    v = dist.isf(p)
    exact = v + spi.quad(dist.sf, v, v + 200, epsabs=0, limit=200)[0] / p
    assert approx.expected_shortfall(1 - p, backend=backend) == pytest.approx(exact, rel=0.06)


@pytest.mark.parametrize("order", [1, 2])
def test_second_order_stays_the_better_one(order):
    approx, dist = _inverse_gaussian(0.51)
    x = dist.isf(TAILS[:4])
    error = np.abs(np.log(approx.cdf(x=x, tail="upper", order=order) / TAILS[:4]))
    assert np.all(error < (0.41 if order == 1 else 0.35))


def test_mixture():
    parts = [_inverse_gaussian(0.51), _inverse_gaussian(0.8)]
    mix = MixtureSaddlePointApprox([a for a, _ in parts], [0.5, 0.5])
    x = 40.0
    expected = np.mean([a.cdf(x=x, tail="upper") for a, _ in parts])
    assert mix.cdf(x, tail="upper") == pytest.approx(expected, rel=1e-10)


def test_sample_with_outlier_does_not_change_around_the_mean():
    """Between the bulk and the outlier the exact upper tail is 1/41 = 0.024."""
    approx = UnivariateSaddlePointApprox(univariate_empirical([*np.linspace(0, 3, 40), 1000]))
    t = approx.cgf.dK_inv(np.array([20.0, 25, 30, 50, 100, 500]))
    y = approx.cdf(t=t, tail="upper")
    np.testing.assert_array_equal(y, approx._smooth_cdf(t, tail="upper"))
    assert y[0] < 0.05 < approx.cdf(t=t[0], tail="upper", backend="BN")


def test_comparison_with_normal_tail_is_a_necessary_condition():
    """Without the Barndorff-Nielsen values, no point is missed where they are needed."""
    w, log_ratio = np.meshgrid(np.geomspace(1e-2, 30, 300), np.linspace(-20, 20, 401))
    w = np.concatenate([w, -w])
    ratio = np.exp(np.concatenate([log_ratio, log_ratio]))
    # t = w, x = w and K = w^2 / 2 give this w, and K'' = (u / w)^2 this u
    args = w, w, w**2 / 2, ratio**2
    for tail in ("lower", "upper"):
        y, bn = _lugannani_rice(*args, tail=tail), _barndorff_nielsen(*args, tail=tail)
        quick = _lr_too_small(y, *args[:3], tail)
        assert np.any(quick)
        rounded = np.minimum(bn, 1 - bn) < 1e-14  # one minus a probability is only rounding there
        assert not np.any(_lr_too_small(y, *args[:3], tail, bn) & ~quick & ~rounded)
