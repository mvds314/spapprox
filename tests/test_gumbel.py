"""
Tests for the Gumbel distribution, Ohman-Strickland and Casella (2002), Section 5.2.
"""

import numpy as np
import pytest
import scipy.stats as sps
from scipy.integrate import quad
from scipy.special import digamma, k1

from spapprox import UnivariateSaddlePointApprox, gumbel, univariate_sample_mean

CASES = [
    pytest.param(gumbel(), sps.gumbel_r(), id="maximum"),
    pytest.param(gumbel(1, 2), sps.gumbel_r(1, 2), id="maximum, loc and scale"),
    pytest.param(-1 * gumbel(-1, 2), sps.gumbel_l(1, 2), id="minimum, loc and scale"),
]


def _sum_of_two_cdf(x):
    """P(-log(E1 E2) <= x) for independent standard exponentials E1 and E2."""
    z = np.exp(-np.asarray(x) / 2)
    return 2 * z * k1(2 * z)


@pytest.mark.parametrize("cgf, dist", CASES)
def test_cumulants(cgf, dist):
    mean, var, skew, kurt = dist.stats(moments="mvsk")
    assert np.allclose(
        [cgf.dK0, cgf.d2K0, cgf.d3K0, cgf.d4K0], [mean, var, skew * var**1.5, kurt * var**2]
    )


@pytest.mark.parametrize("cgf, dist", CASES)
@pytest.mark.parametrize("st", [-2, -0.3, 0.4, 0.8])
def test_K_matches_integral(cgf, dist, st):
    t = st / cgf.scale
    lb, ub = dist.ppf(1e-300), dist.isf(1e-300)
    points = dist.ppf([0.01, 0.5, 0.99])
    mgf = quad(lambda x: np.exp(t * x + dist.logpdf(x)), lb, ub, points=points, limit=500)[0]
    assert np.isclose(cgf.K(t), np.log(mgf), rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("cgf, dist", CASES)
def test_dK_inv(cgf, dist):
    # From far in the light tail, where t is about -exp(-x), to far in the exponential tail
    st = np.array([-1e200, -1e8, -50, -1, -1e-3, 0, 1e-3, 0.5, 0.9, 0.999, 1 - 1e-6])
    t = st / cgf.scale
    assert np.allclose(cgf.dK_inv(cgf.dK(t)), t, rtol=1e-10, atol=1e-14)
    # On both sides of the switch between the two starting points, at -x = -2.22
    x = cgf.loc + cgf.scale * np.linspace(-8, 30, 400)
    assert np.allclose(cgf.dK(cgf.dK_inv(x)), x, rtol=1e-12, atol=1e-12)
    assert np.isscalar(cgf.dK_inv(1.0))
    assert np.isnan(cgf.dK_inv(np.nan))


def test_domain():
    cgf = gumbel(1, 2)
    for f in [cgf.K, cgf.dK, cgf.d2K, cgf.d3K, cgf.d4K]:
        assert np.isfinite(f(0.499))
        assert np.isnan(f(0.5)) and np.isnan(f(0.7))
        # The gamma function is finite between its poles, but the mgf is not
        assert f(0.7, fillna=0) == 0
    minimum = -1 * cgf
    assert np.isnan(minimum.K(-0.5)) and np.isfinite(minimum.K(3))


@pytest.mark.parametrize("cgf, dist", CASES)
def test_approximation(cgf, dist):
    approx = UnivariateSaddlePointApprox(cgf)
    q = np.array([1e-6, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1 - 1e-6])
    x = dist.ppf(q)
    assert np.allclose(approx.pdf(x=x), dist.pdf(x), rtol=0.11)
    for backend in ["LR", "BN"]:
        assert np.allclose(approx.cdf(x=x, backend=backend), q, atol=6e-3)
    assert np.allclose(approx.cdf(x=x, tail="upper"), dist.sf(x), rtol=0.05)
    assert np.allclose(approx.cdf(x=approx.ppf(q)), q, atol=1e-6)


def test_pdf_error_in_the_tails():
    # The unnormalized density tends to the exact one in the light tail (t to -infinity). In the
    # exponential tail (t to 1) its error is that of Stirling's formula for Gamma(1), as for
    # the exponential distribution
    approx = UnivariateSaddlePointApprox(gumbel())
    ratio = approx.pdf(x=-6.0, normalize_pdf=False) / sps.gumbel_r.pdf(-6)
    assert np.isclose(ratio, 1, rtol=1e-3)
    ratio = approx.pdf(x=500.0, normalize_pdf=False) / sps.gumbel_r.pdf(500)
    assert np.isclose(ratio, np.e / np.sqrt(2 * np.pi), rtol=1e-2)


def test_sum_of_two():
    approx = UnivariateSaddlePointApprox(gumbel() + gumbel())
    x = np.linspace(-2, 12, 15)
    exact = _sum_of_two_cdf(x)
    assert np.allclose(approx.cdf(x=x), exact, atol=3e-3)
    # The second-order correction improves on it
    error = [np.abs(approx.cdf(x=x, order=order) - exact).max() for order in (1, 2)]
    assert error[1] < error[0] / 3


def test_sample_mean():
    # The mean of two draws is half their sum
    approx = UnivariateSaddlePointApprox(univariate_sample_mean(gumbel(), 2))
    x = np.linspace(-1, 6, 8)
    assert np.allclose(approx.cdf(x=x), _sum_of_two_cdf(2 * x), atol=3e-3)


def test_density_of_ohman_strickland_casella_is_of_the_minimum():
    # Their density has mean loc + scale * psi(1), not the loc - scale * psi(1) they print
    a, g = 1, 2
    mean = quad(lambda x: x / g * np.exp(-np.exp((x - a) / g) + (x - a) / g), -100, 15)[0]
    assert np.isclose(mean, a + g * digamma(1))
    assert np.isclose(mean, (-1 * gumbel(-a, g)).dK0)
    assert np.isclose(gumbel(a, g).dK0, a - g * digamma(1))
