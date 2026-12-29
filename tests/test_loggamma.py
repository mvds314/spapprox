"""
Tests for the logarithms of gamma and beta variables, `loggamma` and `logbeta`.
"""

import numpy as np
import pytest
import scipy.stats as sps
from scipy.integrate import quad
from scipy.special import betaln, digamma, kv, polygamma

from spapprox import UnivariateSaddlePointApprox, gamma, gumbel, logbeta, loggamma
from spapprox.cgfs import _digamma_difference_inv, _polygamma_difference

Q = np.array([1e-6, 1e-3, 0.05, 0.3, 0.5])


@pytest.mark.parametrize("a", [0.25, 1, 5])
@pytest.mark.parametrize("loc, scale", [(0, 1), (1, 2)])
def test_loggamma(a, loc, scale):
    cgf, dist = loggamma(a, loc, scale), sps.loggamma(a, loc, scale)
    mean, var, skew, kurt = dist.stats(moments="mvsk")
    assert np.allclose(
        [cgf.dK0, cgf.d2K0, cgf.d3K0, cgf.d4K0], [mean, var, skew * var**1.5, kurt * var**2]
    )
    approx = UnivariateSaddlePointApprox(cgf)
    for order, rtol in [(1, 0.05), (2, 0.02)]:
        assert np.allclose(approx.cdf(dist.ppf(Q), order=order), Q, rtol=rtol)
        assert np.allclose(approx.cdf(dist.isf(Q), tail="upper", order=order), Q, rtol=rtol)


def test_loggamma_inverse_and_domain():
    cgf = loggamma(2.5, 1, 2)
    t = np.array([-1.2499, -1, -1e-3, 0, 1e-3, 1, 100, 1e8])
    assert np.allclose(cgf.dK_inv(cgf.dK(t)), t, rtol=1e-10, atol=1e-12)
    assert np.isnan(cgf.K(-1.25)) and np.isnan(cgf.dK(-2.0))
    assert np.isscalar(cgf.dK_inv(1.0))


def test_loggamma_special_cases():
    t = np.linspace(-0.9, 3, 9)
    for name in ["K", "dK", "d2K", "d3K", "d4K"]:
        assert np.allclose(getattr(loggamma(1), name)(t), getattr(-1 * gumbel(), name)(t))
    # Logistic: K(t) = log(pi t / sin(pi t)), |t| < 1
    logistic = loggamma(1) - loggamma(1)
    t = np.array([-0.9, -0.3, 0.2, 0.7])
    assert np.allclose(logistic.K(t), np.log(np.pi * t / np.sin(np.pi * t)))
    x = sps.logistic.isf(Q)
    assert np.allclose(UnivariateSaddlePointApprox(logistic).cdf(x, tail="upper"), Q, rtol=0.03)


def test_product_of_gammas():
    # Johnson, Kotz and Balakrishnan (1994), (17.110b)
    a, b = 1.5, 3.0
    approx = UnivariateSaddlePointApprox(loggamma(a) + loggamma(b))
    for y in [20, 100, 400]:
        exact = quad(
            lambda u: sps.gamma(a).pdf(u) * sps.gamma(b).sf(y / u), 0, np.inf, epsabs=0, limit=500
        )[0]
        assert np.isclose(approx.cdf(np.log(y), tail="upper"), exact, rtol=6e-3)
    y = np.array([0.1, 1, 5, 40])
    norm = np.exp(sps.gamma(a).logpdf(1) + sps.gamma(b).logpdf(1) + 2)  # 1 / (Gamma(a) Gamma(b))
    exact = 2 * y ** ((a + b) / 2 - 1) * kv(a - b, 2 * np.sqrt(y)) * norm
    assert np.allclose(approx.pdf(np.log(y)) / y, exact, rtol=0.02)


def test_generalized_gamma():
    dist = sps.gengamma(1.4, 0.5, scale=2)
    approx = UnivariateSaddlePointApprox(loggamma(1.4, loc=np.log(2), scale=1 / 0.5))
    assert np.allclose(approx.cdf(np.log(dist.isf(Q)), tail="upper"), Q, rtol=0.01)


@pytest.mark.parametrize("a, b", [(2.5, 4), (0.5, 0.5), (30, 2), (1, 1)])
def test_logbeta(a, b):
    cgf, dist = logbeta(a, b), sps.beta(a, b)
    t = np.array([-0.9 * a, -0.1, 0, 2, 50])
    assert np.allclose(cgf.K(t), betaln(a + t, b) - betaln(a, b))
    assert np.allclose(cgf.dK(t), digamma(a + t) - digamma(a + b + t))
    for n, f in [(1, cgf.d2K), (2, cgf.d3K), (3, cgf.d4K)]:
        assert np.allclose(f(t), polygamma(n, a + t) - polygamma(n, a + b + t))
    assert np.allclose(cgf.dK_inv(cgf.dK(t)), t, rtol=1e-10, atol=1e-12)
    approx = UnivariateSaddlePointApprox(cgf)
    assert np.allclose(approx.cdf(np.log(dist.ppf(Q))), Q, rtol=0.05)
    x = np.log(dist.isf(Q))
    # Near its upper end -log(B) is like a gamma variable with shape b, so Lugannani-Rice has the
    # relative error it has for that gamma: up to 16% for shape 0.5 and 8% for the exponential
    twin = UnivariateSaddlePointApprox(gamma(b)).cdf(sps.gamma(b).ppf(Q[:2]))
    assert np.allclose(approx.cdf(x[:2], tail="upper"), twin, rtol=2e-3)
    assert np.allclose(approx.cdf(x, tail="upper", order=2), Q, rtol=0.045)
    assert np.allclose(approx.cdf(approx.ppf([0.01, 0.5, 0.99])), [0.01, 0.5, 0.99], atol=1e-6)


def test_logbeta_support():
    approx = UnivariateSaddlePointApprox(logbeta(2.5, 4, loc=1, scale=2))
    lower, upper = approx.support()
    assert lower == -np.inf and np.isclose(upper, 1)
    assert approx.cdf(1.5) == 1 and approx.cdf(1.5, tail="upper") == 0
    assert np.isnan(approx.cgf.dK_inv(1.5))


@pytest.mark.parametrize("b", [1e-6, 0.01, 1, 3, 100, 1e6])
def test_polygamma_difference(b):
    # Far out psi(z + b) - psi(z) cancels: compare with the expansion of psi for large z
    z = max(b, 1) * np.array([1e5, 1e8, 1e12])
    exact = np.log1p(b / z) + b / (2 * z * (z + b))
    assert np.allclose(_polygamma_difference(0, z, b), exact, rtol=1e-10, atol=0)
    z = np.logspace(-10, 14, 200)
    y = _polygamma_difference(0, z, b)
    assert np.all(np.diff(y) < 0)
    assert np.allclose(_digamma_difference_inv(y, b), z, rtol=1e-12, atol=0)


def test_wilks_lambda():
    # Two responses: Lambda is a product of two betas, and exactly related to an F variable
    n, m = 10, 3
    cgf = logbeta(n / 2, m / 2) + logbeta((n - 1) / 2, m / 2)
    f = sps.f(2 * m, 2 * (n - 1)).isf(Q)
    x = -2 * np.log1p(f * m / (n - 1))
    assert np.allclose(UnivariateSaddlePointApprox(cgf).cdf(x), Q, rtol=0.01)


@pytest.mark.parametrize("f, args", [(loggamma, (0,)), (logbeta, (1, -1)), (logbeta, (np.nan, 1))])
def test_shapes_should_be_positive(f, args):
    with pytest.raises(ValueError, match="positive"):
        f(*args)
