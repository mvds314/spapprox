"""
Tests of the saddle point partial expectation and expected shortfall, see
``UnivariateSaddlePointApprox.partial_expectation`` and ``expected_shortfall``.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.optimize as spo
import scipy.stats as sps
from scipy.integrate import quad

import spapprox as spa


def _bp_partial_expectation(x):
    r"""Exact :math:`E[Q 1_{Q\leq x}]` for :math:`Q=S+S^2`, :math:`S\sim N(0,1)`."""
    d = np.sqrt(1 + 4 * np.asanyarray(x, dtype=float))
    lo, hi = (-1 - d) / 2, (-1 + d) / 2

    def antiderivative(s):  # of (s + s^2) phi(s)
        return sps.norm.cdf(s) - (1 + s) * sps.norm.pdf(s)

    return antiderivative(hi) - antiderivative(lo)


def _bp_cdf(x):
    d = np.sqrt(1 + 4 * x)
    return sps.norm.cdf((-1 + d) / 2) - sps.norm.cdf((-1 - d) / 2)


@pytest.mark.parametrize("backend", ["Martin", "BW"])
def test_partial_expectation_normal_exact(backend):
    """Both approximations are exact for the normal distribution, also at the mean."""
    mu, sigma = 1.5, 2.0
    approx = spa.UnivariateSaddlePointApprox(spa.norm(loc=mu, scale=sigma))
    x = np.array([-3, 0, mu, mu + 1e-9, mu + 0.02, 4, 8])
    z = (x - mu) / sigma
    exact = mu * sps.norm.cdf(z) - sigma * sps.norm.pdf(z)
    lower = approx.partial_expectation(x=x, backend=backend)
    upper = approx.partial_expectation(x=x, tail="upper", backend=backend)
    assert np.allclose(lower, exact, atol=1e-10)
    assert np.allclose(upper, mu - exact, atol=1e-10)


@pytest.mark.parametrize(
    "backend, rtol_lower, rtol_upper", [("Martin", 0.32, 0.025), ("BW", 0.03, 0.005)]
)
def test_partial_expectation_gamma(backend, rtol_lower, rtol_upper):
    r""":math:`E[X 1_{X\leq x}] = a\theta F_{a+1}(x)` for a gamma(a, theta) variable."""
    a, scale = 3, 2
    approx = spa.UnivariateSaddlePointApprox(spa.gamma(a=a, scale=scale))
    x = np.array([0.5, 2, 5, 5.9, 6, 6.1, 8, 15, 30])
    exact = a * scale * sps.gamma(a + 1, scale=scale).cdf(x)
    lower = approx.partial_expectation(x=x, backend=backend)
    upper = approx.partial_expectation(x=x, tail="upper", backend=backend)
    assert np.allclose(lower, exact, rtol=rtol_lower)
    assert np.allclose(upper, a * scale - exact, rtol=rtol_upper)


def test_partial_expectation_bw_more_accurate():
    """Butler-Wood beats the first-order approximation, Broda and Paolella (2011), Fig. 32.3."""
    approx = spa.UnivariateSaddlePointApprox(spa.quadratic_form(np.array([[1.0]]), b=[1.0]))
    x = np.array([0, 1, 2, 4, 6, 8, 10.0])
    exact = _bp_partial_expectation(x)
    rel = {
        b: np.abs(approx.partial_expectation(x=x, backend=b) - exact) / (1 - exact)
        for b in ["Martin", "BW"]
    }
    assert np.all(rel["BW"] < rel["Martin"])
    assert np.max(rel["Martin"]) < 0.16
    assert np.max(rel["BW"]) < 0.07


@pytest.mark.parametrize("backend", ["Martin", "BW"])
def test_partial_expectation_smooth_at_mean(backend):
    """No jump where the window around t = 0 starts."""
    approx = spa.UnivariateSaddlePointApprox(spa.gamma(a=3, scale=2))
    t = np.linspace(-0.1, 0.1, 401)
    g = np.asarray(approx.partial_expectation(t=t, backend=backend))
    assert np.all(np.isfinite(g))
    assert np.all(np.diff(g) > 0)
    second = np.diff(g, 2)
    assert np.max(np.abs(second)) < 1e-4


def test_partial_expectation_t_and_x_agree():
    approx = spa.UnivariateSaddlePointApprox(spa.gamma(a=3))
    t = np.array([-1.0, 0.2])
    x = approx.cgf.dK(t)
    assert np.allclose(approx.partial_expectation(t=t), approx.partial_expectation(x=x))


def test_partial_expectation_pandas():
    approx = spa.UnivariateSaddlePointApprox(spa.norm())
    x = pd.Series([-1.0, 0.0, 1.0], index=["a", "b", "c"])
    pe = approx.partial_expectation(x=x)
    assert isinstance(pe, pd.Series)
    assert list(pe.index) == ["a", "b", "c"]
    assert isinstance(approx.partial_expectation(x=0.5), float)


def test_partial_expectation_bad_arguments():
    approx = spa.UnivariateSaddlePointApprox(spa.norm())
    with pytest.raises(ValueError):
        approx.partial_expectation(x=0, tail="left")
    with pytest.raises(ValueError):
        approx.partial_expectation(x=0, backend="LR")
    with pytest.raises(ValueError):
        approx.expected_shortfall(1.0)


@pytest.mark.parametrize("q", [0.9, 0.99, 0.999])
def test_expected_shortfall_normal(q):
    mu, sigma = 1.5, 2.0
    approx = spa.UnivariateSaddlePointApprox(spa.norm(loc=mu, scale=sigma))
    z = sps.norm.ppf(q)
    assert np.isclose(approx.expected_shortfall(q), mu + sigma * sps.norm.pdf(z) / (1 - q))
    lower = approx.expected_shortfall(1 - q, tail="lower")
    assert np.isclose(lower, mu - sigma * sps.norm.pdf(z) / (1 - q))


def test_expected_shortfall_vector():
    approx = spa.UnivariateSaddlePointApprox(spa.gamma(a=3))
    q = np.array([0.9, 0.99])
    es = approx.expected_shortfall(q, backend="BW")
    assert np.allclose(es, [approx.expected_shortfall(qq, backend="BW") for qq in q])


@pytest.mark.parametrize("q", [0.9, 0.95, 0.99, 0.999])
def test_expected_shortfall_risk_factor(q):
    r"""
    Broda and Paolella (2011), Section 32.6: the loss :math:`Q=S+S^2` of short calls with one
    normal risk factor. With the Butler-Wood partial expectation the ES is within 2%.
    """
    approx = spa.UnivariateSaddlePointApprox(spa.quadratic_form(np.array([[1.0]]), b=[1.0]))
    var = spo.brentq(lambda x: _bp_cdf(x) - q, -0.25, 100)
    exact = (1 - _bp_partial_expectation(var)) / (1 - q)
    assert np.isclose(approx.expected_shortfall(q, backend="BW"), exact, rtol=0.01)
    assert np.isclose(approx.expected_shortfall(q, backend="Martin"), exact, rtol=0.12)


@pytest.mark.parametrize(
    "cgf, dist",
    [
        (spa.exponential(), sps.expon()),
        (spa.gamma(a=0.5), sps.gamma(0.5)),
        (spa.gamma(a=3), sps.gamma(3)),
        (spa.gumbel(), sps.gumbel_r()),
        (spa.laplace(), sps.laplace()),
    ],
    ids=["exponential", "gamma0.5", "gamma3", "gumbel", "laplace"],
)
def test_expected_shortfall_default(cgf, dist):
    """
    The default was Martin's first order, 2% to 13% too high for these. It is the Butler-Wood
    version now, within 0.5% in the far tail, and for a skewed variable the mean of the quantiles.
    """
    approx = spa.UnivariateSaddlePointApprox(cgf)
    for q, rtol in [(0.9, 0.012), (0.99, 0.004), (0.999, 0.002)]:
        var = dist.ppf(q)
        exact = var + quad(dist.sf, var, np.inf, epsabs=0)[0] / (1 - q)
        es = approx.expected_shortfall(q)
        assert es == pytest.approx(exact, rel=rtol)
        butler_wood = approx.expected_shortfall(q, backend="BW")
        if approx._default_backend() == "auto":
            assert es == pytest.approx(exact, rel=1e-6)
            assert butler_wood == pytest.approx(exact, rel=rtol)
        else:
            assert es == butler_wood
        assert abs(approx.expected_shortfall(q, backend="Martin") - exact) > 3 * abs(es - exact)
        second = approx.expected_shortfall(q, order=2)
        assert second == approx.expected_shortfall(q, order=2, backend="Martin")


def test_scalar_ppf_is_quiet():
    # The scalar quantile search tries methods that hit a zero derivative on the way; those
    # are expected and must not reach the user
    approx = spa.UnivariateSaddlePointApprox(spa.quadratic_form(np.array([[1.0]]), b=[1.0]))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        x = approx.ppf(0.95)
    assert not rec
    assert np.isclose(approx.cdf(x), 0.95, atol=1e-4)


def test_cdf_window_skewed():
    """
    The interpolation window around t = 0 shrinks with the skewness. A rare default with a
    large exposure has skewness ~ 1 / sqrt(p); before, its window covered the whole tail.
    """
    p = 1e-12
    approx = spa.UnivariateSaddlePointApprox(25 * spa.binomial(n=20, p=p))
    # P(X >= 25) = 1 - (1 - p)^20, compare with the continuous approximation at 25
    t = approx.cgf.dK_inv(25.0)
    assert np.isfinite(approx.cdf(x=25.0, t=t))
    assert np.isfinite(approx.partial_expectation(x=25.0, t=t, tail="upper"))
