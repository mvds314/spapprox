"""
Tests for MultivariateSaddlePointApprox.es_contributions, E[X_i | w^T X >= x].
"""

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps
from scipy.integrate import quad

import spapprox as spa
from spapprox import MultivariateCumulantGeneratingFunction as MCGF


def gamma_plus_normal(a=3.0):
    return spa.MultivariateSaddlePointApprox(MCGF.from_univariate(spa.gamma(a), spa.norm(0, 1)))


def gamma_plus_normal_exact(x, a=3.0, tail="upper"):
    """E[X_1 | X_1 + X_2 >= x] (or <= x) for X_1 ~ gamma(a), X_2 ~ N(0, 1), by quadrature."""
    tail_prob = sps.norm.sf if tail == "upper" else sps.norm.cdf
    G = sps.gamma(a)
    num = quad(lambda y: y * G.pdf(y) * tail_prob(x - y), 0, np.inf)[0]
    den = quad(lambda y: G.pdf(y) * tail_prob(x - y), 0, np.inf)[0]
    return num / den


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("tail", ["upper", "lower"])
def test_normal_exact(order, tail):
    mu = np.array([0.5, -1.0, 2.0])
    cov = np.array([[1.0, 0.3, -0.2], [0.3, 2.0, 0.5], [-0.2, 0.5, 1.5]])
    approx = spa.MultivariateSaddlePointApprox(spa.multivariate_norm(loc=mu, cov=cov))
    w = np.array([0.2, 0.4, 0.4])
    sd = np.sqrt(w @ cov @ w)
    # Points on both sides of the mean w @ mu = 0.5, and inside the window around t = 0
    x = np.array([-2.0, 0.5, 0.5 + 1e-3 * sd, 1.5, 3.0])
    z = (x - w @ mu) / sd
    if tail == "upper":
        ratio = sps.norm.pdf(z) / sps.norm.sf(z)
    else:
        ratio = -sps.norm.pdf(z) / sps.norm.cdf(z)
    exact = mu + np.outer(ratio, cov @ w) / sd
    c = approx.es_contributions(x=x, weights=w, tail=tail, order=order)
    assert np.allclose(c, exact, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("tail", ["upper", "lower"])
def test_euler_identity(order, tail):
    approx = spa.MultivariateSaddlePointApprox(spa.bivariate_gamma(a=[0.7, 1.3, 2.1]))
    w = np.array([1.0, 2.0])
    L = spa.UnivariateSaddlePointApprox(approx.cgf.ldot(w))
    t = np.array([-0.3, -1e-3, 0.0, 0.1, 0.25])
    x = L.cgf.dK(t)
    c = approx.es_contributions(t=t, weights=w, tail=tail, order=order)
    assert c.shape == (5, 2)
    pe = L.partial_expectation(t=t, tail=tail, order=order)
    F = L.cdf(t=t, order=order)
    expected = pe / (1 - F) if tail == "upper" else pe / F
    # The second-order limit at t = 0 uses a difference quotient for the components
    assert np.allclose(c @ w, expected, rtol=1e-6)
    assert np.all((c @ w >= x) if tail == "upper" else (c @ w <= x))


@pytest.mark.parametrize("order", [1, 2])
def test_sum_is_expected_shortfall(order):
    approx = spa.MultivariateSaddlePointApprox(spa.bivariate_gamma(a=[0.7, 1.3, 2.1]))
    w = np.array([1.0, 2.0])
    L = spa.UnivariateSaddlePointApprox(approx.cgf.ldot(w))
    q = np.array([0.9, 0.99, 0.999])
    t = L._ppf_t(q, order=order)
    c = approx.es_contributions(t=t, weights=w, order=order)
    # The expected shortfall divides by 1 - q, the contributions by the tail probability
    # at the quantile, which the quantile solver matches to its tolerance
    es = L.expected_shortfall(q, order=order, backend="Martin")
    assert np.allclose(c @ w, es, rtol=1e-6)


@pytest.mark.parametrize("order", [1, 2])
def test_gammas_common_scale_proportional(order):
    # E[X_i | L] = a_i L / sum(a), so the contributions are proportional to the shapes
    a = np.array([0.5, 2.0, 3.5])
    approx = spa.MultivariateSaddlePointApprox(
        MCGF.from_univariate(*[spa.gamma(ai, 2.0) for ai in a])
    )
    c = approx.es_contributions(x=np.array([1.0, 12.0, 25.0]), order=order)
    assert np.allclose(c / c.sum(axis=1, keepdims=True), a / a.sum(), rtol=1e-10)


def test_independent_component():
    # With weight 0, X_2 is independent of L = X_1: its contribution is its mean, and that
    # of X_1 is the expected shortfall E[X_1 | X_1 >= x] of the gamma
    approx = gamma_plus_normal()
    x = np.array([4.0, 8.0])
    c = approx.es_contributions(x=x, weights=[1.0, 0.0], order=2)
    assert np.allclose(c[:, 1], 0.0, atol=1e-12)
    G = sps.gamma(3.0)
    exact = [quad(lambda y: y * G.pdf(y), v, np.inf)[0] / G.sf(v) for v in x]
    assert np.allclose(c[:, 0], exact, rtol=1e-3)


@pytest.mark.parametrize("tail", ["upper", "lower"])
def test_gamma_plus_normal(tail):
    approx = gamma_plus_normal()
    # Relative errors: order 1 up to 1.8% (upper) and 10% (lower, x = -1, deep in the left
    # tail of the gamma); order 2 up to 3e-4 and 1%
    if tail == "upper":
        x, bound1, bound2 = np.array([1.0, 2.0, 5.0, 8.0, 12.0]), 0.025, 5e-4
    else:
        x, bound1, bound2 = np.array([-1.0, 1.0, 2.0]), 0.12, 0.012
    exact = np.array([gamma_plus_normal_exact(v, tail=tail) for v in x])
    err = {
        o: np.abs(approx.es_contributions(x=x, tail=tail, order=o)[:, 0] / exact - 1)
        for o in (1, 2)
    }
    assert np.max(err[1]) < bound1
    assert np.max(err[2]) < bound2
    assert np.all(err[2] < err[1])


@pytest.mark.parametrize("order", [1, 2])
def test_smooth_around_zero(order):
    # The formulas cancel close to t = 0 and are interpolated there
    approx = gamma_plus_normal()
    t = np.linspace(-0.05, 0.05, 21)
    c = approx.es_contributions(t=t, order=order)[:, 0]
    assert np.all(np.isfinite(c))
    fit = np.polyval(np.polyfit(t, c, 4), t)
    assert np.max(np.abs(fit - c)) < 1e-6


def test_shapes_and_pandas():
    approx = gamma_plus_normal()
    assert approx.es_contributions(x=4.0).shape == (2,)
    assert approx.es_contributions(x=[3.0, 4.0, 6.0], order=2).shape == (3, 2)
    y = approx.es_contributions(x=pd.Series([3.0, 6.0], index=["a", "b"]), order=2)
    assert isinstance(y, pd.DataFrame)
    assert list(y.index) == ["a", "b"]
    single = approx.es_contributions(t=0.1, order=2)
    assert np.allclose(single, approx.es_contributions(t=[0.1], order=2)[0])


def test_invalid_arguments():
    approx = gamma_plus_normal()
    with pytest.raises(ValueError):
        approx.es_contributions(x=4.0, tail="middle")
    with pytest.raises(ValueError):
        approx.es_contributions(x=4.0, weights=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        approx.es_contributions(x=4.0, order=3)
