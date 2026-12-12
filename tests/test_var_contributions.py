"""
Tests for MultivariateSaddlePointApprox.var_contributions, E[X_i | w^T X = x].
"""

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps
from scipy.integrate import quad

import spapprox as spa
from spapprox import MultivariateCumulantGeneratingFunction as MCGF


@pytest.mark.parametrize("order", [1, 2])
def test_euler_identity(order):
    approx = spa.MultivariateSaddlePointApprox(spa.bivariate_gamma(a=[0.7, 1.3, 2.1]))
    w = np.array([1.0, 2.0])
    t = np.array([-0.3, 0.0, 0.1, 0.25])
    c = approx.var_contributions(t=t, weights=w, order=order)
    assert c.shape == (4, 2)
    assert np.allclose(c @ w, approx.cgf.ldot(w).dK(t), rtol=1e-10)


@pytest.mark.parametrize("order", [1, 2])
def test_normal_exact(order):
    mu = np.array([0.5, -1.0, 2.0])
    cov = np.array([[1.0, 0.3, -0.2], [0.3, 2.0, 0.5], [-0.2, 0.5, 1.5]])
    approx = spa.MultivariateSaddlePointApprox(spa.multivariate_norm(loc=mu, cov=cov))
    w = np.array([0.2, 0.4, 0.4])
    x = np.array([-2.0, 0.5, 3.0])
    exact = mu + np.outer(x - w @ mu, cov @ w) / (w @ cov @ w)
    assert np.allclose(approx.var_contributions(x=x, weights=w, order=order), exact)


@pytest.mark.parametrize("order", [1, 2])
def test_gammas_common_scale_exact(order):
    # E[X_i | sum X = x] = a_i x / sum(a) for independent gammas with a common scale; the
    # first-order term is exact, so the second-order correction vanishes
    a = np.array([0.5, 2.0, 3.5])
    cgf = MCGF.from_univariate(*[spa.gamma(ai, 2.0) for ai in a])
    approx = spa.MultivariateSaddlePointApprox(cgf)
    x = np.array([1.0, 8.0, 25.0])
    exact = np.outer(x, a / a.sum())
    assert np.allclose(approx.var_contributions(x=x, order=order), exact, rtol=1e-8)


def test_gamma_plus_normal():
    G, N = sps.gamma(2), sps.norm(0, 0.5)
    cgf = MCGF.from_univariate(spa.gamma(2), spa.norm(0, 0.5))
    approx = spa.MultivariateSaddlePointApprox(cgf)
    x = np.array([0.3, 1.0, 2.0, 4.0, 7.0, 10.0])
    exact = np.array(
        [
            quad(lambda y, x=x: y * G.pdf(y) * N.pdf(x - y), 0, np.inf)[0]
            / quad(lambda y, x=x: G.pdf(y) * N.pdf(x - y), 0, np.inf)[0]
            for x in x
        ]
    )
    err = {
        o: np.abs(approx.var_contributions(x=x, order=o)[:, 0] / exact - 1) for o in (1, 2)
    }
    assert np.all(err[2] < err[1] / 5)
    assert np.max(err[2]) < 1e-2


def _bernoulli_loss_pmf(p, e):
    f = np.zeros(e.sum() + 1)
    f[0] = 1
    for pi, ei in zip(p, e):
        g = f * (1 - pi)
        g[ei:] += f[: len(f) - ei] * pi
        f = g
    return f


def test_bernoulli_portfolio():
    # Twenty names with unit exposure; exact contributions by convolution,
    # E[X_i | L = x] = p_i P(L_{-i} = x - 1) / P(L = x)
    p = np.random.default_rng(3).uniform(0.005, 0.05, 20)
    e = np.ones(20, dtype=int)
    approx = spa.MultivariateSaddlePointApprox(
        MCGF.from_univariate(*[spa.bernoulli(pi) for pi in p])
    )
    fL = _bernoulli_loss_pmf(p, e)
    for x in (2, 4, 6):
        exact = np.array(
            [p[i] * _bernoulli_loss_pmf(np.delete(p, i), np.delete(e, i))[x - 1] / fL[x]
             for i in range(len(p))]
        )
        err = {
            o: np.max(np.abs(approx.var_contributions(x=x, order=o) / exact - 1)) for o in (1, 2)
        }
        assert err[1] > 0.03
        assert err[2] < 3e-3


def test_shapes_and_pandas():
    approx = spa.MultivariateSaddlePointApprox(spa.bivariate_gamma(a=[0.7, 1.3, 2.1]))
    assert approx.var_contributions(x=4.0).shape == (2,)
    assert approx.var_contributions(x=[3.0, 4.0, 6.0], order=2).shape == (3, 2)
    y = approx.var_contributions(x=pd.Series([3.0, 6.0], index=["a", "b"]), order=2)
    assert isinstance(y, pd.DataFrame)
    assert list(y.index) == ["a", "b"]
    single = approx.var_contributions(t=0.1, order=2)
    assert np.allclose(approx.var_contributions(t=[0.1], order=2)[0], single)


def test_refused_options():
    approx = spa.MultivariateSaddlePointApprox(spa.bivariate_gamma(a=[0.7, 1.3, 2.1]))
    with pytest.raises(ValueError):
        approx.var_contributions(x=4.0, order=3)
    with pytest.raises(ValueError):
        approx.var_contributions(x=4.0, weights=[1.0, 2.0, 3.0])
