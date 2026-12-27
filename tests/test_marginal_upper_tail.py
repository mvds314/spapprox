"""
The upper tail of the marginal cdfs, ``tail="upper"``: computed directly, it keeps its relative
accuracy where one minus the cdf is lost to rounding.
"""

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps

import spapprox as spa

DATA = np.array([-8.27, -7.47, -4.87, -2.87, -1.27, -0.67, -0.57, 3.93, 6.13, 15.93])
SLEEP = np.array([1.2, 2.4, 1.3, 1.3, 0.0, 1.0, 1.8, 0.8, 4.6, 1.4])


def t_approx(k, nu=0.0):
    X = spa.MultivariateCumulantGeneratingFunction.from_univariate(spa.norm(loc=nu), spa.chi2(k))
    return spa.MarginalSaddlePointApprox(
        X,
        g=lambda y: np.array([y[0] * y[1], k * y[1] ** 2]),
        g_inv=lambda x: np.array([x[0] / np.sqrt(x[1] / k), np.sqrt(x[1] / k)]),
    )


@pytest.mark.parametrize("k, nu", [(40, 0.0), (20, 1.0)])
def test_marginal_laplace_far_tail(k, nu):
    dist = sps.nct(k, nu) if nu else sps.t(k)
    x = sps.t(k).isf([1e-3, 1e-8, 1e-20, 1e-40])
    approx = t_approx(k, nu)
    np.testing.assert_allclose(approx.cdf(x, tail="upper"), dist.sf(x), rtol=2e-2)
    assert np.all(1 - approx.cdf(x[2:]) == 0)


@pytest.mark.parametrize(
    "p", [*(pytest.param(p, marks=pytest.mark.slow) for p in (0.2, 1e-14)), 1e-40]
)
def test_marginal_integrate_far_tail(p):
    x = sps.t(40).isf(p)
    S = t_approx(40).cdf(x, backend="integrate", tail="upper")
    np.testing.assert_allclose(S, p, rtol=1e-7)


@pytest.mark.slow
def test_marginal_integrate_power_tail():
    x = sps.t(5).isf([1e-3, 1e-14, 1e-40])
    S = t_approx(5).cdf(x, backend="integrate", tail="upper")
    np.testing.assert_allclose(S, [1e-3, 1e-14, 1e-40], rtol=1e-7)


def test_marginal_complement():
    """Both tails add up to one, also in the interpolated window around alpha."""
    approx = t_approx(20, 1.0)
    y = pd.Series([-2.0, approx.alpha - 1e-4, approx.alpha, approx.alpha + 1e-4, 3.0], name="y")
    upper = approx.cdf(y, tail="upper")
    assert isinstance(upper, pd.Series)
    np.testing.assert_allclose(upper + approx.cdf(y), 1.0, rtol=1e-12)
    assert isinstance(approx.cdf(1.0, tail="upper"), float)


def test_marginal_path_keeps_its_branch():
    """A large jump must not end in the mirror image of the solution, y_2 < 0."""
    approx = t_approx(5)
    y = 1e3 * np.array([10.0, 12.0])
    approx.pdf(y)
    z = approx._path(100 * y)
    assert np.all(z[:, 2] > 0)
    f = approx.pdf(100 * y, backend="integrate")
    np.testing.assert_allclose(f[0] / f[1], 1.2**6, rtol=1e-6)


def test_studentized_far_tail():
    """The integrated densities agree with Temme's formula, which needs no grid."""
    approx = spa.StudentizedMeanSaddlePointApprox(
        np.random.default_rng(0).standard_exponential(60)
    )
    z = np.array([0.2, 0.5, 0.8, 1.2, 1.8])
    temme = approx.cdf(z, tail="upper")
    assert temme[-1] < 1e-30
    np.testing.assert_allclose(approx.cdf(z, backend="laplace", tail="upper"), temme, rtol=0.05)
    np.testing.assert_allclose(approx.cdf(z, backend="integrate", tail="upper"), temme, rtol=0.1)


@pytest.mark.parametrize("backend", ["temme", "laplace", "integrate"])
def test_studentized_complement(backend):
    approx = spa.StudentizedMeanSaddlePointApprox(DATA)
    z = np.array([-1.0, -0.01, 0.0, 0.001, 0.3, 1.0, 2.0, 2.9])
    upper = approx.cdf(z, backend=backend, tail="upper")
    np.testing.assert_allclose(upper + approx.cdf(z, backend=backend), 1.0, atol=1e-5)
    assert np.all(np.diff(upper) < 0)


@pytest.mark.parametrize("backend", ["laplace", "integrate"])
def test_studentized_end_of_support(backend):
    """A studentized mean of n draws is at most sqrt(n - 1)."""
    approx = spa.StudentizedMeanSaddlePointApprox(DATA)
    upper = approx.cdf([2.95, 2.99, 3.0, 5.0], backend=backend, tail="upper")
    assert upper[0] > upper[1] > 0
    np.testing.assert_array_equal(upper[2:], 0.0)


def test_mixture_parts_complement():
    approx = spa.StudentizedMeanSaddlePointApprox(SLEEP, outlier=8)
    z = np.array([-1.0, 0.0, 0.5, 1.5])
    upper = approx.cdf(z, tail="upper")
    np.testing.assert_allclose(upper + approx.cdf(z), 1.0, atol=1e-5)


def test_grid_backend():
    approx = spa.StudentizedMeanSaddlePointApprox(DATA).approx
    ax = np.linspace(-3, 3, 7)
    upper = approx.marginal_cdf(0, ax, tail="upper")
    np.testing.assert_allclose(upper + approx.marginal_cdf(0, ax), 1.0, rtol=1e-12)
    assert upper[0] == 1 and upper[-1] == 0


def test_invalid_tail():
    studentized = spa.StudentizedMeanSaddlePointApprox(DATA)
    for cdf in (
        t_approx(5).cdf,
        studentized.cdf,
        lambda z, tail: studentized.approx.marginal_cdf(0, z, tail=tail),
    ):
        with pytest.raises(ValueError, match="tail"):
            cdf(1.0, tail="both")
