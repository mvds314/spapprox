import time
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.integrate import quad

import spapprox as spa


def _t_cumulants(n):
    """Cumulants of the sample correlation of n independent normal pairs, rho = 0."""
    return 0, 1 / (n - 1), 0, 3 / (n**2 - 1) - 3 / (n - 1) ** 2


def _r_cdf(r, n):
    return stats.t(n - 2).cdf(r * np.sqrt((n - 2) / (1 - r**2)))


def test_exported():
    assert "truncated_cgf" in spa.__all__


def test_normal_is_exact():
    cgf = spa.truncated_cgf(1, 4)
    x = np.linspace(-6, 8, 15)
    approx = spa.UnivariateSaddlePointApprox(cgf)
    np.testing.assert_allclose(approx.cdf(x=x), stats.norm(1, 2).cdf(x), atol=1e-10)
    np.testing.assert_allclose(approx.pdf(x=x), stats.norm(1, 2).pdf(x), rtol=1e-4)


# Convex, non-convex by negative kurtosis, by skewness, and by skewness only
SHAPES = [(0.8, 1.2), (0.0, -0.5), (-1.5, 0.6), (0.7, 0.0)]


@pytest.mark.filterwarnings("ignore:The truncated cgf is not convex")
@pytest.mark.parametrize("r3, r4", SHAPES)
@pytest.mark.parametrize("damping", ["auto", None])
def test_cumulants_and_derivatives(r3, r4, damping):
    sd = 2.0
    k = (1.5, sd**2, r3 * sd**3, r4 * sd**4)
    cgf = spa.truncated_cgf(*k, damping=damping)
    np.testing.assert_allclose([cgf.dK0, cgf.d2K0, cgf.d3K0, cgf.d4K0], k, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        [f(0.0) for f in (cgf.K, cgf.dK, cgf.d2K, cgf.d3K, cgf.d4K)], (0, *k), atol=1e-12
    )
    t, h = np.linspace(-0.2, 0.2, 9), 1e-5
    for f, df in zip((cgf.K, cgf.dK, cgf.d2K, cgf.d3K), (cgf.dK, cgf.d2K, cgf.d3K, cgf.d4K)):
        np.testing.assert_allclose((f(t + h) - f(t - h)) / (2 * h), df(t), rtol=1e-6, atol=1e-6)


@pytest.mark.filterwarnings("ignore:The truncated cgf is not convex")
def test_auto_damping_is_convex():
    t = np.linspace(-200, 200, 200001)
    for r3 in (-5, -2, -0.5, 0, 0.1, 1, 3):
        for r4 in (-5, -1, -0.01, 0, 0.01, 1, 5, 20):
            cgf = spa.truncated_cgf(0, 1, r3, r4)
            assert np.min(cgf.d2K(t)) > 0.39, (r3, r4)


def test_auto_warns_only_if_damped():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spa.truncated_cgf(0, 1, 0.8, 1.2)
        spa.truncated_cgf(0, 1)
        spa.truncated_cgf(0, 1, 0, -0.5, damping=None)
        spa.truncated_cgf(0, 1, 0, -0.5, damping=1.0)
    with pytest.warns(RuntimeWarning, match="not convex"):
        spa.truncated_cgf(0, 1, 0, -0.5)


@pytest.mark.filterwarnings("ignore:The truncated cgf is not convex")
@pytest.mark.parametrize("r3, r4", SHAPES)
def test_dK_inv(r3, r4):
    cgf = spa.truncated_cgf(1, 4, 8 * r3, 16 * r4)
    x = np.linspace(-40, 40, 41)
    np.testing.assert_allclose(cgf.dK(cgf.dK_inv(x)), x, rtol=1e-10, atol=1e-10)
    assert np.isscalar(cgf.dK_inv(2.0))


def test_restricted_domain():
    """Without damping the saddle point only exists where K is convex; NaN, fast, elsewhere."""
    cgf = spa.truncated_cgf(0, 1, 0, -0.5, damping=None)
    t = cgf.dK_inv(np.array([-3.0, -1.0, 0.0, 1.0, 3.0]))
    assert np.isnan(t[[0, -1]]).all()
    np.testing.assert_allclose(cgf.dK(t[1:-1]), [-1, 0, 1], atol=1e-10)
    start = time.perf_counter()
    assert np.isnan(spa.UnivariateSaddlePointApprox(cgf).cdf(x=3.0))
    assert time.perf_counter() - start < 1
    # One-sided: K'' = 1 + t / 2 > 0 for t > -2
    cgf = spa.truncated_cgf(0, 1, 0.5, 0, damping=None)
    assert np.isnan(cgf.dK(-2.1)) and np.isfinite(cgf.dK(50.0))


@pytest.mark.parametrize(
    "args, kwargs",
    [
        ((0, 0), {}),
        ((0, -1), {}),
        ((0, np.nan), {}),
        ((np.inf, 1), {}),
        ((0, 1, 0, -0.5), {"damping": 0}),
        ((0, 1), {"damping": -1}),
        ((0, 1), {"damping": "wrong"}),
    ],
)
def test_invalid(args, kwargs):
    with pytest.raises(ValueError):
        spa.truncated_cgf(*args, **kwargs)


def test_gamma():
    """Against the exact gamma, better than the normal approximation."""
    a = 10
    dist = stats.gamma(a)
    approx = spa.UnivariateSaddlePointApprox(spa.truncated_cgf(a, a, 2 * a, 6 * a))
    x = dist.ppf([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    err = np.abs(approx.cdf(x=x) - dist.cdf(x))
    assert err.max() < 0.02
    assert err.max() < 0.5 * np.abs(stats.norm(a, np.sqrt(a)).cdf(x) - dist.cdf(x)).max()


@pytest.mark.filterwarnings("ignore:The truncated cgf is not convex")
def test_correlation_uncorrelated():
    """rho = 0 has negative kurtosis, so the cgf is damped."""
    n = 20
    k = _t_cumulants(n)
    # The cumulants themselves, against the exact density
    f = stats.beta(n / 2 - 1, n / 2 - 1, loc=-1, scale=2).pdf
    m2, m4 = (quad(lambda r, p=p: r**p * f(r), -1, 1)[0] for p in (2, 4))
    np.testing.assert_allclose([k[1], k[3]], [m2, m4 - 3 * m2**2], rtol=1e-8)
    approx = spa.UnivariateSaddlePointApprox(spa.truncated_cgf(*k))
    r = np.linspace(-0.6, 0.6, 13)
    np.testing.assert_allclose(approx.cdf(x=r), _r_cdf(r, n), atol=0.003)


def test_wang_table2():
    """Wang (1992), Table 2: the mean of five Beta(2, 5) variables."""
    n = 5
    m, v, s, k = (float(c) for c in stats.beta(2, 5).stats("mvsk"))
    cumulants = (m, v / n, s * v**1.5 / n**2, k * v**2 / n**3)
    x = np.array([0.07, 0.09, 0.12, 0.16, 0.17, 0.20, 0.30, 0.40, 0.55, 0.58])
    modified = [0.0002, 0.0007, 0.0039, 0.0275, 0.0411, 0.1103, 0.5946, 0.9378, 0.9996, 0.9999]
    plain = [np.nan] * 4 + [0.0534, 0.1155, 0.5947, 0.9382, 0.9996, 0.9999]
    simulated = [0.0001, 0.0006, 0.0039, 0.0291, 0.0430, 0.1118, 0.5945, 0.9375, 0.9996, 0.9999]
    for damping, expected in ((0.5 / np.sqrt(n), modified), (None, plain)):
        approx = spa.UnivariateSaddlePointApprox(spa.truncated_cgf(*cumulants, damping=damping))
        np.testing.assert_allclose(approx.cdf(x=x), expected, atol=6e-5)
    with pytest.warns(RuntimeWarning, match="not convex"):
        approx = spa.UnivariateSaddlePointApprox(spa.truncated_cgf(*cumulants))
    np.testing.assert_allclose(approx.cdf(x=x), simulated, atol=2e-3)


def test_ppf_and_pandas():
    approx = spa.UnivariateSaddlePointApprox(spa.truncated_cgf(1, 4, 6, 18))
    q = np.array([0.05, 0.5, 0.95])
    np.testing.assert_allclose(approx.cdf(x=approx.ppf(q)), q, atol=1e-3)
    x = pd.Series([0.0, 1.5, 4.0], index=list("abc"))
    out = approx.cdf(x=x)
    assert isinstance(out, pd.Series) and list(out.index) == list("abc")


def test_algebra():
    """Sums of independent statistics add the cumulants."""
    cgf = 2 * spa.truncated_cgf(1, 4, 6, 18) + spa.gamma(2)
    np.testing.assert_allclose([cgf.dK0, cgf.d2K0, cgf.d3K0], [4, 18, 52], rtol=1e-10)
