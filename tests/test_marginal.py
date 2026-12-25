"""
Tests for ``MarginalSaddlePointApprox``, the marginal approximation of Daniels and Young (1991),
on Broda and Paolella's (2011) Examples 2 and 3: Student's t, the singly and the doubly
noncentral t.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps
from scipy.integrate import quad

import spapprox as spa

MCGF = spa.MultivariateCumulantGeneratingFunction


def t_approx(k, nu=0.0, lam=0.0, analytic=False):
    """T = X_1 / sqrt(X_2 / k), X_1 ~ N(nu, 1), X_2 ~ chi2(k, lam): g(y) = (y_1 y_2, k y_2^2)."""
    x2 = spa.chi2(k) if lam == 0 else spa.noncentral_chi2(k, lam)
    X = MCGF.from_univariate(spa.norm(loc=nu), x2)
    extra = {}
    if analytic:
        extra = {
            "dg": lambda y: np.array([[y[1], y[0]], [0.0, 2 * k * y[1]]]),
            "d2g": lambda y: np.array([0.0, 2 * k]),
        }
    return spa.MarginalSaddlePointApprox(
        X,
        g=lambda y: np.array([y[0] * y[1], k * y[1] ** 2]),
        g_inv=lambda x: np.array([x[0] / np.sqrt(x[1] / k), np.sqrt(x[1] / k)]),
        **extra,
    )


def doubly_noncentral_t(y, k, nu, lam):
    """Exact pdf and cdf of t''(k, nu, lam), integrating over the denominator."""
    x2 = sps.ncx2(k, lam)
    F = quad(lambda s: sps.norm.cdf(y * np.sqrt(s / k) - nu) * x2.pdf(s), 0, np.inf)[0]
    f = quad(
        lambda s: np.sqrt(s / k) * sps.norm.pdf(y * np.sqrt(s / k) - nu) * x2.pdf(s), 0, np.inf
    )
    return f[0], F


def test_student_t_exact_after_normalizing():
    """Example 2: f(y) = (n / (y^2 + n))^((n+1)/2) / sqrt(2 pi), (32.31)."""
    k = 5
    approx = t_approx(k)
    y = np.array([-6.0, -1.0, 0.0, 0.5, 2.0, 8.0])
    f = approx.pdf(y)
    np.testing.assert_allclose(
        f, (k / (y**2 + k)) ** ((k + 1) / 2) / np.sqrt(2 * np.pi), rtol=1e-8
    )
    np.testing.assert_allclose(approx.pdf(y, normalize_pdf=True), sps.t(k).pdf(y), rtol=1e-6)
    np.testing.assert_allclose(approx.cdf(y), sps.t(k).cdf(y), atol=5e-4)


def test_analytic_derivatives_match_numerical():
    y = np.array([-2.0, 0.3, 3.0])
    a, b = t_approx(6, 1.0, 2.0), t_approx(6, 1.0, 2.0, analytic=True)
    np.testing.assert_allclose(a.pdf(y), b.pdf(y), rtol=1e-6)
    np.testing.assert_allclose(a.cdf(y), b.cdf(y), rtol=1e-6)


@pytest.mark.slow
def test_noncentral_t():
    """Example 3, singly noncentral: renormalized density within 0.5%, cdf within 1e-3."""
    k, nu = 5, 1.0
    approx = t_approx(k, nu)
    y = np.array([-3.0, -0.5, 0.5, 1.0, 2.0, 5.0, 10.0])
    ref = sps.nct(k, nu)
    np.testing.assert_allclose(approx.pdf(y, normalize_pdf=True), ref.pdf(y), rtol=5e-3)
    np.testing.assert_allclose(approx.cdf(y), ref.cdf(y), atol=1e-3)
    # the removable singularity at alpha = nu / sqrt(1 + lam / k)
    assert approx.alpha == pytest.approx(nu)
    near = approx.alpha + np.array([-1e-4, 0.0, 1e-4])
    np.testing.assert_allclose(approx.cdf(near), ref.cdf(near), atol=1e-3)
    np.testing.assert_allclose(
        approx.ppf(np.array([0.05, 0.5, 0.99])), ref.ppf([0.05, 0.5, 0.99]), rtol=5e-3
    )


def test_doubly_noncentral_t_closed_form_saddle_point():
    """(32.36)-(32.37): t_1 = -nu + y_1 y_2, t_2 = -y_1 t_1 / (2 k y_2), y_2 the root of a cubic."""
    k, nu, lam = 6, 1.0, 2.0
    approx = t_approx(k, nu, lam)
    y1 = np.array([-3.0, -0.5, 0.2, 1.5, 4.0])
    z = approx._path(y1)
    a3 = (k + y1**2) ** 2
    a2 = -2 * nu * y1 * (k + y1**2)
    a1 = nu**2 * y1**2 - k * (k + y1**2) - k * lam
    a0 = k * nu * y1
    c2, c1, c0 = a2 / a3, a1 / a3, a0 / a3
    q = c1 / 3 - c2**2 / 9
    r = (c1 * c2 - 3 * c0) / 6 - c2**3 / 27
    y2 = np.sqrt(-4 * q) * np.cos(np.arccos(r / np.sqrt(-(q**3))) / 3) - c2 / 3
    t1 = -nu + y1 * y2
    np.testing.assert_allclose(z[:, 2], y2, rtol=1e-9)
    np.testing.assert_allclose(z[:, 0], t1, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(z[:, 1], -y1 * t1 / (2 * k * y2), rtol=1e-9, atol=1e-12)
    assert approx.alpha == pytest.approx(nu / np.sqrt(1 + lam / k))


@pytest.mark.slow
def test_doubly_noncentral_t():
    k, nu, lam = 6, 1.0, 2.0
    approx = t_approx(k, nu, lam)
    y = np.array([-2.0, 0.5, 1.5, 4.0])
    ref = np.array([doubly_noncentral_t(v, k, nu, lam) for v in y])
    np.testing.assert_allclose(approx.pdf(y, normalize_pdf=True), ref[:, 0], rtol=5e-3)
    np.testing.assert_allclose(approx.cdf(y), ref[:, 1], atol=5e-4)


def test_shapes_and_errors():
    approx = t_approx(5, 1.0)
    assert isinstance(approx.cdf(1.0), float) and isinstance(approx.pdf(1.0), float)
    s = pd.Series([0.0, 2.0], index=["a", "b"])
    out = approx.cdf(s)
    assert isinstance(out, pd.Series) and list(out.index) == ["a", "b"]
    with pytest.raises(TypeError):
        spa.MarginalSaddlePointApprox(spa.norm(), g=lambda y: y, g_inv=lambda x: x)
    with pytest.raises(ValueError):
        approx.ppf(1.0)


def mixture_mean(c, n=10, p=0.5):
    """
    The cgf of the means of ``X`` and ``X^2`` of a sample of size ``n`` from the mixture of
    ``N(-c, 1)``, with weight ``p``, and ``N(c, 1)``, Daniels and Young (1991), (5.1).
    """
    components = [
        spa.multivariate_quadratic_form(A=[[[0.0]], [[1.0]]], mu=[m], b=[[1.0], [0.0]])
        for m in (-c, c)
    ]
    return spa.multivariate_sample_mean(spa.mixture(components, [p, 1 - p]), n)


def studentized_mean(c):
    """The marginal of ``mean / sd``, integrating out ``sd``."""
    return spa.MarginalSaddlePointApprox(
        mixture_mean(c),
        g=lambda y: np.array([y[0] * y[1], y[1] ** 2 * (1 + y[0] ** 2)]),
        g_inv=lambda x: np.array([x[0] / np.sqrt(x[1] - x[0] ** 2), np.sqrt(x[1] - x[0] ** 2)]),
    )


def standard_deviation(c, p=0.5):
    """The marginal of ``sd``, integrating out ``mean / sd``."""
    return spa.MarginalSaddlePointApprox(
        mixture_mean(c, p=p),
        g=lambda y: np.array([y[0] * y[1], y[0] ** 2 * (1 + y[1] ** 2)]),
        g_inv=lambda x: np.array([np.sqrt(x[1] - x[0] ** 2), x[0] / np.sqrt(x[1] - x[0] ** 2)]),
        support=(0, np.inf),
    )


@pytest.mark.parametrize("k", [1, 5])
def test_integrate_student_t(k):
    """
    The joint density is exact up to the normalizing constant of the chi-square, so its integral
    is the t density times that constant. The denominator must not be integrated over negative
    values, where the joint density has a mirror image.
    """
    y = np.array([-3.0, -0.5, 0.0, 1.0, 20.0])
    constant = spa.UnivariateSaddlePointApprox(spa.chi2(k))._pdf_normalization
    f = t_approx(k).pdf(y, backend="integrate")
    np.testing.assert_allclose(f, constant * sps.t(k).pdf(y), rtol=1e-6)


@pytest.mark.slow
def test_integrate_student_t_cdf():
    approx, ref = t_approx(5), sps.t(5)
    y = np.array([-np.inf, -3.0, 0.0, 1.0, np.inf, np.nan])
    np.testing.assert_allclose(approx.cdf(y, backend="integrate"), ref.cdf(y), atol=1e-8)
    assert approx.ppf(0.9, backend="integrate") == pytest.approx(ref.ppf(0.9), rel=1e-6)


def test_normalize_heavy_tail():
    """The Cauchy: the normalizing integral has a power tail."""
    y = np.array([-3.0, 0.5, 100.0])
    f = t_approx(1).pdf(y, normalize_pdf=True)
    np.testing.assert_allclose(f, sps.t(1).pdf(y), rtol=1e-7)


@pytest.mark.slow
def test_normalize_on_infinite_support():
    """
    Daniels and Young (1991), Table 2 (a), Laplace; took over 10 minutes on the default, infinite
    support, as the solver went far into the tail.
    """
    y = np.array([0.1, 0.3, 0.5, 0.9, 1.5, 1.9])
    f = studentized_mean(2.0).pdf(y, normalize_pdf=True)
    np.testing.assert_allclose(f, [1.1347, 0.7441, 0.3596, 0.0606, 0.0059, 0.0019], atol=6e-4)


def test_two_peaks():
    """
    Where the integrand has two peaks, the equations are solved by the trough between them: the
    Laplace approximation was NaN there, and now falls back on numerical integration.
    """
    approx = standard_deviation(2.0)
    low, high = np.array([0.9, 1.5, 1.7]), np.array([1.9, 2.1])
    with pytest.warns(RuntimeWarning, match="more than one peak"):
        f = approx.pdf(low)
    np.testing.assert_allclose(f, approx.pdf(low, backend="integrate"), rtol=1e-12)
    # Table 2 (b): integrated, there normalized by the integral 1.0604; and Laplace
    np.testing.assert_allclose(f / 1.0604, [0.0079, 0.2289, 0.5584], atol=2e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_allclose(approx.pdf(high), [1.4790, 1.5105], atol=1e-4)


@pytest.mark.slow
def test_two_peaks_normalized():
    """Daniels and Young (1991), Table 2 (b), integrated."""
    approx = standard_deviation(2.0)
    s = np.array([0.7, 1.1, 1.5, 1.7, 2.1, 2.5])
    f = approx.pdf(s, normalize_pdf=True, backend="integrate")
    np.testing.assert_allclose(f, [0.0028, 0.0234, 0.2289, 0.5584, 1.2278, 0.5761], atol=5e-4)
    sf = [0.9997, 0.9958, 0.9587, 0.8829, 0.4995, 0.1062]
    np.testing.assert_allclose(1 - approx.cdf(s, backend="integrate"), sf, atol=6e-4)
    with pytest.warns(RuntimeWarning, match="more than one peak"):
        np.testing.assert_allclose(1 - approx.cdf(1.5), 0.9587, atol=6e-4)


def brute_force(approx, y1, y2):
    """The integral over the grid ``y2``, which is wide enough to hold all peaks."""
    n = y2.size
    with np.errstate(all="ignore"):
        log_f, _ = approx._log_joint(
            np.full(n, y1), y2, np.zeros((n, 2)), np.ones(n), np.full(n, -1e9)
        )
    return np.trapezoid(np.exp(log_f), y2)


def test_unequal_peaks():
    """
    With unequal weights the peaks differ in height, and the Laplace approximation follows the
    higher one. The other was not noticed: 0.0193 at 0.9 instead of 0.0210.
    """
    y2 = np.linspace(-12, 12, 4001)
    approx = standard_deviation(2.0, p=0.4)
    s = np.array([0.7, 0.9, 1.1])
    with pytest.warns(RuntimeWarning, match="more than one peak"):
        f = approx.pdf(s)
    np.testing.assert_allclose(f, [brute_force(approx, v, y2) for v in s], rtol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        approx.pdf(2.0)  # a single peak
        standard_deviation(2.0, p=0.1).pdf(0.7)


@pytest.mark.parametrize("c,s", [(4.0, 0.6), (8.0, 1.05), (8.0, 1.95)])
def test_peaks_beyond_a_gap(c, s):
    """
    The integrand vanishes between the peaks, so the search from the solution outwards misses
    one or both: 7.7e-5 instead of 4.5e-3 for the first, and 2% too low for the last.
    """
    approx = standard_deviation(c, p=0.4)
    exact = brute_force(approx, s, np.linspace(-22, 22, 8001))
    np.testing.assert_allclose(approx.pdf(s, backend="integrate"), exact, rtol=1e-6)


def test_invalid_backend():
    with pytest.raises(ValueError, match="backend"):
        t_approx(5).pdf(0.0, backend="quad")
