"""
Tests for ``MarginalSaddlePointApprox``, the marginal approximation of Daniels and Young (1991),
on Broda and Paolella's (2011) Examples 2 and 3: Student's t, the singly and the doubly
noncentral t.
"""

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
