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
from scipy.integrate import quad, simpson

import spapprox as spa
from spapprox.spa.ratio import _adaptive_gauss, _outward_masses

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


@pytest.mark.parametrize("mean, sd", [(200.0, 0.1), (0.0, 1e-4), (0.0, 1e4)])
def test_cdf_window_scales_with_spread(mean, sd):
    """The cdf is interpolated only close to the mean compared with the standard deviation."""
    approx = spa.MarginalSaddlePointApprox(
        spa.multivariate_norm([mean, 0.0], cov=np.diag([sd**2, 1.0])),
        g=lambda y: np.array(y),
        g_inv=lambda x: np.array(x),
    )
    z = np.array([-1.55, -0.5, -2e-3, -5e-4, 0.0, 5e-4, 2e-3, 0.5, 1.55])
    np.testing.assert_allclose(approx.cdf(mean + sd * z), sps.norm.cdf(z), atol=1e-6)
    np.testing.assert_allclose(approx.cdf(mean + sd * z, tail="upper"), sps.norm.sf(z), atol=1e-6)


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


def test_adaptive_gauss_regime_change():
    """
    Where Laplace and the numerical integral take turns, the density jumps or diverges as an
    inverse square root. Halving the interval around that point took hundreds of evaluations.
    """
    cuts, calls = (0.3, 0.7), []

    def regime(x):
        return (x > cuts[0]) & (x < cuts[1])

    def f(x):
        calls.append(x.size)
        with np.errstate(invalid="ignore"):
            return np.where(regime(x), 5 + x, np.exp(x) / np.sqrt(np.abs(x - cuts[0])))

    exact = quad(lambda v: 2 * np.exp(0.3 - v**2), 0, np.sqrt(0.3))[0]
    exact += quad(lambda v: 2 * np.exp(0.3 + v**2), np.sqrt(0.4), np.sqrt(0.7))[0]
    exact += 5 * 0.4 + (0.7**2 - 0.3**2) / 2
    # The cuts are located up to 1e-11, of which the square root matters
    assert _adaptive_gauss(f, 0.0, 1.0, regime=regime) == pytest.approx(exact, abs=1e-6)
    assert len(calls) < 15


def test_outward_masses_finite_end():
    """A density that vanishes at the end of its support is not evaluated close to that end."""
    seen = []

    def f(x):
        seen.append(np.min(x))
        return sps.gamma(10).pdf(x)

    edges, masses = _outward_masses(f, 10.0, 3.0, (0, np.inf))
    assert edges[0] == 0 and masses.sum() == pytest.approx(1, abs=1e-8)
    assert min(seen) > 0.1
    # Not where it does not vanish
    assert _outward_masses(sps.expon.pdf, 1.0, 1.0, (0, np.inf))[1].sum() == pytest.approx(1)


def test_solver_close_to_zero():
    """
    Rounding errors keep the residual from decreasing at the solution. The solver rejected it, and
    the continuation went on with ever smaller steps, without end.
    """
    s = 0.0145
    approx = standard_deviation(2.0, p=0.4)
    t1, t2, y2 = approx._path(np.array([s]))[0]
    x = approx.g(np.array([s, y2]))
    sd = np.sqrt(np.diag(approx.cgf.d2K(np.array([t1, t2]))))
    np.testing.assert_allclose((approx.cgf.dK(np.array([t1, t2])) - x) / sd, 0, atol=1e-5)
    assert s * y2 == pytest.approx(2, rel=1e-3)  # the mean, at a peak of the mixture


def test_path_gives_up(monkeypatch):
    """Steps that keep shrinking, each of which succeeds in the end, are bounded in number."""
    approx, calls = t_approx(5), []

    def solve(y1, z0):
        calls.append(y1)
        return np.array([0.0, 0.0, 1.0]) if y1 < 1 else None

    monkeypatch.setattr(approx, "_solve", solve)
    z = approx._path(np.array([0.5, 1.5, 2.0]))
    assert np.isfinite(z[0]).all() and np.isnan(z[1:]).all()
    assert len(calls) < 1000


@pytest.mark.slow
@pytest.mark.parametrize("backend,constant", [("laplace", 1.0497966), ("integrate", 1.0648295)])
def test_normalize_unequal_mixture(backend, constant):
    """
    Took minutes, or did not return: the Laplace density jumps from 0.0995 to 0.122 at 1.2955,
    where the integral takes over, and the solver got stuck at 0.0147.
    """
    approx = standard_deviation(2.0, p=0.4)
    f = approx.pdf(1.5, normalize_pdf=True, backend=backend)
    assert approx.pdf(1.5, backend=backend) / f == pytest.approx(constant, rel=1e-6)
    # Simpson's rule on either side of the jump
    cut = 1.2954656
    total = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for a, b in ((0.2, cut), (cut, 5.0)) if backend == "laplace" else ((0.2, 5.0),):
            s = np.linspace(a + 1e-6, b - 1e-6, 161)
            total += simpson(approx.pdf(s, backend=backend), x=s)
    assert total == pytest.approx(constant, rel=2e-5)
