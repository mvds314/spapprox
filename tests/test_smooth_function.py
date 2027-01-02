"""
Tests for ``SmoothFunctionSaddlePointApprox``: the distribution of a smooth function of a random
vector, DiCiccio, Martin and Young (1994).
"""

import warnings
from math import comb

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps

import spapprox as spa
from spapprox.spa.smooth import _FoldIntegral, _joint_tail

LSAT = [576, 635, 558, 578, 666, 580, 555, 661, 651, 605, 653, 575, 545, 572, 594]
GPA = [3.39, 3.30, 2.81, 3.03, 3.44, 3.07, 3.00, 3.43, 3.36, 3.13, 3.12, 2.74, 2.76, 2.88, 2.96]

# w, (2), (3) as printed in Table 1, and the exact bootstrap cdf from all 77 558 760 resamples,
# all in %. Formula (3) at 0.70 is 26.8595, printed as 26.860
TABLE1 = np.array(
    [
        [0.25, 0.121, 0.193, 0.1980],
        [0.30, 0.249, 0.367, 0.3762],
        [0.35, 0.500, 0.685, 0.6982],
        [0.40, 0.984, 1.250, 1.2659],
        [0.45, 1.886, 2.235, 2.2472],
        [0.50, 3.509, 3.907, 3.9033],
        [0.55, 6.313, 6.659, 6.6291],
        [0.60, 10.920, 11.014, 10.9453],
        [0.70, 28.309, 26.8595, 26.6872],
        [0.80, 57.728, 53.568, 53.0632],
        [0.85, 74.123, 69.074, 68.0403],
        [0.90, 88.258, 83.585, 82.6370],
        [0.95, 97.509, 95.514, 95.4848],
        [0.99, 99.959, 99.904, 99.8992],
    ]
)


def bootstrap_means(z):
    return spa.multivariate_sample_mean(spa.multivariate_empirical(z), len(z))


def correlation(m):
    return (m[4] - m[0] * m[1]) / np.sqrt((m[2] - m[0] ** 2) * (m[3] - m[1] ** 2))


def correlation_cgf(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return bootstrap_means(np.column_stack([x, y, x**2, y**2, x * y]))


@pytest.fixture(scope="module")
def law():
    return spa.SmoothFunctionSaddlePointApprox(
        correlation_cgf(LSAT, GPA), correlation, support=(-1, 1)
    )


def _gammas(*a):
    return spa.MultivariateCumulantGeneratingFunction.from_univariate(*[spa.gamma(a=i) for i in a])


@pytest.mark.parametrize("backend", ["LR", "BN"])
@pytest.mark.parametrize(
    "a, c", [([3.0], [1.0]), ([2.0, 3.0], [1.0, 0.5]), ([2.0, 1.5, 4.0], [1.0, -0.5, 2.0])]
)
def test_linear_function_is_univariate(a, c, backend):
    """k = 1, 2, 3: Lugannani-Rice and Barndorff-Nielsen for ``<c, X>``."""
    c, cgf = np.array(c), _gammas(*a)
    approx = spa.SmoothFunctionSaddlePointApprox(cgf, lambda x: c @ x)
    ref = spa.UnivariateSaddlePointApprox(cgf.ldot(c))
    sd = np.sqrt(ref.cgf.d2K0)
    w = ref.cgf.dK0 + sd * np.array([-1.3, -0.7, -0.2, 0.3, 1.0, 3.0, 8.0])
    for tail in ("lower", "upper"):
        np.testing.assert_allclose(
            approx.cdf(w, backend=backend, tail=tail),
            ref.cdf(x=w, backend=backend, tail=tail),
            rtol=1e-7,
        )
    np.testing.assert_allclose(approx.pdf(w), ref.pdf(x=w, normalize_pdf=False), rtol=1e-7)


def test_normal_is_exact():
    cov = np.array([[2.0, 0.5, 0.1], [0.5, 1.0, -0.3], [0.1, -0.3, 0.5]])
    c, loc = np.array([1.0, 2.0, -1.0]), np.array([1.0, -1.0, 3.0])
    approx = spa.SmoothFunctionSaddlePointApprox(
        spa.multivariate_norm(loc=loc, cov=cov), lambda x: c @ x
    )
    ref = sps.norm(c @ loc, np.sqrt(c @ cov @ c))
    w = ref.ppf([1e-12, 0.01, 0.499, 0.5, 0.501, 0.9])
    for backend in ("LR", "BN", "signed_root"):
        np.testing.assert_allclose(approx.cdf(w, backend=backend), ref.cdf(w), rtol=1e-7)
        np.testing.assert_allclose(approx.ppf([0.01, 0.5], backend=backend), ref.ppf([0.01, 0.5]))


def test_ratio_of_means():
    """P(Y / X <= w) = P(Y - w X <= 0) for X > 0: fails if a Jacobian is missing."""
    rng = np.random.default_rng(4)
    x = rng.exponential(size=12) + 0.2
    y = 1.5 * x + 0.3 * rng.normal(size=12)
    approx = spa.SmoothFunctionSaddlePointApprox(
        bootstrap_means(np.column_stack([x, y])), lambda m: m[1] / m[0]
    )
    w = [1.35, 1.45, 1.7]
    ref = [
        spa.UnivariateSaddlePointApproxMean(spa.univariate_empirical(y - v * x), 12).cdf(
            x=0.0, backend="LR"
        )
        for v in w
    ]
    np.testing.assert_allclose(approx.cdf(w), ref, rtol=1e-7)
    assert approx.cdf(1.35) == pytest.approx(0.01679445, abs=1e-8)


def test_studentized_mean():
    x = np.array(LSAT) / 100 - 6
    x = x - x.mean()
    cgf = bootstrap_means(np.column_stack([x, x**2]))
    approx = spa.SmoothFunctionSaddlePointApprox(cgf, lambda m: m[0] / np.sqrt(m[1] - m[0] ** 2))
    ref = spa.MarginalSaddlePointApprox(
        cgf,
        g=lambda y: np.array([y[0] * y[1], y[1] ** 2 * (1 + y[0] ** 2)]),
        g_inv=lambda u: np.array([u[0], u[1] - u[0] ** 2]) / np.sqrt(u[1] - u[0] ** 2),
    )
    w = np.array([-0.8, -0.3, 0.5, 0.9])
    np.testing.assert_allclose(approx.cdf(w), ref.cdf(w), rtol=1e-6)
    np.testing.assert_allclose(
        approx.cdf(w), [0.01296482, 0.15163813, 0.96924795, 0.99865194], atol=1e-8
    )


def test_law_school_table1(law):
    w, signed_root, full, exact = TABLE1.T
    np.testing.assert_allclose(100 * law.cdf(w, backend="signed_root"), signed_root, atol=6e-4)
    np.testing.assert_allclose(100 * law.cdf(w), full, atol=6e-4)
    # Against the exact bootstrap distribution
    np.testing.assert_allclose(100 * law.cdf(w), exact, rtol=0.028)
    assert np.max(np.abs(100 * law.cdf(w) - exact)) < 1.04
    np.testing.assert_allclose(
        law.ppf([0.025, 0.05, 0.95, 0.975]), [0.4599, 0.5228, 0.9474, 0.9613], atol=6e-5
    )


def test_regression_slope():
    """k = 4. The reference values are 100,000 resamples, standard error at most 0.0016."""
    rng = np.random.default_rng(12)
    x = rng.normal(size=25)
    y = 0.5 * x + rng.standard_t(6, size=25)
    approx = spa.SmoothFunctionSaddlePointApprox(
        bootstrap_means(np.column_stack([x, y, x * x, x * y])),
        lambda m: (m[3] - m[0] * m[1]) / (m[2] - m[0] ** 2),
    )
    np.testing.assert_allclose(
        approx.cdf([-0.012, 0.192, 0.480, 0.777, 0.977]),
        [0.0050, 0.0500, 0.4996, 0.9499, 0.9950],
        atol=2e-3,
    )


def test_support(law):
    np.testing.assert_array_equal(law.cdf([-2, -1, 1, 2]), [0, 0, 1, 1])
    np.testing.assert_array_equal(law.cdf([-2, -1, 1, 2], tail="upper"), [1, 1, 0, 0])
    np.testing.assert_array_equal(law.pdf([-2, -1, 1, 2]), 0)


@pytest.mark.parametrize(
    "h, scale",
    [
        (np.arctanh, None),
        (lambda r: 200 + 1e-3 * r, None),
        (lambda r: 1e-6 * r, None),
        (lambda r: 1e6 * r - 5, None),
    ],
    ids=["arctanh", "small spread far from 0", "tiny", "huge"],
)
def test_invariance(law, h, scale):
    w = np.array([0.3, 0.6, 0.77, law.center, 0.78, 0.9])
    approx = spa.SmoothFunctionSaddlePointApprox(law.cgf, lambda m: h(correlation(m)))
    for backend in ("LR", "BN", "signed_root"):
        np.testing.assert_allclose(
            approx.cdf(h(w), backend=backend), law.cdf(w, backend=backend), rtol=2e-5
        )


def test_linear_map_of_the_means(law):
    """Centred data and the exact derivatives of g give the same as raw data without."""
    x, y = (np.array(v) - np.mean(v) for v in (LSAT, GPA))

    def dg(m):
        u, v = m[2] - m[0] ** 2, m[3] - m[1] ** 2
        r, s = correlation(m), np.sqrt(u * v)
        return np.array(
            [-m[1] / s + r * m[0] / u, -m[0] / s + r * m[1] / v, -r / 2 / u, -r / 2 / v, 1 / s]
        )

    cgf = correlation_cgf(x, y)
    w = [0.3, 0.6, 0.78, 0.9, 0.99]
    for kwargs in ({}, {"dg": dg}):
        approx = spa.SmoothFunctionSaddlePointApprox(cgf, correlation, **kwargs)
        np.testing.assert_allclose(approx.cdf(w), law.cdf(w), rtol=1e-6)


def test_user_hessian():
    """The product of two gammas, with and without exact derivatives."""
    cgf = _gammas(3.0, 4.0)
    numerical = spa.SmoothFunctionSaddlePointApprox(cgf, lambda x: x[0] * x[1])
    exact = spa.SmoothFunctionSaddlePointApprox(
        cgf,
        lambda x: x[0] * x[1],
        dg=lambda x: np.array([x[1], x[0]]),
        d2g=lambda x: np.array([[0.0, 1.0], [1.0, 0.0]]),
    )
    w = np.array([1.0, 5.0, 12.0, 12.1, 30.0, 100.0])
    np.testing.assert_allclose(numerical.cdf(w), exact.cdf(w), rtol=1e-7)
    # Against the exact distribution, by integrating over the first factor
    u = np.linspace(0, 60, 600_001)[1:]
    ref = [
        np.sum(sps.gamma(3).pdf(u) * sps.gamma(4).cdf(v / u)) * (u[1] - u[0]) for v in (5.0, 30.0)
    ]
    np.testing.assert_allclose(exact.cdf([5.0, 30.0]), ref, rtol=0.02)


def test_smooth_through_the_center(law):
    sd = law.std
    w = law.center + sd * np.linspace(-0.12, 0.12, 49)
    for backend in ("LR", "BN"):
        F = law.cdf(w, backend=backend)
        assert np.all(np.diff(F) > 0)
        # A jump or kink at the border of the interpolation shows in the second differences
        d2 = np.diff(F, 2)
        assert np.ptp(d2) < 4e-6


def test_density_follows_the_cdf(law):
    """Up to the normalization, 1.10 here."""
    w = np.linspace(0.5, 0.95, 46)
    ratio = (law.pdf(w) / np.gradient(law.cdf(w), w))[1:-1]
    assert np.all((ratio > 1.0) & (ratio < 1.17))


def test_unreachable_is_nan():
    """The mean of two products stays within the range of the data."""
    x = np.array([1.0, 2.0, 3.0, 5.0, 7.0])
    cgf = bootstrap_means(np.column_stack([x, x**2]))
    approx = spa.SmoothFunctionSaddlePointApprox(cgf, lambda m: m[0])
    F = approx.cdf([0.5, 1.5, 6.0, 7.5])
    np.testing.assert_array_equal(np.isnan(F), [True, False, False, True])
    assert approx.cdf(7.5, fillna=-1) == -1
    assert np.isnan(approx.cdf(np.nan))


def test_fold_is_nan():
    """The squared mean far below the centre: no point of the surface g = w exists."""
    cgf = spa.multivariate_norm(loc=[2.0, 1.0], cov=np.eye(2))
    approx = spa.SmoothFunctionSaddlePointApprox(cgf, lambda x: x[0] ** 2 + x[1] ** 2)
    F = approx.cdf([-1.0, 1.0, 5.0])
    np.testing.assert_array_equal(np.isnan(F), [True, False, False])


def _square(loc, **kwargs):
    """The square of a normal variable, with constrained maxima at -sqrt(w) and sqrt(w)."""
    cgf = spa.multivariate_norm(loc=[loc, 0.0], cov=np.eye(2))
    return spa.SmoothFunctionSaddlePointApprox(cgf, lambda x: x[0] ** 2, **kwargs)


@pytest.mark.parametrize("loc", [0.5, -0.3, 4.0])
def test_two_maxima_of_a_square_are_exact(loc):
    """Below the centre the second one is taken off, above it is added."""
    approx, exact = _square(loc), sps.ncx2(1, loc**2)
    w = np.array([0.04, 0.2, loc**2, 0.3, 1.0, 4.0, 9.0, 20.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for backend in ("LR", "BN", "signed_root"):
            np.testing.assert_allclose(approx.cdf(w, backend=backend), exact.cdf(w), rtol=1e-7)
            np.testing.assert_allclose(
                approx.cdf(w, tail="upper", backend=backend), exact.sf(w), rtol=1e-7
            )
        np.testing.assert_allclose(approx.pdf(w), exact.pdf(w), rtol=1e-7)
        q = [0.1, 0.3, 0.5, 0.9, 0.999]
        np.testing.assert_allclose(approx.ppf(q), exact.ppf(q), rtol=1e-7)
    # Without the search, only the root on the side of the mean
    one = sps.norm.cdf(np.sqrt(w) - abs(loc))
    np.testing.assert_allclose(_square(loc, starts=0).cdf(w), one, rtol=1e-7)


def test_two_maxima_that_overlap():
    """A smooth maximum of two normals of correlation 0.6: the regions beyond the two maxima
    share a part. Exact by integration over a grid."""
    loc, cov, k = [0.3, 0.0], [[1.0, 0.6], [0.6, 1.0]], 6.0
    x = np.linspace(-8, 8, 801)
    X, Y = np.meshgrid(x, x)
    f = sps.multivariate_normal(loc, cov).pdf(np.dstack([X, Y])) * (x[1] - x[0]) ** 2
    G = np.logaddexp(k * X, k * Y) / k
    approx = spa.SmoothFunctionSaddlePointApprox(
        spa.multivariate_norm(loc=loc, cov=cov), lambda x: np.logaddexp(k * x[0], k * x[1]) / k
    )
    w = [2.5, 3.0, 3.5]
    exact = [np.sum(f * np.clip((G - v) / 0.04 + 0.5, 0, 1)) for v in w]
    np.testing.assert_allclose(approx.cdf(w, tail="upper"), exact, rtol=0.03)
    h = 1e-3
    slope = [(approx.cdf(v + h) - approx.cdf(v - h)) / (2 * h) for v in w]
    np.testing.assert_allclose(approx.pdf(w), slope, rtol=0.05)


def test_joint_tail():
    # By the angle form of the bivariate normal distribution
    for b1, b2, rho in [(0.0, 0.0, 0.5), (2.0, 2.5, -0.7), (1.0, -0.1, 0.05), (4.0, 3.0, 0.95)]:
        v = np.linspace(0, np.arcsin(rho), 20_001)
        e = np.exp(-(b1**2 + b2**2 - 2 * b1 * b2 * np.sin(v)) / (2 * np.cos(v) ** 2))
        ref = sps.norm.sf(b1) * sps.norm.sf(b2) + np.trapezoid(e, v) / (2 * np.pi)
        assert _joint_tail(b1, b2, rho) == pytest.approx(ref, rel=1e-6)
    assert _joint_tail(1.0, 2.0, 1.0) == pytest.approx(sps.norm.sf(2.0), rel=1e-9)
    assert _joint_tail(1.0, 2.0, -1.0) == pytest.approx(0.0, abs=1e-12)
    assert _joint_tail(-1.0, 0.5, -1.0) == pytest.approx(
        sps.norm.cdf(1.0) - sps.norm.cdf(0.5), rel=1e-6
    )
    assert _joint_tail(np.inf, 1.0, 0.3) == pytest.approx(0.0, abs=1e-300)


def test_no_false_alarm(law):
    """A plain correlation: no other maximum that matters, so the same result and no warning."""
    w = TABLE1[:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        F, f = law.cdf(w), law.pdf(w)
        law.ppf([0.001, 0.05, 0.5, 0.95, 0.999])
        _square(0.5).cdf([-1.0, np.nan, np.inf])  # nothing to warn about
    one = spa.SmoothFunctionSaddlePointApprox(law.cgf, correlation, starts=0)
    np.testing.assert_allclose(F, one.cdf(w), rtol=1e-3)
    np.testing.assert_allclose(f, one.pdf(w), rtol=1e-3)


@pytest.fixture(scope="module")
def lognormal():
    """The correlation of a lognormal sample, with two maxima below -0.14."""
    x, y = np.exp(np.random.default_rng(3).standard_normal((50, 2))).T
    return spa.SmoothFunctionSaddlePointApprox(correlation_cgf(x, y), correlation)


def test_two_maxima_of_a_correlation(lognormal):
    """The reference values are from 1,000,000 resamples, standard error at most 0.0004."""
    w = np.array([-0.30, -0.27, -0.24, -0.21, -0.18])
    sim = np.array([0.00253, 0.00663, 0.01718, 0.04700, 0.12517])
    F = lognormal.cdf(w)
    np.testing.assert_allclose(F, sim, rtol=0.08)
    one = spa.SmoothFunctionSaddlePointApprox(lognormal.cgf, correlation, starts=0)
    assert np.all(one.cdf(w) < 0.7 * sim)
    np.testing.assert_allclose(lognormal.pdf(w[:4]), [0.0875, 0.2155, 0.5879, 1.6470], rtol=0.08)
    np.testing.assert_allclose(lognormal.ppf(F), w, atol=1e-9)
    # The second one is found everywhere, without holes
    assert np.all(np.diff(lognormal.cdf(np.linspace(-0.31, -0.16, 31))) > 0)


def test_through_a_fold(lognormal):
    """One of the two maxima disappears at -0.14. Reference values as above; without the integral
    over the fold the error is up to 0.065, and the cdf jumps."""
    w = np.array([-0.18, -0.15, -0.12, -0.09, -0.06, -0.03, 0.0])
    sim = [0.12517, 0.28003, 0.48458, 0.66306, 0.77145, 0.82808, 0.86522]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        F = lognormal.cdf(w)
        np.testing.assert_allclose(F, sim, atol=0.02)
        np.testing.assert_allclose(lognormal.cdf(w, tail="upper"), 1 - F, rtol=1e-9)
        np.testing.assert_allclose(lognormal.ppf(F[1:3]), w[1:3], atol=1e-8)
        steps = np.diff(lognormal.cdf(np.linspace(-0.2, 0.02, 89)))
    assert np.all(steps > 0)
    assert np.all(steps[1:-1] < 1.2 * np.maximum(steps[:-2], steps[2:]))


def test_folds_of_a_small_sample():
    """The variance of 8 values, against all 8^8 resamples."""
    x = np.array([1.2, 0.3, 2.5, 1.9, 0.8, 3.1, 1.4, 2.2])
    approx = spa.SmoothFunctionSaddlePointApprox(
        bootstrap_means(np.column_stack([x, x**2])), lambda m: m[1] - m[0] ** 2
    )
    w, exact = [0.2, 0.3, 0.4, 0.5, 1.0], [0.0230, 0.0784, 0.1727, 0.3025, 0.8982]
    np.testing.assert_allclose(approx.cdf(w), exact, rtol=0.04)


def test_path_that_ends_goes_on_at_another_maximum():
    """A normal variable plus a bump of another one. The path from the centre follows the bump and
    ends at its top, before 2. Exact by integration over a grid."""

    def g(x):
        return x[0] + 1.2 * np.exp(-2 * ((x[0] - 0.5) ** 2 + (x[1] - 1) ** 2))

    cgf = spa.multivariate_norm(loc=[0, 0], cov=np.eye(2))
    x = np.linspace(-8, 8, 801)
    X, Y = np.meshgrid(x, x)
    f = sps.norm.pdf(X) * sps.norm.pdf(Y) * (x[1] - x[0]) ** 2
    w = [2.0, 2.5, 3.0, 3.5]
    exact = [np.sum(f * np.clip((g((X, Y)) - v) / 0.04 + 0.5, 0, 1)) for v in w]
    approx = spa.SmoothFunctionSaddlePointApprox(cgf, g)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # at the fold
        np.testing.assert_allclose(approx.cdf(w, tail="upper"), exact, rtol=0.03)
        q = approx.ppf(exact[1:], tail="upper")
        assert np.all(approx.pdf(w) > 0)
    np.testing.assert_allclose(q, w[1:], atol=0.02)
    one = spa.SmoothFunctionSaddlePointApprox(cgf, g, starts=0)
    assert np.all(np.isnan(one.cdf(w)))


def test_fold_integral_without_a_fold():
    """For a linear function the integral over any direction gives Lugannani-Rice again, up to the
    error of a saddle point density, and for a normal variable it is exact."""
    c = np.array([1.0, 2.0, -1.0])
    cov = np.array([[2.0, 0.5, 0.1], [0.5, 1.0, -0.3], [0.1, -0.3, 0.5]])
    approx = spa.SmoothFunctionSaddlePointApprox(
        spa.multivariate_norm(loc=[0, 0, 0], cov=cov), lambda x: c @ x
    )
    integral = _FoldIntegral(approx, np.array([0.3, -0.5, 0.8]))
    for w in (-2.0, 0.5, 3.0):
        p = integral(w, [approx._solve(w)], w >= 0)
        assert p == pytest.approx(sps.norm.sf(abs(w)), rel=1e-3)


def test_warning_where_a_maximum_disappears(lognormal):
    """``"signed_root"`` does not use the integral."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q = lognormal.cdf([-0.3, -0.145], backend="signed_root")
    for call in (
        lambda: lognormal.cdf([-0.3, -0.145, 0.0], backend="signed_root"),
        lambda: lognormal.ppf(q, backend="signed_root"),
    ):
        with pytest.warns(RuntimeWarning, match="disappears") as record:
            call()
        assert len(record) == 1 and record[0].filename == __file__


@pytest.mark.slow
def test_second_maximum_of_a_studentized_correlation():
    """k = 14, Section 4 of the paper, on made-up data. Around 16 there are two maxima,
    and the one on the path from the centre disappears."""
    n = 31
    u = np.random.default_rng(31).standard_normal((n, 3))
    a, b = (sps.zscore(u[:, 0] + 0.5 * u[:, i]) for i in (1, 2))
    powers = [(i, j) for i in range(5) for j in range(5 - i) if i + j > 0]
    z = np.column_stack([a**i * b**j for i, j in powers])

    def g(m):
        raw = {(0, 0): 1.0, **dict(zip(powers, m))}
        ma, mb = raw[1, 0], raw[0, 1]

        def central(i, j):
            return sum(
                comb(i, k) * comb(j, h) * (-ma) ** (i - k) * (-mb) ** (j - h) * raw[k, h]
                for k in range(i + 1)
                for h in range(j + 1)
            )

        va, vb = central(2, 0), central(0, 2)
        rho = central(1, 1) / np.sqrt(va * vb)
        # The mean squared influence of arctanh(rho)
        m22 = central(2, 2) / (va * vb)
        v = m22 + rho**2 / 4 * (central(4, 0) / va**2 + central(0, 4) / vb**2 + 2 * m22)
        v -= rho * (central(3, 1) / va + central(1, 3) / vb) / np.sqrt(va * vb)
        return np.sqrt(n) * np.arctanh(rho) * (1 - rho**2) / np.sqrt(v)

    approx = spa.SmoothFunctionSaddlePointApprox(bootstrap_means(z), g)
    # 600,000 resamples. The path from the centre ends at 16.9
    w, sim = [16.0, 17.0], [0.98598, 0.99284]
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="The result is rough")
        np.testing.assert_allclose(approx.cdf(w), sim, atol=2.5e-3)


def test_other_maxima_do_not_depend_on_earlier_calls(lognormal):
    w = np.array([0.1, -0.3, -0.13])

    def new():
        return spa.SmoothFunctionSaddlePointApprox(lognormal.cgf, correlation)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        F = new().cdf(w)
        np.testing.assert_array_equal(F, new().cdf(w[::-1])[::-1])
        np.testing.assert_array_equal(F[1], new().cdf(w[1]))


def test_order_of_calls_does_not_matter(law):
    w = np.array([0.9, 0.2, 0.5, 0.99, 0.7])

    def new():
        return spa.SmoothFunctionSaddlePointApprox(law.cgf, correlation)

    a = new()
    together, single, reverse = a.cdf(w), [new().cdf(v) for v in w], new().cdf(w[::-1])[::-1]
    np.testing.assert_array_equal(together, single)
    np.testing.assert_array_equal(together, reverse)


def test_tails_and_quantiles(law):
    w = np.array([0.4, 0.776, 0.95])
    np.testing.assert_allclose(law.cdf(w) + law.cdf(w, tail="upper"), 1, rtol=1e-12)
    q = np.array([1e-4, 0.05, 0.47, 0.5, 0.9])
    np.testing.assert_allclose(law.cdf(law.ppf(q)), q, rtol=1e-8)
    # At w = 0.996 rounding errors of the correlation itself count
    np.testing.assert_allclose(law.cdf(law.ppf(q, tail="upper"), tail="upper"), q, rtol=2e-6)
    # A small upper tail keeps its digits
    cgf = _gammas(3.0, 2.0)
    approx = spa.SmoothFunctionSaddlePointApprox(cgf, lambda x: x[0] + x[1])
    assert approx.cdf(60.0, tail="upper") == pytest.approx(sps.gamma(5).sf(60.0), rel=0.02)


def test_containers(law):
    w = pd.Series([0.5, 0.9], index=["a", "b"])
    out = law.cdf(w)
    assert isinstance(out, pd.Series) and list(out.index) == ["a", "b"]
    assert isinstance(law.cdf(0.5), float)
    assert isinstance(law.ppf(0.5), float)
    assert law.cdf(np.array([[0.5, 0.9]])).shape == (1, 2)


def test_invalid_input():
    cgf = spa.multivariate_norm(loc=[0, 0], cov=np.eye(2))
    with pytest.raises(TypeError):
        spa.SmoothFunctionSaddlePointApprox(spa.norm(), lambda x: x)
    with pytest.raises(ValueError, match="gradient"):
        spa.SmoothFunctionSaddlePointApprox(cgf, lambda x: x @ x)
    with pytest.raises(ValueError, match="finite"):
        spa.SmoothFunctionSaddlePointApprox(cgf, lambda x: np.nan)
    with pytest.raises(ValueError, match="singular"):
        x = np.arange(5.0)
        spa.SmoothFunctionSaddlePointApprox(
            bootstrap_means(np.column_stack([x, 2 * x])), lambda m: m[0]
        )
    for starts in (-1, 2.5):
        with pytest.raises(ValueError, match="starts"):
            spa.SmoothFunctionSaddlePointApprox(cgf, lambda x: x[0], starts=starts)
    approx = spa.SmoothFunctionSaddlePointApprox(cgf, lambda x: x[0])
    with pytest.raises(ValueError, match="backend"):
        approx.cdf(0.0, backend="foo")
    with pytest.raises(ValueError, match="tail"):
        approx.cdf(0.0, tail="foo")
    with pytest.raises(ValueError, match="q must"):
        approx.ppf(1.0)
