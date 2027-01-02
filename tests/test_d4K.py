"""
Tests for the fourth derivative of the cumulant generating function, ``d4K`` and ``d4K0``.
"""

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps

import spapprox as spa
from spapprox import UnivariateCumulantGeneratingFunction
from spapprox.cgf_base import has_numdifftools
from spapprox.diff import _has_findiff as has_findiff


def _without_d4K(cgf):
    """The same cgf with its analytic d4K dropped, so d4K falls back to differencing d3K."""
    return UnivariateCumulantGeneratingFunction(
        cgf._K,
        loc=cgf.loc,
        scale=cgf.scale,
        dK=cgf._dK,
        d2K=cgf._d2K,
        d3K=cgf._d3K,
        domain=cgf.domain,
    )


_rng = np.random.default_rng(0)

# (cgf, t values inside the domain)
_ANALYTIC = {
    "norm": (lambda: spa.norm(1, 2), np.linspace(-2, 2, 7)),
    "exponential": (lambda: spa.exponential(scale=2), np.linspace(-1, 0.45, 7)),
    "gamma": (lambda: spa.gamma(3, 2), np.linspace(-1, 0.45, 7)),
    "inverse_gaussian": (lambda: spa.inverse_gaussian(2, 3), np.linspace(-0.5, 0.04, 7)),
    "gumbel": (lambda: spa.gumbel(1, 2), np.linspace(-2, 0.45, 7)),
    "loggamma": (lambda: spa.loggamma(2, 1, 2), np.linspace(-0.8, 3, 7)),
    "logbeta": (lambda: spa.logbeta(2, 3, 1, 2), np.linspace(-0.8, 3, 7)),
    "chi": (lambda: spa.chi(2.5, 2), np.linspace(-2, 1, 7)),
    "noncentral_chi2": (lambda: spa.noncentral_chi2(3, 2), np.linspace(-1, 0.45, 7)),
    "laplace": (lambda: spa.laplace(0, 2), np.linspace(-0.45, 0.45, 7)),
    "asymmetric_laplace": (
        lambda: spa.asymmetric_laplace(2, 0, 1.5),
        np.linspace(-0.3, 1.2, 7),
    ),
    "poisson": (lambda: spa.poisson(3), np.linspace(-2, 2, 7)),
    "binomial": (lambda: spa.binomial(10, 0.3), np.linspace(-3, 3, 7)),
    "negative_binomial": (lambda: spa.negative_binomial(3, 0.4), np.linspace(-2, 0.45, 7)),
    "geometric": (lambda: spa.geometric(0.4), np.linspace(-2, 0.45, 7)),
    "weighted_chi2": (
        lambda: spa.weighted_chi2([1, -0.5, 2], df=[1, 2, 1], nc=[0.5, 0, 1]),
        np.linspace(-0.9, 0.2, 7),
    ),
    "quadratic_form": (
        lambda: spa.quadratic_form(np.array([[1, 0.3], [0.3, -0.5]]), mu=[1, 0.5]),
        np.linspace(-0.8, 0.4, 7),
    ),
    "univariate_empirical": (
        lambda: spa.univariate_empirical(_rng.normal(size=50)),
        np.linspace(-2, 2, 7),
    ),
    "generalized_normal": (lambda: spa.generalized_normal(3, 0, 2), np.linspace(-3, 3, 7)),
    "asymmetric_generalized_normal": (
        lambda: spa.asymmetric_generalized_normal((1.2, 6), (1, 0.3)),
        np.linspace(-0.8, 3, 7),
    ),
    "split_normal": (
        lambda: spa.asymmetric_generalized_normal(2, (1, 2)),
        np.linspace(-8, 8, 7),
    ),
    "univariate_sample_mean": (
        lambda: spa.univariate_sample_mean(spa.gamma(2), 5),
        np.linspace(-3, 4, 7),
    ),
}


@pytest.mark.parametrize("name", list(_ANALYTIC))
def test_analytic_d4K_matches_difference_of_d3K(name):
    make, t = _ANALYTIC[name]
    cgf = make()
    analytic = np.asarray(cgf.d4K(t))
    numerical = np.asarray(_without_d4K(cgf).d4K(t))
    assert np.all(np.isfinite(analytic))
    assert np.allclose(analytic, numerical, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize(
    "cgf, dist",
    [
        (spa.norm(1, 2), sps.norm(1, 2)),
        (spa.exponential(scale=2), sps.expon(scale=2)),
        (spa.gamma(3, 2), sps.gamma(3, scale=2)),
        (spa.chi2(4), sps.chi2(4)),
        (spa.inverse_gaussian(2, 3), sps.invgauss(2, scale=3)),
        (spa.gumbel(1, 2), sps.gumbel_r(1, 2)),
        (spa.noncentral_chi2(3, 2), sps.ncx2(3, 2)),
        (spa.laplace(0, 2), sps.laplace(0, 2)),
        (spa.asymmetric_laplace(2, 0, 1.5), sps.laplace_asymmetric(2, 0, 1.5)),
        (spa.poisson(3), sps.poisson(3)),
        (spa.binomial(10, 0.3), sps.binom(10, 0.3)),
        (spa.bernoulli(0.2), sps.bernoulli(0.2)),
        (spa.negative_binomial(3, 0.4), sps.nbinom(3, 0.4)),
        (spa.geometric(0.4), sps.geom(0.4)),
        (spa.univariate_sample_mean(spa.gamma(2), 5), sps.gamma(10, scale=0.2)),
        (spa.generalized_normal(3, 1, 2), sps.gennorm(3, 1, 2)),
        (spa.generalized_normal(1.5), sps.gennorm(1.5)),
    ],
)
def test_d4K0_is_fourth_cumulant(cgf, dist):
    _, var, _, kurt = dist.stats(moments="mvsk")
    assert np.isclose(cgf.d4K0, kurt * var**2, rtol=1e-8, atol=1e-12)


def test_d4K_empirical_fourth_cumulant():
    x = _rng.normal(size=40) ** 2
    cgf = spa.univariate_empirical(x)
    m = x - x.mean()
    assert np.isclose(cgf.d4K0, np.mean(m**4) - 3 * np.mean(m**2) ** 2)


def test_d4K_loc_and_scale():
    cgf = 3 * spa.exponential() + 2
    t = np.array([-1, 0, 0.1, 0.3])
    assert np.allclose(cgf.d4K(t), 81 * 6 / (1 - 3 * t) ** 4)
    assert np.isclose(cgf.d4K0, 81 * 6)
    assert np.isclose(cgf.d4K(0.1, scale=1), 6 / 0.9**4)


def test_d4K_sum_and_caches():
    cgf = spa.gamma(2) + spa.gamma(3)
    t = np.array([-1, 0, 0.5])
    assert np.allclose(cgf.d4K(t), spa.gamma(5).d4K(t))
    assert np.isclose(cgf.d4K0, 30)
    # A changed scale clears the cached cumulant
    cgf = spa.gamma(2)
    assert np.isclose(cgf.d4K0, 12)
    cgf.mul(2, inplace=True)
    assert np.isclose(cgf.d4K0, 12 * 16)


def test_d4K_outside_domain_is_fillna():
    cgf = spa.gamma(2, scale=2)
    assert np.isnan(cgf.d4K(0.6))
    assert cgf.d4K(0.6, fillna=0) == 0
    assert np.isnan(_without_d4K(cgf).d4K(0.6))


def test_d4K_from_d3K_near_domain_bound():
    cgf = _without_d4K(spa.gamma(3))
    t = np.array([0.99, 0.999, 0.9999])
    assert np.allclose(cgf.d4K(t), 18 / (1 - t) ** 4, rtol=1e-3)


# Points close to a domain bound and far in the tails, where K'' is large or tiny. The
# difference step is capped by the curvature 1 / sqrt(K''): without the cap the error near the
# bounds is about 2e-8; with the curvature step alone it is 0.2 in the empirical tails.
_STEP_CASES = {
    "gamma_near_bound": (lambda: spa.gamma(0.5), [0.9, 0.99, 0.999, -15.0]),
    "ncx2_near_bound": (lambda: spa.noncentral_chi2(3, 5), [0.45, 0.495, 0.4995]),
    "laplace_near_bounds": (lambda: spa.laplace(), [-0.999, -0.99, 0.99, 0.999]),
    "quadratic_form_large": (
        lambda: spa.quadratic_form(np.diag([10.0, 9.5, 0.3]), mu=[1, -1, 2]),
        [0.0499, 0.045, -3.0],
    ),
    "poisson_tails": (lambda: spa.poisson(2), [-8.0, -5.0, 5.0, 8.0]),
    "empirical_tails": (
        lambda: spa.univariate_empirical(np.random.default_rng(0).standard_exponential(50)),
        [-6.0, -4.0, 4.0, 6.0],
    ),
}


@pytest.mark.parametrize("name", list(_STEP_CASES))
def test_d4K_from_d3K_step_near_bounds_and_tails(name):
    make, t = _STEP_CASES[name]
    cgf = make()
    t = np.asarray(t)
    analytic = np.asarray(cgf.d4K(t, loc=0, scale=1))
    numerical = np.asarray(_without_d4K(cgf).d4K(t, loc=0, scale=1))
    assert np.all(np.isfinite(analytic))
    assert np.allclose(numerical, analytic, rtol=1e-8, atol=0)


def test_d4K_pandas_round_trip():
    cgf = spa.gamma(3)
    t = pd.Series([-0.5, 0.0, 0.5], index=list("abc"))
    y = cgf.d4K(t)
    assert isinstance(y, pd.Series)
    assert list(y.index) == list("abc")
    assert isinstance(cgf.d4K(0.5), float)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(
            "numdifftools",
            marks=pytest.mark.skipif(not has_numdifftools, reason="No numdifftools"),
        ),
        pytest.param("findiff", marks=pytest.mark.skipif(not has_findiff, reason="No findiff")),
    ],
)
def test_d4K_from_K_only(backend):
    cgf = UnivariateCumulantGeneratingFunction(
        lambda t: -3 * np.log(1 - t), domain=spa.Domain(l=1), numdiff_backend=backend
    )
    t = np.array([-0.5, 0.0, 0.3])
    assert np.allclose(cgf.d4K(t), 18 / (1 - t) ** 4, rtol=1e-3)
    assert np.isclose(cgf.d4K0, 18, rtol=1e-3)


@pytest.mark.parametrize(
    "cgf",
    [spa.gamma(3), spa.gamma(0.5, 2), spa.noncentral_chi2(3, 2), spa.laplace(1, 2)],
)
def test_butler_wood_limit(cgf):
    approx = spa.UnivariateSaddlePointApprox(cgf)
    mu = cgf.dK0
    h = 1e-2 / np.sqrt(cgf.d2K0)

    def correction(t):
        x = cgf.dK(t)
        w = np.sign(t) * np.sqrt(2 * (t * x - cgf.K(t)))
        u = t * np.sqrt(cgf.d2K(t))
        return (x - mu) / w**3 - 1 / (t * u)

    # The symmetric mean of the raw correction at +-h is the limit up to O(h^2)
    assert np.isclose(approx._bw_limit(), (correction(h) + correction(-h)) / 2, atol=1e-4)



@pytest.mark.parametrize(
    "beta, sigma", [(1.5, 1), ((1.2, 6), (1, 0.3)), (2, (1, 2)), ((2, 1), (1, 1))]
)
def test_d4K0_generalized_normal_matches_d4K(beta, sigma):
    """The closed-form fourth cumulant agrees with the quadrature (or split normal) d4K."""
    cgf = spa.asymmetric_generalized_normal(beta, sigma)
    assert cgf._d4K0_raw_cache is not None
    assert np.isclose(cgf.d4K0, cgf.d4K(0.0), rtol=1e-9, atol=1e-10)
