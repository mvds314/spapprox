"""
Tests for the compound (random) sum cgf, ``spa.compound`` and ``spa.compound_poisson``.
"""

import numpy as np
import pytest
import scipy.stats as sps

import spapprox as spa
from spapprox.cgf_base import _count_p0, has_numdifftools

if has_numdifftools:
    import numdifftools as nd


def _tweedie(x, mu, a, scale):
    """Exact cdf and pdf (of the continuous part) of compound Poisson-gamma."""
    n = np.arange(1, 400)[:, None]
    pn = sps.poisson.pmf(n, mu)
    cdf = np.exp(-mu) + (pn * sps.gamma.cdf(x, n * a, scale=scale)).sum(0)
    pdf = (pn * sps.gamma.pdf(x, n * a, scale=scale)).sum(0)
    return cdf, pdf


def _panjer_poisson(lam, f, smax):
    """Exact pmf of a compound Poisson sum with severity pmf f on {0, 1, ...}."""
    g = np.zeros(smax + 1)
    g[0] = np.exp(-lam * (1 - f[0]))
    for s in range(1, smax + 1):
        j = np.arange(1, min(s, len(f) - 1) + 1)
        g[s] = lam / s * np.sum(j * f[j] * g[s - j])
    return g


def test_compound_poisson_cumulants():
    """kappa_r(S) = mu E[Y^r] for a compound Poisson sum."""
    mu, y = 3.0, sps.gamma(2.5, scale=1.5)
    cgf = spa.compound_poisson(mu, spa.gamma(a=2.5, scale=1.5))
    actual = [cgf.dK0, cgf.d2K0, cgf.d3K0, cgf.d4K0]
    np.testing.assert_allclose(actual, [mu * y.moment(r) for r in range(1, 5)], rtol=1e-10)


def test_compound_mean_variance():
    """E S = E N E Y and Var S = E N Var Y + Var N (E Y)^2."""
    n, y = sps.nbinom(3, 0.4), sps.norm(1.5, 2)
    cgf = spa.compound(spa.negative_binomial(r=3, p=0.4), spa.norm(loc=1.5, scale=2))
    assert np.isclose(cgf.dK0, n.mean() * y.mean())
    assert np.isclose(cgf.d2K0, n.mean() * y.var() + n.var() * y.mean() ** 2)


@pytest.mark.skipif(not has_numdifftools, reason="No numdifftools")
@pytest.mark.parametrize("given_positive", [False, True])
def test_derivatives(given_positive):
    cgf = spa.compound(
        spa.negative_binomial(r=3, p=0.4),
        spa.norm(loc=1.5, scale=2),
        given_positive=given_positive,
    )
    t = np.linspace(-0.3, 0.12, 5)  # domain about (-1.06, 0.15)
    for n, d in enumerate([cgf.dK, cgf.d2K, cgf.d3K, cgf.d4K], start=1):
        expected = nd.Derivative(cgf.K, n=n)(t)
        np.testing.assert_allclose(d(t), expected, rtol=1e-5, err_msg=f"order {n}")


def test_domain_from_count():
    """
    Negative binomial count: K_Y(t) < -log(q). With an exponential severity of scale theta,
    t < p / theta; with a standard normal severity, t^2 / 2 < c on both sides of 0.
    """
    p, theta = 0.4, 2.0
    cgf = spa.compound(spa.negative_binomial(r=2, p=p), spa.exponential(scale=theta))
    assert np.isclose(cgf.domain.l, p / theta, rtol=1e-12)
    assert cgf.domain.g is None
    assert np.isfinite(cgf.K(p / theta * 0.999))
    assert np.isnan(cgf.K(p / theta * 1.001))

    c = -np.log(1 - p)
    cgf = spa.compound(spa.negative_binomial(r=2, p=p), spa.norm())
    assert np.isclose(cgf.domain.l, np.sqrt(2 * c), rtol=1e-12)
    assert np.isclose(cgf.domain.g, -np.sqrt(2 * c), rtol=1e-12)


def test_domain_from_severity():
    """A Poisson count has no bound, so the severity's domain is the domain."""
    cgf = spa.compound_poisson(2, spa.gamma(a=2, scale=4))
    assert np.isclose(cgf.domain.l, 0.25)


def test_shifted_count():
    """N + 1 terms: compound(N + 1, Y) is compound(N, Y) plus an independent Y."""
    y = spa.gamma(a=2, scale=0.5)
    t = np.linspace(-1, 1.5, 6)
    lhs = spa.compound(spa.poisson(3) + 1, y)
    rhs = spa.compound_poisson(3, y) + y
    for name in ["K", "dK", "d2K", "d3K"]:
        np.testing.assert_allclose(getattr(lhs, name)(t), getattr(rhs, name)(t), rtol=1e-12)


def test_count_p0():
    assert np.isclose(_count_p0(spa.poisson(3)), np.exp(-3), rtol=1e-12)
    assert np.isclose(_count_p0(spa.negative_binomial(r=2, p=0.4)), 0.4**2, rtol=1e-12)
    assert np.isclose(_count_p0(spa.binomial(5, 0.3)), 0.7**5, rtol=1e-12)
    assert _count_p0(spa.poisson(3) + 1) == 0


def test_given_positive_moments():
    """Mean and variance of S | N > 0 from the zero-truncated count."""
    mu = 1.5
    k = np.arange(1, 200)
    pk = sps.poisson.pmf(k, mu) / (1 - np.exp(-mu))
    en, vn = np.sum(k * pk), np.sum(k**2 * pk) - np.sum(k * pk) ** 2
    ey, vy = 2.0, 3.0  # gamma(a=4/3, scale=1.5)
    cgf = spa.compound_poisson(mu, spa.gamma(a=4 / 3, scale=1.5), given_positive=True)
    assert np.isclose(cgf.dK0, en * ey, rtol=1e-10)
    assert np.isclose(cgf.d2K0, en * vy + vn * ey**2, rtol=1e-8)
    explicit = spa.compound(spa.poisson(mu), spa.gamma(a=4 / 3, scale=1.5), given_positive=True)
    assert np.isclose(explicit.d2K0, cgf.d2K0, rtol=1e-10)


@pytest.mark.parametrize(
    "mu, rtol_cdf, rtol_sf",
    [(1.0, 1e-2, 3e-2), (5.0, 4e-2, 1e-2)],
)
def test_tweedie_given_positive(mu, rtol_cdf, rtol_sf):
    """
    P(S <= x) = p0 + (1 - p0) P(S <= x | N > 0) against the exact series. Without the
    split, the cdf near 0 is about 20% off.
    """
    a, scale = 2.0, 3.0
    p0 = np.exp(-mu)
    m, s = mu * a * scale, np.sqrt(mu * a * (a + 1)) * scale
    x = np.maximum(m + s * np.array([-1.5, 0, 1.5, 3, 4.5]), 0.5)
    cdf, pdf = _tweedie(x, mu, a, scale)
    approx = spa.UnivariateSaddlePointApprox(
        spa.compound_poisson(mu, spa.gamma(a=a, scale=scale), given_positive=True)
    )
    approx_cdf = p0 + (1 - p0) * approx.cdf(x=x)
    np.testing.assert_allclose(approx_cdf, cdf, rtol=rtol_cdf)
    np.testing.assert_allclose(1 - approx_cdf, 1 - cdf, rtol=rtol_sf)
    approx_pdf = (1 - p0) * approx.pdf(x=x, normalize_pdf=False)
    np.testing.assert_allclose(approx_pdf, pdf, rtol=0.1)


def test_tweedie_large_mean():
    """With mu = 50 the atom is negligible and the plain approximation is accurate."""
    mu, a, scale = 50.0, 2.0, 3.0
    m, s = mu * a * scale, np.sqrt(mu * a * (a + 1)) * scale
    x = m + s * np.array([-2.5, -1.5, 0, 1.5, 3])
    cdf, pdf = _tweedie(x, mu, a, scale)
    approx = spa.UnivariateSaddlePointApprox(spa.compound_poisson(mu, spa.gamma(a=a, scale=scale)))
    np.testing.assert_allclose(approx.cdf(x=x), cdf, rtol=1e-3)
    np.testing.assert_allclose(approx.pdf(x=x, normalize_pdf=False), pdf, rtol=1e-2)


def test_lattice_against_panjer():
    """Integer claim sizes on {1, 2, 3}: S is a lattice variable with span 1."""
    lam = 4.0
    f = np.r_[0, sps.binom.pmf([0, 1, 2], 2, 0.4)]
    g = _panjer_poisson(lam, f, 80)
    cdf = np.cumsum(g)
    approx = spa.UnivariateSaddlePointApprox(spa.compound_poisson(lam, spa.binomial(2, 0.4) + 1))
    x = np.array([2, 4, 7, 10, 14, 18, 22])
    approx_cdf = approx.cdf(x=x, delta=1)
    np.testing.assert_allclose(approx_cdf, cdf[x], rtol=2e-2)
    np.testing.assert_allclose(1 - approx_cdf, 1 - cdf[x], rtol=5e-3)
    np.testing.assert_allclose(approx.pdf(x=x, normalize_pdf=False), g[x], rtol=5e-2)


def test_invalid():
    y = spa.exponential()
    with pytest.raises(ValueError):
        spa.compound(spa.poisson(3) + 1, y, given_positive=True)  # P(N = 0) = 0
    with pytest.raises(ValueError):
        spa.compound(spa.poisson(3), y, p0=0.1)  # p0 without given_positive
    with pytest.raises(NotImplementedError):
        spa.compound(-1 * spa.negative_binomial(r=2, p=0.4), y)  # domain bounded below
    with pytest.raises(TypeError):
        spa.compound(spa.poisson(3), [y])  # a list needs a multivariate count


@pytest.mark.parametrize("count", [spa.negative_binomial(r=2, p=0.6), 2 * spa.poisson(0.8)])
def test_given_positive_far_left_tail(count):
    """
    Where E[e^{uN}; N > 0] is lost to rounding, N | N > 0 is its smallest value: the cgf stays
    finite, and the support of the compound sum starts at 0.
    """
    k = 1 if count.dK0 < 1.5 else 2
    cgf = spa.compound(count, spa.gamma(a=3), given_positive=True)
    t = np.array([-1e2, -1e4, -1e6])
    np.testing.assert_allclose(cgf.dK(t), 3 * k / (1 - t), rtol=1e-4)
    assert np.all(np.isfinite(cgf.K(t))) and np.all(cgf.d2K(t) > 0)
    approx = spa.MixtureSaddlePointApprox.from_compound(count, spa.gamma(a=3))
    p0 = float(np.exp(count.K(-700.0)))
    np.testing.assert_allclose(approx.cdf([0.0, 1e-9]), p0, rtol=1e-6)
