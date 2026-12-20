"""
Tests for the finite mixture cgf, ``spa.mixture``, and for mixing approximations,
``spa.MixtureSaddlePointApprox``.
"""

import numpy as np
import pandas as pd
import pytest
import scipy.optimize as spo
import scipy.stats as sps

import spapprox as spa
from spapprox.cgf_base import has_numdifftools

if has_numdifftools:
    import numdifftools as nd


def _normal_gamma_mixture():
    return spa.mixture([spa.norm(loc=1, scale=2), spa.gamma(a=3, scale=0.5)], [0.3, 0.7])


def _cumulants_from_moments(m):
    """First four cumulants from the first four raw moments."""
    m1, m2, m3, m4 = m
    return np.array(
        [
            m1,
            m2 - m1**2,
            m3 - 3 * m2 * m1 + 2 * m1**3,
            m4 - 4 * m3 * m1 - 3 * m2**2 + 12 * m2 * m1**2 - 6 * m1**4,
        ]
    )


def test_cumulants():
    cgf = _normal_gamma_mixture()
    dists, p = [sps.norm(1, 2), sps.gamma(3, scale=0.5)], [0.3, 0.7]
    moments = [sum(pi * d.moment(r) for pi, d in zip(p, dists)) for r in range(1, 5)]
    expected = _cumulants_from_moments(moments)
    actual = [cgf.dK0, cgf.d2K0, cgf.d3K0, cgf.d4K0]
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


@pytest.mark.skipif(not has_numdifftools, reason="No numdifftools")
def test_derivatives():
    cgf = _normal_gamma_mixture()
    t = np.linspace(-1.5, 1.5, 5)  # the gamma component needs t < 2
    for n, d in enumerate([cgf.dK, cgf.d2K, cgf.d3K, cgf.d4K], start=1):
        expected = nd.Derivative(cgf.K, n=n)(t)
        np.testing.assert_allclose(d(t), expected, rtol=1e-6, err_msg=f"order {n}")


def test_single_component():
    t = np.linspace(-0.4, 0.4, 5)
    single = spa.mixture([spa.gamma(a=2, scale=2)], [1])
    reference = spa.gamma(a=2, scale=2)
    for name in ["K", "dK", "d2K", "d3K", "d4K"]:
        np.testing.assert_allclose(getattr(single, name)(t), getattr(reference, name)(t))


def test_domain():
    cgf = spa.mixture([spa.gamma(a=2), spa.exponential(scale=2)], [0.5, 0.5])
    assert cgf.domain.l == 0.5
    assert np.isnan(cgf.K(0.6))
    assert np.isfinite(cgf.K(0.4))


def test_tails_do_not_overflow():
    cgf = spa.mixture([spa.norm(scale=1), spa.norm(scale=40)], [0.5, 0.5])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        # exp(K_2(30)) = exp(720000) overflows; the second component dominates
        assert np.isclose(cgf.K(30.0), np.log(0.5) + 40**2 * 30**2 / 2)
        assert np.isclose(cgf.dK(30.0), 40**2 * 30)
        assert np.isclose(cgf.d2K(30.0), 40**2)


@pytest.mark.parametrize(
    "weights",
    [[0.5, 0.6], [1.0], [-0.2, 1.2], [0.0, 1.0], [np.nan, 1.0]],
)
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        spa.mixture([spa.norm(), spa.norm(scale=2)], weights)


def test_invalid_components():
    with pytest.raises(ValueError):
        spa.mixture([], [])
    with pytest.raises(TypeError):
        spa.mixture([spa.multivariate_norm(dim=2), spa.norm()], [0.5, 0.5])


def test_mean_of_normal_mixtures():
    r"""
    The mean of :math:`n` i.i.d. draws from a two-component normal mixture is itself a normal
    mixture over the number :math:`k` of draws from the first component, which gives the exact
    cdf and pdf.
    """
    p, n = 0.8, 20
    (m1, s1), (m2, s2) = (0.2, 1.0), (-0.8, 3.0)
    mix = spa.mixture([spa.norm(loc=m1, scale=s1), spa.norm(loc=m2, scale=s2)], [p, 1 - p])
    approx = spa.UnivariateSaddlePointApprox(spa.univariate_sample_mean(mix, n))
    k = np.arange(n + 1)[:, None]
    pk = sps.binom.pmf(k, n, p)
    mu = (k * m1 + (n - k) * m2) / n
    sd = np.sqrt(k * s1**2 + (n - k) * s2**2) / n
    x = np.array([-1.5, -1.0, -0.5, 0.0, 0.3, 0.8])
    cdf = (pk * sps.norm.cdf(x, mu, sd)).sum(0)
    pdf = (pk * sps.norm.pdf(x, mu, sd)).sum(0)
    np.testing.assert_allclose(approx.cdf(x=x), cdf, rtol=1e-2)
    np.testing.assert_allclose(approx.pdf(x=x), pdf, rtol=5e-2)


# MixtureSaddlePointApprox: mixing the approximations of the components


def _exact_normal_mixture(x, locs, scales, weights):
    cdf = sum(w * sps.norm.cdf(x, m, s) for m, s, w in zip(locs, scales, weights))
    pdf = sum(w * sps.norm.pdf(x, m, s) for m, s, w in zip(locs, scales, weights))
    return cdf, pdf


def test_separated_normals():
    """
    Normal components are approximated exactly, so mixing them is exact, also in the trough
    where the approximation of the mixture cgf is off by a factor 20.
    """
    locs, scales, weights = [-3, 3], [1, 1], [0.5, 0.5]
    cgfs = [spa.norm(loc=m, scale=s) for m, s in zip(locs, scales)]
    approx = spa.MixtureSaddlePointApprox(cgfs, weights)
    x = np.array([-5, -3, -1.5, 0, 1.5, 3, 5])
    cdf, pdf = _exact_normal_mixture(x, locs, scales, weights)
    np.testing.assert_allclose(approx.cdf(x), cdf, rtol=1e-8)
    np.testing.assert_allclose(approx.pdf(x), pdf, rtol=1e-8)
    q = np.array([0.01, 0.3, 0.5, 0.7, 0.99])
    np.testing.assert_allclose(approx.cdf(approx.ppf(q)), q, rtol=1e-8)
    direct = spa.UnivariateSaddlePointApprox(spa.mixture(cgfs, weights))
    assert direct.pdf(x=0.0, normalize_pdf=False) > 10 * pdf[3]


def test_gamma_mixture():
    approx = spa.MixtureSaddlePointApprox(
        [spa.gamma(a=2), spa.gamma(a=20)], [0.3, 0.7]
    )
    x = np.array([-1.0, 0.0, 0.5, 2, 6, 12, 20, 30])
    cdf = 0.3 * sps.gamma.cdf(x, 2) + 0.7 * sps.gamma.cdf(x, 20)
    pdf = 0.3 * sps.gamma.pdf(x, 2) + 0.7 * sps.gamma.pdf(x, 20)
    np.testing.assert_allclose(approx.cdf(x), cdf, rtol=1e-2, atol=1e-12)
    np.testing.assert_allclose(approx.pdf(x), pdf, rtol=1e-2, atol=1e-12)
    assert np.isclose(approx.mean, 0.3 * 2 + 0.7 * 20)
    assert np.isclose(approx.variance, 0.3 * 6 + 0.7 * 420 - (0.3 * 2 + 0.7 * 20) ** 2)


class _Tweedie:
    """Exact compound Poisson-gamma: cdf, quantile and upper tail expectation."""

    def __init__(self, mu, a, scale):
        self.mu, self.a, self.scale = mu, a, scale
        self.n = np.arange(1, 400)
        self.pn = sps.poisson.pmf(self.n, mu)

    def cdf(self, x):
        g = sps.gamma.cdf(np.asarray(x)[..., None], self.n * self.a, scale=self.scale)
        return np.exp(-self.mu) + np.sum(self.pn * g, axis=-1)

    def ppf(self, q):
        return spo.brentq(lambda x: self.cdf(x) - q, 1e-12, 1e4)

    def upper_pe(self, v):
        m = self.n * self.a * self.scale
        return np.sum(self.pn * m * sps.gamma.sf(v, self.n * self.a + 1, scale=self.scale))


@pytest.mark.parametrize(
    "kw, rtol", [({}, 2e-3), ({"order": 2}, 5e-5), ({"backend": "BN"}, 2e-3)]
)
def test_gamma_mixture_upper_tail(kw, rtol):
    """The upper tail directly, down to 1e-40, where one minus the cdf is 0."""
    approx = spa.MixtureSaddlePointApprox([spa.gamma(a=2), spa.gamma(a=20)], [0.3, 0.7])
    x = np.array([-1.0, 0.0, 5, 30, 60, 100, 150])
    exact = 0.3 * sps.gamma.sf(x, 2) + 0.7 * sps.gamma.sf(x, 20)
    assert exact[-1] < 1e-40
    upper = approx.cdf(x, tail="upper", **kw)
    np.testing.assert_allclose(upper, exact, rtol=rtol)
    np.testing.assert_allclose(approx.cdf(x, **kw) + upper, 1, atol=1e-12)


def test_compound_atom():
    mu, a, scale = 1.0, 2.0, 3.0
    exact = _Tweedie(mu, a, scale)
    approx = spa.MixtureSaddlePointApprox.from_compound(spa.poisson(mu), spa.gamma(a=a, scale=scale))
    assert approx.atoms == {0.0: pytest.approx(np.exp(-mu))}
    x = np.array([-1.0, 0.0, 0.5, 6, 17, 28, 39])
    np.testing.assert_allclose(approx.cdf(x[:2]), [0, np.exp(-mu)], rtol=1e-12)
    np.testing.assert_allclose(approx.cdf(x[2:]), exact.cdf(x[2:]), rtol=1e-2)
    np.testing.assert_allclose(1 - approx.cdf(x[2:]), 1 - exact.cdf(x[2:]), rtol=3e-2)
    assert np.isclose(approx.mean, mu * a * scale)
    assert np.isclose(approx.variance, mu * a * (a + 1) * scale**2)
    # inside the jump of the atom the quantile is the atom
    assert abs(approx.ppf(0.2)) < 1e-8


@pytest.mark.parametrize("order, rtol_var, rtol_es", [(1, 1e-2, 3e-2), (2, 1e-2, 3e-3)])
def test_compound_var_es(order, rtol_var, rtol_es):
    mu, a, scale = 1.0, 2.0, 3.0
    exact = _Tweedie(mu, a, scale)
    approx = spa.MixtureSaddlePointApprox.from_compound(spa.poisson(mu), spa.gamma(a=a, scale=scale))
    q = np.array([0.5, 0.9, 0.99, 0.999])
    var = np.array([exact.ppf(qq) for qq in q])
    es = np.array([exact.upper_pe(v) for v in var]) / (1 - q)
    np.testing.assert_allclose(approx.ppf(q, order=order), var, rtol=rtol_var)
    np.testing.assert_allclose(approx.expected_shortfall(q, order=order), es, rtol=rtol_es)


def test_compound_without_atom():
    approx = spa.MixtureSaddlePointApprox.from_compound(spa.poisson(3) + 1, spa.exponential())
    assert approx.atoms == {}
    assert len(approx.components) == 1


def test_atoms_and_partial_expectation():
    """An atom at 2 with mass 0.25 next to a standard normal component."""
    approx = spa.MixtureSaddlePointApprox([spa.norm()], [0.75], atoms={2.0: 0.25})
    x = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(approx.cdf(x), 0.75 * sps.norm.cdf(x) + 0.25 * (x >= 2))
    upper = 0.75 * sps.norm.sf(x) + 0.25 * (x < 2)
    np.testing.assert_allclose(approx.cdf(x, tail="upper"), upper, rtol=1e-12)
    lower = 0.75 * -sps.norm.pdf(x) + 0.25 * 2 * (x >= 2)
    np.testing.assert_allclose(approx.partial_expectation(x), lower, atol=1e-10)
    upper = 0.75 * sps.norm.pdf(x) + 0.25 * 2 * (x < 2)
    np.testing.assert_allclose(approx.partial_expectation(x, tail="upper"), upper, atol=1e-10)
    # q = 0.8 falls in the jump at 2: ES_0.8 = (E[X 1{X>2}] + 2 (F(2) - 0.8)) / 0.2
    f2 = 0.75 * sps.norm.cdf(2) + 0.25
    es = (0.75 * sps.norm.pdf(2) + 2 * (f2 - 0.8)) / 0.2
    assert np.isclose(approx.ppf(0.8), 2.0)
    assert np.isclose(approx.expected_shortfall(0.8), es, rtol=1e-8)


def test_pandas_round_trip():
    approx = spa.MixtureSaddlePointApprox([spa.norm(), spa.norm(loc=2)], [0.5, 0.5])
    x = pd.Series([-1.0, 0.5, 2.0], index=list("abc"))
    out = approx.cdf(x)
    assert isinstance(out, pd.Series) and list(out.index) == list("abc")
    assert isinstance(approx.cdf(0.5), float)


def test_mixture_approx_invalid():
    with pytest.raises(ValueError):
        spa.MixtureSaddlePointApprox([spa.norm()], [0.5])  # does not sum to one
    with pytest.raises(ValueError):
        spa.MixtureSaddlePointApprox([spa.norm()], [0.5, 0.5])
    with pytest.raises(ValueError):
        spa.MixtureSaddlePointApprox([spa.norm()], [1.2], atoms={0.0: -0.2})
    with pytest.raises(TypeError):
        spa.MixtureSaddlePointApprox([lambda t: t], [1.0])
    with pytest.raises(ValueError):
        spa.MixtureSaddlePointApprox([spa.norm()], [1.0]).ppf(1.0)
    with pytest.raises(ValueError):
        spa.MixtureSaddlePointApprox([spa.norm()], [1.0]).cdf(0.0, tail="middle")
