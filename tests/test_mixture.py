"""
Tests for the finite mixture cgf, ``spa.mixture``.
"""

import numpy as np
import pytest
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
        spa.mixture([spa.multivariate_norm(dim=2)], [1.0])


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
