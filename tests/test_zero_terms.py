"""Compound sums with terms that can be zero (docs/TODO.md, item 92)."""

import warnings

import numpy as np
import pytest
import scipy.stats as sps
import spapprox as spa

from_compound = spa.MixtureSaddlePointApprox.from_compound


def test_thinned_poisson():
    # A Poisson number of Bernoulli terms is Poisson with mean 2 * 0.5
    approx = from_compound(spa.poisson(2), spa.binomial(1, 0.5))
    assert np.isclose(approx.cdf(0), np.exp(-1), rtol=1e-12)
    assert np.isclose(approx.mean, 1) and np.isclose(approx.variance, 1)
    x = np.arange(1, 8)
    np.testing.assert_allclose(approx.cdf(x, delta=1), sps.poisson(1).cdf(x), atol=0.013)
    assert np.array_equal(approx.ppf([0.3, 0.5, 0.9], delta=1), [0, 1, 2])


@pytest.mark.parametrize("unit", [1e-6, 1, 1000])
@pytest.mark.parametrize("make", [spa.poisson, lambda q: spa.negative_binomial(2, 0.6)])
def test_unit(make, unit):
    count = spa.negative_binomial(2, 0.4)
    y = make(0.7)
    x = np.arange(6)
    approx = from_compound(count, unit * y)
    q = np.exp(y.K(-700.0))
    assert np.isclose(approx.cdf(0), (0.4 / (1 - 0.6 * q)) ** 2, rtol=1e-12)
    reference = from_compound(count, y).cdf(x, delta=1)
    np.testing.assert_allclose(approx.cdf(unit * x, delta=unit), reference, rtol=1e-7)


def test_generic_equals_thinning():
    # binomial goes by S given S > 0, discrete with the same probabilities by thinning
    n = np.arange(4)
    a = from_compound(spa.poisson(2), spa.binomial(3, 0.2))
    b = from_compound(spa.poisson(2), spa.discrete(n, sps.binom(3, 0.2).pmf(n)))
    x = np.arange(10)
    np.testing.assert_allclose(a.cdf(x, delta=1), b.cdf(x, delta=1), rtol=1e-7)
    t = -np.geomspace(1e-3, 600, 50)  # over the switch to the integral, far into the tail
    for name in ("K", "dK", "d2K", "d3K", "d4K"):
        va, vb = (np.asarray(getattr(c.components[0].cgf, name)(t)) for c in (a, b))
        np.testing.assert_allclose(va, vb, rtol=1e-6, atol=1e-6, err_msg=name)


def test_values_close_together():
    # The smallest positive value is much larger than the distance to the next one
    approx = from_compound(spa.poisson(2), spa.discrete([0, 1000, 1001], [0.5, 0.3, 0.2]))
    assert np.isclose(approx.cdf(0), np.exp(-1), rtol=1e-12)
    assert np.isclose(approx.components[0].support()[0], 1000)


def test_empirical_with_zeros():
    approx = from_compound(spa.poisson(3), spa.univariate_empirical([0, 0, 1.2, 3.4]))
    np.testing.assert_allclose(approx.cdf([0, 0.5]), np.exp(-1.5), rtol=1e-12)
    assert np.isclose(approx.mean, 3 * 1.15)


def test_continuous_terms_with_atom():
    mu, x = 1.0, np.array([0.1, 1.0, 3.0, 8.0])
    approx = from_compound(spa.poisson(2), spa.compound_poisson(mu, spa.exponential()))
    assert np.isclose(approx.cdf(0), np.exp(2 * np.expm1(-mu)), rtol=1e-12)
    # Given M jumps in all, S is gamma(M), and M has a Neyman type A distribution
    n = np.arange(60)
    pm = sps.poisson(2).pmf(n) @ sps.poisson(mu * n[:, None]).pmf(n)
    exact = pm[0] + sps.gamma(n[1:, None]).cdf(x).T @ pm[1:]
    np.testing.assert_allclose(approx.cdf(x), exact, rtol=0.012)


def test_no_atom_is_unchanged():
    # The mgf of gamma(0.01) falls so slowly that it looks like one with an atom
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for severity in (spa.gamma(0.01), spa.norm(), spa.exponential() + 1):
            approx = from_compound(spa.poisson(2), severity)
            assert np.isclose(approx.atoms[0.0], np.exp(-2))


def test_unresolved_warns():
    with pytest.warns(RuntimeWarning, match="Thin the count"):
        approx = from_compound(spa.poisson(2), 1 - spa.bernoulli(0.5))
    # P(N = 0) alone is split off as an atom, but the cdf at 0 has the atom of the rest too
    assert np.isclose(approx.atoms[0.0], np.exp(-2))
    assert np.isclose(approx.cdf(0), np.exp(-1))
