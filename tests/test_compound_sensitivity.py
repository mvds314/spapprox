"""Sensitivity of the tail of a compound sum, against exact sums over the count."""

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps

import spapprox as spa

A = 2.0  # the shape of the gamma claims
K = np.arange(150)
COUNTS = {
    "poisson": (spa.poisson(2), sps.poisson(2)),
    "negative binomial": (spa.negative_binomial(r=3, p=0.4), sps.nbinom(3, 0.4)),
    "binomial": (spa.binomial(6, 0.3), sps.binom(6, 0.3)),
    "at least one": (spa.poisson(2) + 1, sps.poisson(2, loc=1)),
}


def tail(shape, s):
    """P(X > s) for X ~ gamma(shape), and X = 0 for shape 0."""
    return np.where(shape > 0, sps.gamma.sf(s, np.maximum(shape, 1e-300)), float(s < 0))


def brute_force(pmf, s, x, eps=1e-5):
    """The difference quotient, with a binomial number of the n claims moved to x."""

    def prob(e):
        moved = np.arange(4)[:, None]
        shapes, w = A * (K - moved), sps.binom.pmf(moved, K, e)
        tails = [tail(np.maximum(sh, 0), s - j * x) for j, sh in enumerate(shapes)]
        return np.sum(pmf * w * tails)

    return (prob(eps) - prob(0.0)) / eps


@pytest.mark.parametrize("name", COUNTS)
@pytest.mark.parametrize("order, rtol", [(1, 0.015), (2, 0.004)])
def test_point_mass(name, order, rtol):
    count, dist = COUNTS[name]
    x = np.array([1.0, 5.0, 10.0, 14.0, 16.0])
    exact = np.array([brute_force(dist.pmf(K), 14.75, xx) for xx in x])
    got = spa.compound_sensitivity(count, spa.gamma(a=A), 14.75, x=x, order=order)
    np.testing.assert_allclose(got, exact, rtol=rtol)


@pytest.mark.parametrize("name", COUNTS)
def test_distribution(name):
    """Direction G = gamma(5): with it the sum of n claims is gamma(2 (n - 1) + 5)."""
    count, dist = COUNTS[name]
    n, s = K[1:], np.array([9.0, 15.0, 25.0])
    weights = n * dist.pmf(n)
    exact = [np.sum(weights * (tail(A * (n - 1) + 5, v) - tail(A * n, v))) for v in s]
    got = spa.compound_sensitivity(count, spa.gamma(a=A), s, cgf=spa.gamma(a=5), order=2)
    np.testing.assert_allclose(got, exact, rtol=0.004)
    # The direction of the claims themselves changes nothing
    zero = spa.compound_sensitivity(count, spa.gamma(a=A), s, cgf=spa.gamma(a=A))
    np.testing.assert_allclose(zero, 0, atol=1e-10)


def test_at_most_one_claim():
    """N is 0 or 1: P(S > s) = p P(Y > s), so the derivative is p (1{x > s} - P(Y > s))."""
    got = spa.compound_sensitivity(spa.bernoulli(0.3), spa.gamma(a=A), 4.0, x=[3.0, 5.0], order=2)
    exact = 0.3 * (np.array([0.0, 1.0]) - sps.gamma(A).sf(4))
    np.testing.assert_allclose(got, exact, rtol=2e-3)


def test_atom_of_the_other_claims():
    """The tail jumps where s - x passes 0, by the probability of no other claims."""
    x = np.array([10 - 1e-9, 10 + 1e-9])
    got = spa.compound_sensitivity(spa.poisson(2), spa.gamma(a=A), 10.0, x=x, order=2)
    assert np.diff(got)[0] == pytest.approx(2 * np.exp(-2), rel=1e-3)


def test_arguments():
    n, y = spa.poisson(2), spa.gamma(a=A)
    s = pd.Series([10.0, 15.0], index=["a", "b"])
    got = spa.compound_sensitivity(n, y, s, x=5)
    assert isinstance(got, pd.Series) and list(got.index) == ["a", "b"]
    assert isinstance(spa.compound_sensitivity(n, y, 10.0, x=5.0), float)
    grid = spa.compound_sensitivity(n, y, np.array([[10.0], [15.0]]), x=[1.0, 5.0, 9.0])
    assert grid.shape == (2, 3)
    assert grid[1, 1] == pytest.approx(got["b"])
    with pytest.raises(ValueError, match="either x or cgf"):
        spa.compound_sensitivity(n, y, 10.0)
    with pytest.raises(ValueError, match="either x or cgf"):
        spa.compound_sensitivity(n, y, 10.0, x=1.0, cgf=y)
    with pytest.raises(TypeError, match="severity"):
        spa.compound_sensitivity(n, 2.0, 10.0, x=1.0)
