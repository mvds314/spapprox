"""The cdf next to an atom at an end of the support, which had a hump (TODO item 92)."""

import numpy as np
import pytest
import scipy.stats as sps

import spapprox as spa
from spapprox import UnivariateSaddlePointApprox

KWARGS = pytest.mark.parametrize("kwargs", [{}, {"order": 2}, {"backend": "BN"}])


def exact_cdf(x, mu, a):
    """The cdf of a Poisson(mu) sum of gamma variables with shape a."""
    n = np.arange(1, 200)[:, None]
    return np.exp(-mu) + np.sum(sps.poisson.pmf(n, mu) * sps.gamma.cdf(x, a * n), axis=0)


def compound(mu, a):
    return UnivariateSaddlePointApprox(spa.compound_poisson(mu, spa.gamma(a)))


@KWARGS
@pytest.mark.parametrize("mu, a", [(5, 1), (0.5, 1), (0.1, 1), (2, 3), (1, 0.3)])
def test_cdf_increases(mu, a, kwargs):
    """It went from 0.00775 at 0.001 to 0.00674 at 0.01 for 5 exponentials on average."""
    approx, x = compound(mu, a), np.append(0, np.geomspace(1e-6, 30, 1001))
    lower, upper = approx.cdf(x, **kwargs), approx.cdf(x, tail="upper", **kwargs)
    assert np.all(np.diff(lower) >= -1e-14)
    assert np.all(np.diff(upper) <= 1e-14)
    np.testing.assert_allclose(lower + upper, 1, atol=1e-12)
    assert lower[0] == pytest.approx(np.exp(-mu), rel=1e-5)


@pytest.mark.parametrize(
    "mu, a, rtol", [(5, 1, 0.13), (1, 1, 0.09), (0.3, 1, 0.055), (1, 3, 0.081)]
)
def test_cdf_is_closer_to_the_exact_one(mu, a, rtol):
    """The largest error was 16%, 16%, 14% and 8%."""
    x = np.geomspace(1e-5, 20, 150)
    np.testing.assert_allclose(compound(mu, a).cdf(x), exact_cdf(x, mu, a), rtol=rtol)
    assert compound(5, 1).cdf(0.001) == pytest.approx(exact_cdf(0.001, 5, 1)[0], rel=0.006)


def test_cdf_is_unchanged_away_from_the_hump():
    approx = compound(5, 1)
    x = np.array([0.1, 1.0, 5.0, 12.0, 30.0])
    formula = approx._cdf_formula(x, approx._dK_inv(x))
    np.testing.assert_array_equal(approx.cdf(x), formula)


def test_hump_at_the_upper_end():
    """The mirror image: an atom at 3, the largest value."""
    cgf = spa.compound_poisson(5, spa.exponential())
    plain, mirror = UnivariateSaddlePointApprox(cgf), UnivariateSaddlePointApprox(3 - cgf)
    x = np.geomspace(1e-5, 20, 50)
    np.testing.assert_allclose(mirror.cdf(3 - x, tail="upper"), plain.cdf(x), rtol=1e-7)


@pytest.mark.parametrize("scale", [1e-6, 1, 1e6])
@pytest.mark.parametrize(
    "cgf, expected",
    [
        (lambda: spa.compound_poisson(5, spa.exponential()), True),
        (lambda: spa.compound_poisson(0.1, spa.gamma(0.3)), True),
        (lambda: 3 - 2 * spa.compound_poisson(0.5, spa.gamma(4)), True),
        (lambda: spa.compound(spa.binomial(4, 0.3), spa.half_logistic()), True),
        (lambda: spa.compound_poisson(2, spa.exponential() + 1), False),
        (lambda: spa.univariate_empirical([1.0, 2, 4, 7, 20]), False),
        (lambda: spa.univariate_empirical(np.linspace(0, 1, 200) ** 2), False),
        (lambda: spa.poisson(5), False),
        (lambda: spa.binomial(10, 0.01), False),
        (lambda: spa.bernoulli_portfolio([1, 1, 1, 200], [0.002] * 4), False),
        (lambda: spa.exponential(), False),
    ],
)
def test_density_at_atom(cgf, expected, scale):
    """Only a cdf with a density next to its atom is flattened, not that of a discrete one."""
    assert UnivariateSaddlePointApprox(scale * cgf())._density_at_atom() == expected


def test_cdf_at_t_and_scalars():
    approx = compound(5, 1)
    t = np.array([-80.0, -20.0, -1.0, 0.2])
    x = approx.cgf.dK(t)
    np.testing.assert_allclose(approx.cdf(t=t), approx.cdf(x), rtol=1e-10)
    assert approx.cdf(float(x[0])) == pytest.approx(approx.cdf(x)[0], rel=1e-12)


@pytest.mark.parametrize("a", [0.16, 0.2, 0.3, 0.5])
@pytest.mark.parametrize("scale", [1e-6, 1, 1e6])
def test_atom_of_a_sum_with_small_shape(a, scale):
    """The atom was not found for shapes up to about 0.4, and cdf(0) was 0."""
    approx = UnivariateSaddlePointApprox(spa.compound_poisson(1, spa.gamma(a, scale=scale)))
    assert approx.cdf(0.0) == pytest.approx(np.exp(-1), rel=1e-5)
    assert approx.ppf(0.3) == 0


@pytest.mark.parametrize(
    "cgf",
    [
        lambda: spa.gamma(0.002),
        lambda: spa.beta(0.01, 0.01),
        lambda: spa.gamma(0.05) + spa.gamma(0.1, scale=100),
        lambda: spa.compound_poisson(1, spa.gamma(0.3), given_positive=True),
    ],
)
def test_no_atom_where_the_density_is_infinite(cgf):
    assert UnivariateSaddlePointApprox(cgf())._end_atoms()[2:] == (0, 0)
