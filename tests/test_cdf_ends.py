"""The cdf at and next to the ends of a bounded support (TODO item 92)."""

import numpy as np
import pytest
import scipy.stats as sps

import spapprox as spa
from spapprox import MixtureSaddlePointApprox, UnivariateSaddlePointApprox

CORRECTIONS = pytest.mark.parametrize("correction", [1, 2])
ORDERS = pytest.mark.parametrize("order", [1, 2])


@CORRECTIONS
@ORDERS
@pytest.mark.parametrize(
    "cgf, dist, delta",
    [
        (spa.poisson(1.8), sps.poisson(1.8), 1),
        (spa.binomial(10, 0.5), sps.binom(10, 0.5), 1),
        (0.5 * spa.binomial(10, 0.3), sps.binom(10, 0.3), 0.5),
        (spa.bernoulli(0.3), sps.bernoulli(0.3), 1),
    ],
)
def test_lattice_cdf_is_exact_at_the_ends(cgf, dist, delta, correction, order):
    """``cdf(0, delta=1)`` of ``poisson(1.8)`` was 0.1587, exact 0.1653."""
    approx = UnivariateSaddlePointApprox(cgf)
    kwargs = {"delta": delta, "correction": correction, "order": order}
    n = dist.support()[1]
    k = np.array([0]) if np.isinf(n) else np.array([0, n - 1, n])
    np.testing.assert_allclose(approx.cdf(k * delta, **kwargs), dist.cdf(k), rtol=1e-7)
    np.testing.assert_allclose(
        approx.cdf(k * delta, tail="upper", **kwargs), dist.sf(k), rtol=1e-7
    )


@CORRECTIONS
def test_small_end_atoms_of_a_difference(correction):
    """The lower end was 7.2e-12, and the upper end 2.6e-6 with the second correction."""
    approx = UnivariateSaddlePointApprox(spa.binomial(10, 0.5) + -1 * spa.binomial(15, 0.3))
    kwargs = {"delta": 1, "correction": correction}
    assert approx.cdf(-15.0, **kwargs) == pytest.approx(0.5**10 * 0.3**15, rel=1e-7)
    assert approx.cdf(9.0, tail="upper", **kwargs) == pytest.approx(0.5**10 * 0.7**15, rel=1e-7)


@CORRECTIONS
def test_lattice_quantile_at_the_lower_end(correction):
    """The levels between the old and the exact cdf at 0 gave 1."""
    approx = UnivariateSaddlePointApprox(spa.poisson(1.8))
    q = [0.1, 0.16, 0.165, 0.166, 0.5]
    x = approx.ppf(q, delta=1, correction=correction)
    np.testing.assert_array_equal(x, sps.poisson(1.8).ppf(q))


@pytest.mark.parametrize("kwargs", [{}, {"backend": "BN"}, {"order": 2}])
def test_cdf_is_not_below_the_atom(kwargs):
    """``cdf(0.01)`` was 0.00640, below the atom ``exp(-5)`` at 0."""
    approx = UnivariateSaddlePointApprox(spa.compound_poisson(5, spa.exponential()))
    x, atom = np.geomspace(1e-6, 30, 200), np.exp(-5)
    lower, upper = approx.cdf(x, **kwargs), approx.cdf(x, tail="upper", **kwargs)
    assert np.all(lower >= atom * (1 - 1e-7))
    assert np.all(upper <= 1 - atom + 1e-9)
    np.testing.assert_allclose(lower + upper, 1, atol=1e-12)


def test_cdf_is_within_the_atoms_of_a_sample():
    approx = UnivariateSaddlePointApprox(spa.univariate_empirical([1.0, 2, 4, 7, 20]))
    x = np.linspace(1, 20, 400)[:-1]
    for tail in ("lower", "upper"):
        y = approx.cdf(x, tail=tail)
        assert np.all((y >= 0.2 - 1e-7) & (y <= 0.8 + 1e-7))


def test_quantiles_where_the_atom_covers_the_mean():
    """The search starts at the far end when the cdf at the mean is held at the atom."""
    cgf = spa.compound_poisson(0.3, spa.exponential())
    approx = UnivariateSaddlePointApprox(cgf)
    q = np.array([0.5, 0.74, 0.8, 0.9, 0.99, 0.999])
    x = np.asarray(approx.ppf(q))
    assert np.all(x[:2] == 0) and np.all(np.diff(x[1:]) > 0)
    np.testing.assert_allclose(approx.cdf(x[2:]), q[2:], rtol=1e-6)
    np.testing.assert_allclose(approx.ppf(1 - q[2:], tail="upper"), x[2:], rtol=1e-5)


@pytest.mark.parametrize("tail", ["lower", "upper"])
@pytest.mark.parametrize("delta", [None, 1])
def test_mixture_includes_the_atoms_of_its_components(tail, delta):
    """Without ``delta``, ``cdf(0)`` was 0; at the mean of a component it was below the atom."""
    pd, exposures = np.full(5, 0.002), np.array([1.0, 1.0, 1.0, 1.0, 200.0])
    mix = MixtureSaddlePointApprox.from_vasicek(exposures, pd, 0.2, nodes=8)
    atom = sum(w * c._end_atoms()[2] for w, c in zip(mix.weights, mix.components))
    assert atom == pytest.approx(0.990215443, rel=1e-6)
    exact = atom if tail == "lower" else 1 - atom
    assert mix.cdf(0.0, tail=tail, delta=delta) == pytest.approx(exact, rel=1e-6)
    y = mix.cdf(np.array([1.0, 2.0, 3.0, 50.0]), tail=tail, delta=delta)
    assert np.all(y >= atom - 1e-7) if tail == "lower" else np.all(y <= 1 - atom + 1e-7)


def test_mixture_of_components_given():
    """The same for components without a batched cdf."""
    mix = MixtureSaddlePointApprox([spa.binomial(3, 0.5), spa.poisson(1.0)], [0.4, 0.6])
    exact = 0.4 / 8 + 0.6 * np.exp(-1)
    assert mix.cdf(0.0) == pytest.approx(exact)
    assert mix.cdf(0.0, delta=1) == pytest.approx(exact)
    assert mix.cdf(-0.5) == 0
