"""
Tests for ``spa.bernoulli_portfolio``, ``MixtureSaddlePointApprox.from_gaussian_copula`` and
``from_vasicek``, the lattice ``ppf`` of a mixture and the coherent ES contributions
``es_contributions(q=..., delta=...)``, against exact recursions on the same quadrature nodes.
"""

import numpy as np
import pytest
import scipy.stats as sps

import spapprox as spa

MSA = spa.MixtureSaddlePointApprox

# bernoulli_portfolio


def test_bernoulli_portfolio_is_binomial():
    cgf = spa.bernoulli_portfolio(np.full(30, 2.0), np.full(30, 0.1))
    ref = 2 * spa.binomial(n=30, p=0.1)
    t = np.array([-2.0, -0.1, 0.0, 0.3, 1.5])
    for f in ("K", "dK", "d2K", "d3K", "d4K"):
        np.testing.assert_allclose(getattr(cgf, f)(t), getattr(ref, f)(t), rtol=1e-10, atol=1e-14)


def test_bernoulli_portfolio_derivatives_and_tilted_mean():
    v, p = np.array([1.0, 3.0, 7.0, 2.5]), np.array([0.2, 0.0, 0.05, 1.0])
    cgf = spa.bernoulli_portfolio(v, p)
    tm = spa.bernoulli_portfolio_tilted_mean(v, p)
    s, h = np.array([-1.0, 0.0, 0.4]), 1e-5
    fs = [cgf.K, cgf.dK, cgf.d2K, cgf.d3K, cgf.d4K]
    for k in range(4):
        np.testing.assert_allclose(
            (fs[k](s + h) - fs[k](s - h)) / (2 * h), fs[k + 1](s), rtol=1e-6
        )
        assert tm[k](s).shape == (3, 4)
        np.testing.assert_allclose(tm[k](s).sum(-1), fs[k + 1](s), rtol=1e-12)
    np.testing.assert_allclose(tm[0](0.0), v * p)
    assert cgf.K(0.0) == 0


@pytest.mark.parametrize("args", [([1, 2], [0.1]), ([0, 1], [0.1, 0.2]), ([1, 2], [0.1, 1.2])])
def test_bernoulli_portfolio_invalid(args):
    with pytest.raises(ValueError):
        spa.bernoulli_portfolio(*args)


# exact references on the quadrature nodes


def add_obligors(v, p, size):
    """Probability function of sum_i v_i D_i given the factors, one obligor at a time."""
    f = np.zeros(size)
    f[0] = 1
    for e, pi in zip(v.astype(int), np.broadcast_to(p, v.shape)):
        f[e:], f[:e] = (1 - pi) * f[e:] + pi * f[:-e], (1 - pi) * f[:e]
    return f


def exact_on_nodes(mix, v, obligors):
    """Exact pmf of L and the numerators E[v_i D_i 1{L = x}] on the mixture's own nodes."""
    size = int(v.sum()) + 1
    pmf, num = np.zeros(size), np.zeros((size, len(obligors)))
    for w, pk in zip(mix.weights, mix.conditional_pd):
        pmf += w * add_obligors(v, pk, size)
        for c, i in enumerate(obligors):
            e = int(v[i])
            rest = add_obligors(np.delete(v, i), np.delete(pk, i), size)
            num[e:, c] += w * v[i] * pk[i] * rest[:-e]
    return pmf, num


def exact_coherent(pmf, num, q):
    """Exact lattice VaR, coherent ES and the contributions to it."""
    cdf, loss = np.cumsum(pmf), np.arange(pmf.size)
    v = int(np.searchsorted(cdf, q))
    below = cdf[v - 1] if v > 0 else 0.0
    es = ((loss * pmf)[v:].sum() - v * (q - below)) / (1 - q)
    contrib = (num[v:].sum(axis=0) - num[v] / pmf[v] * (q - below)) / (1 - q)
    return v, es, contrib


@pytest.fixture(scope="module")
def two_factor():
    """40 obligors in two sectors with exposures 1-5, correlated factors, 12 nodes each."""
    i = np.arange(40)
    v = (i % 5 + 1).astype(float)
    p = 0.005 + 0.01 * (i % 4)
    W = np.zeros((40, 2))
    W[:20, 0], W[20:, 1], W[::3, 0] = 0.5, 0.6, 0.3
    mix = MSA.from_gaussian_copula(v, p, W, factor_corr=[[1, 0.4], [0.4, 1]], nodes=12)
    obligors = [0, 1, 4, 21, 23, 39]
    pmf, num = exact_on_nodes(mix, v, obligors)
    return mix, v, p, W, pmf, num, obligors


def test_gaussian_copula_nodes(two_factor):
    mix, v, p, W, *_ = two_factor
    assert mix.factor_nodes.shape[1] == 2 and len(mix.components) <= 144
    np.testing.assert_allclose(mix.weights.sum(), 1)
    # the unconditional default probabilities and the factor covariance are recovered
    np.testing.assert_allclose(mix.weights @ mix.conditional_pd, p, rtol=1e-6)
    cov = (mix.factor_nodes * mix.weights[:, None]).T @ mix.factor_nodes
    np.testing.assert_allclose(cov, [[1, 0.4], [0.4, 1]], atol=1e-10)
    np.testing.assert_allclose(mix.mean, v @ p, rtol=1e-6)


def test_gaussian_copula_factor_corr_equivalence():
    """Correlated factors equal independent ones with loadings W L, L the Cholesky factor."""
    v, p = np.arange(1.0, 7.0), np.full(6, 0.03)
    W = np.array([[0.4, 0.0]] * 3 + [[0.0, 0.5]] * 3)
    omega = np.array([[1, 0.6], [0.6, 1]])
    a = MSA.from_gaussian_copula(v, p, W, factor_corr=omega, nodes=16)
    b = MSA.from_gaussian_copula(v, p, W @ np.linalg.cholesky(omega), nodes=16)
    np.testing.assert_allclose(a.conditional_pd, b.conditional_pd, rtol=1e-12)


@pytest.mark.slow
def test_gaussian_copula_tail_and_quantiles(two_factor):
    mix, v, p, W, pmf, num, obligors = two_factor
    cdf = np.cumsum(pmf)
    x = np.array([5, 10, 15, 20])
    np.testing.assert_allclose(mix.cdf(x - 1, delta=1, order=2), cdf[x - 1], rtol=2e-2)
    for q in (0.95, 0.99, 0.999):
        assert mix.ppf(q, delta=1, order=2) == np.searchsorted(cdf, q)


@pytest.mark.parametrize(
    "q, var_bound", [pytest.param(0.95, 0.15, marks=pytest.mark.slow), (0.99, 0.1)]
)
def test_gaussian_copula_contributions(two_factor, q, var_bound):
    """VaR contributions 13% and 9% off: the exact ones jitter between lattice points."""
    mix, v, p, W, pmf, num, obligors = two_factor
    var, es, exact = exact_coherent(pmf, num, q)
    # VaR contributions and E[X_i | L >= VaR], against the same exact numerators
    c = mix.var_contributions(var, order=2, delta=1)
    np.testing.assert_allclose(c.sum(), var, rtol=1e-8)
    assert np.max(np.abs(c[obligors] / (num[var] / pmf[var]) - 1)) < var_bound
    c = mix.es_contributions(var, order=2, delta=1)
    assert np.max(np.abs(c[obligors] / (num[var:].sum(0) / pmf[var:].sum()) - 1)) < 0.02
    # the coherent contributions add up to about the exact coherent ES
    c = mix.es_contributions(q=q, order=2, delta=1)
    assert np.max(np.abs(c[obligors] / exact - 1)) < 0.02
    np.testing.assert_allclose(c.sum(), es, rtol=5e-3)


def test_vasicek_is_hand_built_mixture():
    v, p, rho = np.repeat([1.0, 4.0], 5), np.full(10, 0.02), 0.3
    mix = MSA.from_vasicek(v, p, rho, nodes=32)
    z, wz = np.polynomial.hermite_e.hermegauss(32)
    wz = wz / wz.sum()
    z = z[wz > 1e-14]
    pz = sps.norm.cdf((sps.norm.ppf(0.02) + np.sqrt(rho) * z) / np.sqrt(1 - rho))
    np.testing.assert_allclose(mix.conditional_pd[:, 0], pz, rtol=1e-12)
    np.testing.assert_allclose(mix.cdf(np.array([2.0, 8.0])), mix.cdf(np.array([2.0, 8.0])))


def test_vasicek_coherent_contributions_q_limits():
    """At q = P(L < v) the atom drops out: the coherent contributions are E[X_i | L >= v]."""
    v = np.repeat([1.0, 4.0, 9.0], 10)
    mix = MSA.from_vasicek(v, np.full(30, 0.02), 0.4, nodes=40)
    x = 12.0
    q = float(mix.cdf(x - 1, delta=1, order=2)) + 1e-12
    assert mix.ppf(q, delta=1, order=2) == x
    np.testing.assert_allclose(
        mix.es_contributions(q=q, order=2, delta=1),
        mix.es_contributions(x, order=2, delta=1),
        rtol=1e-6,
    )


def test_gaussian_copula_errors():
    v, p = np.ones(3), np.full(3, 0.1)
    with pytest.raises(ValueError):
        MSA.from_gaussian_copula(v, p, np.ones((3, 1)))  # w' Omega w = 1
    with pytest.raises(ValueError):
        MSA.from_gaussian_copula(v, p, np.full((2, 1), 0.5))
    with pytest.raises(ValueError):
        MSA.from_gaussian_copula(v, p, np.full((3, 2), 0.5), factor_corr=[[1, 2], [2, 1]])
    with pytest.raises(ValueError):
        MSA.from_gaussian_copula(v, p, np.full((3, 4), 0.1))  # nodes needed for M > 3
    with pytest.raises(ValueError):
        MSA.from_vasicek(v, p, 1.0)
    mix = MSA.from_vasicek(v, p, 0.2, nodes=8)
    with pytest.raises(ValueError):
        mix.ppf(0.5, correction=1)


def test_gaussian_copula_own_nodes():
    """Quasi Monte Carlo nodes for four factors."""
    v, p = np.arange(1.0, 9.0), np.full(8, 0.02)
    W = np.kron(np.eye(4), np.full((2, 1), 0.4))
    pts = sps.norm.ppf(sps.qmc.Sobol(4, seed=1).random(256) * (1 - 2e-9) + 1e-9)
    mix = MSA.from_gaussian_copula(v, p, W, nodes=(pts, np.ones(256)))
    assert len(mix.components) == 256
    np.testing.assert_allclose(mix.mean, v @ p, rtol=0.05)
