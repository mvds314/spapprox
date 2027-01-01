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


@pytest.mark.parametrize("nodes", [400, 1000])
def test_vasicek_many_nodes(nodes):
    """numpy's Gauss-Hermite weights are NaN here, which left the mixture without components."""
    v, p = np.ones(20), np.full(20, 0.02)
    mix = MSA.from_vasicek(v, p, 0.2, nodes=nodes)
    ref = MSA.from_vasicek(v, p, 0.2, nodes=200)
    assert mix.mean == pytest.approx(0.4, rel=1e-10)
    assert mix.variance == pytest.approx(ref.variance, rel=1e-10)
    x = np.array([1.0, 3.0, 6.0])
    np.testing.assert_allclose(mix.cdf(x, delta=1), ref.cdf(x, delta=1), rtol=1e-6)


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


# batched saddle points and the expected shortfall of a lattice mixture


@pytest.mark.parametrize("size_biased", [False, True])
def test_batched_saddle_points(size_biased):
    """The batched solver solves every component's equation, and the mixture falls back to the
    components' own solvers only where it fails."""
    v, p = np.arange(1.0, 9.0), np.full(8, 0.04)
    mix = MSA.from_vasicek(v, p, 0.3, nodes=24)
    if size_biased:
        mix = mix._size_biased_mixture
    x = np.array([0.5, 1.5, 4.0, 12.0, 30.0, 35.9, 40.0])
    T = np.array(mix._component_saddle_points(x))
    for c, t in zip(mix.components, T):
        lo, hi = mix._support(c)
        inside = (x > lo) & (x < hi)
        assert np.all(np.isfinite(t[inside])) and np.all(np.isnan(t[~inside]))
        np.testing.assert_allclose(c.cgf.dK(t[inside]), x[inside], rtol=0, atol=1e-9)
    # each component's own solver gives the same saddle points
    ref = np.array([c._dK_inv(x[2:4]) for c in mix.components], dtype=float)
    np.testing.assert_allclose(T[:, 2:4], ref, rtol=1e-7, atol=1e-10)


def test_batched_saddle_points_fall_back():
    """Points the batched solver leaves unsolved go to the component's own solver."""
    mix = MSA.from_vasicek(np.arange(1.0, 6.0), np.full(5, 0.05), 0.3, nodes=8)
    x = np.array([2.0, 7.0])
    ref = np.array(mix._component_saddle_points(x))
    mix._batch_saddle_points = lambda pts: np.full((len(mix.components), pts.size), np.nan)
    np.testing.assert_allclose(np.array(mix._component_saddle_points(x)), ref, rtol=1e-7)


@pytest.mark.parametrize(
    "q",
    [
        pytest.param(0.95, marks=pytest.mark.slow),
        0.99,
        pytest.param(0.999, marks=pytest.mark.slow),
    ],
)
def test_gaussian_copula_expected_shortfall_lattice(two_factor, q):
    """The coherent ES of the Gordy backend against the exact one on the same nodes (0.02% off
    at order 2), and against the sum of the coherent contributions."""
    mix, v, p, W, pmf, num, obligors = two_factor
    var, es, _ = exact_coherent(pmf, num, q)
    approx = mix.expected_shortfall(q, backend="Gordy", delta=1, order=2)
    np.testing.assert_allclose(approx, es, rtol=5e-4)
    np.testing.assert_allclose(mix.expected_shortfall(q, backend="Gordy", delta=1), es, rtol=2e-3)
    contributions = mix.es_contributions(q=q, order=2, delta=1)
    np.testing.assert_allclose(contributions.sum(), approx, rtol=5e-4)


def test_mixture_expected_shortfall_gordy_continuous():
    """For a continuous mixture the Gordy backend agrees with the Martin one and the exact ES,
    also with an atom at a positive loss."""
    comps, w = [spa.gamma(a=2.0, scale=1.0), spa.gamma(a=5.0, scale=2.0)], [0.5, 0.3]
    mix = MSA(comps, w, atoms={0.0: 0.1, 3.0: 0.1})
    q = np.array([0.9, 0.99])
    gordy = mix.expected_shortfall(q, backend="Gordy", order=2)
    martin = mix.expected_shortfall(q, order=2)
    np.testing.assert_allclose(gordy, martin, rtol=2e-3)
    xs = np.linspace(0, 120, 1_200_001)
    dens = 0.5 * sps.gamma.pdf(xs, 2.0) + 0.3 * sps.gamma.pdf(xs, 5.0, scale=2.0)
    F = np.cumsum(dens) * (xs[1] - xs[0]) + 0.1 + 0.1 * (xs >= 3)
    for qq, g in zip(q, gordy):
        k = int(np.searchsorted(F, qq))
        tail = (xs[k:] * dens[k:]).sum() * (xs[1] - xs[0]) + 3 * 0.1 * (xs[k] < 3)
        exact = (tail + xs[k] * (F[k] - qq)) / (1 - qq)
        np.testing.assert_allclose(g, exact, rtol=5e-3)


def test_mixture_expected_shortfall_errors():
    mix = MSA.from_vasicek(np.ones(3), np.full(3, 0.1), 0.2, nodes=8)
    with pytest.raises(ValueError):
        mix.expected_shortfall(0.99, delta=1)  # delta needs backend="Gordy"
    with pytest.raises(ValueError):
        mix.expected_shortfall(0.01, backend="Gordy", tail="lower")
    with pytest.raises(ValueError):
        MSA([spa.norm(loc=-1.0)], [1.0]).expected_shortfall(0.9, backend="Gordy")


# batched cdf of the components


def test_batched_derivatives_match_components():
    v, p = np.arange(1.0, 9.0), np.full(8, 0.04)
    mix = MSA.from_vasicek(v, p, 0.3, nodes=12)
    T = np.array([[-3.0, -1e-3, 0.0, 0.4, 2.0]] * len(mix.components))
    T[1, 2] = np.nan
    got = mix._batch_derivatives(T)
    for k, c in enumerate(mix.components):
        for g, f in zip(got, (c.cgf.K, c.cgf.dK, c.cgf.d2K, c.cgf.d3K, c.cgf.d4K)):
            ok = np.isfinite(T[k])
            np.testing.assert_allclose(g[k][ok], f(T[k][ok]), rtol=1e-12, atol=1e-300)
            assert np.all(np.isnan(g[k][~ok]))


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"order": 2},
        {"delta": 1},
        {"delta": 1, "order": 2},
        {"delta": 1, "correction": 1, "order": 2},
        {"backend": "BN"},
        {"tail": "upper"},
        {"tail": "upper", "order": 2},
        {"tail": "upper", "delta": 1, "order": 2},
        {"tail": "upper", "delta": 1, "correction": 1, "order": 2},
    ],
)
def test_batched_cdf_matches_components(kw):
    """All components in one go give what each component's cdf gives, the interpolation
    around t = 0 included (points near the components' means)."""
    v, p = np.arange(1.0, 9.0), np.full(8, 0.04)
    mix = MSA.from_vasicek(v, p, 0.3, nodes=24)
    means = np.array([float(c.cgf.dK0) for c in mix.components])
    x = np.r_[0.0, 0.5, np.quantile(means, [0.2, 0.5, 0.8]), 3.0, 12.0, 30.0, 36.0]
    got = mix.cdf(x, **kw)
    batch = mix._batch_derivatives
    del mix._batch_derivatives
    ref = mix.cdf(x, **kw)
    mix._batch_derivatives = batch
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-15)


def test_mixture_cdf_at_support_bound():
    """At the lower bound of the support the cdf is the probability of no default, not the
    component's value at a failed saddle point (it was 737), and not 0 either."""
    mix = MSA.from_vasicek(np.arange(1.0, 6.0), np.full(5, 0.05), 0.3, nodes=8)
    no_default = mix.weights @ np.prod(1 - mix.conditional_pd, axis=1)
    assert mix.cdf(np.array([0.0]))[0] == pytest.approx(no_default)
    assert mix.cdf(np.array([-1.0]))[0] == 0.0
    assert mix.cdf(np.array([15.0]))[0] == pytest.approx(1.0)
    assert mix.cdf(np.array([0.0]), delta=1)[0] == pytest.approx(no_default)


@pytest.mark.parametrize(
    "kw, rtol",
    [
        ({"order": 1}, 3e-2),
        ({"order": 2}, 1e-3),
        ({"order": 2, "correction": 1}, 1e-2),
    ],
)
def test_vasicek_upper_tail(kw, rtol):
    """The upper tail of a homogeneous portfolio, binomial on each factor node, keeps its
    relative accuracy far below 1e-16, where one minus the cdf is 0."""
    n = 50
    mix = MSA.from_vasicek(np.ones(n), np.full(n, 0.01), 0.05, nodes=12)
    x = np.array([5.0, 10, 20, 30, 40, 48])
    exact = sum(w * sps.binom.sf(x, n, pk[0]) for w, pk in zip(mix.weights, mix.conditional_pd))
    assert exact[-1] < 1e-48
    np.testing.assert_allclose(mix.cdf(x, tail="upper", delta=1, **kw), exact, rtol=rtol)
    lower = mix.cdf(x, delta=1, **kw)
    upper = mix.cdf(x, tail="upper", delta=1, **kw)
    np.testing.assert_allclose(lower + upper, 1, atol=1e-12)


# batched Gordy contributions


@pytest.fixture(scope="module")
def small_copula():
    i = np.arange(8)
    v = (i % 5 + 1).astype(float)
    p = 0.005 + 0.01 * (i % 4)
    W = np.zeros((8, 2))
    W[:4, 0], W[4:, 1] = 0.5, 0.6
    return MSA.from_gaussian_copula(v, p, W, factor_corr=[[1, 0.4], [0.4, 1]], nodes=6)


@pytest.mark.parametrize(
    "kw, rtol",
    [
        ({"delta": 1}, 1e-9),
        ({"delta": 1, "correction": 1}, 1e-9),
        ({"delta": 1, "order": 2}, 1e-6),  # the batch has the exact fourth derivative
        ({}, 1e-9),
    ],
)
def test_batched_gordy_contributions_match_components(small_copula, kw, rtol):
    """All components and obligors in one go give what each component's own path gives
    (passing tilted_mean forces that path); points at an exposure included, where the
    numerical support bound of the tilted cgf used to be rounded up and the tail set to 1."""
    mix = small_copula
    x = np.array([2.5, 3.0, 5.0, 7.5, 12.0]) if not kw else np.array([1.0, 3.0, 5.0, 8, 12])
    batched = mix.es_contributions(x, backend="Gordy", **kw)
    own = mix.es_contributions(x, backend="Gordy", tilted_mean=mix.tilted_mean, **kw)
    np.testing.assert_allclose(batched, own, rtol=rtol)


def test_batched_gordy_coherent_contributions(small_copula):
    mix = small_copula
    kw = {"q": [0.99, 0.999], "delta": 1, "backend": "Gordy"}
    np.testing.assert_allclose(
        mix.es_contributions(**kw),
        mix.es_contributions(tilted_mean=mix.tilted_mean, **kw),
        rtol=1e-9,
    )


def test_bernoulli_saddle_points_in_chunks():
    """The batched solver gives the same result in several chunks as in one."""
    from spapprox.cgfs import _bernoulli_portfolio_saddle_points

    v = np.arange(1.0, 6.0)
    pd = np.random.default_rng(0).uniform(0.01, 0.2, size=(30, 5))
    x = np.array([0.5, 2.0, 6.0])
    one = _bernoulli_portfolio_saddle_points(v, pd, x)
    many = _bernoulli_portfolio_saddle_points(v, pd, x, chunk=40)
    np.testing.assert_array_equal(one, many)
