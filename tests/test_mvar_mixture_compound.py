"""
Tests for mixtures and compound sums of random vectors, ``spa.mixture`` and ``spa.compound``
with multivariate arguments. Linear combinations and marginals reduce to the univariate code,
which is tested against exact answers.
"""

import itertools

import numpy as np
import pytest
import scipy.stats as sps

import spapprox as spa
from spapprox import MultivariateCumulantGeneratingFunction as MCGF
from spapprox.cgf_base import _sym, _sym_outer, has_numdifftools

NAMES = ["K", "dK", "d2K", "d3K", "d4K"]
CUMULANTS = ["dK0", "d2K0", "d3K0", "d4K0"]


def _assert_same(a, b, t, rtol=1e-9):
    for name in NAMES:
        x, y = getattr(a, name)(t), getattr(b, name)(t)
        assert np.all(np.isfinite(y)), name
        atol = 1e-10 * np.max(np.abs(y))
        np.testing.assert_allclose(x, y, rtol=rtol, atol=atol, err_msg=name)
    for name in CUMULANTS:
        x, y = getattr(a, name), getattr(b, name)
        np.testing.assert_allclose(x, y, rtol=rtol, atol=1e-10 * np.max(np.abs(y)), err_msg=name)


def _normal(d, loc):
    A = np.random.default_rng(d).normal(size=(d, d))
    return spa.multivariate_norm(loc=np.full(d, loc), cov=A @ A.T + np.eye(d))


_MIXTURES = {
    "normals": lambda: ([_normal(2, 1.0), _normal(2, -3.0)], [0.8, 0.2]),
    "gamma_normal": lambda: (
        # A scaled component: its loc and scale should be applied once
        [0.5 * spa.bivariate_gamma(a=[0.7, 1.3, 2.1]) + 1, _normal(2, 0.5)],
        [0.3, 0.7],
    ),
    "three_dim": lambda: (
        [
            _normal(3, 1.0),
            MCGF.from_univariate(spa.gamma(a=2), spa.norm(), spa.poisson(2)),
            MCGF.from_univariate(spa.exponential(), spa.laplace(), spa.norm(loc=1)),
        ],
        [0.5, 0.3, 0.2],
    ),
}

_VECTOR_SEVERITY = {
    "poisson_gamma": lambda: (spa.poisson(3), 0.5 * spa.bivariate_gamma(a=[0.7, 1.3, 2.1])),
    "negbin_normal": lambda: (spa.negative_binomial(r=2, p=0.4), _normal(3, 0.5)),
    "binomial_independent": lambda: (
        spa.binomial(6, 0.3),
        MCGF.from_univariate(spa.gamma(a=2), spa.norm(loc=1)),
    ),
}

_VECTOR_COUNT = {
    "bivariate_poisson": lambda: (
        spa.bivariate_poisson(mu=[1.5, 2, 0.5]),
        [spa.gamma(a=2, scale=0.5), spa.norm(loc=1, scale=0.7)],
    ),
    "multinomial": lambda: (
        spa.multinomial(n=5, p=[0.2, 0.3, 0.4, 0.1]),
        [spa.gamma(a=2, scale=0.5), spa.norm(loc=1, scale=0.7), spa.exponential(scale=0.8)],
    ),
}


# Each case builds the cgf of a random vector
def _cases():
    for name, f in _MIXTURES.items():
        yield pytest.param(lambda f=f: spa.mixture(*f()), id=f"mixture-{name}")
    for group in (_VECTOR_SEVERITY, _VECTOR_COUNT):
        for name, f in group.items():
            yield pytest.param(lambda f=f: spa.compound(*f()), id=f"compound-{name}")
    yield pytest.param(
        lambda: spa.compound(*_VECTOR_SEVERITY["poisson_gamma"](), given_positive=True),
        id="compound-given_positive",
    )


def _points(d, n=3):
    return np.random.default_rng(1).uniform(-0.3, 0.2, size=(n, d))


@pytest.mark.parametrize(
    "ranks", [(1, 1), (2, 1), (1, 2), (1, 1, 1), (3, 1), (2, 2), (2, 1, 1), (1, 1, 2), (1,) * 4]
)
def test_sym_outer(ranks):
    """Against the sum over all permutations, divided by the number of equal terms."""
    rng = np.random.default_rng(0)
    d, batch = 3, 2
    tensors = {}
    for r in set(ranks):
        T = rng.normal(size=(batch,) + (d,) * r)
        tensors[r] = sum(
            np.transpose(T, (0, *(1 + np.array(p)))) for p in itertools.permutations(range(r))
        )
    val = _sym_outer(*[(tensors[r], r) for r in ranks])
    m = sum(ranks)
    perms = list(itertools.permutations(range(m)))
    blocks = np.split(np.arange(m), np.cumsum(ranks)[:-1])
    distinct = {tuple(sorted(tuple(sorted(p[i] for i in b)) for b in blocks)) for p in perms}
    expected = np.zeros((batch,) + (d,) * m)
    for k in range(batch):
        for idx in itertools.product(range(d), repeat=m):
            total = 0.0
            for p in perms:
                i = [idx[q] for q in p]
                total += np.prod([tensors[len(b)][(k, *[i[j] for j in b])] for b in blocks])
            expected[(k, *idx)] = total * len(distinct) / len(perms)
    np.testing.assert_allclose(val, expected, rtol=1e-12)


def test_sym_without_batch():
    T = np.arange(4.0).reshape(2, 2)
    np.testing.assert_allclose(
        _sym(np.multiply.outer([1.0, 2.0], T + T.T), (1, 2)).shape, (2,) * 3
    )


@pytest.mark.parametrize("case", _MIXTURES.values(), ids=_MIXTURES)
def test_mixture_ldot(case):
    """<a, X> for a mixture X is the mixture of the components' <a, X_i>."""
    cgfs, p = case()
    cgf = spa.mixture(cgfs, p)
    t = np.linspace(-0.3, 0.25, 4)
    for a in np.random.default_rng(2).uniform(-1, 1, size=(2, cgf.dim)):
        _assert_same(cgf.ldot(a), spa.mixture([c.ldot(a) for c in cgfs], p), t)
    _assert_same(cgf[0], spa.mixture([c[0] for c in cgfs], p), t)


def test_mixture_domain():
    """The domain is the intersection of the components' domains."""
    g1 = MCGF.from_univariate(spa.gamma(a=2, scale=2), spa.norm())
    g2 = MCGF.from_univariate(spa.norm(), spa.gamma(a=2, scale=4))
    cgf = spa.mixture([g1, g2], [0.5, 0.5])
    t = np.array([[0.4, 0.2], [0.6, 0.2], [0.4, 0.3]])
    np.testing.assert_array_equal(np.isfinite(cgf.K(t)), [True, False, False])


@pytest.mark.parametrize("given_positive", [False, True])
@pytest.mark.parametrize("case", _VECTOR_SEVERITY.values(), ids=_VECTOR_SEVERITY)
def test_vector_severity_ldot(case, given_positive):
    count, y = case()
    cgf = spa.compound(count, y, given_positive=given_positive)
    t = np.linspace(-0.15, 0.15, 4)
    for a in np.random.default_rng(2).uniform(-1, 1, size=(2, cgf.dim)):
        _assert_same(cgf.ldot(a), spa.compound(count, y.ldot(a), given_positive=given_positive), t)


def test_vector_severity_compound_poisson():
    y = spa.bivariate_gamma(a=[0.7, 1.3, 2.1])
    _assert_same(spa.compound_poisson(3, y), spa.compound(spa.poisson(3), y), _points(2))


def test_vector_severity_domain():
    """
    Negative binomial count and standard normal severities: finite for |t|^2 / 2 < -log(q), a
    disc, beyond which the cgf and its derivatives are NaN.
    """
    p = 0.4
    cgf = spa.compound(spa.negative_binomial(r=2, p=p), spa.multivariate_norm(dim=2))
    r = np.sqrt(-2 * np.log(1 - p))
    u = np.array([0.6, -0.8])
    for name in NAMES:
        f = getattr(cgf, name)
        assert np.all(np.isfinite(f(0.999 * r * u))), name
        assert np.all(np.isnan(f(1.001 * r * u))), name
    t = 0.95 * r * u
    np.testing.assert_allclose(cgf.dK_inv(cgf.dK(t)), t, rtol=1e-6)


def _common_shock(mu, y):
    """The common shock model as a sum of three independent compound Poisson vectors."""
    e = np.eye(2)
    both = MCGF.from_univariate(*y)
    return (
        spa.compound_poisson(mu[1], MCGF.from_univariate(y[0], y[0]).ldot(np.diag(e[0])))
        + spa.compound_poisson(mu[2], MCGF.from_univariate(y[1], y[1]).ldot(np.diag(e[1])))
        + spa.compound_poisson(mu[0], both)
    )


def test_common_shock():
    mu = [1.5, 2, 0.5]
    y = [spa.gamma(a=2, scale=0.5), spa.norm(loc=1, scale=0.7)]
    cgf = spa.compound(spa.bivariate_poisson(mu), y)
    _assert_same(cgf, _common_shock(mu, y), _points(2))
    t = np.linspace(-0.3, 0.3, 4)
    _assert_same(cgf[0], spa.compound_poisson(mu[0] + mu[1], y[0]), t)
    _assert_same(cgf[1], spa.compound_poisson(mu[0] + mu[2], y[1]), t)
    total = (
        spa.compound_poisson(mu[1], y[0])
        + spa.compound_poisson(mu[2], y[1])
        + spa.compound_poisson(mu[0], y[0] + y[1])
    )
    _assert_same(cgf.ldot(np.ones(2)), total, t)


def test_vector_count_multinomial():
    """
    A multinomial count of n trials is n i.i.d. draws of a mixture: with probability p_j a
    claim in line j only, and nothing with the last probability.
    """
    count, y = _VECTOR_COUNT["multinomial"]()
    cgf = spa.compound(count, y)
    p = np.array([0.2, 0.3, 0.4, 0.1])
    t = _points(3)

    def M(s):  # moment generating function of one draw, at a multiple s of t
        return p[-1] + sum(p[j] * np.exp(y[j].K(s * t[:, j])) for j in range(3))

    np.testing.assert_allclose(cgf.K(t), 5 * np.log(M(1)), rtol=1e-12)
    # K(s t) as a function of s, second derivative by central differences
    h = 1e-4
    num = 5 * (np.log(M(1 + h)) - 2 * np.log(M(1)) + np.log(M(1 - h))) / h**2
    np.testing.assert_allclose(np.einsum("nij,ni,nj->n", cgf.d2K(t), t, t), num, rtol=1e-5)
    s = np.linspace(-0.3, 0.2, 4)
    for j in range(3):
        _assert_same(cgf[j], spa.compound(spa.binomial(5, p[j]), y[j]), s)


def test_vector_count_dim_one():
    y = spa.gamma(a=2, scale=0.5)
    count = MCGF.from_univariate(spa.negative_binomial(r=2, p=0.4))
    cgf = spa.compound(count, [y])
    _assert_same(
        cgf[0], spa.compound(spa.negative_binomial(r=2, p=0.4), y), np.array([-0.5, 0.1, 0.3])
    )


def test_vector_count_domain():
    """A bounded count, and a severity with a bounded domain."""
    p = 0.4
    count = MCGF.from_univariate(spa.negative_binomial(r=2, p=p), spa.poisson(1))
    cgf = spa.compound(count, [spa.exponential(scale=2), spa.exponential(scale=4)])
    t = np.array([[p / 2 * 0.99, 0.24], [p / 2 * 1.01, 0.24], [0.0, 0.26]])
    np.testing.assert_array_equal(np.isfinite(cgf.K(t)), [True, False, False])


@pytest.mark.parametrize("make", _cases())
def test_shapes_and_symmetry(make):
    cgf = make()
    d = cgf.dim
    t = _points(d)
    for rank, name in enumerate(NAMES):
        f = getattr(cgf, name)
        batch = f(t)
        assert batch.shape == (3,) + (d,) * rank
        np.testing.assert_allclose(f(t[:1]), batch[:1], rtol=1e-12)
        for i in range(3):
            single = np.asarray(f(t[i]))
            assert single.shape == (d,) * rank
            np.testing.assert_allclose(single, batch[i], rtol=1e-10, atol=1e-12)
        for perm in itertools.permutations(range(rank)):
            np.testing.assert_allclose(
                np.transpose(batch, (0, *(1 + np.array(perm, dtype=int)))),
                batch,
                rtol=1e-10,
                atol=1e-12 * np.max(np.abs(batch)),
            )


@pytest.mark.parametrize("make", _cases())
def test_derivatives_by_differences(make):
    """Each derivative tensor against central differences of the one before it."""
    cgf = make()
    d, h = cgf.dim, 1e-4
    t = _points(d, n=1)[0]
    for lower, upper in zip(NAMES[:-1], NAMES[1:]):
        f = getattr(cgf, lower)
        num = np.stack([(f(t + h * e) - f(t - h * e)) / (2 * h) for e in np.eye(d)], axis=-1)
        val = getattr(cgf, upper)(t)
        np.testing.assert_allclose(
            val, num, rtol=1e-5, atol=1e-5 * np.max(np.abs(val)), err_msg=upper
        )


@pytest.mark.slow
@pytest.mark.skipif(not has_numdifftools, reason="No numdifftools")
@pytest.mark.parametrize("make", _cases())
def test_derivatives_numdifftools(make):
    import numdifftools as nd

    cgf = make()
    t = _points(cgf.dim, n=1)[0]
    np.testing.assert_allclose(cgf.dK(t), nd.Gradient(cgf.K)(t), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(cgf.d2K(t), nd.Hessian(cgf.K)(t), rtol=1e-5, atol=1e-7)


def _common_shock_gamma_cdf(x, mu, a, n_max=60):
    """Exact joint cdf for gamma(a_j) severities: a sum over the three Poisson counts."""
    n = np.arange(n_max)
    pmf = [sps.poisson.pmf(n, m) for m in mu]
    # F[j][n0, nj] is the cdf of line j given its counts
    total = n[:, None] + n[None, :]
    G = []
    for j in range(2):
        with np.errstate(invalid="ignore"):
            F = np.where(total > 0, sps.gamma.cdf(x[j], np.maximum(total, 1) * a[j]), 1.0)
        G.append(F @ pmf[1 + j])
    return np.sum(pmf[0] * G[0] * G[1])


@pytest.mark.parametrize("backend", ["KL", "Kolassa"])
def test_common_shock_joint_cdf(backend):
    mu, a = [4.0, 8.0, 6.0], [2.0, 1.0]
    cgf = spa.compound(spa.bivariate_poisson(mu), [spa.gamma(a=ai) for ai in a])
    approx = spa.BivariateSaddlePointApprox(cgf)
    m, s = cgf.dK0, np.sqrt(cgf.variance)
    for z in [(-1, -1), (0.5, -0.5), (1, 2), (2, 2)]:
        x = m + s * np.array(z)
        exact = _common_shock_gamma_cdf(x, mu, a)
        np.testing.assert_allclose(approx.cdf(x=x, backend=backend), exact, rtol=0.02)


def test_kl_cdf_outside_domain():
    """
    Negative binomial count: K is finite at the saddle point but infinite at (0, t_2), which one
    of the two orders of the KL approximation needs. The other is then used alone. Reference:
    12e6 simulated values, standard error below 2e-4.
    """
    y = spa.bivariate_gamma(a=[0.7, 1.3, 2.1])
    cgf = spa.compound(spa.negative_binomial(r=2, p=0.4), y, given_positive=True)
    approx = spa.BivariateSaddlePointApprox(cgf)
    for x, mc in [((3, 20), 0.2710), ((10, 10), 0.5898), ((30, 3), 0.1679)]:
        t = cgf.dK_inv(np.array(x, dtype=float))
        assert np.isfinite(cgf.K(t))
        assert np.isnan(cgf.K(np.array([0, t[1]]))) or np.isnan(cgf.K(np.array([t[0], 0])))
        val = approx.cdf(x=np.array(x, dtype=float), backend="KL")
        np.testing.assert_allclose(val, mc, rtol=0.01)


def test_invalid():
    y = spa.exponential()
    count = spa.bivariate_poisson()
    with pytest.raises(TypeError):
        spa.mixture([spa.multivariate_norm(dim=2), spa.multivariate_norm(dim=3)], [0.5, 0.5])
    with pytest.raises(TypeError):
        spa.compound(count, y)
    with pytest.raises(TypeError):
        spa.compound(count, spa.multivariate_norm(dim=2))
    with pytest.raises(ValueError):
        spa.compound(count, [y])
    with pytest.raises(NotImplementedError):
        spa.compound(count, [y, y], given_positive=True)
    with pytest.raises(NotImplementedError):
        spa.compound(-1 * spa.negative_binomial(r=2, p=0.4), spa.multivariate_norm(dim=2))
    with pytest.raises(TypeError):
        spa.compound("poisson", y)
