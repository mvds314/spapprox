"""
Tests for ``MixtureSaddlePointApprox.var_contributions`` and ``es_contributions``: a mixture of
normal portfolios, where every step is exact, and the Vasicek credit portfolio of
``examples/example_credit_portfolio_es.py`` against an exact recursion on the same quadrature
nodes.
"""

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps

import spapprox as spa

# A mixture of normal portfolios


def normal_mixture():
    """Two normal portfolios of three parts, with means m_k and covariances S_k, mixed."""
    means = [np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.0, 4.0])]
    A = np.array([[1.0, 0.2, 0.0], [0.3, 1.0, 0.5], [0.0, 0.4, 2.0]])
    covs = [A @ A.T, 2 * A @ A.T + np.eye(3)]
    weights = np.array([0.7, 0.3])
    comps, tms = [], []
    for m, S in zip(means, covs):
        c = S.sum(axis=1)  # Cov(X_i, L)
        comps.append(spa.norm(loc=m.sum(), scale=np.sqrt(c.sum())))
        tms.append(
            [
                lambda s, m=m, c=c: (
                    np.multiply.outer(np.ones(np.shape(s)), m) + np.multiply.outer(s, c)
                ),
                lambda s, c=c: np.multiply.outer(np.ones(np.shape(s)), c),
                lambda s: np.zeros(np.shape(s) + (3,)),
            ]
        )
    return spa.MixtureSaddlePointApprox(comps, weights), tms, means, covs, weights


def normal_mixture_exact(x, means, covs, weights):
    """Exact E[X_i | L = x] and E[X_i | L >= x] of the normal mixture."""
    num_v, den_v, num_e, den_e = 0.0, 0.0, 0.0, 0.0
    for m, S, w in zip(means, covs, weights):
        c = S.sum(axis=1)
        mu, sd = m.sum(), np.sqrt(c.sum())
        z = (x - mu) / sd
        f, P = sps.norm.pdf(z) / sd, sps.norm.sf(z)
        num_v = num_v + w * f * (m + c / sd * z)
        den_v = den_v + w * f
        num_e = num_e + w * (m * P + c / sd * sps.norm.pdf(z))
        den_e = den_e + w * P
    return num_v / den_v, num_e / den_e


@pytest.mark.parametrize("order", [1, 2])
def test_normal_mixture_is_exact(order):
    mix, tms, means, covs, weights = normal_mixture()
    for x in (0.0, 5.0, 12.0):
        var_ex, es_ex = normal_mixture_exact(x, means, covs, weights)
        np.testing.assert_allclose(mix.var_contributions(x, tms, order=order), var_ex, rtol=1e-8)
        np.testing.assert_allclose(mix.es_contributions(x, tms, order=order), es_ex, rtol=1e-6)


def test_normal_mixture_lower_tail_and_shapes():
    mix, tms, means, covs, weights = normal_mixture()
    x = np.array([2.0, 6.0])
    lower = mix.es_contributions(x, tms, tail="lower")
    upper = mix.es_contributions(x, tms)
    # E[X 1{L <= x}] + E[X 1{L >= x}] = E[X]
    F = np.asarray(mix.cdf(x))[:, None]
    mean = sum(w * m for w, m in zip(weights, means))
    np.testing.assert_allclose(lower * F + upper * (1 - F), np.tile(mean, (2, 1)), rtol=1e-6)
    assert upper.shape == (2, 3)
    assert mix.var_contributions(5.0, tms).shape == (3,)
    s = pd.Series([5.0, 8.0], index=["a", "b"])
    out = mix.es_contributions(s, tms)
    assert isinstance(out, pd.DataFrame) and list(out.index) == ["a", "b"]
    # Euler: the contributions add up to the tail mean
    np.testing.assert_allclose(
        upper.sum(axis=1), mix.partial_expectation(x, "upper") / (1 - F[:, 0])
    )


def test_normal_mixture_q():
    mix, tms, *_ = normal_mixture()
    q = np.array([0.9, 0.99])
    np.testing.assert_allclose(
        mix.es_contributions(q=q, tilted_mean=tms),
        mix.es_contributions(mix.ppf(q), tms),
        rtol=1e-10,
    )


def test_mixture_contributions_errors():
    mix, tms, *_ = normal_mixture()
    with pytest.raises(ValueError):
        mix.es_contributions(5.0, tms[:1])
    with pytest.raises(ValueError):
        mix.var_contributions(5.0, [tms[0][:1], tms[1][:1]])
    with pytest.raises(ValueError):
        mix.es_contributions(5.0, tms, q=0.9)
    with pytest.raises(ValueError):
        mix.es_contributions(q=0.9, tilted_mean=tms, delta=1)
    with pytest.raises(ValueError):
        mix.es_contributions(5.0, tms, backend="Gordy", tail="lower")
    atoms = spa.MixtureSaddlePointApprox([spa.norm()], [0.5], atoms={0.0: 0.5})
    with pytest.raises(ValueError):
        atoms.var_contributions(1.0, [tms[0]])


# The Vasicek model


def bernoulli_sum(v, p):
    """The cgf of sum_i v_i B_i, with independent B_i ~ Bernoulli(p)."""

    def cumulant(t, k):
        w = 1 / (1 + np.exp(-(np.multiply.outer(np.asarray(t, dtype=float), v) + logit)))
        kappa = [w, w * (1 - w), w * (1 - w) * (1 - 2 * w), w * (1 - w) * (1 - 6 * w * (1 - w))]
        return (kappa[k - 1] * v**k).sum(-1)

    logit = np.log(p) - np.log1p(-p)
    return spa.UnivariateCumulantGeneratingFunction(
        lambda t: np.logaddexp(np.log1p(-p), np.log(p) + np.multiply.outer(t, v)).sum(-1),
        dK=lambda t: cumulant(t, 1),
        d2K=lambda t: cumulant(t, 2),
        d3K=lambda t: cumulant(t, 3),
        d4K=lambda t: cumulant(t, 4),
    )


def bernoulli_tilted_mean(v, p):
    """Tilted means v_i P~(B_i = 1) of the obligor losses and three derivatives."""
    logit = np.log(p) - np.log1p(-p)

    def derivative(k):
        def g(s):
            w = 1 / (1 + np.exp(-(np.multiply.outer(np.asarray(s, dtype=float), v) + logit)))
            kappa = [
                w,
                w * (1 - w),
                w * (1 - w) * (1 - 2 * w),
                w * (1 - w) * (1 - 6 * w * (1 - w)),
            ]
            return kappa[k] * v ** (k + 1)

        return g

    return [derivative(k) for k in range(4)]


def add_obligors(v, p, size):
    """Probability function of sum_i v_i B_i, adding one obligor at a time."""
    f = np.zeros(size)
    f[0] = 1
    for e in v.astype(int):
        f[e:], f[:e] = (1 - p) * f[e:] + p * f[:-e], (1 - p) * f[:e]
    return f


@pytest.fixture(scope="module")
def vasicek():
    """
    Kwok and Zheng's Table 5.1 portfolio (exposures 1, 4, 9, 16, 25, twenty each, p = 0.01,
    asset correlation 0.5) as a mixture over 64 Gauss-Hermite nodes of the factor, with the
    exact loss distribution and contribution numerators E[X_i 1{L = x}] on the same nodes, one
    obligor per exposure class.
    """
    v = np.repeat([1, 4, 9, 16, 25.0], 20)
    p, rho = 0.01, 0.5
    z, wz = np.polynomial.hermite_e.hermegauss(64)
    wz = wz / wz.sum()
    z, wz = z[wz > 1e-16], wz[wz > 1e-16]
    pz = sps.norm.cdf((sps.norm.ppf(p) - np.sqrt(rho) * z) / np.sqrt(1 - rho))
    mix = spa.MixtureSaddlePointApprox([bernoulli_sum(v, pj) for pj in pz], wz)
    tms = [bernoulli_tilted_mean(v, pj) for pj in pz]
    size, classes = int(v.sum()) + 1, [0, 20, 40, 60, 80]
    pmf, num = np.zeros(size), np.zeros((size, len(classes)))
    for pj, wj in zip(pz, wz):
        pmf += wj * add_obligors(v, pj, size)
        for c, i in enumerate(classes):
            e = int(v[i])
            num[e:, c] += wj * v[i] * pj * add_obligors(np.delete(v, i), pj, size)[:-e]
    return mix, tms, pmf, num, classes


def test_vasicek_var_contributions(vasicek):
    """At the 99% VaR 194: 1.8% at order 1, 1% at order 2; they add up to the VaR."""
    mix, tms, pmf, num, classes = vasicek
    x = int(np.searchsorted(np.cumsum(pmf), 0.99))
    exact = num[x] / pmf[x]
    for order, bound in ((1, 0.02), (2, 0.011)):
        c = mix.var_contributions(x, tms, order=order)
        assert np.max(np.abs(c[classes] / exact - 1)) < bound
        np.testing.assert_allclose(c.sum(), x, rtol=1e-8)
        np.testing.assert_allclose(mix.var_contributions(x, tms, order=order, delta=1), c)


def vasicek_es_exact(pmf, num, q):
    x = int(np.searchsorted(np.cumsum(pmf), q))
    return x, num[x:].sum(axis=0) / pmf[x:].sum()


@pytest.mark.parametrize("q, bound", [(0.95, 0.01), (0.99, 1e-3)])
def test_vasicek_es_contributions(vasicek, q, bound):
    """E[X_i | L >= VaR], lattice: 0.8% at the 95% VaR, 0.01% at 99%; continuous 0.3%."""
    mix, tms, pmf, num, classes = vasicek
    x, exact = vasicek_es_exact(pmf, num, q)
    c = mix.es_contributions(x, tms, order=2, delta=1)
    assert np.max(np.abs(c[classes] / exact - 1)) < bound
    for order in (1, 2):
        c = mix.es_contributions(x, tms, order=order)
        assert np.max(np.abs(c[classes] / exact - 1)) < 4e-3


@pytest.mark.slow
@pytest.mark.parametrize("q, bound", [(0.95, 0.01), (0.99, 1e-3)])
def test_vasicek_es_contributions_gordy(vasicek, q, bound):
    """Gordy's form, as accurate as the lattice Martin form, but one search per obligor."""
    mix, tms, pmf, num, classes = vasicek
    x, exact = vasicek_es_exact(pmf, num, q)
    c = mix.es_contributions(x, tms, order=2, delta=1, backend="Gordy")
    assert np.max(np.abs(c[classes] / exact - 1)) < bound
