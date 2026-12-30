"""
Tests for ``MultivariateMixtureSaddlePointApprox.var_contributions`` and ``es_contributions``.

With gamma severities of a common scale the exact contributions are sums over the counts: given
the counts, each line's loss is a gamma variable and the total is gamma too, so
``E[X_j | L = x] = x a_j k_j / sum_i a_i k_i``. A mixture of normal vectors with an atom is exact
at every step.
"""

import itertools

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps

import spapprox as spa

MVMixture = spa.MultivariateMixtureSaddlePointApprox

MU = np.array([0.5, 1.0, 0.7])  # common claims, line 1 only, line 2 only
SHAPES = np.array([2.0, 1.5])


@pytest.fixture(scope="module")
def lines():
    count = spa.bivariate_poisson(MU)
    return MVMixture.from_compound(count, [spa.gamma(a=a) for a in SHAPES])


def _counts(n_max=30):
    """The bivariate Poisson counts (k_1, k_2) and their probabilities."""
    n = np.arange(n_max)
    pmf = [sps.poisson.pmf(n, m) for m in MU]
    k, w = [], []
    for i, j in itertools.product(n, n):
        q = sum(pmf[0][c] * pmf[1][i - c] * pmf[2][j - c] for c in range(min(i, j) + 1))
        if q > 1e-18:
            k.append((i, j))
            w.append(q)
    return np.array(k), np.array(w)


def _exact(x, k, w, shapes):
    """Exact E[X | L = x], E[X | L >= x] and E[L | L >= x], for x > 0."""
    a = k * shapes
    S = a.sum(axis=1)
    pos = S > 0
    a, S, w = a[pos], S[pos], w[pos]
    f = w * sps.gamma.pdf(x, S)
    var = x * (f @ (a / S[:, None])) / f.sum()
    P = w @ sps.gamma.sf(x, S)
    es = (w * sps.gamma.sf(x, S + 1)) @ a / P
    return var, es


@pytest.mark.parametrize("order, rtol_var, rtol_es", [(1, 0.025, 0.015), (2, 0.004, 0.0015)])
def test_against_exact(lines, order, rtol_var, rtol_es):
    k, w = _counts()
    for x in (4.0, 17.3):
        var, es = _exact(x, k, w, SHAPES)
        np.testing.assert_allclose(lines.var_contributions(x, order=order), var, rtol=rtol_var)
        np.testing.assert_allclose(lines.es_contributions(x, order=order), es, rtol=rtol_es)


@pytest.mark.slow
@pytest.mark.parametrize("order, rtol", [(1, 0.025), (2, 0.003)])
def test_against_exact_far_in_the_tail(lines, order, rtol):
    k, w = _counts()
    x = np.array([10.4, 23.4, 30.0])
    exact = [_exact(xx, k, w, SHAPES) for xx in x]
    np.testing.assert_allclose(
        lines.var_contributions(x, order=order), [e[0] for e in exact], rtol=rtol
    )
    np.testing.assert_allclose(
        lines.es_contributions(x, order=order), [e[1] for e in exact], rtol=rtol
    )


def test_euler(lines):
    x = np.array([0.0, 2.0, 9.0])
    np.testing.assert_allclose(lines.var_contributions(x, order=2).sum(axis=1), x, atol=1e-10)


@pytest.mark.slow
def test_euler_at_the_value_at_risk(lines):
    c = lines.es_contributions(q=0.99)
    es = lines.ldot([1, 1]).expected_shortfall(0.99, backend="Martin")
    np.testing.assert_allclose(c.sum(), es, rtol=1e-10)


def test_atom_at_zero(lines):
    """P(L = 0) = exp(-2.2): no claims at all."""
    p0 = np.exp(-MU.sum())
    np.testing.assert_allclose(lines.var_contributions(0.0), [0, 0], atol=0)
    # At a level within the atom the value at risk is 0 and the tail is all of L, but the
    # part of the atom below the level is left out: ES_q = E[X] / (1 - q)
    mean = MU[0] + MU[1:]
    mean = mean * SHAPES
    for q in (0.05, p0 - 1e-3):
        assert lines.ldot([1, 1]).ppf(q) == 0.0
        np.testing.assert_allclose(lines.es_contributions(q=q), mean / (1 - q), rtol=1e-8)
    # E[X | L >= 0] is the mean; E[X | L <= 0] the atom
    np.testing.assert_allclose(lines.es_contributions(0.0), mean, rtol=1e-8)
    np.testing.assert_allclose(lines.es_contributions(0.0, tail="lower"), [0, 0], atol=0)


def test_ppf_is_the_atom():
    approx = spa.MixtureSaddlePointApprox.from_compound(spa.poisson(1), spa.gamma(a=2))
    assert approx.ppf(0.2) == 0.0
    approx = spa.MixtureSaddlePointApprox([spa.norm()], [0.75], atoms={2.0: 0.25})
    assert approx.ppf(0.8) == 2.0


@pytest.mark.parametrize(
    "order, rtol", [(1, 0.015), pytest.param(2, 0.003, marks=pytest.mark.slow)]
)
def test_gordy(lines, order, rtol):
    """Lines without claims have mean zero in their components: they contribute nothing."""
    martin = lines.es_contributions([0.0, 17.3], order=order)
    gordy = lines.es_contributions([0.0, 17.3], order=order, backend="Gordy")
    np.testing.assert_allclose(gordy, martin, rtol=rtol)


def test_lower_tail(lines):
    """The lower tail and the upper tail add up to the mean."""
    x = 6.0
    P = float(lines.ldot([1, 1]).cdf(x, order=2))
    lower = lines.es_contributions(x, tail="lower", order=2)
    upper = lines.es_contributions(x, order=2)
    mean = (MU[0] + MU[1:]) * SHAPES
    np.testing.assert_allclose(P * lower + (1 - P) * upper, mean, rtol=2e-3)


def test_weights(lines):
    """A zero weight keeps the coordinate; the Euler sum only counts the weighted ones."""
    c = lines.var_contributions(5.0, weights=[1, 0], order=2)
    assert c[0] == pytest.approx(5.0, rel=1e-10)
    assert 0 < c[1] < 5
    x = 20.0
    e = lines.es_contributions(x, weights=[2, 0.5])
    L = lines.ldot([2, 0.5])
    es = L.partial_expectation(x, tail="upper") / L.cdf(x, tail="upper")
    assert e @ [2, 0.5] == pytest.approx(es, rel=1e-10)


def _normal_with_atom():
    """75% a normal vector, 25% an atom at (2, 1)."""
    m, S = np.array([1.0, 0.0]), np.array([[1.0, 0.5], [0.5, 4.0]])
    comp = spa.multivariate_norm(loc=m, cov=S)
    return MVMixture([comp], [0.75], atoms={(2.0, 1.0): 0.25}), m, S


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("w", [[1.0, 1.0], [1.0, -0.5]])
def test_normal_with_atom(order, w):
    approx, m, S = _normal_with_atom()
    w = np.array(w)
    a, mu, c = 2.0 * w[0] + w[1], m @ w, S @ w
    sd = np.sqrt(w @ c)
    # Away from the atom the normal part alone; at the atom the atom
    x = np.array([a + 1, a - 1.5, a])
    var = m + np.outer((x - mu) / sd**2, c)
    var[2] = [2.0, 1.0]
    np.testing.assert_allclose(approx.var_contributions(x, weights=w, order=order), var, rtol=1e-8)
    z = (x - mu) / sd
    P = 0.75 * sps.norm.sf(z) + 0.25 * (x <= a)
    num = 0.75 * (m * sps.norm.sf(z)[:, None] + np.outer(sps.norm.pdf(z) / sd, c))
    num = num + 0.25 * np.outer(x <= a, [2.0, 1.0])
    es = approx.es_contributions(x, weights=w, order=order)
    np.testing.assert_allclose(es, num / P[:, None], rtol=1e-6)
    # At a level within the jump of the atom, only the part above the level counts
    L = approx.ldot(w)
    q = float(L.cdf(a)) - 0.1
    assert L.ppf(q) == a
    e = approx.es_contributions(q=q, weights=w, order=order)
    za = (a - mu) / sd
    exact = 0.75 * (m * sps.norm.sf(za) + sps.norm.pdf(za) / sd * c)
    exact = (exact + 0.1 * np.array([2.0, 1.0])) / (1 - q)
    np.testing.assert_allclose(e, exact, rtol=1e-6)
    es = L.expected_shortfall(q, order=order, backend="Martin")
    assert e @ w == pytest.approx(es, rel=1e-8)


def test_fixed_coordinates():
    """A component with a fixed coordinate contributes its value."""
    norm = spa.multivariate_norm(loc=[0.0, 1.0], scale=[1.0, 1.0])
    approx = MVMixture([norm, spa.norm(loc=2.0)], [0.5, 0.5], fixed=[{}, {1: 3.0}])
    # Given L = x in the second component: X_1 = x - 3, X_2 = 3
    x = 10.0
    f1 = sps.norm.pdf(x, 1, np.sqrt(2))
    f2 = sps.norm.pdf(x - 3, 2, 1)
    exact = (f1 * np.array([(x - 1) / 2, (x - 1) / 2 + 1]) + f2 * np.array([x - 3, 3])) / (f1 + f2)
    np.testing.assert_allclose(approx.var_contributions(x, order=2), exact, rtol=1e-8)


def test_lattice():
    """Claims of 1 + Poisson(lam_j): given k_j claims, X_j = k_j + Poisson(k_j lam_j)."""
    lam = np.array([4.0, 3.0])
    approx = MVMixture.from_compound(spa.bivariate_poisson(MU), [spa.poisson(v) + 1 for v in lam])
    k, w = _counts(20)
    pos = k.sum(axis=1) > 0
    k, w = k[pos], w[pos]
    S, R = k.sum(axis=1), k @ lam
    for x, rtol in ((5, 0.03), (12, 0.01)):
        # Given the counts, P(L = x) and E[X_j 1{L = x}] from the Poisson part P(R) = x - S
        f = w * sps.poisson.pmf(x - S, R)
        cond = k + (x - S)[:, None] * (k * lam) / R[:, None]
        exact = f @ cond / f.sum()
        val = approx.var_contributions(float(x), delta=1, order=2)
        np.testing.assert_allclose(val, exact, rtol=rtol)
        assert val.sum() == pytest.approx(x, rel=1e-10)
    np.testing.assert_allclose(approx.var_contributions(0.0, delta=1), [0, 0], atol=0)


@pytest.mark.slow
def test_three_lines():
    n, p, a = 4, np.array([0.2, 0.3, 0.2, 0.3]), np.array([2.0, 3.0, 1.5])
    approx = MVMixture.from_compound(spa.multinomial(n=n, p=p), [spa.gamma(a=ai) for ai in a])
    k = np.array([k for k in itertools.product(range(n + 1), repeat=3) if sum(k) <= n])
    w = sps.multinomial.pmf(np.c_[k, n - k.sum(axis=1)], n, p)
    for x in (5.0, 14.0):
        var, es = _exact(x, k, w, a)
        np.testing.assert_allclose(approx.var_contributions(x, order=2), var, rtol=0.01)
        np.testing.assert_allclose(approx.es_contributions(x, order=2), es, rtol=0.01)


def test_output_types(lines):
    x = pd.Series([3.0, 8.0], index=["a", "b"])
    out = lines.es_contributions(x)
    assert isinstance(out, pd.DataFrame) and list(out.index) == ["a", "b"]
    assert lines.var_contributions(3.0).shape == (2,)
    assert lines.var_contributions([3.0, 8.0]).shape == (2, 2)


def test_invalid(lines):
    with pytest.raises(ValueError):
        lines.var_contributions(3.0, weights=[1, 1, 1])
    with pytest.raises(ValueError):
        lines.es_contributions()
    L = lines.ldot([1, 1])
    with pytest.raises(ValueError):  # atoms need their means
        L.var_contributions(3.0, tilted_mean=lines._portfolio(np.ones(2))[1])
    with pytest.raises(ValueError):
        L.es_contributions(3.0, tilted_mean=lines._portfolio(np.ones(2))[1], atom_means={1.0: 0})
