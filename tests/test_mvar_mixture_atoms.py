"""
Tests for ``spa.MultivariateMixtureSaddlePointApprox``: mixtures of joint approximations, and
vectors of compound sums with their atoms split off. With gamma severities, the exact joint cdf
is a sum over the counts.
"""

import itertools

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps

import spapprox as spa
from spapprox import MultivariateCumulantGeneratingFunction as MCGF
from spapprox.cgf_base import _count_cells

MVMixture = spa.MultivariateMixtureSaddlePointApprox

MU = np.array([0.5, 1.0, 0.7])  # common claims, line 1 only, line 2 only
SHAPES = np.array([2.0, 1.5])


def _few_claims(**kwargs):
    count = spa.bivariate_poisson(MU)
    return MVMixture.from_compound(count, [spa.gamma(a=a) for a in SHAPES], **kwargs)


def _exact_few_claims(x, tail="lower", n_max=40):
    n = np.arange(n_max)
    pmf = [sps.poisson.pmf(n, m) for m in MU]
    total = n[:, None] + n[None, :]
    F = []
    for j in range(2):
        dist = sps.gamma(np.maximum(total, 1) * SHAPES[j])
        if tail == "lower":
            val = np.where(total > 0, dist.cdf(x[j]), float(x[j] >= 0))
        else:
            val = np.where(total > 0, dist.sf(x[j]), float(x[j] <= 0))
        F.append(val @ pmf[1 + j])
    return np.sum(pmf[0] * F[0] * F[1])


def _stable_cell_cgf(u):
    """log E[exp(<u, N>); N > 0] + const for the bivariate Poisson, without cancellation."""
    e1, e2 = MU[1] * np.exp(u[0]), MU[2] * np.exp(u[1])
    e0 = MU[0] * np.exp(u[0] + u[1])
    return np.log(np.expm1(e1) * np.expm1(e2) + np.exp(e1 + e2) * np.expm1(e0))


def test_cell_probabilities():
    """Against sums of the multinomial probabilities."""
    n, p = 3, np.array([0.2, 0.3, 0.1, 0.4])
    p0, cells = _count_cells(spa.multinomial(n=n, p=p))
    exact = {}
    for k in itertools.product(range(n + 1), repeat=3):
        if sum(k) <= n:
            A = tuple(j for j in range(3) if k[j] > 0)
            q = sps.multinomial.pmf([*k, n - sum(k)], n, p)
            exact[A] = exact.get(A, 0) + q
    np.testing.assert_allclose(p0, exact.pop(()), rtol=1e-12)
    assert {A for A, _, _ in cells} == set(exact)
    for A, q, cgf in cells:
        np.testing.assert_allclose(q, exact[A], rtol=1e-12)
        assert getattr(cgf, "dim", 1) == len(A)


def test_impossible_cells_are_left_out():
    """Two trials cannot hit three lines."""
    _, cells = _count_cells(spa.multinomial(n=2, p=[0.2, 0.3, 0.1, 0.4]))
    assert sorted(len(A) for A, _, _ in cells) == [1, 1, 1, 2, 2, 2]


def test_cells_of_a_large_count():
    """With many claims, only the event that all lines have claims is left."""
    p0, cells = _count_cells(spa.bivariate_poisson([20, 60, 50]))
    assert p0 == 0
    assert [(A, p) for A, p, _ in cells] == [((0, 1), 1.0)]


@pytest.mark.parametrize(
    "u", [(0, 0), (1, 2), (-3, -3), (-9, 1), (-11, -11), (-30, 2), (-50, -40)]
)
def test_cell_cgf_far_in_the_left_tail(u):
    """Accurate where inclusion-exclusion cancels, and below the floor."""
    _, cells = _count_cells(spa.bivariate_poisson(MU))
    cgf = next(c for A, _, c in cells if A == (0, 1))
    u = np.array(u, dtype=float)
    exact = _stable_cell_cgf(u) - _stable_cell_cgf(np.zeros(2))
    np.testing.assert_allclose(cgf.K(u), exact, rtol=0, atol=5e-5)
    assert np.all(np.linalg.eigvalsh(cgf.d2K(u)) >= 0)
    h = 1e-5
    grad = [
        (_stable_cell_cgf(u + h * e) - _stable_cell_cgf(u - h * e)) / (2 * h) for e in np.eye(2)
    ]
    np.testing.assert_allclose(cgf.dK(u), grad, rtol=2e-5)


@pytest.mark.parametrize("d", [2, 3])
def test_cell_cgf_derivatives(d):
    """Against the moments of the count given the cell, enumerated."""
    n, p = 5, np.array([0.2, 0.3, 0.1, 0.4]) if d == 3 else np.array([0.2, 0.3, 0.5])
    _, cells = _count_cells(spa.multinomial(n=n, p=p))
    u = np.array([0.3, -0.8, 0.5])[:d]
    for A, _, cgf in cells:
        k = np.array([
            k for k in itertools.product(range(n + 1), repeat=d)
            if sum(k) <= n and tuple(np.flatnonzero(k)) == A
        ])  # fmt: skip
        w = sps.multinomial.pmf(np.c_[k, n - k.sum(axis=1)], n, p)
        k = k[:, list(A)]
        K0 = np.log(w.sum())
        w = w * np.exp(k @ u[list(A)])
        K = np.log(w.sum()) - K0
        w = w / w.sum()
        c = k - w @ k
        m2 = np.einsum("n,ni,nj->ij", w, c, c)
        m4 = np.einsum("n,ni,nj,nk,nl->ijkl", w, c, c, c, c)
        pairs = np.einsum("ij,kl->ijkl", m2, m2)
        expected = {
            "K": K,
            "dK": w @ k,
            "d2K": m2,
            "d3K": np.einsum("n,ni,nj,nk->ijk", w, c, c, c),
            "d4K": m4 - pairs - pairs.transpose(0, 2, 1, 3) - pairs.transpose(0, 3, 2, 1),
        }
        at = u[A[0]] if len(A) == 1 else u[list(A)]
        for name, val in expected.items():
            np.testing.assert_allclose(
                getattr(cgf, name)(at),
                np.squeeze(val),
                rtol=1e-9,
                atol=1e-9,
                err_msg=f"{A} {name}",
            )


def test_moments():
    """Splitting leaves the mean and the covariance unchanged."""
    count = spa.multinomial(n=3, p=[0.2, 0.3, 0.1, 0.4])
    y = [spa.gamma(a=2), spa.norm(loc=1), spa.exponential(scale=2)]
    approx, cgf = MVMixture.from_compound(count, y), spa.compound(count, y)
    np.testing.assert_allclose(approx.mean, cgf.dK0, rtol=1e-10)
    np.testing.assert_allclose(approx.cov, cgf.cov, rtol=1e-10, atol=1e-10)


X = np.array([(0, 0), (0, 3), (0.01, 0.01), (0.5, 0.5), (1, 5), (3, 3), (6, 1), (15, 15)])


@pytest.mark.parametrize("backend, order, rtol", [("KL", 1, 0.01), ("Kolassa", 2, 0.003)])
def test_joint_cdf(backend, order, rtol):
    exact = [_exact_few_claims(x) for x in X]
    val = _few_claims().cdf(X, backend=backend, order=order)
    np.testing.assert_allclose(val, exact, rtol=rtol)
    # The atom is exact
    np.testing.assert_allclose(val[0], np.exp(-MU.sum()), rtol=1e-12)


def test_better_than_smoothing_over_the_atom():
    count, y = spa.bivariate_poisson(MU), [spa.gamma(a=a) for a in SHAPES]
    x = np.array([0.1, 0.1])
    exact = _exact_few_claims(x)
    plain = spa.BivariateSaddlePointApprox(spa.compound(count, y)).cdf(x=x)
    assert abs(plain / exact - 1) > 0.2
    assert abs(_few_claims().cdf(x) / exact - 1) < 1e-3


def test_upper_tail():
    exact = [_exact_few_claims(x, tail="upper") for x in [*X, (40, 40)]]
    val = _few_claims().cdf([*X, (40, 40)], tail="upper")
    np.testing.assert_allclose(val, exact, rtol=0.02)
    assert val[0] == pytest.approx(1)


def test_infinite_and_negative_points():
    approx = _few_claims()
    val = approx.cdf([(np.inf, 3), (3, np.inf), (np.inf, np.inf), (-1, 3), (3, -np.inf)])
    marginals = [approx[1].cdf(3.0), approx[0].cdf(3.0)]
    np.testing.assert_allclose(val, [*marginals, 1, 0, 0], rtol=1e-12)
    up = approx.cdf([(-np.inf, -1), (np.inf, 0)], tail="upper")
    np.testing.assert_allclose(up, [1, 0], atol=1e-12)
    assert np.isnan(approx.cdf([np.nan, 1.0]))
    assert approx.cdf([np.nan, 1.0], fillna=-1) == -1


def test_three_lines():
    """Three lines, against an enumeration of the counts."""
    n, p, a = 4, np.array([0.2, 0.3, 0.2, 0.3]), np.array([2.0, 3.0, 1.5])
    approx = MVMixture.from_compound(spa.multinomial(n=n, p=p), [spa.gamma(a=ai) for ai in a])
    assert len(approx.components) == 7
    k = np.array([k for k in itertools.product(range(n + 1), repeat=3) if sum(k) <= n])
    w = sps.multinomial.pmf(np.c_[k, n - k.sum(axis=1)], n, p)
    for x in [(0, 0, 0), (1, 0, 3), (2, 4, 1), (5, 6, 4)]:
        F = np.where(k > 0, sps.gamma.cdf(x, np.maximum(k, 1) * a), 1.0)
        exact = w @ np.prod(F, axis=1)
        np.testing.assert_allclose(approx.cdf(x), exact, rtol=0.035)
        if x == (1, 0, 3):  # the second order is slow in three dimensions
            val = approx.cdf(x, backend="Kolassa", order=2)
            np.testing.assert_allclose(val, exact, rtol=0.02)


def test_independent_lines():
    """Independent negative binomial and Poisson counts: the product of the marginals."""
    counts = [spa.negative_binomial(r=2, p=0.6), spa.poisson(0.8)]
    y = [spa.gamma(a=3), spa.exponential(scale=2)]
    approx = MVMixture.from_compound(MCGF.from_univariate(*counts), y)
    single = [spa.MixtureSaddlePointApprox.from_compound(n, yi) for n, yi in zip(counts, y)]
    for x in [(0, 0), (0, 2), (1, 1), (5, 2), (12, 6)]:
        expected = single[0].cdf(x[0]) * single[1].cdf(x[1])
        np.testing.assert_allclose(approx.cdf(x), expected, rtol=1e-3)


def test_lattice_severities():
    """Claims of 1 + Poisson(lam_j): a lattice, with exact atoms at zero."""
    lam = [4.0, 3.0]
    approx = MVMixture.from_compound(spa.bivariate_poisson(MU), [spa.poisson(v) + 1 for v in lam])
    n = np.arange(25)
    pm = [sps.poisson.pmf(n, mu) for mu in MU]
    k = n[:, None] + n[None, :]  # k claims add up to k + Poisson(k lam)
    pts = np.array([(0, 0), (0, 4), (3, 3), (5, 8), (12, 5), (20, 20)])
    for tail, rtol in (("lower", 0.02), ("upper", 0.02)):
        exact = []
        for x in pts:
            G = []
            for j in range(2):
                cdf = sps.poisson.cdf(x[j] - k - (tail == "upper"), np.maximum(k * lam[j], 1e-300))
                G.append((cdf if tail == "lower" else 1 - cdf) @ pm[1 + j])
            exact.append(np.sum(pm[0] * G[0] * G[1]))
        val = approx.cdf(pts, delta=1, tail=tail, backend="Kolassa", order=2)
        np.testing.assert_allclose(val, exact, rtol=rtol, err_msg=tail)


def test_univariate_count_vector_severity():
    """One atom, at the origin. Each claim hits both lines, so there are no other atoms."""
    lam, a = 1.2, np.array([2.0, 3.0])
    y = MCGF.from_univariate(*[spa.gamma(a=ai) for ai in a])
    approx = MVMixture.from_compound(spa.poisson(lam), y)
    assert list(approx.atoms) == [(0.0, 0.0)]
    n = np.arange(1, 40)
    for x in [(0, 0), (1, 1), (3, 5), (8, 8)]:
        F = sps.gamma.cdf(np.array(x)[:, None], n * a[:, None])
        exact = np.exp(-lam) + sps.poisson.pmf(n, lam) @ np.prod(F, axis=0)
        np.testing.assert_allclose(approx.cdf(x), exact, rtol=0.02)
    # With many claims there is no atom left
    assert MVMixture.from_compound(spa.poisson(100), y).atoms == {}


def test_marginals():
    approx = _few_claims()
    for j in range(2):
        exact = spa.MixtureSaddlePointApprox.from_compound(
            spa.poisson(MU[0] + MU[1 + j]), spa.gamma(a=SHAPES[j])
        )
        marginal = approx[j]
        assert isinstance(marginal, spa.MixtureSaddlePointApprox)
        np.testing.assert_allclose(marginal.cdf(0.0), exact.cdf(0.0), rtol=1e-12)
        np.testing.assert_allclose(marginal.mean, approx.mean[j], rtol=1e-12)
        np.testing.assert_allclose(marginal.cdf([0.5, 2, 6]), exact.cdf([0.5, 2, 6]), rtol=0.01)
    swapped = approx[[1, 0]]
    np.testing.assert_allclose(swapped.mean, approx.mean[::-1])
    np.testing.assert_allclose(swapped.cdf([1.0, 3.0]), approx.cdf([3.0, 1.0]), rtol=1e-6)
    np.testing.assert_allclose(approx[-1].cdf(2.0), approx[1].cdf(2.0))


def test_marginals_of_three_lines():
    count = spa.multinomial(n=4, p=[0.2, 0.3, 0.2, 0.3])
    approx = MVMixture.from_compound(count, [spa.gamma(a=a) for a in (2, 3, 1.5)])
    pair = approx[[2, 0]]
    assert pair.dim == 2 and pair.atoms.keys() == {(0.0, 0.0)}
    np.testing.assert_allclose(pair.cdf([0, 0]), 0.6**4, rtol=1e-10)
    np.testing.assert_allclose(pair.cov, approx.cov[np.ix_([2, 0], [2, 0])], rtol=1e-10)
    np.testing.assert_allclose(pair.cdf([1, 2]), approx.cdf([2, np.inf, 1]), rtol=1e-6)


def test_total():
    approx = _few_claims()
    total = approx.ldot([1, 1])
    n = np.arange(30)
    k = np.array(list(itertools.product(n[:15], repeat=3)))
    w = np.prod(sps.poisson.pmf(k, MU), axis=1)
    shape = (k[:, 0] + k[:, 1]) * SHAPES[0] + (k[:, 0] + k[:, 2]) * SHAPES[1]
    for x in [0, 0.5, 4, 12, 25]:
        F = np.where(shape > 0, sps.gamma.cdf(x, np.maximum(shape, 1)), 1.0)
        np.testing.assert_allclose(total.cdf(float(x)), w @ F, rtol=0.01)
    np.testing.assert_allclose(total.mean, approx.mean.sum())
    np.testing.assert_allclose(total.variance, approx.cov.sum())
    # A line with weight zero
    first = approx.ldot([2, 0])
    np.testing.assert_allclose(first.cdf([0.0, 5.0]), approx[0].cdf([0.0, 2.5]), rtol=1e-9)


def test_mixture_of_normals():
    """Exact for normal components, with fixed coordinates and atoms that are not zero."""
    cov = np.array([[1.0, 0.5], [0.5, 2.0]])
    approx = MVMixture(
        [spa.multivariate_norm(loc=[1, -1], cov=cov), spa.norm(loc=2)],
        [0.5, 0.3],
        atoms={(1.0, 4.0): 0.2},
        fixed=[{}, {0: 3.0}],
    )
    mvn = sps.multivariate_normal([1, -1], cov)
    for x in [(0, 0), (2.9, 5), (3, 1), (3, 4), (1, 3.9)]:
        exact = 0.5 * mvn.cdf(x)
        exact += 0.3 * sps.norm.cdf(x[1] - 2) * (x[0] >= 3) + 0.2 * (x[0] >= 1 and x[1] >= 4)
        np.testing.assert_allclose(approx.cdf(x), exact, rtol=1e-5)
    x = np.array([[0.0, 0.0], [2.0, 1.0]])
    np.testing.assert_allclose(approx.pdf(x, normalize_pdf=False), 0.5 * mvn.pdf(x), rtol=1e-10)
    np.testing.assert_allclose(approx.mean, [0.5 + 0.9 + 0.2, -0.5 + 0.6 + 0.8])
    total = approx.ldot([1, 2])
    expected = 0.5 * sps.norm.cdf((5 + 1) / np.sqrt(11)) + 0.3 * sps.norm.cdf(-2 / 2)
    np.testing.assert_allclose(total.cdf(5.0), expected, rtol=1e-6)
    assert total.atoms == {9.0: pytest.approx(0.2)}


def test_pdf_of_compound():
    """Second order, against the sum over the counts; zero outside the support."""
    approx = _few_claims()
    n = np.arange(40)
    pmf = [sps.poisson.pmf(n, m) for m in MU]
    total = n[:, None] + n[None, :]
    x = np.array([(3.0, 2.0), (6.0, 5.0), (-1.0, 2.0)])
    exact = np.zeros(3)
    for i, xi in enumerate(x[:2]):
        G = [
            np.where(total > 0, sps.gamma.pdf(xi[j], np.maximum(total, 1) * SHAPES[j]), 0)
            @ pmf[1 + j]
            for j in range(2)
        ]
        exact[i] = np.sum(pmf[0] * G[0] * G[1])
    val = approx.pdf(x, normalize_pdf=False, order=2)
    np.testing.assert_allclose(val, exact, rtol=0.1)


def test_output_types():
    approx = _few_claims()
    assert isinstance(approx.cdf([1, 1]), float)
    df = pd.DataFrame([[1.0, 1.0], [2.0, 3.0]], index=["a", "b"])
    val = approx.cdf(df)
    assert isinstance(val, pd.Series) and list(val.index) == ["a", "b"]
    assert approx.cdf(np.ones((2, 3, 2))).shape == (2, 3)


def test_invalid():
    norm2, count = spa.multivariate_norm(dim=2), spa.bivariate_poisson(MU)
    y = spa.exponential()
    with pytest.raises(ValueError, match="sum to one"):
        MVMixture([norm2], [0.5])
    with pytest.raises(ValueError, match="same dimension"):
        MVMixture([norm2, spa.multivariate_norm(dim=3)], [0.5, 0.5])
    with pytest.raises(ValueError, match="same dimension"):
        MVMixture([norm2], [0.5], atoms={(0, 0, 0): 0.5})
    with pytest.raises(ValueError, match="one dimension"):
        MVMixture([spa.norm()], [1.0])
    with pytest.raises(ValueError, match="Fixed"):
        MVMixture([spa.norm()], [1.0], fixed=[{2: 0.0}])
    with pytest.raises(TypeError):
        MVMixture(["norm"], [1.0])
    with pytest.raises(TypeError):
        MVMixture.from_compound(count, y)
    with pytest.raises(TypeError):
        MVMixture.from_compound(spa.poisson(1), y)
    with pytest.raises(ValueError, match="values in"):
        MVMixture.from_compound(MCGF.from_univariate(spa.norm(), spa.poisson(1)), [y, y])
    approx = _few_claims()
    with pytest.raises(ValueError):
        approx.cdf([1, 2, 3])
    with pytest.raises(ValueError):
        approx.cdf([1, 2], tail="both")
    with pytest.raises(ValueError):
        approx.ldot([1, 2, 3])
    with pytest.raises(IndexError):
        approx[2]
    with pytest.raises(IndexError):
        approx[[0, 0]]
