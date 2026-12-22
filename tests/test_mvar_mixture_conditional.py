"""
Tests for ``MultivariateMixtureSaddlePointApprox.conditional_cdf``, ``conditional_pdf``,
``conditional_ppf`` and ``conditional_weights``.

A mixture of normal vectors is exact at every step: the weights of the components given
``x_J`` are normal densities, and their conditionals are normal. For compound sums with
bivariate Poisson counts and gamma severities, the exact conditional cdf is a sum over the
counts: given them, each line's loss is a gamma variable (or 0 without claims).
"""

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


def _count_pmf(n_max=40):
    """P(N_1 = i, N_2 = j) of the bivariate Poisson counts, shape (n_max, n_max)."""
    pmf = [sps.poisson.pmf(np.arange(n_max), m) for m in MU]
    P = np.zeros((n_max, n_max))
    for c in range(n_max):
        P[c:, c:] += pmf[0][c] * np.outer(pmf[1][: n_max - c], pmf[2][: n_max - c])
    return P


def _exact_lines(x, s):
    """Exact P(S_1 <= x | S_2 = s)."""
    P = _count_pmf()
    n = np.arange(P.shape[0])
    w = P[:, 0] if s == 0 else P[:, 1:] @ sps.gamma.pdf(s, n[1:] * SHAPES[1])
    F = np.where(n == 0, 1.0 * (x >= 0), sps.gamma.cdf(x, np.maximum(n, 1) * SHAPES[0]))
    return (w @ F) / w.sum()


# A mixture of two normal vectors in three dimensions
MEANS = [np.array([0.0, 1.0, -1.0]), np.array([2.0, -1.0, 0.5])]
COVS = [
    np.array([[1.0, 0.5, 0.2], [0.5, 2.0, -0.3], [0.2, -0.3, 1.5]]),
    np.array([[2.0, -0.4, 0.0], [-0.4, 1.0, 0.6], [0.0, 0.6, 1.0]]),
]
WEIGHTS = [0.6, 0.4]


@pytest.fixture(scope="module")
def normals():
    comps = [spa.multivariate_norm(loc=m, cov=C) for m, C in zip(MEANS, COVS)]
    return MVMixture(comps, WEIGHTS)


def _normal_parts(I, J, xJ):  # noqa: E741
    """Weights, conditional means and covariances of the normal mixture given x_J."""
    w, means, covs = [], [], []
    for p, m, C in zip(WEIGHTS, MEANS, COVS):
        CJJ = C[np.ix_(J, J)]
        CIJ = C[np.ix_(I, J)]
        w.append(p * sps.multivariate_normal(m[J], CJJ).pdf(xJ))
        means.append(m[I] + CIJ @ np.linalg.solve(CJJ, xJ - m[J]))
        covs.append(C[np.ix_(I, I)] - CIJ @ np.linalg.solve(CJJ, CIJ.T))
    w = np.array(w) / sum(w)
    return w, means, covs


def test_normal_scalar(normals):
    x = np.array([-1.0, 0.3, 2.5])
    w, m, C = _normal_parts([0], [1, 2], np.array([0.5, -0.2]))
    sd = [np.sqrt(c[0, 0]) for c in C]
    cdf = sum(wk * sps.norm.cdf(x, mk[0], s) for wk, mk, s in zip(w, m, sd))
    pdf = sum(wk * sps.norm.pdf(x, mk[0], s) for wk, mk, s in zip(w, m, sd))
    given = {1: 0.5, 2: -0.2}
    # Exact without normalizing; the numerical normalization of the two-dimensional
    # densities in the weights moves them by about 2e-4
    y = normals.conditional_cdf(x, given=given, normalize_pdf=False)
    np.testing.assert_allclose(y, cdf, rtol=1e-6)
    np.testing.assert_allclose(normals.conditional_cdf(x, given=given), cdf, rtol=1e-3)
    np.testing.assert_allclose(normals.conditional_pdf(x, given=given), pdf, rtol=3e-3)
    q = np.array([0.1, 0.5, 0.9])
    v = normals.conditional_ppf(q, given=given)
    np.testing.assert_allclose(normals.conditional_cdf(v, given=given), q, atol=1e-8)


def test_normal_integrated_out(normals):
    """Given X_2 only, X_1 is integrated out."""
    x = np.array([-0.5, 1.5])
    w, m, C = _normal_parts([0], [2], np.array([0.4]))
    cdf = sum(wk * sps.norm.cdf(x, mk[0], np.sqrt(c[0, 0])) for wk, mk, c in zip(w, m, C))
    y = normals.conditional_cdf(x, given={2: 0.4}, i=0, normalize_pdf=False)
    np.testing.assert_allclose(y, cdf, rtol=1e-6)


def test_normal_vector(normals):
    """Two variables of interest: the lower orthant probability."""
    x = np.array([[0.0, 0.5], [1.5, -0.5]])
    w, m, C = _normal_parts([0, 1], [2], np.array([0.4]))
    exact = [
        sum(wk * sps.multivariate_normal(mk, ck).cdf(xx) for wk, mk, ck in zip(w, m, C))
        for xx in x
    ]
    y = normals.conditional_cdf(x, given={2: 0.4}, normalize_pdf=False)
    np.testing.assert_allclose(y, exact, rtol=1e-4)


def test_normal_given_vector(normals):
    """One given value per x, as a vector, equals the values one by one."""
    x = np.array([0.0, 1.0])
    s = np.array([0.4, -1.0])
    y = normals.conditional_cdf(x, given={2: s}, i=0)
    expected = [normals.conditional_cdf(xx, given={2: ss}, i=0) for xx, ss in zip(x, s)]
    np.testing.assert_allclose(y, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "order, rtol", [(1, 0.02), pytest.param(2, 0.006, marks=pytest.mark.slow)]
)
@pytest.mark.parametrize("s", [0.0, 2.0])
def test_lines_against_exact(lines, order, rtol, s):
    x = np.array([0.5, 5.0])
    y = lines.conditional_cdf(x, given={1: s}, order=order)
    exact = np.array([_exact_lines(v, s) for v in x])
    np.testing.assert_allclose(y, exact, rtol=rtol)
    np.testing.assert_allclose(1 - y, 1 - exact, rtol=2 * rtol)


def test_lines_atom(lines):
    """No claims in the second line: the first has none with probability exp(-1)."""
    assert lines.conditional_cdf(0.0, given={1: 0.0}) == pytest.approx(np.exp(-1), rel=1e-12)
    assert lines.conditional_cdf(-0.1, given={1: 0.0}) == 0.0
    # Below P(S_1 = 0 | S_2 = 0) = 0.37, the quantile is the atom at zero
    assert lines.conditional_ppf(0.2, given={1: 0.0}) == 0.0
    # Given a positive loss, S_1 = 0 has probability P(N_1 = 0 | N_2 > 0, S_2 = s) > 0
    p0 = lines.conditional_cdf(0.0, given={1: 2.0})
    assert p0 == pytest.approx(_exact_lines(0.0, 2.0), rel=0.02)
    assert lines.conditional_ppf(p0 / 2, given={1: 2.0}) == 0.0


def _exact_lines_pdf(x, s):
    """Exact density of the continuous part of S_1 given S_2 = s > 0."""
    P = _count_pmf()
    n = np.arange(P.shape[0])
    w = P[:, 1:] @ sps.gamma.pdf(s, n[1:] * SHAPES[1])
    return np.array([w[1:] @ sps.gamma.pdf(v, n[1:] * SHAPES[0]) for v in x]) / w.sum()


@pytest.mark.parametrize("order, rtol", [(1, 0.1), (2, 0.015)])
def test_lines_pdf(lines, order, rtol):
    x = np.array([0.5, 3.0, 10.0])
    y = lines.conditional_pdf(x, given={1: 2.0}, order=order)
    np.testing.assert_allclose(y, _exact_lines_pdf(x, 2.0), rtol=rtol)


@pytest.mark.slow
def test_lines_ppf(lines):
    given = {1: 2.0}
    q = np.array([0.5, 0.95])
    v = lines.conditional_ppf(q, given=given)
    np.testing.assert_allclose(lines.conditional_cdf(v, given=given), q, atol=1e-8)


def test_atoms_win():
    """An atom on the given value wins over a component with a density there."""
    comp = spa.multivariate_norm(loc=[0.0, 0.0], scale=[1.0, 1.0])
    approx = MVMixture([comp], [0.7], atoms={(3.0, 1.0): 0.3})
    assert approx.conditional_cdf(2.9, given={1: 1.0}) == 0.0
    assert approx.conditional_cdf(3.0, given={1: 1.0}) == 1.0
    # Elsewhere the atom does not fit
    assert approx.conditional_cdf(0.0, given={1: 0.5}) == pytest.approx(0.5, abs=1e-8)


@pytest.mark.filterwarnings("ignore:Could not expand t range")
def test_given_delta():
    """With given_delta, the lattice component and the atom are on equal footing."""
    rates = [2.0, 3.0]
    comp = spa.MultivariateCumulantGeneratingFunction.from_univariate(
        *[spa.poisson(r) + 1 for r in rates]
    )
    approx = MVMixture([comp], [0.7], atoms={(0.0, 2.0): 0.3})
    q = 0.7 * sps.poisson.pmf(1, rates[1])
    exact = 0.3 / (0.3 + q)
    y = approx.conditional_cdf(0.0, given={1: 2.0}, given_delta={1: 1})
    assert y == pytest.approx(exact, rel=0.03)
    # Without the span, the atom wins
    assert approx.conditional_cdf(0.0, given={1: 2.0}) == 1.0


@pytest.mark.filterwarnings("ignore:Could not expand t range")
def test_given_delta_counts():
    """Counts: the weight comes from the lattice cdf. At the bound of the support the
    component's conditional cdf has no saddle point, so the result is NaN, not a wrong value."""
    rates = [2.0, 3.0]
    comp = spa.MultivariateCumulantGeneratingFunction.from_univariate(
        *[spa.poisson(r) for r in rates]
    )
    approx = MVMixture([comp], [0.7], atoms={(5.0, 1.0): 0.3})
    q = 0.7 * sps.poisson.pmf(1, rates[1])
    exact = q * sps.poisson.cdf(4, rates[0]) / (0.3 + q)
    y = approx.conditional_cdf(4.0, given={1: 1.0}, delta=1, given_delta={1: 1})
    assert y == pytest.approx(exact, rel=0.03)
    assert np.isnan(approx.conditional_cdf(4.0, given={1: 0.0}, delta=1, given_delta={1: 1}))


def test_vector_with_fixed_coordinate():
    """Two variables of interest, one of them fixed in a component."""
    full = spa.multivariate_norm(loc=MEANS[0], cov=COVS[0])
    sub = [0, 2]  # the free coordinates of the second component
    part = spa.multivariate_norm(loc=MEANS[1][sub], cov=COVS[1][np.ix_(sub, sub)])
    approx = MVMixture([full, part], WEIGHTS, fixed=[{}, {1: 0.5}])
    s, x = 0.4, np.array([[0.0, 0.3], [1.5, 1.0]])
    m, C = MEANS[1][sub], COVS[1][np.ix_(sub, sub)]
    w = np.array(
        [
            WEIGHTS[0] * sps.norm.pdf(s, MEANS[0][2], np.sqrt(COVS[0][2, 2])),
            WEIGHTS[1] * sps.norm.pdf(s, m[1], np.sqrt(C[1, 1])),
        ]
    )
    w /= w.sum()
    _, m0, C0 = _normal_parts([0, 1], [2], np.array([s]))
    # the full component: its conditional of (X_0, X_1); the other: X_1 = 0.5 and X_0 | X_2
    mean1 = m[0] + C[0, 1] / C[1, 1] * (s - m[1])
    sd1 = np.sqrt(C[0, 0] - C[0, 1] ** 2 / C[1, 1])
    exact = [
        w[0] * sps.multivariate_normal(m0[0], C0[0]).cdf(xx)
        + w[1] * (xx[1] >= 0.5) * sps.norm.cdf(xx[0], mean1, sd1)
        for xx in x
    ]
    y = approx.conditional_cdf(x, given={2: s}, normalize_pdf=False)
    np.testing.assert_allclose(y, exact, rtol=1e-4)
    with pytest.raises(NotImplementedError, match="single free variable"):
        approx.conditional_cdf(x, given={2: s}, order=2)


def test_no_part_fits(lines):
    """A negative loss: no part fits, NaN or fillna."""
    assert np.isnan(lines.conditional_cdf(1.0, given={1: -1.0}))
    assert lines.conditional_cdf(1.0, given={1: -1.0}, fillna=-1.0) == -1.0


def test_pandas(normals):
    x = pd.Series([0.0, 1.0], index=["a", "b"])
    y = normals.conditional_cdf(x, given={1: 0.5, 2: -0.2})
    assert isinstance(y, pd.Series)
    assert list(y.index) == ["a", "b"]


def test_bad_input(normals):
    with pytest.raises(TypeError, match="dict"):
        normals.conditional_cdf(0.0, given=[0.5, 0.2])
    with pytest.raises(ValueError, match="both"):
        normals.conditional_cdf(0.0, given={1: 0.5}, i=1)
    with pytest.raises(ValueError, match="not given"):
        normals.conditional_cdf(0.0, given={1: 0.5, 2: 0.0}, given_delta={0: 1})
    with pytest.raises(ValueError, match="single"):
        normals.conditional_pdf([0.0, 0.0], given={2: 0.5})
    with pytest.raises(ValueError, match="q must"):
        normals.conditional_ppf(1.0, given={1: 0.5, 2: 0.0})


def test_normal_weights(normals):
    s = np.array([[0.5, -0.2], [2.0, 1.0]])
    exact = [_normal_parts([0], [1, 2], row)[0] for row in s]
    w, atoms = normals.conditional_weights(given={1: s[:, 0], 2: s[:, 1]}, normalize_pdf=False)
    np.testing.assert_allclose(w, exact, rtol=1e-6)
    assert atoms == {}
    # A scalar given value gives one weight per component; all variables can be given
    w, _ = normals.conditional_weights(given={1: 0.5, 2: -0.2}, normalize_pdf=False)
    np.testing.assert_allclose(w, exact[0], rtol=1e-6)
    x = np.array([0.3, 0.5, -0.2])
    f = [p * sps.multivariate_normal(m, C).pdf(x) for p, m, C in zip(WEIGHTS, MEANS, COVS)]
    w, _ = normals.conditional_weights(given=dict(enumerate(x)), normalize_pdf=False)
    np.testing.assert_allclose(w, np.array(f) / sum(f), rtol=1e-6)


def test_lines_weights(lines):
    """The probability that the first line had no claims, given the loss of the second."""
    s = np.array([1.0, 5.0, 10.0])
    w, atoms = lines.conditional_weights(given={1: s}, order=2, normalize_pdf=False)
    none = [k for k, f in enumerate(lines.fixed) if f.get(0) == 0]
    np.testing.assert_allclose(
        w[:, none].sum(axis=1), [_exact_lines(0.0, v) for v in s], rtol=0.005
    )
    np.testing.assert_allclose(w.sum(axis=1), 1, rtol=1e-12)
    np.testing.assert_array_equal(atoms[(0.0, 0.0)], 0.0)
    # No loss of the second line: the atom, or claims of the first line only
    w, atoms = lines.conditional_weights(given={1: 0.0})
    assert atoms == {(0.0, 0.0): pytest.approx(np.exp(-1), rel=1e-12)}
    assert w.sum() == pytest.approx(1 - np.exp(-1), rel=1e-12)
    # No part fits a negative loss
    w, atoms = lines.conditional_weights(given={1: -1.0}, fillna=-1.0)
    np.testing.assert_array_equal(w, -1.0)
    assert atoms == {(0.0, 0.0): -1.0}


SEVERITIES = [np.array([0, 0.5, 0.3, 0.2]), np.array([0, 0.6, 0.4])]  # P(claim = 0, 1, ...)


@pytest.fixture(scope="module")
def lattice_lines():
    """Two lines with integer claims, and the exact joint probabilities of their losses."""
    severities = [spa.discrete(np.arange(1, p.size), p[1:]) for p in SEVERITIES]
    approx = MVMixture.from_compound(spa.bivariate_poisson(MU), severities)
    P, size = _count_pmf(30), 80
    sums = []
    for p in SEVERITIES:
        S = np.zeros((P.shape[0], size))  # S[n]: the probabilities of the sum of n claims
        S[0, 0] = 1
        for n in range(1, P.shape[0]):
            S[n] = np.convolve(S[n - 1], p)[:size]
        sums.append(S)
    return approx, sums[0].T @ P @ sums[1]


@pytest.mark.parametrize("s", [0, 3, 6])
def test_lattice_ppf(lattice_lines, s):
    approx, joint = lattice_lines
    F = np.cumsum(joint[:, s]) / joint[:, s].sum()
    q = np.array([0.1, 0.3, 0.75, 0.99])  # not within the approximation error of a jump of F
    v = approx.conditional_ppf(q, given={1: s}, delta=1, given_delta={1: 1})
    np.testing.assert_array_equal(v, [np.argmax(F >= p) for p in q])


def test_lattice_ppf_inverts_cdf(lattice_lines):
    """The smallest lattice point whose cdf reaches q, also when there are only components."""
    given = {1: 3.0}
    rates = [2.0, 3.0]
    comps = [
        spa.MultivariateCumulantGeneratingFunction.from_univariate(
            *[spa.poisson(r * m) + 1 for r in rates]
        )
        for m in (1, 3)
    ]
    for approx in (lattice_lines[0], MVMixture(comps, [0.5, 0.5])):
        kw = {"given": given, "delta": 1, "given_delta": {1: 1}}
        for q in (0.4, 0.9):
            v = approx.conditional_ppf(q, **kw)
            assert v == round(v)
            assert approx.conditional_cdf(v, **kw) >= q
            assert approx.conditional_cdf(v - 1, **kw) < q


def test_lattice_weights(lattice_lines):
    approx, joint = lattice_lines
    for s, rtol in [(1, 0.03), (6, 0.03)]:
        w, _ = approx.conditional_weights(given={1: s}, given_delta={1: 1})
        assert w[1] == pytest.approx(joint[0, s] / joint[:, s].sum(), rel=rtol)


def test_lattice_given_at_bound(lattice_lines):
    """The smallest positive loss of the second line: no saddle point given it, so NaN."""
    kw = {"given": {1: 1.0}, "delta": 1, "given_delta": {1: 1}}
    assert np.isnan(lattice_lines[0].conditional_cdf([0.0, 1.0, 2.0], **kw)).all()
    assert np.isnan(lattice_lines[0].conditional_ppf([0.1, 0.5], **kw)).all()


def test_ppf_bad_delta(normals):
    with pytest.raises(ValueError, match="delta must be positive"):
        normals.conditional_ppf(0.5, given={1: 0.5, 2: 0.0}, delta=0)
