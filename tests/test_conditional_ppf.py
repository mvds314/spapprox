"""
The dict form of ``given`` in the conditional methods, ``conditional_ppf`` (continuous and
lattice variables of interest), and the equicoordinate ``MultivariateSaddlePointApprox.ppf``.
"""

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps

from spapprox import (
    BivariateSaddlePointApprox,
    MultivariateCumulantGeneratingFunction,
    MultivariateSaddlePointApprox,
    bivariate_gamma,
    gamma,
    multivariate_norm,
    poisson,
)

COV2 = np.array([[1.0, 0.8], [0.8, 1.0]])
COV3 = np.array([[1.0, 0.5, 0.3], [0.5, 2.0, -0.4], [0.3, -0.4, 1.5]])
MU3 = np.array([0.5, -1.0, 2.0])


def normal2():
    return BivariateSaddlePointApprox(multivariate_norm(cov=COV2))


def normal3():
    return MultivariateSaddlePointApprox(
        multivariate_norm(loc=MU3, scale=np.linalg.cholesky(COV3))
    )


def exact_conditional(mu, cov, I, J, xJ):  # noqa: E741
    """Mean and covariance of X_I given X_J = xJ for a normal vector."""
    S_IJ = cov[np.ix_(I, J)]
    S_JJ_inv = np.linalg.inv(cov[np.ix_(J, J)])
    mean = mu[I] + S_IJ @ S_JJ_inv @ (xJ - mu[J])
    return mean, cov[np.ix_(I, I)] - S_IJ @ S_JJ_inv @ S_IJ.T


# The dict form of given


def test_dict_given_equals_positional():
    approx = normal2()
    x = np.array([-0.5, 0.5, 1.5])
    assert approx.conditional_cdf(x, given={0: 1.0}) == pytest.approx(
        approx.conditional_cdf(x, [1.0], i=1), abs=1e-14
    )
    assert approx.conditional_pdf(x, given={1: 1.0}) == pytest.approx(
        approx.conditional_pdf(x, [1.0], i=0), abs=1e-14
    )
    # A vector value gives one conditioning value per x
    xJ = np.array([-1.0, 0.0, 1.0])
    assert approx.conditional_cdf(x, given={0: xJ}) == pytest.approx(
        approx.conditional_cdf(x, xJ[:, None], i=1), abs=1e-14
    )
    # A negative index
    assert approx.conditional_cdf(0.5, given={-2: 1.0}) == approx.conditional_cdf(
        0.5, given={0: 1.0}
    )


def test_dict_given_exact_normal():
    approx = normal2()
    mean, var = exact_conditional(np.zeros(2), COV2, [1], [0], np.array([1.0]))
    ref = sps.norm(mean[0], np.sqrt(var[0, 0]))
    assert approx.conditional_cdf(0.5, given={0: 1.0}) == pytest.approx(ref.cdf(0.5), abs=1e-10)
    assert approx.conditional_pdf(0.5, given={0: 1.0}) == pytest.approx(ref.pdf(0.5), rel=1e-6)


def test_dict_given_integrates_out_the_others():
    """With X_1 neither given nor of interest, the approximation is that of (X_0, X_2)."""
    approx = normal3()
    mean, var = exact_conditional(MU3, COV3, [0], [2], np.array([2.5]))
    ref = sps.norm(mean[0], np.sqrt(var[0, 0]))
    x = np.array([-0.5, 0.7, 1.5])
    assert approx.conditional_cdf(x, given={2: 2.5}, i=0) == pytest.approx(ref.cdf(x), abs=1e-8)
    assert approx.conditional_pdf(x, given={2: 2.5}, i=0) == pytest.approx(ref.pdf(x), rel=1e-5)
    assert approx.conditional_ppf([0.1, 0.5], given={2: 2.5}, i=0) == pytest.approx(
        ref.ppf([0.1, 0.5]), abs=1e-7
    )


def test_dict_given_several_variables_of_interest():
    approx = normal3()
    x = np.array([0.6, -0.5])
    F = approx.conditional_cdf(x, given={1: -0.8})
    assert F == pytest.approx(approx.conditional_cdf(x, [-0.8], i=[0, 2]), abs=1e-14)
    mean, cov = exact_conditional(MU3, COV3, [0, 2], [1], np.array([-0.8]))
    ref = sps.multivariate_normal(mean, cov, abseps=1e-9, releps=1e-9)
    assert F == pytest.approx(ref.cdf(x), abs=1e-7)


def test_dict_given_errors():
    approx = normal3()
    with pytest.raises(ValueError, match="both of interest and given"):
        approx.conditional_cdf(0.0, given={0: 1.0}, i=0)
    with pytest.raises(ValueError, match="at least one"):
        approx.conditional_cdf(0.0, given={})
    with pytest.raises(ValueError, match="given twice"):
        approx.conditional_cdf(0.0, given={0: 1.0, -3: 1.0}, i=1)
    with pytest.raises(ValueError, match="No variable of interest"):
        approx.conditional_cdf(0.0, given={0: 1.0, 1: 1.0, 2: 1.0})
    with pytest.raises(IndexError):
        approx.conditional_cdf(0.0, given={3: 1.0}, i=0)
    with pytest.raises(ValueError, match="single variable"):
        approx.conditional_pdf(0.0, given={1: 1.0})


def test_conditional_pandas_round_trip():
    approx = normal2()
    x = pd.Series([0.0, 0.5], index=["a", "b"])
    F = approx.conditional_cdf(x, given={0: 1.0})
    assert isinstance(F, pd.Series) and list(F.index) == ["a", "b"]
    q = approx.conditional_ppf(pd.Series([0.2, 0.7], index=["c", "d"]), given={0: 1.0})
    assert isinstance(q, pd.Series) and list(q.index) == ["c", "d"]


# conditional_ppf


def test_conditional_ppf_exact_normal():
    approx = normal2()
    q = np.array([1e-4, 0.025, 0.5, 0.9, 0.9999])
    ref = sps.norm(0.8, 0.6).ppf(q)
    assert approx.conditional_ppf(q, given={0: 1.0}) == pytest.approx(ref, abs=1e-8)
    assert approx.conditional_ppf(0.5, [1.0], i=1) == pytest.approx(0.8, abs=1e-10)
    # One conditioning value per probability
    xJ = np.array([-1.0, 0.0, 2.0])
    assert approx.conditional_ppf(0.5, given={0: xJ}) == pytest.approx(0.8 * xJ, abs=1e-8)


@pytest.mark.parametrize("backend", ["Skovgaard", "Kolassa"])
def test_conditional_ppf_inverts_cdf(backend):
    """A skewed distribution with a lower bound: the bracket search must stop at it."""
    approx = BivariateSaddlePointApprox(bivariate_gamma(a=[1.5, 2.0, 2.5]))
    q = np.array([0.001, 0.05, 0.5, 0.95])
    x = np.asarray(approx.conditional_ppf(q, given={1: 3.0}, backend=backend))
    assert np.all(np.diff(x) > 0) and np.all(x > 0)
    F = approx.conditional_cdf(x, given={1: 3.0}, backend=backend)
    assert F == pytest.approx(q, abs=1e-8)


def test_conditional_ppf_edges_and_errors():
    approx = normal2()
    assert np.isnan(approx.conditional_ppf([0.0, 1.0], given={0: 1.0})).all()
    assert approx.conditional_ppf(0.0, given={0: 1.0}, fillna=-1.0) == -1.0
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        approx.conditional_ppf(1.5, given={0: 1.0})
    with pytest.raises(ValueError, match="single variable"):
        normal3().conditional_ppf(0.5, given={1: 0.0})
    with pytest.raises(ValueError, match="Unknown backend"):
        approx.conditional_ppf(0.5, given={0: 1.0}, backend="KL")


# Lattice variable of interest


def poisson_pair(scale=1.0, shift=0.0):
    """(scale N1 + shift, N1 + N2), N1 and N2 independent Poisson with means 2 and 3: given
    N1 + N2 = s, N1 is binomial(s, 0.4)."""
    cgf = MultivariateCumulantGeneratingFunction.from_univariate(poisson(2.0), poisson(3.0))
    return BivariateSaddlePointApprox(cgf.ldot([[scale, 0], [1, 1]]) + np.array([shift, 0.0]))


def brute_force_ppf(approx, q, s, delta=1.0, shift=0.0, **kwargs):
    """The smallest lattice point whose lattice cdf reaches q, scanning the whole support."""
    v = shift + delta * np.arange(0, s + 1)
    F = np.asarray(approx.conditional_cdf(v, given={1: s}, delta=delta, **kwargs), dtype=float)
    F = np.where(np.isnan(F), (v > shift + delta * 0.4 * s).astype(float), F)
    return np.array([v[np.argmax(F >= qq)] for qq in np.atleast_1d(q)])


Q = np.array([1e-4, 0.01, 0.2, 0.5, 0.8, 0.99, 0.9999])


@pytest.mark.parametrize(
    "backend, correction", [("Skovgaard", 2), ("Skovgaard", 1), ("Kolassa", 2)]
)
@pytest.mark.parametrize("s", [3.0, 12.0])
def test_conditional_lattice_ppf_binomial(backend, correction, s):
    approx = poisson_pair()
    kw = {"backend": backend, "correction": correction}
    got = np.asarray(approx.conditional_ppf(Q, given={1: s}, delta=1, **kw))
    np.testing.assert_array_equal(got, brute_force_ppf(approx, Q, s, **kw))
    # Close to the exact binomial quantile: one lattice point off at most, and only where q
    # is within the approximation error of the exact cdf there. The first correction has no
    # cdf at s - 1 (its saddle point would be at the bound s), so it returns s - 1 for every
    # q above the cdf at s - 2
    exact = sps.binom.ppf(Q, s, 0.4)
    assert np.all(np.abs(got - exact) <= 1)
    off = (got != exact) & ((correction == 2) | (exact < s - 1))
    lower = np.minimum(got, exact)[off]
    assert np.all(np.abs(sps.binom.cdf(lower, s, 0.4) - Q[off]) < 0.01)


def test_conditional_lattice_ppf_span_and_origin():
    """2 N1 + 1 lies on the lattice 1 + 2 k: the quantiles are 1 + 2 times those of N1."""
    q, s = np.array([0.01, 0.3, 0.7, 0.99]), 12.0
    ref = np.asarray(poisson_pair().conditional_ppf(q, given={1: s}, delta=1))
    got = np.asarray(poisson_pair(2.0, 1.0).conditional_ppf(q, given={1: s}, delta=2))
    np.testing.assert_array_equal(got, 1 + 2 * ref)


def test_conditional_lattice_ppf_edges_and_vector_given():
    approx = poisson_pair()
    # At the bounds of the conditional support the lattice cdf is undefined beyond them
    assert approx.conditional_ppf(1e-9, given={1: 12.0}, delta=1) == 0
    assert approx.conditional_ppf(1 - 1e-9, given={1: 12.0}, delta=1) == 12
    # One conditioning value per probability
    s = np.array([3.0, 12.0, 30.0])
    got = np.asarray(approx.conditional_ppf(0.5, given={1: s}, delta=1))
    np.testing.assert_array_equal(got, [brute_force_ppf(approx, 0.5, ss)[0] for ss in s])


def test_conditional_lattice_ppf_errors():
    approx = poisson_pair()
    with pytest.raises(ValueError, match="delta"):
        approx.conditional_ppf(0.5, given={1: 5.0}, delta=0)
    with pytest.raises(ValueError):
        approx.conditional_ppf(0.5, given={1: 5.0}, correction=1)
    with pytest.raises(NotImplementedError):
        approx.conditional_ppf(0.5, given={1: 5.0}, delta=1, correction=1, backend="Kolassa")


# Equicoordinate ppf


def test_ppf_exact_normal():
    approx = normal2()
    q = np.array([0.05, 0.5, 0.95])
    x = approx.ppf(q)
    assert x.shape == (3, 2) and np.all(x[:, 0] == x[:, 1])
    assert sps.multivariate_normal(cov=COV2).cdf(x) == pytest.approx(q, abs=1e-8)
    assert approx.ppf(0.5).shape == (2,)


def test_ppf_loc_scale():
    approx = normal3()
    sd = np.sqrt(np.diag(COV3))
    x = approx.ppf([0.1, 0.6], loc=MU3, scale=sd)
    c = (x - MU3) / sd
    assert c[:, 0] == pytest.approx(c[:, 1]) and c[:, 0] == pytest.approx(c[:, 2])
    # scipy integrates by quasi Monte Carlo: tighten its tolerance. It still varies by 1.5e-7
    ref = sps.multivariate_normal(MU3, COV3, abseps=1e-9, releps=1e-9, maxpts=10**7)
    assert ref.cdf(x) == pytest.approx([0.1, 0.6], abs=1e-6)
    with pytest.raises(ValueError, match="positive"):
        approx.ppf(0.5, scale=[1.0, -1.0, 1.0])


def test_ppf_independent_gammas():
    """Positive components: the bracket search must stop at the lower bound of the support."""
    cgf = MultivariateCumulantGeneratingFunction.from_univariate(gamma(2), gamma(3), gamma(5))
    approx = MultivariateSaddlePointApprox(cgf)
    q = np.array([0.05, 0.5])
    x = approx.ppf(q)
    assert np.all(x > 0)
    assert approx.cdf(x=x) == pytest.approx(q, abs=1e-8)
    exact = np.prod([sps.gamma(a).cdf(x[:, k]) for k, a in enumerate([2, 3, 5])], axis=0)
    assert exact == pytest.approx(q, abs=5e-3)
    assert np.isnan(approx.ppf([0.0, 1.0])).all()
