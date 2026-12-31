"""Starting values, and conditioning far from the mean (docs/TODO.md, item 92)."""

import numpy as np
import pytest
import spapprox as spa
from scipy.special import digamma, gammaln, polygamma

G = np.array([2.0, 3.0, 4.0])


def scale_free_pair():
    """``(sum_j g_j log u_j, sum_j u_j)`` for independent ``u_j ~ gamma(g_j)``."""

    def parts(t):
        return G * (1 + t[..., :1]), 1 - t[..., 1:]

    def K(t):
        a, u = parts(t)
        return np.sum(gammaln(a) - gammaln(G) - a * np.log(u), axis=-1)

    def dK(t):
        a, u = parts(t)
        return np.stack([np.sum(G * (digamma(a) - np.log(u)), -1), np.sum(a / u, -1)], -1)

    def d2K(t):
        a, u = parts(t)
        xx, xy, yy = (np.sum(v, -1) for v in (G**2 * polygamma(1, a), G / u, a / u**2))
        return np.stack([np.stack([xx, xy], -1), np.stack([xy, yy], -1)], -2)

    domain = spa.Domain(dim=2, g=[-1, -np.inf], l=[np.inf, 1])
    return spa.BivariateSaddlePointApprox(
        spa.MultivariateCumulantGeneratingFunction(K, dim=2, dK=dK, d2K=d2K, domain=domain)
    )


@pytest.mark.parametrize("total", [1e-4, 1e-3, 0.01, 1, 1e3, 1e6])
def test_far_from_mean(total):
    # log(u_j / sum u) is independent of the sum, so the conditional cdf is the same for any sum
    approx = scale_free_pair()
    shift = G.sum() * np.log(total / G.sum())
    x = approx.cgf.dK0[0]
    reference = approx.conditional_cdf(x, given={1: G.sum()})
    assert 0.01 < reference < 0.99
    value = approx.conditional_cdf(x + shift, given={1: total})
    assert np.isclose(value, reference, rtol=1e-6)


@pytest.fixture(scope="module")
def empirical():
    x = np.random.default_rng(0).normal(size=(40, 4))
    return spa.MultivariateSaddlePointApprox(spa.multivariate_empirical(x))


@pytest.mark.parametrize("t0", [0.0, [0.0, 0.1, 0.1, 0.1], np.zeros(4)])
def test_t0(empirical, t0):
    all_given = {0: 0.2, 1: 0.1, 3: -0.1}
    for given in ({0: 0.2}, all_given):  # the first integrates two variables out
        for method in ("conditional_cdf", "conditional_pdf"):
            f = getattr(empirical, method)
            assert np.isclose(f(0.1, given=given, i=2, t0=t0), f(0.1, given=given, i=2), rtol=1e-6)
    q = empirical.conditional_ppf(0.4, given={0: 0.2}, i=2, t0=t0)
    assert np.isclose(q, empirical.conditional_ppf(0.4, given={0: 0.2}, i=2), rtol=1e-6)
    two = empirical.conditional_cdf([0.1, 0.2], given={0: 0.2}, i=[1, 3], t0=t0)
    assert np.isclose(two, empirical.conditional_cdf([0.1, 0.2], given={0: 0.2}, i=[1, 3]))


def test_t0_shape(empirical):
    with pytest.raises(ValueError, match="t0 should be"):
        empirical.conditional_cdf(0.1, given={0: 0.2}, i=2, t0=[0.0, 0.0])
