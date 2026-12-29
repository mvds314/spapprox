"""Small tail probabilities of ratios and ruin probabilities, items 93, 97 and 98 of docs/TODO.md."""

import numpy as np
import pytest
import scipy.integrate as si
import scipy.stats as sps

import spapprox as spa
from spapprox import RatioSaddlePointApprox, UnivariateSaddlePointApprox

NUM, DEN = np.diag([1 / 3] * 3 + [0] * 5), np.diag([0] * 3 + [1 / 5] * 5)


def f_ratio(sign=1):
    """F(3, 5) as a ratio, with a positive or a negative denominator."""
    return RatioSaddlePointApprox.from_quadratic_forms(sign * NUM, sign * DEN)


def normal_ratio():
    """e2 / e1 = e1 e2 / e1^2 for independent normals with means 2 and 0.2."""
    A, B = np.array([[0, 0.5], [0.5, 0]]), np.diag([1.0, 0])
    return RatioSaddlePointApprox.from_quadratic_forms(A, B, mu=np.array([0.2, 2.0]))


def exact_normal_ratio_cdf(r):
    def f(y):
        tail = sps.norm.cdf if y > 0 else sps.norm.sf
        return sps.norm.pdf(y - 0.2) * tail(r * y - 2)

    c = 40 / abs(r)
    parts = [(-10, -c), (-c, 0), (0, c), (c, 10)]
    return sum(si.quad(f, a, b, epsabs=0, limit=500)[0] for a, b in parts)


@pytest.mark.parametrize("r", [-3e5, -5e5, -1e6, -1e7])
def test_ratio_far_lower_tail(r):
    S = normal_ratio()
    assert S.cdf(r) == pytest.approx(exact_normal_ratio_cdf(r), rel=0.25)
    # Lugannani-Rice in a power tail: a constant factor
    assert S.cdf(r) * r == pytest.approx(S.cdf(-1e5) * -1e5, rel=5e-3)


@pytest.mark.parametrize("r", [5e5, 1e6])
def test_ratio_far_upper_tail(r):
    S = normal_ratio()
    exact = exact_normal_ratio_cdf(-r)  # the far tails are those of a Cauchy variable
    assert S.cdf(r, tail="upper") == pytest.approx(exact, rel=0.25)


@pytest.mark.parametrize("r", [-5e5, -1e6, 1e6])
def test_support_with_undeclared_domain(r):
    W = normal_ratio().cgf.ldot(np.array([1.0, -r]))
    assert UnivariateSaddlePointApprox(W).support() == (-np.inf, np.inf)


def test_support_with_overflow():
    """NaN from an overflow after K' has converged still gives the end of the support."""

    def dK(t):
        return np.exp(t) / (1 + np.exp(t))  # inf / inf above 709

    cgf = spa.UnivariateCumulantGeneratingFunction(
        K=lambda t: np.log((1 + np.exp(t)) / 2), dK=dK, d2K0=0.25, d3K0=0.0
    )
    assert UnivariateSaddlePointApprox(cgf).support() == pytest.approx((0.0, 1.0))


@pytest.mark.parametrize("sign", [1, -1])
def test_ratio_definite_tails(sign):
    S, exact = f_ratio(sign), sps.f(3, 5)
    assert S.cdf(2.5, tail="upper") == pytest.approx(exact.sf(2.5), rel=0.01)
    r = np.array([1e3, 1e6, 1e8])
    np.testing.assert_allclose(S.cdf(r, tail="upper"), exact.sf(r), rtol=0.08)
    r = np.array([1e-3, 1e-8, 1e-12])
    np.testing.assert_allclose(S.cdf(r), exact.cdf(r), rtol=0.08)
    assert list(S.cdf([-np.inf, np.inf], tail="upper")) == [1.0, 0.0]


@pytest.mark.parametrize(
    "x, y",
    [
        ([0.7, -1.6, -0.2, -1.2, 3.4, 3.7], [1.9, 0.8, 1.1, -0.4, 4.4, 5.5]),  # finite beta
        ([1.0, -2.0, 3.0, 0.5], [1.0, 2.0, 3.0, 1.5]),  # positive denominator
        ([0.8, -0.6, 1.9, 0.2, -1.1, 2.4], [1.31, 0.43, -0.71, 2.23, -0.97, 1.61]),  # neither
    ],
)
def test_ratio_tails_add_up(x, y):
    """Also P(R > r) = P(-X / Y < -r), and (-X) / (-Y) for definite pairs."""
    x, y = np.array(x), np.array(y)
    S = RatioSaddlePointApprox.from_sample(x, y)
    r = np.array([-3.0, -0.4, 0.2, 0.5, 3.0])
    lower, upper = np.asarray(S.cdf(r)), np.asarray(S.cdf(r, tail="upper"))
    np.testing.assert_allclose(lower + upper, 1, atol=1e-10)
    if S.definite_pair is not None:
        mirrored = RatioSaddlePointApprox.from_sample(-x, y)
        np.testing.assert_allclose(mirrored.cdf(-r), upper, atol=1e-8)
        negated = RatioSaddlePointApprox.from_sample(-x, -y)
        assert negated.definite_pair[1] != S.definite_pair[1]
        np.testing.assert_allclose(negated.cdf(r), lower, atol=1e-8)
        beta = S.definite_pair[0]
        if np.isfinite(beta):
            assert S.cdf(beta) + S.cdf(beta, tail="upper") == pytest.approx(1)


def test_ratio_normal_upper_tail():
    """Exact for a normal pair with a denominator of either sign."""
    S = RatioSaddlePointApprox(spa.multivariate_norm(loc=[1, 0.5], scale=np.eye(2)))
    mirrored = RatioSaddlePointApprox(spa.multivariate_norm(loc=[-1, 0.5], scale=np.eye(2)))
    r = np.array([-2.0, 0.3, 50.0])
    np.testing.assert_allclose(S.cdf(r, tail="upper"), mirrored.cdf(-r), rtol=1e-6)


def test_ratio_keywords():
    S = f_ratio()
    for kwargs in ({"order": 2}, {"nonsense": 1}):
        with pytest.raises(TypeError, match=next(iter(kwargs))):
            S.cdf(2.5, **kwargs)
    with pytest.raises(ValueError, match="tail"):
        S.cdf(2.5, tail="both")


@pytest.mark.parametrize("diffusion", [0.0, 0.5])
def test_ruin_small_probabilities(diffusion):
    ruin = spa.RuinProbability(spa.exponential(), 0.7, 1, diffusion=diffusion)
    u = np.array([10.0, 120.0, 150.0, 1000.0])
    if diffusion == 0:
        exact = 0.7 * np.exp(-0.3 * u)
    else:  # Lundberg's approximation, exact in the limit
        u = u[1:]
        exact = ruin.lundberg(u)
    np.testing.assert_allclose(ruin.psi(u), exact, rtol=0.08)
    np.testing.assert_allclose(ruin.psi(u, order=2), exact, rtol=0.015)


def test_ruin_small_probability_skovgaard():
    ruin = spa.RuinProbability(spa.exponential(), 0.7, 1)
    p = ruin.psi(150.0, t=1000.0, backend="Skovgaard")
    assert 0 < p <= ruin.psi(150.0)


@pytest.mark.parametrize("t", [None, 10.0])
def test_ruin_refuses_tail(t):
    ruin = spa.RuinProbability(spa.exponential(), 0.7, 1)
    with pytest.raises(TypeError, match="tail"):
        ruin.psi(10.0, t=t, tail="upper")
