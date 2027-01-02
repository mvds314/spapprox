"""The default cdf and quantiles of a skewed variable have a nonnormal base (TODO item 102)."""

import numpy as np
import pytest
import scipy.stats as sps

import spapprox as spa
from spapprox.spa.univariate import _ridders

Approx = spa.UnivariateSaddlePointApprox
Q = np.array([1e-3, 0.05, 0.5, 0.9, 0.99, 1 - 1e-6])


def test_todo_example():
    """It was 0.00054, a possible probability, so nothing replaced it."""
    approx, exact = Approx(spa.negative_binomial(0.05, 0.05)), sps.nbinom(0.05, 0.05).sf(10)
    assert approx.cdf(10, tail="upper", delta=1) == pytest.approx(exact, rel=1e-3)
    assert approx.cdf(10, tail="upper", delta=1, backend="LR") < exact / 40


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize(
    "cgf, dist",
    [(spa.gamma(a), sps.gamma(a)) for a in (0.2, 0.5, 1)]
    + [(spa.inverse_gaussian(m), sps.invgauss(m)) for m in (0.5, 1, 4)],
)
def test_exact_families(cgf, dist, sign):
    """Cdf, quantiles and expected shortfall, also of the reflected variable."""
    approx = Approx(sign * cgf)
    lower, upper = ("lower", "upper") if sign == 1 else ("upper", "lower")
    x = dist.ppf(Q)
    np.testing.assert_allclose(approx.cdf(sign * x, tail=lower), Q, rtol=1e-6)
    np.testing.assert_allclose(approx.ppf(Q, tail=lower), sign * x, rtol=1e-6)
    np.testing.assert_allclose(approx.ppf(1e-9, tail=upper), sign * dist.isf(1e-9), rtol=1e-6)


@pytest.mark.parametrize(
    "cgf, expected",
    [
        (lambda: spa.norm(), "LR"),
        (lambda: spa.gamma(3), "LR"),
        (lambda: spa.exponential(), "auto"),
        (lambda: 3 - 1e6 * spa.exponential(), "auto"),
        (lambda: spa.exponential() + spa.norm(scale=0.1), "auto"),
        # The fourth cumulant would need numerical differentiation of K
        (lambda: _only_k(), "LR"),
        (lambda: _only_k() + spa.gamma(0.1), "LR"),
    ],
)
def test_default_backend(cgf, expected):
    approx = Approx(cgf())
    assert approx._default_backend() == expected
    assert approx._default_backend(order=2) == "LR"


def test_default_backend_ignores_earlier_calls():
    """Computing a numerical fourth cumulant does not make it an analytic one."""
    cgf = _only_k()
    cgf.d4K(0.1)
    assert Approx(cgf)._default_backend() == "LR"


def _only_k():
    return spa.UnivariateCumulantGeneratingFunction(
        lambda t: -np.log1p(-np.asarray(t, dtype=float)), domain=spa.Domain(l=1)
    )


@pytest.mark.parametrize(
    "cgf",
    [
        lambda: spa.compound_poisson(0.5, spa.gamma(0.3)),
        lambda: spa.noncentral_chi2(0.1, 0.5),
        lambda: spa.beta(0.3, 3),
        lambda: spa.mixture([spa.exponential(), spa.exponential(scale=5)], [0.7, 0.3]),
    ],
)
def test_quantiles_invert_the_cdf(cgf):
    """An array, a scalar, after a fit and from either tail."""
    approx, q = Approx(cgf()), np.array([0.85, 0.99, 0.9999])
    x = approx.ppf(q)
    np.testing.assert_allclose(approx.cdf(x), q, rtol=1e-9)
    np.testing.assert_allclose([approx.ppf(v) for v in q], x, rtol=1e-9)
    np.testing.assert_allclose(approx.ppf(1 - q, tail="upper"), x, rtol=1e-7)
    assert np.all(approx.expected_shortfall(q) > x)
    approx.fit_ppf()
    np.testing.assert_allclose(approx.ppf(q[:2]), x[:2], rtol=0.02)


def test_lattice_quantiles():
    dist = sps.nbinom(0.1, 0.05)
    approx = Approx(spa.negative_binomial(0.1, 0.05))
    q = np.array([0.5, 0.8, 0.9, 0.99, 0.9999])
    np.testing.assert_allclose(approx.ppf(q, delta=1), dist.ppf(q), atol=1)
    assert approx.ppf(0.9, delta=1, backend="LR") < 0.5 * dist.ppf(0.9)


def test_no_base_fits():
    """Next to an atom the base would be Barndorff-Nielsen's, which was worse than the default."""
    approx, x = Approx(spa.compound_poisson(0.05, spa.exponential())), np.array([0.5, 2, 6])
    n = np.arange(1, 50)[:, None]
    exact = np.sum(sps.poisson.pmf(n, 0.05) * sps.gamma.sf(x, n), axis=0)
    lr, default, bn = (approx.cdf(x, tail="upper", backend=b) for b in ("LR", None, "BN"))
    assert np.all(np.abs(default / exact - 1) <= np.abs(lr / exact - 1) + 1e-3)
    assert np.all(np.abs(default / exact - 1) < np.abs(bn / exact - 1))


def test_ridders():
    def f(t):
        return np.where(t < 1, t**3, t**3 + 1)

    a, b = np.array([0.0, 0, 0, 2, 0]), np.array([3.0, 3, 3, 3, 1])
    t = _ridders(f, a, b, np.array([0.5, 1.5, 9, 9, 0]))
    np.testing.assert_allclose(t, [0.5 ** (1 / 3), 1, 2, 2, 0], rtol=1e-12)
    assert np.isnan(_ridders(f, np.array([2.0]), np.array([3.0]), np.array([0.0])))[0]


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize(
    "dist, cgf", [(sps.gamma(0.2), spa.gamma(0.2)), (sps.expon(), spa.gamma(1))]
)
def test_partial_expectation(dist, cgf, sign):
    """Of an inverse Gaussian upper tail, "BW" gave 0.33 times the exact one (TODO item 94)."""
    approx, a = Approx(sign * cgf), dist.mean()
    x = np.append(dist.ppf([0.3, 0.9, 1 - 1e-5]), dist.mean())
    upper = a * sps.gamma.sf(x, a + 1)  # E[X 1{X > x}]
    tails = ("upper", "lower") if sign == 1 else ("lower", "upper")
    for tail, exact in zip(tails, (upper, a - upper)):
        y = approx.partial_expectation(sign * x, tail=tail)
        np.testing.assert_allclose(y, sign * exact, rtol=1e-6)
    assert approx.partial_expectation(sign * x[1], tail=tails[0]) == pytest.approx(
        sign * upper[1], rel=1e-6
    )


@pytest.mark.parametrize("phi", [0.51, 0.6, 1, 2])
@pytest.mark.parametrize("p", [0.2, 0.01, 1e-5])
def test_partial_expectation_of_inverse_gaussian(phi, p):
    """By the size-biased variable, whose law is known: E[X 1{X > x}]."""
    approx, x = Approx(spa.inverse_gaussian(1 / phi)), sps.invgauss(1 / phi).isf(p)
    root = 1 / np.sqrt(x)
    mu = 1 / phi
    # E[X 1{X <= x}] = mu (Phi(a) - exp(2 / mu) Phi(b)), from that of the reciprocal
    a, b = root * (x / mu - 1), -root * (x / mu + 1)
    exact = mu * (sps.norm.sf(a) + np.exp(2 / mu + sps.norm.logcdf(b)))
    assert approx.partial_expectation(x, tail="upper") == pytest.approx(exact, rel=1e-6)


@pytest.mark.parametrize("rate, shape", [(0.5, 1), (1, 0.3), (0.5, 4)])
def test_partial_expectation_next_to_an_atom(rate, shape):
    """It increases, from 0 at the atom to the mean, also across the mean."""
    approx = Approx(spa.compound_poisson(rate, spa.gamma(shape)))
    y = approx.partial_expectation(np.append(0, np.geomspace(1e-5, 30, 150)))
    assert y[0] == 0
    assert np.all(np.diff(y) > -1e-12)
    assert y[-1] == pytest.approx(rate * shape, rel=1e-3)
