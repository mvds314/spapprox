"""The cdf with a chi-square or inverse Gaussian base, Wood, Booth and Butler (1993)."""

import numpy as np
import pytest
import scipy.stats as sps
from scipy.special import gammaincc, gammaln

import spapprox as spa

P = np.array([1e-10, 1e-4, 0.05, 0.3, 0.7, 0.95, 0.999])
Approx = spa.UnivariateSaddlePointApprox


def passage(p, a):
    """
    Cgf of the number of steps down of a random walk, up with probability ``p``, before it first
    reaches ``a``, the second example of the paper.
    """
    t0 = -np.log(4 * p * (1 - p))

    def r(t):
        return np.sqrt(-np.expm1(np.asarray(t, dtype=float) - t0))

    def d2K(t):
        return a * (r(t) ** -3 - 1 / r(t)) / 4

    return spa.UnivariateCumulantGeneratingFunction(
        lambda t: a * (-np.asarray(t, dtype=float) + np.log((1 - r(t)) / (2 * (1 - p)))),
        dK=lambda t: a * (1 / r(t) - 1) / 2,
        d2K=d2K,
        d3K=lambda t: d2K(t) * (3 / r(t) ** 2 - 1) / 2,
        domain=spa.Domain(l=t0),
    )


def passage_sf(y, p, a, terms=400_000):
    """``P(X >= y)``, summed upwards from ``y``."""
    j = np.arange(y, y + terms, dtype=float)
    n = a + 2 * j
    log_p = np.log(a / n) + gammaln(n + 1) - gammaln(j + 1) - gammaln(a + j + 1)
    return np.exp(log_p + (a + j) * np.log(p) + j * np.log1p(-p)).sum()


def test_paper_example():
    """It was 0.00026, by Barndorff-Nielsen."""
    approx = Approx(passage(0.51, 1))
    exact = passage_sf(23, 0.51, 1)
    assert exact == pytest.approx(0.100, abs=5e-4)
    for backend in ("LR", "IG", "auto"):
        y = approx.cdf(x=22, tail="upper", delta=1, correction=1, backend=backend)
        assert y == pytest.approx(exact, rel=5e-3)


@pytest.mark.parametrize("p, a", [(0.51, 1), (0.51, 10), (0.7, 1), (0.9, 1)])
def test_passage_times(p, a):
    approx = Approx(passage(p, a))
    for y in (2, 5, 30, 200):
        kwargs = {"delta": 1, "correction": 1, "backend": "auto"}
        exact = passage_sf(y, p, a)
        upper = approx.cdf(x=y - 1, tail="upper", **kwargs)
        assert upper == pytest.approx(exact, rel=0.04)
        assert approx.cdf(x=y - 1, **kwargs) == pytest.approx(1 - upper, abs=1e-12)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize(
    "cgf, dist, backend",
    [(spa.gamma(a), sps.gamma(a), "chi2") for a in (0.1, 0.5, 3, 300)]
    + [(spa.inverse_gaussian(m), sps.invgauss(m), "IG") for m in (0.01, 0.5, 4, 50)],
)
def test_exact_for_its_own_family(cgf, dist, backend, sign):
    """Both tails, also of the reflected variable, near the mean and far from it."""
    approx = Approx(sign * cgf)
    x = np.append(dist.ppf(P), dist.mean() * np.array([1 - 1e-4, 1, 1 + 1e-4, 1.02]))
    for tail, exact in (("lower", dist.cdf(x)), ("upper", dist.sf(x))):
        tail = tail if sign == 1 else {"lower": "upper", "upper": "lower"}[tail]
        for b in (backend, "auto"):
            np.testing.assert_allclose(
                approx.cdf(x=sign * x, tail=tail, backend=b), exact, rtol=1e-6
            )


@pytest.mark.parametrize("rate, shape, rtol", [(1, 1, 0.07), (0.2, 1, 0.4), (0.1, 0.3, 0.6)])
def test_compound_poisson(rate, shape, rtol):
    """A variable of neither family."""
    approx = Approx(spa.compound_poisson(rate, spa.gamma(shape)))
    n = np.arange(1, 200)
    for x in (0.5, 2.0, 5.0, 15.0):
        exact = np.sum(sps.poisson.pmf(n, rate) * gammaincc(n * shape, x))
        assert approx.cdf(x=x, tail="upper", backend="auto") == pytest.approx(exact, rel=rtol)


def test_sample_with_outlier():
    """Neither base fits; they gave 0.78 between the bulk and the outlier."""
    approx = Approx(spa.univariate_empirical([*np.linspace(0, 3, 40), 1000]))
    for backend in ("LR", "auto"):
        assert approx.cdf(x=5.0, backend=backend) == pytest.approx(40 / 41, abs=1e-3)
    assert 1 < approx.ppf(0.5) < 2


def test_normal_and_nearly_symmetric():
    t = np.array([-2.0, -0.1, 0, 0.1, 2])
    for cgf in (spa.norm(1, 2), spa.laplace()):
        t = t if cgf.domain.l is None else t / 4
        y = [Approx(cgf).cdf(t=t, backend=b) for b in ("chi2", "IG", "auto")]
        assert np.all(np.isfinite(y))
    np.testing.assert_allclose(
        Approx(spa.norm(1, 2)).cdf(t=t, backend="auto"), Approx(spa.norm(1, 2)).cdf(t=t)
    )


@pytest.mark.parametrize("correction", [1, 2])
def test_lattice_around_the_mean(correction):
    """The limit at the mean and its lattice term join the formula."""
    approx = Approx(spa.negative_binomial(0.5, 0.05))
    kwargs = {"delta": 1, "correction": correction, "backend": "auto"}
    h = approx._singular_width(approx._cdf_singular_width)
    near = approx.cdf(t=np.array([-1.001, -0.5, 0, 0.5, 1.001]) * h, **kwargs)
    steps = np.diff(near)
    assert np.all(steps > 0)
    np.testing.assert_allclose(steps, steps.mean(), rtol=0.02)
    exact = sps.nbinom(0.5, 0.05)
    x = np.array([1, 5, 9, 10, 20, 60])
    np.testing.assert_allclose(approx.cdf(x=x, tail="upper", **kwargs), exact.sf(x), rtol=0.01)


@pytest.mark.parametrize("backend", ["BN", "chi2", "IG", "auto"])
def test_ppf(backend):
    approx = Approx(spa.gamma(2))
    q = np.array([0.01, 0.5, 0.99])
    for tail in ("lower", "upper"):
        x = approx.ppf(q, backend=backend, tail=tail)
        np.testing.assert_allclose(approx.cdf(x=x, backend=backend, tail=tail), q, rtol=1e-8)
    if backend in ("chi2", "auto"):
        np.testing.assert_allclose(approx.ppf(q, backend=backend), sps.gamma(2).ppf(q), rtol=1e-8)


def test_invalid():
    approx = Approx(spa.gamma(2))
    with pytest.raises(ValueError, match="backend"):
        approx.cdf(x=1.0, backend="gamma")
    with pytest.raises(ValueError, match="backend"):
        approx.ppf(0.5, backend="gamma")
    with pytest.raises(ValueError, match="backend"):
        approx.ppf(0.5, backend="auto", order=2)
    with pytest.raises(ValueError, match="backend"):
        approx.cdf(x=1.0, backend="auto", order=2)


@pytest.mark.parametrize("tail", ["lower", "upper"])
@pytest.mark.parametrize("kwargs", [{}, {"delta": 1}, {"delta": 1, "correction": 1}, {"order": 2}])
def test_batched_mixture_equals_its_components(kwargs, tail):
    """Skewed components, so that the nonnormal base replaces Lugannani-Rice in some of them."""
    v, p = np.r_[np.ones(20), 5, 30], np.full(22, 0.003)
    mix = spa.MixtureSaddlePointApprox.from_vasicek(v, p, 0.3, nodes=8)
    x = np.array([1.0, 3, 6, 12, 31, 36])
    offset = 0 if "delta" not in kwargs else 1 if kwargs.get("correction") == 1 else 0.5
    points = mix._batched_component_saddle_points(x + offset)
    batched = mix._batched_cdf(points, tail=tail, **kwargs)
    for c, t, y in zip(mix.components, points, batched):
        ok = np.isfinite(t) & np.isfinite(y)
        exact = c.cdf(t=t[ok], tail=tail, **kwargs)
        y = c._bound_by_atoms(y[ok], x[ok], tail, kwargs.get("delta"))
        np.testing.assert_allclose(y, exact, rtol=1e-7, atol=1e-14)
