"""
Tests for ``split`` in ``MixtureSaddlePointApprox.from_gaussian_copula`` and ``from_vasicek``:
portfolios with a few exposures far above the others, against the exact loss distribution.
"""

import warnings

import numpy as np
import pytest
import scipy.stats as sps

import spapprox as spa

# 100 names, the largest 150 times the median, after Martin, arXiv 1201.0106, Figure 6
V = np.r_[np.tile([1, 1, 1, 2, 1, 1, 3, 1, 2, 1], 9), [5, 8, 10, 12, 15, 20, 25, 30, 70, 150]]
P = np.r_[
    np.tile([0.01, 0.02, 0.04, 0.01, 0.005, 0.02, 0.004, 0.03, 0.01, 0.015], 9),
    [0.005, 0.004, 0.003, 0.003, 0.002, 0.002, 0.001, 0.001, 0.0006, 0.0003],
]
Mix = spa.MixtureSaddlePointApprox


def exact_pmf(v, p):
    f = np.ones(1)
    for vi, pi in zip(v, p):
        f = np.convolve(f, np.r_[1 - pi, np.zeros(vi - 1), pi])
    return f


def exact_es(f, q):
    y, cdf = np.arange(f.size), np.cumsum(f)
    n = int(np.argmax(cdf >= q))
    return n, ((f * y)[n + 1 :].sum() + n * (cdf[n] - q)) / (1 - q)


@pytest.fixture(scope="module")
def independent():
    return Mix.from_gaussian_copula(V, P, np.zeros(V.size), nodes=1, split="auto")


def test_auto_finds_the_large_names(independent):
    assert sorted(independent.split_obligors) == list(range(90, 100))
    assert np.all(np.isin(independent.conditional_pd[0, 90:], [0, 1]))
    assert independent.weights.sum() == pytest.approx(1, abs=1e-12)
    assert independent.mean == pytest.approx(V @ P, rel=1e-12)
    assert independent.variance == pytest.approx(V**2 @ (P * (1 - P)), rel=1e-10)


@pytest.mark.parametrize("q", [0.95, 0.99, 0.999])
def test_independent_quantile_and_shortfall(independent, q):
    var, es = exact_es(exact_pmf(V, P), q)
    assert independent.ppf(q, delta=1) == var
    assert independent.expected_shortfall(q, backend="Gordy", delta=1) == pytest.approx(
        es, rel=2e-3
    )


def test_independent_continuous(independent):
    """Without delta the 99% quantile was 1.88 and the shortfall 143.7."""
    assert independent.ppf(0.99) == pytest.approx(13, abs=0.5)
    assert independent.expected_shortfall(0.99) == pytest.approx(26.93, rel=0.01)


def test_cdf_increases(independent):
    F = independent.cdf(np.arange(0, 200.0), delta=1)
    assert np.all(np.diff(F) > -1e-6)
    exact = np.cumsum(exact_pmf(V, P))[:200]
    assert np.max(np.abs(F - exact)) < 0.01


def test_shortfall_contributions(independent):
    x, f = 13, exact_pmf(V, P)
    exact = np.empty(V.size)
    for i in range(V.size):
        rest = exact_pmf(np.delete(V, i), np.delete(P, i))
        exact[i] = V[i] * P[i] * rest[max(0, x - V[i]) :].sum() / f[x:].sum()
    got = independent.es_contributions(x, backend="Gordy", delta=1)
    np.testing.assert_allclose(got, exact, atol=0.02, rtol=0.01)


def test_vasicek():
    """Correlated defaults, against the exact mixture over the same nodes."""
    v, p = np.r_[np.ones(40, int), 30, 60], np.full(42, 0.02)
    approx = Mix.from_vasicek(v, p, 0.2, nodes=16, split="auto")
    assert sorted(approx.split_obligors) == [40, 41]
    z, w = np.polynomial.hermite_e.hermegauss(16)
    pz = sps.norm.cdf((sps.norm.ppf(p) + np.sqrt(0.2) * z[:, None]) / np.sqrt(0.8))
    f = sum(wk * exact_pmf(v, pk) for wk, pk in zip(w / w.sum(), pz))
    for q in (0.95, 0.99, 0.999):
        var, es = exact_es(f, q)
        assert approx.ppf(q, delta=1) == pytest.approx(var, abs=1)
        assert approx.expected_shortfall(q, backend="Gordy", delta=1) == pytest.approx(
            es, rel=0.01
        )


def test_warning():
    with pytest.warns(RuntimeWarning, match="split='auto'"):
        Mix.from_gaussian_copula(V, P, np.zeros(V.size), nodes=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        even = Mix.from_vasicek(np.ones(50), np.full(50, 0.001), 0.2, nodes=4)
        same = Mix.from_vasicek(np.ones(50), np.full(50, 0.001), 0.2, nodes=4, split="auto")
    assert even.split_obligors == same.split_obligors == ()
    assert even.cdf(1.0, delta=1) == same.cdf(1.0, delta=1)


@pytest.mark.parametrize("split", ["largest", [3], [-1], [0, 0], [0.5], [[0]], [0, 1, 2]])
def test_invalid_split(split):
    with pytest.raises(ValueError, match="split"):
        Mix.from_gaussian_copula([1, 2, 9], [0.1] * 3, np.zeros(3), nodes=1, split=split)
