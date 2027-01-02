"""
Tests for ``spa.finite_population_sum``, the sum of a sample drawn without replacement.
"""

from itertools import combinations

import numpy as np
import pytest
import scipy.stats as sps

import spapprox as spa
from spapprox.cgfs import _finite_population_contour, _finite_population_recursion

NAMES = ("K", "dK", "d2K", "d3K", "d4K")

# Wang (1993), Table 1
WANG = np.array(
    """-4.528 25.813 2.381 -5.782 -5.129 -8.253 22.201 2.422 -0.232 3.922 -2.255 -4.910 9.792
    -2.491 -1.982 -7.918 4.787 6.158 1.280 -6.613 -8.058 -3.767 -1.785 -6.974 -7.229 9.627 -7.232
    -2.167 13.929 3.930 -8.033 -3.818 -1.405 2.498 -3.192 -4.989""".split(),
    dtype=float,
)


def _skewed(N, seed=0):
    return 5 + 3 * np.random.default_rng(seed).exponential(size=N)


def _cumulants(x, n):
    """The first four cumulants of the sum, Wang (1993), p. 589."""
    N, m = len(x), x.mean()
    m2, m3, m4 = (((x - m) ** i).mean() for i in (2, 3, 4))
    q = (n - 2) * (2 * N - n - 3) / ((N - 2) * (N - 3))
    f = (N - n) / (N - 1)
    k4 = (3 * (n - 1) * N / (N - 1) * (1 - q) - 3 * n * f**2) * m2**2
    k4 += (1 + (n - 1) / (N - 1) * (6 * q - 7)) * m4
    return n * m, n * f * m2, n * f * (N - 2 * n) / (N - 2) * m3, n * k4


def _tilted_cumulants(sums, t):
    """K(t) and its derivatives for equally likely ``sums``."""
    w = np.exp(t * (sums - sums.mean()))
    K = np.log(w.mean()) + t * sums.mean()
    w /= w.sum()
    m = w @ sums
    c2, c3, c4 = (w @ (sums - m) ** i for i in (2, 3, 4))
    return K, m, c2, c3, c4 - 3 * c2**2


@pytest.mark.parametrize("x", [_skewed(9), np.array([1, 1, 2, 2, 2, 5, 5, 7.0])], ids=["", "ties"])
@pytest.mark.parametrize("n", range(1, 8))
def test_against_enumeration(x, n):
    sums = np.array([sum(c) for c in combinations(x, n)])
    cgf = spa.finite_population_sum(x, n)
    for t in (-1.0, -0.1, 0.0, 0.2, 0.9):
        ref = _tilted_cumulants(sums, t)
        out = [getattr(cgf, name)(t) for name in NAMES]
        np.testing.assert_allclose(out, ref, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("N, n", [(5, 2), (12, 1), (36, 10), (60, 30), (300, 40), (300, 260)])
def test_recursion_and_contour_agree(N, n):
    """Two independent ways to compute the same numbers, far into both tails."""
    x = _skewed(N)
    x = (x - x.mean()) / x.std() / np.sqrt(min(n, N - n))
    t = np.array([-30, -5, -1, -0.01, 0, 0.3, 2, 8.0])
    a, b = _finite_population_recursion(x, n, t), _finite_population_contour(x, n, t)
    for order in range(5):
        # The sd sets the scale of the derivatives
        scale = np.maximum(np.abs(a[order]), np.minimum(1, a[2] ** (order / 2)))
        assert np.max(np.abs(a[order] - b[order]) / scale) < 1e-9, NAMES[order]


@pytest.mark.parametrize("N, n", [(36, 10), (36, 30), (2000, 400), (2000, 1999), (5000, 2500)])
def test_cumulants(N, n):
    x = _skewed(N)
    cgf = spa.finite_population_sum(x, n)
    k1, k2, k3, k4 = _cumulants(x, n)
    sd = np.sqrt(k2)
    assert cgf.K(0) == pytest.approx(0, abs=1e-15)
    np.testing.assert_allclose([cgf.dK0, cgf.d2K0], [k1, k2], rtol=1e-11)
    np.testing.assert_allclose(
        [cgf.d3K0 / sd**3, cgf.d4K0 / sd**4], [k3 / sd**3, k4 / sd**4], atol=1e-9
    )
    assert (cgf / n).dK0 == pytest.approx(x.mean())


@pytest.mark.parametrize("N, n", [(36, 10), (400, 150)])
def test_complement(N, n):
    """The sample and what it leaves behind add up to the population."""
    x = _skewed(N)
    a, b = spa.finite_population_sum(x, n), x.sum() - spa.finite_population_sum(x, N - n)
    t = np.linspace(-1, 1, 7) / np.sqrt(a.d2K0)
    for name in NAMES:
        np.testing.assert_allclose(getattr(a, name)(t), getattr(b, name)(t), rtol=1e-9)


def test_one_draw():
    x = _skewed(20)
    a, b = spa.finite_population_sum(x, 1), spa.univariate_empirical(x)
    t = np.linspace(-1, 1, 7)
    for name in NAMES:
        np.testing.assert_allclose(getattr(a, name)(t), getattr(b, name)(t), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("x, n", [([1.0, 2.0, 6.0], 3), ([2.0] * 5, 3), ([3.0], 1)])
def test_point_mass(x, n):
    cgf = spa.finite_population_sum(x, n)
    total = n * np.mean(x)
    assert cgf.K(0.5) == pytest.approx(total / 2)
    assert cgf.dK(0.5) == pytest.approx(total)
    assert cgf.d2K(0.5) == 0


def test_range():
    x = _skewed(30)
    s = np.sort(x)
    for n in (4, 25):
        cgf = spa.finite_population_sum(x, n)
        ends = np.array([s[:n].sum(), s[-n:].sum()])
        np.testing.assert_allclose(cgf.dK(np.array([-1e6, 1e6])), ends)
        np.testing.assert_allclose(spa.UnivariateSaddlePointApprox(cgf).support(), ends)
        assert np.all(np.isnan(cgf.dK_inv(ends + [-0.1, 0.1])))
        inside = ends + np.array([0.01, -0.01]) * np.ptp(ends)
        np.testing.assert_allclose(cgf.dK(cgf.dK_inv(inside)), inside)


@pytest.mark.parametrize("big", [False, True])
def test_far_tilt_with_ties(big):
    """At a huge t the sample holds the largest values, some of them tied."""
    x = np.r_[np.zeros(1000 if big else 20), np.ones(50 if big else 8), 2.0]
    cgf = spa.finite_population_sum(x, 4)
    t = np.array([-1e30, -50, 50, 1e30])
    np.testing.assert_allclose(cgf.dK(t), [0, 0, 5, 5], atol=1e-8)
    assert np.all(cgf.d2K(t) >= 0)
    assert np.all(np.isfinite([getattr(cgf, name)(t) for name in NAMES]))


@pytest.mark.parametrize("N, ones, n", [(50, 20, 15), (3000, 900, 200)])
def test_hypergeometric(N, ones, n):
    x = np.r_[np.ones(ones), np.zeros(N - ones)]
    ref = sps.hypergeom(N, ones, n)
    approx = spa.UnivariateSaddlePointApprox(spa.finite_population_sum(x, n))
    k = np.round(ref.mean() + ref.std() * np.array([-3, -1, 0, 1, 3]))
    np.testing.assert_allclose(approx.cdf(x=k, delta=1), ref.cdf(k), rtol=1e-2)
    np.testing.assert_allclose(approx.cdf(x=k, delta=1, tail="upper"), ref.sf(k), rtol=1e-2)


# x, and the column G_n of Table 2, which ``wang-finite-population`` recomputed in full
@pytest.mark.parametrize(
    "n, table",
    [
        (
            5,
            {-7.2: 0.0004, -6.0: 0.0091, -4.8: 0.0494, -3.6: 0.1371, -1.6: 0.3528}
            | {1.2: 0.6629, 3.6: 0.8487, 6.0: 0.9468, 8.8: 0.9891, 12.8: 0.9996},
        ),
        (
            10,
            {-5.8: 0.0002, -4.6: 0.0063, -3.4: 0.0482, -2.6: 0.1148, -1.0: 0.3427}
            | {0.2: 0.5527, 2.6: 0.8749, 3.8: 0.9512, 5.4: 0.9908, 7.4: 0.9996},
        ),
    ],
)
def test_wang_table_2(n, table):
    approx = spa.UnivariateSaddlePointApprox(spa.finite_population_sum(WANG, n) / n)
    out = approx.cdf(x=np.array(list(table)), backend="LR")
    np.testing.assert_allclose(out, list(table.values()), atol=6e-5)


def test_large_population():
    """N = 2000, n = 400 against the exact distribution of integer data."""
    x = np.random.default_rng(3).binomial(3, 0.3, 2000)
    n = 400
    counts = np.bincount(x)
    # The number of units per value is multivariate hypergeometric: convolve over the values
    top = 1201
    p = np.zeros((n + 1, top))
    p[0, 0] = 1
    left = len(x)
    for v, c in enumerate(counts):
        left -= c
        new = np.zeros_like(p)
        for drawn in range(n + 1):
            if not p[drawn].any():
                continue
            law = sps.hypergeom(left + c, c, n - drawn)
            lo, hi = max(0, n - drawn - left), min(c, n - drawn)
            for k, pk in zip(range(lo, hi + 1), law.pmf(np.arange(lo, hi + 1))):
                if pk > 1e-30:
                    new[drawn + k, k * v :] += pk * p[drawn, : top - k * v]
        p = new
    law = p[n]
    mean = law @ np.arange(top)
    sd = np.sqrt(law @ (np.arange(top) - mean) ** 2)
    k = np.round(mean + sd * np.array([-5, -2, 0, 2, 5])).astype(int)
    approx = spa.UnivariateSaddlePointApprox(spa.finite_population_sum(x, n))
    np.testing.assert_allclose(
        approx.cdf(x=k.astype(float), delta=1), np.cumsum(law)[k], rtol=2e-3
    )


def test_location_and_scale():
    x, n, t = _skewed(40), 12, np.array([-0.1, 0.05])
    a = spa.finite_population_sum(1e6 + 1e-3 * x, n)
    b = spa.finite_population_sum(x, n)
    np.testing.assert_allclose(a.d2K(1e3 * t), 1e-6 * b.d2K(t), rtol=1e-6)
    np.testing.assert_allclose(a.K(1e3 * t) - 1e9 * n * t, b.K(t), atol=1e-4)


@pytest.mark.parametrize(
    "x, n", [([1.0, 2.0], 0), ([1.0, 2.0], 3), ([1.0, 2.0], 1.5), ([], 1), ([1.0, np.nan], 1)]
)
def test_invalid_input(x, n):
    with pytest.raises(ValueError):
        spa.finite_population_sum(x, n)


def test_two_dimensional_input():
    with pytest.raises(ValueError, match="one-dimensional"):
        spa.finite_population_sum(np.ones((4, 2)), 2)
