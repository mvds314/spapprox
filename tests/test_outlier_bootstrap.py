import itertools

import numpy as np
import pytest
import scipy.stats as sps
from scipy.special import gammaln

import spapprox as spa

# Daniels and Young (1991), the sample of Kuonen (2001), section 5.2: one outlier, 2.0723
DY = np.array(
    [-0.4621, -0.4608, -0.4492, -0.3830, -0.3109, -0.2282, -0.0896, 0.0927, 0.2183, 2.0723]
)


def exact_bootstrap_mean(x):
    """All distinct resamples of ``x`` with their multinomial probabilities: sorted means and
    the cumulative probabilities."""
    n = len(x)
    counts = []
    for bars in itertools.combinations(range(2 * n - 1), n - 1):
        edges = np.r_[-1, bars, 2 * n - 1]
        counts.append(np.diff(edges) - 1)
    counts = np.array(counts)
    logp = gammaln(n + 1) - gammaln(counts + 1).sum(axis=1) - n * np.log(n)
    means = counts @ x / n
    order = np.argsort(means)
    return means[order], np.cumsum(np.exp(logp[order]))


@pytest.fixture(scope="module")
def exact_dy():
    return exact_bootstrap_mean(DY)


def exact_cdf(exact, v):
    means, cp = exact
    i = np.searchsorted(means, v, side="right") - 1
    return np.where(i >= 0, cp[np.maximum(i, 0)], 0.0)


def test_enumeration_sums_to_one(exact_dy):
    assert exact_dy[1][-1] == pytest.approx(1, abs=1e-12)


def test_daniels_young_cdf(exact_dy):
    approx = spa.MixtureSaddlePointApprox.from_bootstrap_outlier(DY)
    grid = np.array([-0.35, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8])
    exact = exact_cdf(exact_dy, grid)
    assert np.max(np.abs(approx.cdf(grid) - exact)) < 1e-3
    # The benchmark separates the two: the plain approximation is off by 0.025 at -0.2
    plain = spa.UnivariateSaddlePointApprox(
        spa.univariate_sample_mean(spa.univariate_empirical(DY), len(DY))
    )
    assert abs(plain.cdf(x=-0.2) - exact_cdf(exact_dy, -0.2)) > 0.02
    assert abs(approx.cdf(-0.2) - exact_cdf(exact_dy, -0.2)) < 1e-3


def test_moments():
    approx = spa.MixtureSaddlePointApprox.from_bootstrap_outlier(DY, tail_tol=0)
    assert approx.mean == pytest.approx(DY.mean(), abs=1e-10)
    assert approx.variance == pytest.approx(DY.var() / len(DY), rel=1e-8)


def test_all_counts_and_atom():
    n = len(DY)
    approx = spa.MixtureSaddlePointApprox.from_bootstrap_outlier(DY, tail_tol=0)
    assert len(approx.components) == n
    assert list(approx.atoms) == [DY[-1]]
    assert approx.atoms[DY[-1]] == pytest.approx(float(n) ** -n)
    assert approx.weights == pytest.approx(sps.binom.pmf(np.arange(n), n, 1 / n))


def test_truncation_large_sample():
    rng = np.random.default_rng(0)
    x = np.r_[rng.standard_normal(99), 8.0]
    approx = spa.MixtureSaddlePointApprox.from_bootstrap_outlier(x)
    assert 5 <= len(approx.components) <= 15
    assert not approx.atoms
    assert approx.weights.sum() == pytest.approx(1)
    assert approx.mean == pytest.approx(x.mean(), abs=1e-8)


def test_outlier_choice():
    default = spa.MixtureSaddlePointApprox.from_bootstrap_outlier(DY)
    explicit = spa.MixtureSaddlePointApprox.from_bootstrap_outlier(DY, outlier=9)
    grid = np.array([-0.2, 0.3])
    assert default.cdf(grid) == pytest.approx(explicit.cdf(grid))
    # Another index: the mixture is still the bootstrap distribution, only differently split
    other = spa.MixtureSaddlePointApprox.from_bootstrap_outlier(DY, outlier=0)
    assert other.mean == pytest.approx(DY.mean(), abs=1e-10)


@pytest.mark.parametrize(
    "x, kwargs",
    [
        ([1.0, 2.0], {}),
        ([[1.0, 2.0, 3.0]], {}),
        ([1.0, 2.0, np.nan], {}),
        (DY, {"outlier": 10}),
        (DY, {"outlier": 1.5}),
        (DY, {"tail_tol": -1}),
        (DY, {"tail_tol": 1}),
    ],
)
def test_invalid_input(x, kwargs):
    with pytest.raises(ValueError):
        spa.MixtureSaddlePointApprox.from_bootstrap_outlier(x, **kwargs)


def test_ppf_inverts_cdf():
    approx = spa.MixtureSaddlePointApprox.from_bootstrap_outlier(DY)
    q = np.array([0.05, 0.5, 0.95])
    assert approx.cdf(approx.ppf(q)) == pytest.approx(q, abs=1e-7)
