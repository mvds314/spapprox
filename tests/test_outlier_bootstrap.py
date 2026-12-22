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
        (DY, {"outlier": []}),
        (DY, {"outlier": [0, 10]}),
        (DY, {"outlier": [9, -1]}),
        (DY, {"outlier": [0, True]}),
        (DY, {"outlier": list(range(9))}),
        ([1.0, 1.0, 1.0, 5.0], {}),
    ],
)
def test_invalid_input(x, kwargs):
    with pytest.raises(ValueError):
        spa.MixtureSaddlePointApprox.from_bootstrap_outlier(x, **kwargs)


def test_ppf_inverts_cdf():
    approx = spa.MixtureSaddlePointApprox.from_bootstrap_outlier(DY)
    q = np.array([0.05, 0.5, 0.95])
    assert approx.cdf(approx.ppf(q)) == pytest.approx(q, abs=1e-7)


def exact_bootstrap_cdf(x, delta):
    """The exact bootstrap cdf of the mean of data on a lattice with span ``delta``: the
    distribution of the sum is an n-fold convolution."""
    n = len(x)
    z = np.round((x - x.min()) / delta).astype(int)
    size = n * z.max() + 1
    pmf = np.bincount(z, minlength=size) / n
    cum = np.cumsum(np.fft.irfft(np.fft.rfft(pmf, 2 * size) ** n, 2 * size)[:size])

    def cdf(v):
        k = np.floor((np.asarray(v) - x.min()) * n / delta + 1e-6).astype(int)
        return np.where(k < 0, 0.0, cum[np.clip(k, 0, size - 1)])

    return cdf


def test_convolution_is_enumeration(exact_dy):
    grid = np.array([-0.2, 0.0, 0.5])
    assert exact_bootstrap_cdf(DY, 1e-4)(grid) == pytest.approx(exact_cdf(exact_dy, grid))


@pytest.mark.parametrize("second", [3.1, -2.5])
def test_two_outliers_cdf(second):
    x = np.r_[DY, second]
    grid = np.linspace(-0.35, 1.2, 40)
    exact = exact_bootstrap_cdf(x, 1e-4)(grid)
    from_outliers = spa.MixtureSaddlePointApprox.from_bootstrap_outlier
    approx = from_outliers(x, outlier=[9, 10])
    assert np.max(np.abs(approx.cdf(grid) - exact)) < 5e-4
    assert np.max(np.abs(approx.cdf(grid, order=2) - exact)) < 5e-4
    # Splitting off one of the two only is not enough
    assert np.max(np.abs(from_outliers(x, outlier=10).cdf(grid) - exact)) > 5e-3
    assert approx.mean == pytest.approx(x.mean(), abs=1e-8)
    assert approx.variance == pytest.approx(x.var() / len(x), rel=1e-6)


def test_three_outliers_cdf():
    rng = np.random.default_rng(1)
    x = np.r_[np.round(rng.standard_normal(27), 3), 9, -7, 14]
    grid = x.mean() + x.std() / np.sqrt(30) * np.linspace(-3, 3.5, 20)
    approx = spa.MixtureSaddlePointApprox.from_bootstrap_outlier(
        x, outlier=[27, 28, 29], tail_tol=1e-7
    )
    assert np.max(np.abs(approx.cdf(grid) - exact_bootstrap_cdf(x, 1e-3)(grid))) < 1e-4


def test_two_outliers_all_counts():
    n = len(DY)
    approx = spa.MixtureSaddlePointApprox.from_bootstrap_outlier(DY, outlier=[0, 9], tail_tol=0)
    # All (r_1, r_2) with a sum below n, and the n + 1 with a sum of n as atoms
    assert len(approx.components) == n * (n + 1) // 2
    assert len(approx.atoms) == n + 1
    assert sum(approx.atoms.values()) == pytest.approx((2 / n) ** n)
    assert approx.weights.sum() + sum(approx.atoms.values()) == pytest.approx(1)
    assert approx.variance == pytest.approx(DY.var() / n, rel=1e-8)


def test_equal_outliers_are_counted_together():
    """Two outliers with the same value: only their total count matters."""
    x = np.r_[DY, DY[-1]]
    approx = spa.MixtureSaddlePointApprox.from_bootstrap_outlier(x, outlier=[9, 10], tail_tol=0)
    n = len(x)
    assert approx.weights == pytest.approx(sps.binom.pmf(np.arange(n), n, 2 / n))
    assert list(approx.atoms) == [DY[-1]]
    grid = np.linspace(-0.3, 1.2, 20)
    exact = exact_bootstrap_cdf(x, 1e-4)(grid)
    assert np.max(np.abs(approx.cdf(grid) - exact)) < 1e-3


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("tail", ["lower", "upper"])
def test_batched_equals_components(order, tail):
    """The batched saddle points and cdf against the components' own."""
    approx = spa.MixtureSaddlePointApprox.from_bootstrap_outlier(DY, outlier=[0, 9])
    plain = spa.MixtureSaddlePointApprox(
        [c.cgf for c in approx.components], approx.weights, atoms=approx.atoms
    )
    x = np.array([-0.3, 0.1, 0.6])
    y = approx.cdf(x, order=order, tail=tail)
    np.testing.assert_allclose(y, plain.cdf(x, order=order, tail=tail), rtol=1e-6)
    np.testing.assert_allclose(
        approx.pdf(x, normalize_pdf=False), plain.pdf(x, normalize_pdf=False), rtol=1e-6
    )


def test_shared_normalization():
    """Components with the same number of other draws share their normalization."""
    approx = spa.MixtureSaddlePointApprox.from_bootstrap_outlier(DY, outlier=[0, 9], tail_tol=0.1)
    assert len({id(c._base) for c in approx.components}) < len(approx.components)
    c = approx.components[-1]
    own = spa.UnivariateSaddlePointApprox(c.cgf)
    assert c._pdf_normalization == pytest.approx(own._pdf_normalization, rel=1e-5)


def test_all_counts_large_sample():
    """``tail_tol=0`` with counts whose probability underflows."""
    x = np.r_[np.random.default_rng(0).standard_normal(299), 8.0]
    approx = spa.MixtureSaddlePointApprox.from_bootstrap_outlier(x, tail_tol=0)
    assert np.all(approx.weights > 0)
    assert approx.mean == pytest.approx(x.mean(), abs=1e-10)
