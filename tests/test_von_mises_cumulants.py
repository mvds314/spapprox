import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln

import spapprox as spa


def mean(x, w):
    return w @ x


def variance(x, w):
    return w @ (x - w @ x) ** 2


def skewness(x, w):
    d = x - w @ x
    return (w @ d**3) / (w @ d**2) ** 1.5


def correlation(x, w):
    d = x - w @ x
    c = (w * d.T) @ d
    return c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])


POINTS = np.array([0.0, 1.0, 3.0])
POINTS_2D = np.array([[0.0, 0.5], [1.0, 0.0], [3.0, 2.0]])


def exact_cumulants(statistic, points, m):
    """
    Bootstrap cumulants of a sample with every point repeated m times, by enumerating how often
    each of the three points is drawn. Draws of a single point are left out: the statistic may not
    exist there, and their probability is below 1e-13 for m >= 10.
    """
    n = 3 * m
    counts = np.array([(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)])
    counts = counts[counts.max(axis=1) < n]
    p = np.exp(gammaln(n + 1) - gammaln(counts + 1).sum(axis=1) - n * np.log(3))
    values = np.array([statistic(points, c / n) for c in counts])
    k1 = p @ values
    m2, m3, m4 = (p @ (values - k1) ** j for j in (2, 3, 4))
    return np.array([k1, m2, m3, m4 - 3 * m2**2])


def test_exported():
    assert "von_mises_cumulants" in spa.__all__


def test_mean_is_exact():
    x = np.random.default_rng(1).exponential(size=30)
    n, d = len(x), x - x.mean()
    m2, m3, m4 = (np.mean(d**j) for j in (2, 3, 4))
    expected = (x.mean(), m2 / n, m3 / n**2, (m4 - 3 * m2**2) / n**3)
    np.testing.assert_allclose(spa.von_mises_cumulants(mean, x), expected, rtol=1e-6)


def test_variance_mean_and_variance():
    """The mean of the sample variance is exact, its variance up to O(n^-3)."""
    x = np.random.default_rng(2).exponential(size=30)
    n, d = len(x), x - x.mean()
    m2, m4 = np.mean(d**2), np.mean(d**4)
    k1, k2, *_ = spa.von_mises_cumulants(variance, x)
    np.testing.assert_allclose(k1, (n - 1) / n * m2, rtol=1e-8)
    np.testing.assert_allclose(k2, (m4 - m2**2) / n - 2 * (m4 - 2 * m2**2) / n**2, rtol=1e-6)


@pytest.mark.parametrize(
    "statistic, points, m",
    # The skewness needs a larger sample before its leading error term dominates
    [(variance, POINTS, 20), (skewness, POINTS, 40), (correlation, POINTS_2D, 20)],
)
def test_order_of_the_error(statistic, points, m):
    """
    The error is O(n^-2), O(n^-3), O(n^-3) and O(n^-4): doubling n divides it by at least 4, 8, 8
    and 16. A wrong or missing term gives half of that. The exact bootstrap is the reference.
    """
    errors = []
    for k in (m, 2 * m):
        approx = spa.von_mises_cumulants(statistic, np.repeat(points, k, axis=0))
        exact = exact_cumulants(statistic, points, k)
        errors.append(np.abs(approx - exact))
    # Below 1e-5 the error is that of the numerical derivatives
    ok = (errors[1] < errors[0] / [3, 6, 6, 12]) | (errors[1] < 1e-5 * np.abs(exact))
    assert ok.all(), errors[0] / errors[1]


def test_against_bootstrap():
    """The cdf of a variance ratio, from the cumulants, against a simulated bootstrap."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(40, 2)) * [1.0, 1.5]

    def log_ratio(x, w):
        return np.log(variance(x[:, 0], w) / variance(x[:, 1], w))

    weights = rng.multinomial(len(x), np.full(len(x), 1 / len(x)), size=100_000) / len(x)
    m1, m2 = weights @ x, weights @ x**2
    v = m2 - m1**2
    simulated = np.log(v[:, 0] / v[:, 1])
    k = spa.von_mises_cumulants(log_ratio, x)
    np.testing.assert_allclose(k[0], simulated.mean(), atol=0.02 * np.sqrt(k[1]))
    np.testing.assert_allclose(k[1], simulated.var(), rtol=0.05)
    approx = spa.UnivariateSaddlePointApprox(spa.truncated_cgf(*k, damping=0.5 / np.sqrt(40)))
    q = np.array([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    np.testing.assert_allclose(approx.cdf(x=np.quantile(simulated, q)), q, atol=0.01)


def test_weights_are_valid():
    """The statistic only sees nonnegative weights that sum to 1."""
    x = np.random.default_rng(4).normal(size=8)

    def statistic(x, w):
        assert w.shape == x.shape and w.min() > 0
        np.testing.assert_allclose(w.sum(), 1, rtol=1e-12)
        return variance(x, w)

    spa.von_mises_cumulants(statistic, x)


def test_equivariance():
    x = np.random.default_rng(5).gamma(3, size=20)
    k = spa.von_mises_cumulants(skewness, x)
    scaled = spa.von_mises_cumulants(lambda x, w: 5 - 100 * skewness(x, w), x)
    expected = [5 - 100 * k[0], 1e4 * k[1], -1e6 * k[2], 1e8 * k[3]]
    np.testing.assert_allclose(scaled, expected, rtol=1e-5)


def test_input_types():
    x = np.random.default_rng(6).normal(size=(12, 2))
    k = spa.von_mises_cumulants(correlation, x)
    assert all(isinstance(v, float) for v in k)
    np.testing.assert_allclose(spa.von_mises_cumulants(correlation, x.tolist()), k)
    df = pd.DataFrame(x, columns=["a", "b"])
    out = spa.von_mises_cumulants(
        lambda d, w: correlation(d[["a", "b"]].to_numpy(), w), df
    )  # reaches the statistic as a DataFrame
    np.testing.assert_allclose(out, k)


@pytest.mark.parametrize(
    "statistic, x, kwargs, match",
    [
        (mean, [1.0], {}, "two observations"),
        (mean, 1.0, {}, "two observations"),
        (mean, [1.0, 2.0], {"step": 0}, "step"),
        (mean, [1.0, 2.0], {"step": 0.5}, "step"),
        (lambda x, w: np.nan, [1.0, 2.0], {}, "finite number"),
        (lambda x, w: w * x, [1.0, 2.0], {}, "finite number"),
        (lambda x, w: 3.0, [1.0, 2.0], {}, "react"),
        # A weighted median is not smooth: small changes of the weights do not move it
        (lambda x, w: x[np.searchsorted(np.cumsum(w), 0.5)], [1.0, 2.0, 4.0], {}, "react"),
    ],
)
def test_invalid(statistic, x, kwargs, match):
    with pytest.raises(ValueError, match=match):
        spa.von_mises_cumulants(statistic, x, **kwargs)
