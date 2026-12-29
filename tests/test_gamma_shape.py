"""
Tests for the log ratio of the arithmetic to the geometric mean of a gamma sample,
`gamma_log_ratio`, and the inference on the shape that uses it, `GammaShapeInference`.
"""

import numpy as np
import pytest
import scipy.stats as sps
from scipy.integrate import quad
from scipy.special import digamma, gammaln
from scipy.special import loggamma as complex_gammaln

from spapprox import GammaShapeInference, UnivariateSaddlePointApprox, gamma_log_ratio, logbeta

X = np.array([0.8, 1.9, 0.4, 3.1, 1.2, 0.9, 2.2, 1.5])


def exact_tail(a, n, r, tail):
    """P(R <= r) or P(R > r), by numerical inversion of the cgf along a vertical line."""

    def exponent(s):
        out = n * (complex_gammaln(a - s / n) - gammaln(a))
        return out + gammaln(n * a) - complex_gammaln(n * a - s) - s * np.log(n) - s * r

    cgf = gamma_log_ratio(a, n)
    sd = np.sqrt(cgf.d2K0)
    c = float(cgf.dK_inv(r))
    # Stay away from the pole at zero, on the side of the tail
    c = max(c, 0.3 / sd) if tail == "upper" else min(c, -0.3 / sd)
    top = exponent(c + 0j).real

    # The trapezoidal rule converges exponentially fast here. The integrand decays as
    # u^(-(n + 1) / 2)
    u = 0.02 * np.arange(50_000)
    s = c + 1j * u / sd
    values = (np.exp(exponent(s) - top) / s).real / sd
    integral = 0.02 * (values.sum() - values[0] / 2)
    return np.sign(c) * integral * np.exp(top) / np.pi


@pytest.mark.parametrize("a", [0.05, 1, 5, 40])
@pytest.mark.parametrize("n", [2, 3, 10])
def test_cgf(a, n):
    cgf = gamma_log_ratio(a, n)
    t = n * a * np.array([-20, -1, -0.1, 0, 0.3, 0.99])
    direct = n * (gammaln(a - t / n) - gammaln(a)) + gammaln(n * a) - gammaln(n * a - t)
    assert np.allclose(cgf.K(t), direct - t * np.log(n), rtol=1e-9, atol=1e-9)
    # -n R is a sum of n - 1 logarithms of beta variables
    betas = sum((logbeta(a, k / n) for k in range(2, n)), logbeta(a, 1 / n))
    for name in ["K", "dK", "d2K", "d3K", "d4K"]:
        k = int(name[1]) if name[1:2].isdigit() else name.count("d")
        expected = getattr(betas, name)(-t / n) / (-float(n)) ** k
        assert np.allclose(getattr(cgf, name)(t), expected, rtol=1e-9, atol=1e-12)
    assert np.allclose(cgf.dK_inv(cgf.dK(t)), t, rtol=1e-10, atol=1e-10 * n * a)
    assert np.isnan(cgf.K(n * a)) and np.isnan(cgf.dK_inv(-0.1))


@pytest.mark.parametrize("a", [1e6, 1e12])
def test_cgf_large_shape(a):
    # 2 n a R is close to chi-square with n - 1 = 9 degrees of freedom
    cgf = (2 * 10 * a) * gamma_log_ratio(a, 10)
    chi2_cumulants = [9, 18, 72, 432]
    assert np.allclose([cgf.dK0, cgf.d2K0, cgf.d3K0, cgf.d4K0], chi2_cumulants, rtol=2e-6)
    assert np.isclose(cgf.K(0.3), -4.5 * np.log(1 - 0.6), rtol=2e-6)


@pytest.mark.parametrize("a", [0.05, 0.5, 2, 50])
def test_two_observations(a):
    # n = 2: exp(-2 R) = 4 B (1 - B) is a beta variable with shapes a and 1/2
    dist = sps.beta(a, 0.5)
    q = np.array([1e-6, 0.025, 0.5])
    approx = UnivariateSaddlePointApprox(gamma_log_ratio(a, 2))
    upper = approx.cdf(-np.log(dist.ppf(q)) / 2, tail="upper", order=2)
    lower = approx.cdf(-np.log(dist.isf(q)) / 2, order=2)
    assert np.allclose(upper, q, rtol=0.045)
    assert np.allclose(lower, q, rtol=0.045)


@pytest.mark.parametrize("a", [0.2, 2, 50])
def test_three_observations(a):
    # n = 3: exp(-3 R) is a product of two beta variables, with shapes (a, 1/3) and (a, 2/3)
    b1, b2 = sps.beta(a, 1 / 3), sps.beta(a, 2 / 3)
    approx = UnivariateSaddlePointApprox(gamma_log_ratio(a, 3))
    for q in [1e-3, 0.025, 0.5]:
        r = approx.ppf(q, tail="upper")
        y = np.exp(-3 * r)

        def integrand(v):  # over v = log(b2), as the density is singular for small shapes
            return b1.cdf(y * np.exp(-v)) * b2.pdf(np.exp(v)) * np.exp(v)

        exact = b2.cdf(y) + quad(integrand, np.log(y), 0)[0]
        assert np.isclose(approx.cdf(r, tail="upper", order=2), exact, rtol=0.015)
        assert np.isclose(approx.cdf(r, order=2), 1 - exact, rtol=0.015)


@pytest.mark.parametrize("n, rtol", [(5, 0.005), (10, 1e-3), (30, 1e-4)])
@pytest.mark.parametrize("a", [0.05, 2, 50])
def test_tails_against_inversion(a, n, rtol):
    approx = UnivariateSaddlePointApprox(gamma_log_ratio(a, n))
    # The integrand decays slowly for small n, so no smaller probabilities there
    for q in [1e-3, 0.025, 0.5] if n < 10 else [1e-6, 0.025, 0.5]:
        for tail in ["lower", "upper"]:
            r = approx.ppf(q, tail=tail)
            value = approx.cdf(r, tail=tail, order=2)
            assert np.isclose(value, exact_tail(a, n, r, tail), rtol=rtol)


def test_pvalue_is_uniform():
    # Simulated samples with a scale other than one
    a, n = 0.7, 6
    x = np.random.default_rng(1).gamma(a, 3.0, size=(200_000, n))
    r = np.log(x.mean(axis=1)) - np.log(x).mean(axis=1)
    approx = UnivariateSaddlePointApprox(gamma_log_ratio(a, n))
    for q in [0.025, 0.25, 0.5, 0.75, 0.975]:
        se = np.sqrt(q * (1 - q) / len(r))
        assert abs(np.mean(r <= approx.ppf(q, order=2)) - q) < 4 * se


def test_estimates():
    shape = GammaShapeInference(X)
    assert shape.n == 8
    assert np.isclose(shape.statistic, np.log(X.mean()) - np.log(X).mean(), rtol=1e-13)
    assert np.isclose(np.log(shape.mle) - digamma(shape.mle), shape.statistic, rtol=1e-12)
    assert np.isclose(shape.mle, sps.gamma.fit(X, floc=0)[0], rtol=1e-5)
    med = shape.median_unbiased()
    assert med < shape.mle
    assert np.isclose(shape.pvalue(med, "less"), 0.5, rtol=1e-2)


@pytest.mark.parametrize("order", [1, 2])
def test_interval_inverts_pvalue(order):
    shape = GammaShapeInference(X, order=order)
    lo, hi = shape.interval(0.9)
    assert lo < shape.median_unbiased() < hi
    assert np.allclose([shape.pvalue(lo), shape.pvalue(hi)], 0.1, rtol=1e-8)
    assert shape.pvalue(lo * 0.99) < 0.1 < shape.pvalue(lo * 1.01)
    assert shape.pvalue(hi * 1.01) < 0.1 < shape.pvalue(hi * 0.99)
    # One-sided limits at 95% are the ends of the two-sided interval at 90%
    assert np.allclose(shape.interval(0.95, "greater"), (lo, np.inf))
    assert np.allclose(shape.interval(0.95, "less"), (0, hi))
    assert np.isclose(shape.pvalue(lo, "greater"), 0.05)
    assert np.isclose(shape.pvalue(hi, "less"), 0.05)


def test_direction_of_the_alternatives():
    rng = np.random.default_rng(3)
    large, small = (GammaShapeInference(rng.gamma(a, size=50)) for a in (5, 0.2))
    assert large.pvalue(1, "greater") < 1e-6 and large.pvalue(1, "less") > 0.99
    assert small.pvalue(1, "less") < 1e-6 and small.pvalue(1, "greater") > 0.99
    assert large.pvalue(1) < 1e-6 and small.pvalue(1) < 1e-6


def test_two_observations_interval():
    # The limits solve P(Beta(a, 1/2) <= exp(-2 r)) = 0.025 and 0.975, up to the approximation error
    shape = GammaShapeInference([1.0, 3.0])
    y = np.exp(-2 * shape.statistic)
    lo, hi = shape.interval(0.95)
    assert np.isclose(sps.beta.sf(y, lo, 0.5), 0.025, rtol=0.07)
    assert np.isclose(sps.beta.cdf(y, hi, 0.5), 0.025, rtol=0.07)


@pytest.mark.parametrize("scale", [1e-200, 7.0, 1e300])
def test_scale_invariance(scale):
    shape, scaled = GammaShapeInference(X), GammaShapeInference(scale * X)
    assert np.isclose(shape.statistic, scaled.statistic, rtol=1e-12)
    assert np.allclose(shape.interval(), scaled.interval(), rtol=1e-10)


def test_extreme_data():
    # Data close together: R is half the squared coefficient of variation, 2 n a R chi-square
    d = np.linspace(-1, 1, 10) / 2**20
    shape = GammaShapeInference(1 + d)
    assert np.isclose(shape.statistic, np.mean(d**2) / 2, rtol=1e-9)
    limits = sps.chi2.ppf([0.025, 0.975], 9) / (2 * 10 * shape.statistic)
    assert np.allclose(shape.interval(), limits, rtol=1e-3)
    # Data far apart, where x / max(x) underflows
    shape = GammaShapeInference([1e-300, 1, 1e300])
    assert np.isclose(shape.statistic, 300 * np.log(10) - np.log(3), rtol=1e-12)
    assert 0 < shape.interval()[0] < shape.interval()[1] < 0.01


@pytest.mark.parametrize("a, n", [(0, 5), (-1, 5), (np.nan, 5), (np.inf, 5), (1, 1), (1, 2.5)])
def test_invalid_cgf_arguments(a, n):
    with pytest.raises(ValueError, match="should be"):
        gamma_log_ratio(a, n)


@pytest.mark.parametrize(
    "x, match",
    [
        ([1, 0, 2], "positive"),
        ([1, np.nan], "positive"),
        ([1, np.inf], "positive"),
        ([2, 2, 2], "distinct"),
        ([1], "distinct"),
        ([], "distinct"),
        ([[1, 2], [3, 4]], "one-dimensional"),
    ],
)
def test_invalid_samples(x, match):
    with pytest.raises(ValueError, match=match):
        GammaShapeInference(x)


def test_invalid_options():
    with pytest.raises(ValueError, match="order"):
        GammaShapeInference(X, order=3)
    shape = GammaShapeInference(X)
    with pytest.raises(ValueError, match="alternative"):
        shape.pvalue(1, "smaller")
    with pytest.raises(ValueError, match="alternative"):
        shape.interval(alternative="smaller")
    with pytest.raises(ValueError, match="confidence"):
        shape.interval(95)
    with pytest.raises(ValueError, match="positive"):
        shape.pvalue(0)
