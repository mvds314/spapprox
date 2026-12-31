"""Small upper tails of the resampling classes and their quantiles, and the conditional ones."""

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps

import spapprox as spa

SUM = np.array([[1.0, 0.0], [1.0, 1.0]])
SAMPLE = np.random.default_rng(0).standard_exponential(60)


def given_the_sum(x, y):
    """``X`` and ``X + Y``, for independent ``X`` and ``Y``."""
    cgf = spa.MultivariateCumulantGeneratingFunction.from_univariate(x, y).ldot(SUM)
    return spa.MultivariateSaddlePointApprox(cgf)


@pytest.mark.parametrize("backend", ["Skovgaard", "BN", "Kolassa"])
def test_conditional_upper_tail(backend):
    approx = given_the_sum(spa.gamma(20.0), spa.gamma(30.0))
    dist = sps.beta(20, 30)
    x = np.array([0.2, 0.4, 0.5, 0.95, 0.99])
    kwargs = {"given": {1: 1.0}, "backend": backend}
    upper = approx.conditional_cdf(x, tail="upper", **kwargs)
    assert upper[-1] < 1e-20
    np.testing.assert_allclose(upper, dist.sf(x), rtol=0.02)
    np.testing.assert_allclose(upper + approx.conditional_cdf(x, **kwargs), 1, rtol=1e-12)


@pytest.mark.parametrize("correction", [1, 2])
def test_conditional_upper_tail_of_a_lattice(correction):
    approx = given_the_sum(spa.poisson(20.0), spa.poisson(30.0))
    k = np.array([10, 20, 30, 45])
    upper = approx.conditional_cdf(
        k, given={1: 50.0}, delta=1, correction=correction, tail="upper"
    )
    np.testing.assert_allclose(upper, sps.binom(50, 0.4).sf(k), rtol=0.03)


def test_conditional_tail_is_checked():
    approx = given_the_sum(spa.gamma(2.0), spa.gamma(3.0))
    with pytest.raises(ValueError, match="tail"):
        approx.conditional_cdf(0.5, given={1: 1.0}, tail="right")
    normal = spa.MultivariateSaddlePointApprox(spa.multivariate_norm(loc=0, scale=1, dim=3))
    with pytest.raises(NotImplementedError, match="single variable"):
        normal.conditional_cdf([0.0, 0.0], given={2: 0.0}, tail="upper")


@pytest.mark.parametrize("backend", ["Skovgaard", "Kolassa"])
def test_conditional_ppf_warns(backend):
    """It inverted the formula as it was, and returned NaN or a wrong quantile in silence."""
    approx = given_the_sum(spa.gamma(0.005), spa.gamma(0.005))
    with pytest.warns(RuntimeWarning, match="quantile is not reliable"):
        approx.conditional_ppf(0.95, given={1: 0.01}, backend=backend)


@pytest.mark.parametrize("backend", ["Skovgaard", "BN", "Kolassa"])
def test_conditional_ppf_does_not_warn(backend):
    q = np.array([0.001, 0.05, 0.5, 0.95, 0.999])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gammas = given_the_sum(spa.gamma(2.0), spa.gamma(3.0))
        x = gammas.conditional_ppf(q, given={1: 5.0}, backend=backend)
        np.testing.assert_allclose(
            gammas.conditional_cdf(x, given={1: 5.0}, backend=backend), q, rtol=1e-6
        )
        counts = given_the_sum(spa.poisson(2.0), spa.poisson(3.0))
        k = counts.conditional_ppf(q, given={1: 10.0}, backend=backend, delta=1)
    np.testing.assert_array_equal(k, sps.binom(10, 0.4).ppf(q))


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("given", [None, 60.0])
def test_estimating_equation_upper_tail(sign, given):
    """A weighted mean, with a decreasing (``sign=1``) or an increasing score."""
    approx = spa.EstimatingEquationSaddlePointApprox.from_resampling(
        lambda x, tau: sign * (x - tau),
        SAMPLE,
        spa.exponential(),
        given=given,
        decreasing=sign == 1,
        bracket=(0.3, 3.0),
    )
    tau = np.array([0.7, SAMPLE.mean(), 1.3, 3.4])
    lower, upper = approx.cdf(tau), approx.cdf(tau, tail="upper")
    np.testing.assert_allclose(lower + upper, 1, atol=1e-12)
    assert 0 < upper[-1] < 1e-15  # one minus the cdf would be rounding error
    assert 0 < approx.cdf(0.2) < 1e-12
    # The mirror image of the data
    mirror = spa.EstimatingEquationSaddlePointApprox.from_resampling(
        lambda x, tau: x - tau, -SAMPLE, spa.exponential(), given=given
    )
    np.testing.assert_allclose(upper, mirror.cdf(-tau), rtol=1e-6)
    np.testing.assert_allclose(
        approx.cdf(1.3, tail="upper", interpolate=True), upper[2], rtol=0.05
    )
    assert isinstance(approx.cdf(pd.Series(tau), tail="upper"), pd.Series)


def test_estimating_equation_upper_tail_of_a_lattice():
    """Integer data under the multinomial bootstrap, without and with an increasing score."""
    x = np.array([1.0, 2, 2, 3, 5, 7, 8, 11])
    tails = []
    for sign in (1, -1):
        approx = spa.EstimatingEquationSaddlePointApprox.from_resampling(
            lambda x, tau, sign=sign: sign * (x - tau),
            x,
            spa.poisson(1),
            given=8,
            decreasing=sign == 1,
            delta=1,
        )
        tau = np.array([3.0, 5.0, 6.5, 9.0])
        np.testing.assert_allclose(approx.cdf(tau) + approx.cdf(tau, tail="upper"), 1)
        tails.append(approx.cdf(tau, tail="upper"))
    np.testing.assert_allclose(*tails, rtol=1e-6)


@pytest.mark.parametrize("backend", ["temme", "laplace", "integrate"])
def test_studentized_upper_quantiles(backend):
    approx = spa.StudentizedMeanSaddlePointApprox(SAMPLE)
    q = np.array([0.9, 0.5, 0.025, 1e-8, 1e-25])
    z = approx.ppf(q, backend=backend, tail="upper")
    assert np.all(np.diff(z) > 0)
    # The two tails of the integrated densities are interpolated separately
    np.testing.assert_allclose(approx.cdf(z, backend=backend, tail="upper"), q, rtol=1e-5)
    np.testing.assert_allclose(z[:3], approx.ppf(1 - q[:3], backend=backend), atol=1e-5)
    np.testing.assert_array_equal(
        approx.ppf([0.0, 1.0], backend=backend, tail="upper"),
        approx.ppf([1.0, 0.0], backend=backend),
    )


def test_studentized_upper_quantiles_with_outlier():
    approx = spa.StudentizedMeanSaddlePointApprox(np.append(SAMPLE[:15], 9.0), outlier=15)
    q = np.array([0.9, 0.5, 0.025, 1e-9])
    z = approx.ppf(q, tail="upper")
    np.testing.assert_allclose(approx.cdf(z, tail="upper"), q, rtol=1e-5)
    np.testing.assert_allclose(z[:3], approx.ppf(1 - q[:3]), atol=1e-5)
    np.testing.assert_array_equal(approx.ppf([0.0, 1.0], tail="upper"), approx.ppf([1.0, 0.0]))


def test_marginal_ppf_on_the_grid():
    approx = spa.MultivariateEstimatingEquationSaddlePointApprox(
        lambda x, tau: (x - tau[0])[:, None],
        SAMPLE,
        spa.exponential(),
        given=60,
        bracket=[(0.5, 2.0)],
    )
    q = np.array([0.9, 0.5, 0.025])
    np.testing.assert_allclose(
        approx.marginal_ppf(0, q, tail="upper"), approx.marginal_ppf(0, 1 - q), rtol=1e-6
    )
    with pytest.raises(ValueError, match="tail"):
        approx.marginal_ppf(0, q, tail="right")


def test_marginal_transformation_upper_quantiles():
    """Student's t as a function of a normal and a chi-square variable."""
    k = 40
    X = spa.MultivariateCumulantGeneratingFunction.from_univariate(spa.norm(), spa.chi2(k))
    approx = spa.MarginalSaddlePointApprox(
        X,
        g=lambda y: np.array([y[0] * y[1], k * y[1] ** 2]),
        g_inv=lambda x: np.array([x[0] / np.sqrt(x[1] / k), np.sqrt(x[1] / k)]),
    )
    q = pd.Series([0.9, 0.025, 1e-8, 1e-30])
    z = approx.ppf(q, tail="upper")
    assert isinstance(z, pd.Series)
    np.testing.assert_allclose(z, sps.t(k).isf(q), rtol=2e-3)
    np.testing.assert_allclose(approx.cdf(z, tail="upper"), q, rtol=1e-6)


def test_mixture_pdf_of_a_lattice_is_not_normalized():
    """The default was normalized: 0.08693 for this mixture, where the components give 0.09011."""
    parts = [spa.poisson(2), spa.geometric(0.4)]
    mix = spa.MixtureSaddlePointApprox(parts, [0.5, 0.5])
    expected = np.mean([spa.UnivariateSaddlePointApprox(c).pdf(5.0, delta=1) for c in parts])
    assert mix.pdf(5.0, delta=1) == pytest.approx(expected, rel=1e-10)
    assert mix.pdf(5.0, delta=1, normalize_pdf=True) != pytest.approx(expected, rel=1e-3)
    gammas = spa.MixtureSaddlePointApprox([spa.gamma(2), spa.gamma(3)], [0.5, 0.5])
    assert gammas.pdf(1.0) == gammas.pdf(1.0, normalize_pdf=True)
