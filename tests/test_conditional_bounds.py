"""
The conditional cdf where the formulas leave [0, 1], and ``backend="BN"``, which cannot.
"""

import warnings

import numpy as np
import pytest
import scipy.stats as sps

import spapprox as spa

SUM = np.array([[1.0, 0.0], [1.0, 1.0]])


def given_the_sum(x, y):
    """``X`` and ``X + Y``, for independent ``X`` and ``Y``."""
    cgf = spa.MultivariateCumulantGeneratingFunction.from_univariate(x, y).ldot(SUM)
    return spa.MultivariateSaddlePointApprox(cgf)


@pytest.mark.parametrize("backend", ["Skovgaard", "Kolassa"])
def test_probabilities_for_very_skewed_variables(backend):
    """Item 83: 1.149 at 0.002 and -0.149 at 0.008."""
    approx = given_the_sum(spa.gamma(0.005), spa.gamma(0.005))
    x = [0.0002, 0.002, 0.008, 0.0098]
    with pytest.warns(RuntimeWarning, match="leaves"):
        p = approx.conditional_cdf(x, given={1: 0.01}, backend=backend)
    assert np.all((p >= 0) & (p <= 1))
    np.testing.assert_allclose(p, approx.conditional_cdf(x, given={1: 0.01}, backend="BN"))


@pytest.mark.parametrize("backend", ["Skovgaard", "BN", "Kolassa"])
def test_center_of_a_narrow_support(backend):
    """The nodes of the interpolation around the center were outside the support: NaN."""
    approx = given_the_sum(spa.gamma(0.005), spa.gamma(0.005))
    p = approx.conditional_cdf(0.005, given={1: 0.01}, backend=backend)
    assert p == pytest.approx(0.5, abs=1e-4)


def test_bn_continuous():
    """Given the sum, a gamma is a scaled beta variable."""
    approx = given_the_sum(spa.gamma(2.0), spa.gamma(3.0))
    x = np.array([0.2, 1.0, 1.99, 2.0, 2.01, 3.0, 4.5])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = approx.conditional_cdf(x, given={1: 5.0}, backend="BN")
        skovgaard = approx.conditional_cdf(x, given={1: 5.0})
    np.testing.assert_allclose(p, sps.beta(2, 3).cdf(x / 5), rtol=0.02)
    np.testing.assert_allclose(p, skovgaard, atol=1e-3)
    assert np.all(np.diff(p) > 0)


@pytest.mark.parametrize("correction", [1, 2])
def test_bn_lattice(correction):
    """Given the sum, a Poisson count is binomial."""
    approx = given_the_sum(spa.poisson(2.0), spa.poisson(3.0))
    k = np.arange(1, 9)
    p = approx.conditional_cdf(k, given={1: 10.0}, backend="BN", delta=1, correction=correction)
    np.testing.assert_allclose(p, sps.binom(10, 0.4).cdf(k), atol=5e-3)


def test_bn_normal_is_exact_and_ppf_inverts():
    cov = np.array([[1.0, 0.8], [0.8, 1.0]])
    approx = spa.BivariateSaddlePointApprox(spa.multivariate_norm(cov=cov))
    x = np.array([-0.5, 0.8, 2.0])
    p = approx.conditional_cdf(x, given={0: 1.0}, backend="BN")
    np.testing.assert_allclose(p, sps.norm.cdf((x - 0.8) / 0.6), rtol=1e-8)
    np.testing.assert_allclose(approx.conditional_ppf(p, given={0: 1.0}, backend="BN"), x)


def test_fillna_and_unknown_backend():
    approx = given_the_sum(spa.gamma(2.0), spa.gamma(3.0))
    p = approx.conditional_cdf([1.0, 6.0], given={1: 5.0}, fillna=-1.0)
    assert 0 < p[0] < 1 and p[1] == -1
    with pytest.raises(ValueError, match="'BN'"):
        approx.conditional_cdf(1.0, given={1: 5.0}, backend="LR")
