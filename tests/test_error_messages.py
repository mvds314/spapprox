"""Invalid input raises an error that says what is wrong, not an empty ``AssertionError``."""

import numpy as np
import pytest

import spapprox as spa
from spapprox.util import Timer

UCGF = spa.UnivariateCumulantGeneratingFunction


def test_domain_of_wrong_type():
    with pytest.raises(TypeError, match="Domain"):
        UCGF(lambda t: t**2 / 2, domain=lambda t: True)


def test_density_that_cannot_be_normalized():
    """The cgf of a uniform on (-1, 1), NaN at t = 0, makes the normalizing integral NaN."""

    def K(t):
        with np.errstate(all="ignore"):
            return np.log(np.sinh(t) / t)

    approx = spa.UnivariateSaddlePointApproxMean(UCGF(K), 5)
    with pytest.raises(ValueError, match="cannot be normalized"):
        approx.pdf(t=np.array([0.5]))


@pytest.mark.parametrize("method", ["pdf", "cdf", "partial_expectation"])
def test_neither_x_nor_t(method):
    with pytest.raises(ValueError, match="x or t"):
        getattr(spa.UnivariateSaddlePointApprox(spa.norm()), method)()


def test_neither_x_nor_t_multivariate():
    with pytest.raises(ValueError, match="x or t"):
        spa.MultivariateSaddlePointApprox(spa.multivariate_norm(loc=0, scale=1, dim=3)).cdf()


@pytest.mark.parametrize("q", [-0.1, 1.5, np.nan])
def test_ppf_outside_unit_interval(q):
    with pytest.raises(ValueError, match="q must lie in"):
        spa.UnivariateSaddlePointApprox(spa.norm()).ppf(q)


@pytest.mark.parametrize(
    "f, error, match",
    [
        (lambda: spa.UnivariateSaddlePointApprox(1), TypeError, "cgf should be"),
        (lambda: spa.MultivariateSaddlePointApprox(spa.norm()), TypeError, "cgf should be"),
        (lambda: spa.UnivariateSaddlePointApproxMean(1, 5), TypeError, "cgf should be"),
        (lambda: spa.univariate_sample_mean(1, 5), TypeError, "cgf should be"),
        (lambda: spa.univariate_sample_mean(spa.norm(), 0), ValueError, "sample_size"),
        (lambda: Timer(decimals=-1), ValueError, "decimals"),
    ],
)
def test_wrong_arguments(f, error, match):
    with pytest.raises(error, match=match):
        f()
