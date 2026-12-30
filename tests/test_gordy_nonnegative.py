"""Gordy's expected shortfall is for nonnegative losses only; it used to return wrong numbers."""

import numpy as np
import pytest

import spapprox as spa

MCGF = spa.UnivariateCumulantGeneratingFunction

# All have a positive mean, which was the only thing checked
NEGATIVE = {
    "normal": lambda: spa.norm(5),
    "gumbel": spa.gumbel,
    "laplace": lambda: spa.laplace(4),
    "bimodal": lambda: spa.mixture([spa.norm(), spa.norm(5)], [0.7, 0.3]),
    "shifted gamma": lambda: spa.gamma(3) - 0.01,
    "difference": lambda: spa.gamma(9) - spa.gamma(1),
    "discrete": lambda: spa.discrete([-1, 1, 5], [1e-3, 0.5, 0.499]),
}
NONNEGATIVE = {
    "gamma": lambda: spa.gamma(0.5),
    "inverse gaussian": lambda: spa.inverse_gaussian(1),
    "chi2": lambda: spa.weighted_chi2([1, 2, 0.1]),
    "shifted": lambda: spa.exponential() + 1,
    "compound": lambda: spa.compound_poisson(2, spa.gamma(2), given_positive=True),
    "sum": lambda: spa.gamma(2) + 3 * spa.exponential(),
    "K only": lambda: MCGF(lambda t: -2 * np.log(1 - t), domain=spa.Domain(l=1)),
}


@pytest.mark.parametrize("name", NEGATIVE)
def test_refuses_negative_losses(name):
    approx = spa.UnivariateSaddlePointApprox(NEGATIVE[name]())
    with pytest.raises(ValueError, match="requires a nonnegative loss"):
        approx.expected_shortfall(0.9, backend="Gordy")


@pytest.mark.parametrize("name", NONNEGATIVE)
def test_accepts_nonnegative_losses(name):
    approx = spa.UnivariateSaddlePointApprox(NONNEGATIVE[name]())
    es = approx.expected_shortfall(0.9, backend="Gordy")
    assert es == pytest.approx(approx.expected_shortfall(0.9), rel=0.25)


def test_mixture():
    mixture = spa.MixtureSaddlePointApprox([spa.gamma(2), spa.norm(5)], [0.5, 0.5])
    with pytest.raises(ValueError, match="requires a nonnegative loss"):
        mixture.expected_shortfall(0.9, backend="Gordy")
    mixture = spa.MixtureSaddlePointApprox([spa.gamma(2), spa.gamma(9)], [0.5, 0.5])
    es = mixture.expected_shortfall(0.9, backend="Gordy")
    assert es == pytest.approx(mixture.expected_shortfall(0.9), rel=0.02)
