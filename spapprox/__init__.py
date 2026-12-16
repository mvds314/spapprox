"""Saddle point approximations of distributions from their cumulant generating functions."""

from importlib.metadata import PackageNotFoundError, version

from .cgf_base import (
    MultivariateCumulantGeneratingFunction,
    UnivariateCumulantGeneratingFunction,
)

from .cgfs import (
    asymmetric_generalized_normal,
    asymmetric_laplace,
    bernoulli,
    binomial,
    bivariate_gamma,
    bivariate_poisson,
    chi2,
    compound,
    compound_poisson,
    equilibrium,
    exponential,
    gamma,
    generalized_normal,
    inverse_gaussian,
    jensen_multivariate_gamma,
    laplace,
    mixture,
    multinomial,
    multivariate_empirical,
    multivariate_norm,
    multivariate_quadratic_form,
    multivariate_sample_mean,
    negative_binomial,
    noncentral_chi2,
    norm,
    poisson,
    quadratic_form,
    univariate_empirical,
    univariate_sample_mean,
    weighted_chi2,
)
from .domain import Domain
from .spa import (
    BivariateSaddlePointApprox,
    EstimatingEquationSaddlePointApprox,
    MixtureSaddlePointApprox,
    MultivariateEstimatingEquationSaddlePointApprox,
    MultivariateSaddlePointApprox,
    RatioSaddlePointApprox,
    RuinProbability,
    UnivariateSaddlePointApprox,
    UnivariateSaddlePointApproxMean,
)
from .bootstrap import ConditionalBootstrap, conditional_bootstrap_bandwidth, optimal_tilt
from .util import Timer

try:
    __version__ = version("spapprox")
except PackageNotFoundError:  # pragma: no cover, e.g. running from a source tree
    __version__ = "unknown"

__all__ = [
    "asymmetric_generalized_normal",
    "asymmetric_laplace",
    "bernoulli",
    "binomial",
    "bivariate_gamma",
    "bivariate_poisson",
    "BivariateSaddlePointApprox",
    "chi2",
    "compound",
    "compound_poisson",
    "equilibrium",
    "conditional_bootstrap_bandwidth",
    "ConditionalBootstrap",
    "Domain",
    "EstimatingEquationSaddlePointApprox",
    "MixtureSaddlePointApprox",
    "exponential",
    "gamma",
    "generalized_normal",
    "inverse_gaussian",
    "jensen_multivariate_gamma",
    "laplace",
    "mixture",
    "multinomial",
    "multivariate_empirical",
    "multivariate_norm",
    "multivariate_quadratic_form",
    "multivariate_sample_mean",
    "MultivariateCumulantGeneratingFunction",
    "MultivariateEstimatingEquationSaddlePointApprox",
    "MultivariateSaddlePointApprox",
    "negative_binomial",
    "noncentral_chi2",
    "norm",
    "optimal_tilt",
    "poisson",
    "quadratic_form",
    "RatioSaddlePointApprox",
    "RuinProbability",
    "Timer",
    "univariate_empirical",
    "univariate_sample_mean",
    "weighted_chi2",
    "UnivariateCumulantGeneratingFunction",
    "UnivariateSaddlePointApprox",
    "UnivariateSaddlePointApproxMean",
]
