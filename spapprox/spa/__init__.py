r"""
Saddle point approximations of densities and distribution functions.

Given the cumulant generating function :math:`K` of a random variable :math:`X` (see
:mod:`spapprox.cgf_base` and :mod:`spapprox.cgfs`), the saddle point approximation of the
density is

.. math::
    f(x) \approx \frac{1}{\sqrt{2\pi K''(t)}}\exp\big(K(t)-tx\big),
    \qquad K'(t)=x,

where :math:`t` solves the saddle point equation (Daniels, 1954). The cdf is approximated
with the Lugannani and Rice (1980) or the Barndorff-Nielsen (1986, 1990) formula, with the
continuity corrections of Daniels (1987) for lattice variables.

Classes
-------
:class:`UnivariateSaddlePointApprox`
    pdf, cdf and ppf of a univariate random variable.
:class:`UnivariateSaddlePointApproxMean`
    The same for the mean of i.i.d. copies, e.g., the bootstrap distribution of a mean.
:class:`MultivariateSaddlePointApprox`
    joint pdf, marginals, the joint cdf (Kolassa, 2003; Kolassa and Li, 2010) and the
    conditional pdf and cdf (Skovgaard, 1987) of a random vector.
:class:`BivariateSaddlePointApprox`
    adds the bivariate cdf of Wang (1990).
:class:`EstimatingEquationSaddlePointApprox`
    distribution of the root of an estimating equation, e.g., a bootstrapped or
    jackknifed M-estimator (Daniels, 1983; Booth and Butler, 1990).
:class:`MultivariateEstimatingEquationSaddlePointApprox`
    the same for a vector-valued root.
:class:`RatioSaddlePointApprox`
    distribution of a ratio :math:`X/Y` whose denominator may take both signs (Broda and
    Kan, 2016).
:class:`SmoothFunctionSaddlePointApprox`
    distribution of a smooth function of a random vector, e.g., the bootstrap distribution of a
    correlation (DiCiccio, Martin and Young, 1994).
:class:`MixtureSaddlePointApprox`
    a finite mixture of approximations and atoms, e.g., a multimodal mixture or a compound
    sum with an atom at zero.
:class:`MultivariateMixtureSaddlePointApprox`
    the same for random vectors, e.g., the losses of several lines of business, some of which
    can be exactly zero.
:class:`ExtendedEmpiricalSaddlePointApprox`
    a density estimate from a sample, also outside its range (Fasiolo et al., 2018).
:class:`GammaShapeInference`
    tests and confidence intervals for the shape of a gamma distribution with unknown scale.

Modules
-------
:mod:`spapprox.spa.base`
    the abstract base class and shared helpers.
:mod:`spapprox.spa.univariate`
    a random variable, or the mean of i.i.d. copies.
:mod:`spapprox.spa.multivariate`
    a random vector, with the bivariate and the conditional approximations.
:mod:`spapprox.spa.bootstrap`
    roots of estimating equations and studentized bootstrap statistics.
:mod:`spapprox.spa.ratio`
    ratios, and marginals after a nonlinear transformation.
:mod:`spapprox.spa.smooth`
    a smooth function of a random vector of any dimension.
:mod:`spapprox.spa.mixture`
    finite mixtures with atoms, univariate and multivariate.
:mod:`spapprox.spa.empirical`
    the extended empirical density estimate.
:mod:`spapprox.spa.compound`
    the sensitivity of the tail of a compound sum to the distribution of its terms.
:mod:`spapprox.spa.ruin`
    ruin probabilities.
:mod:`spapprox.spa.gamma_shape`
    inference on the shape of a gamma distribution.

Every ``pdf`` and ``cdf`` accepts either ``x`` or the saddle point ``t``. Given ``t``,
``x=K'(t)`` is computed directly; given ``x``, the saddle point equation must be solved
numerically per point, which is slower. Generate ``t`` when sweeping a curve, or call
``fit_saddle_point_eqn`` first.

References
----------
[1] Daniels (1954) - Saddlepoint approximations in statistics
[2] Lugannani, Rice (1980) - Saddle point approximation for the distribution of the sum of
    independent random variables
[3] Daniels (1983) - Saddlepoint approximations for estimating equations
[4] Barndorff-Nielsen (1986) - Inference on full or partial parameters based on the
    standardized signed log likelihood ratio
[5] Daniels (1987) - Tail probability approximations
[6] Skovgaard (1987) - Saddlepoint expansions for conditional distributions
[7] Booth, Butler (1990) - Randomization distributions and saddlepoint approximations in
    generalized linear models
[8] Wang (1990) - Saddlepoint approximations for bivariate distributions
[9] Kolassa (2003) - Multivariate saddlepoint tail probability approximations
[10] Butler (2007) - Saddlepoint Approximations with Applications
[11] Kolassa, Li (2010) - Multivariate saddlepoint approximations in tail probability and
     conditional inference
[12] Broda, Kan (2016) - On distributions of ratios
[13] Fasiolo, Wood, Hartig, Bravington (2018) - An extended empirical saddlepoint
     approximation for intractable likelihoods
"""

from .base import SaddlePointApprox
from .bootstrap import (
    EstimatingEquationSaddlePointApprox,
    MultivariateEstimatingEquationSaddlePointApprox,
    StudentizedHuberSaddlePointApprox,
    StudentizedMeanSaddlePointApprox,
)
from .empirical import ExtendedEmpiricalSaddlePointApprox
from .gamma_shape import GammaShapeInference
from .mixture import MixtureSaddlePointApprox, MultivariateMixtureSaddlePointApprox
from .multivariate import BivariateSaddlePointApprox, MultivariateSaddlePointApprox
from .ratio import MarginalSaddlePointApprox, RatioSaddlePointApprox
from .compound import compound_sensitivity
from .ruin import RuinProbability
from .smooth import SmoothFunctionSaddlePointApprox
from .univariate import UnivariateSaddlePointApprox, UnivariateSaddlePointApproxMean

__all__ = [
    "BivariateSaddlePointApprox",
    "EstimatingEquationSaddlePointApprox",
    "ExtendedEmpiricalSaddlePointApprox",
    "GammaShapeInference",
    "MarginalSaddlePointApprox",
    "MixtureSaddlePointApprox",
    "MultivariateEstimatingEquationSaddlePointApprox",
    "MultivariateMixtureSaddlePointApprox",
    "MultivariateSaddlePointApprox",
    "RatioSaddlePointApprox",
    "RuinProbability",
    "compound_sensitivity",
    "SaddlePointApprox",
    "SmoothFunctionSaddlePointApprox",
    "StudentizedHuberSaddlePointApprox",
    "StudentizedMeanSaddlePointApprox",
    "UnivariateSaddlePointApprox",
    "UnivariateSaddlePointApproxMean",
]
