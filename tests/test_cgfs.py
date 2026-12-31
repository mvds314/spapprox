from pathlib import Path

from spapprox.cgf_base import has_numdifftools
from spapprox.diff import _has_findiff as has_findiff

if has_numdifftools:
    from spapprox.cgf_base import nd

import warnings

import numpy as np
import pytest
import scipy.stats as sps
from scipy.integrate import quad
from scipy.special import gamma as gamma_fn
from scipy.special import logsumexp

from spapprox import (
    Domain,
    MultivariateCumulantGeneratingFunction,
    UnivariateCumulantGeneratingFunction,
    UnivariateSaddlePointApprox,
    asymmetric_generalized_normal,
    asymmetric_laplace,
    bernoulli,
    binomial,
    bivariate_gamma,
    chi2,
    exponential,
    gamma,
    generalized_normal,
    geometric,
    laplace,
    multivariate_norm,
    negative_binomial,
    norm,
    poisson,
    univariate_empirical,
    univariate_sample_mean,
)
from spapprox.diff import PartialDerivative


@pytest.mark.parametrize(
    "cgf_to_test, cgf, ts, dist, backend",
    [
        # Test cases are set up for a particular logic, and then one more based on the multivariate implementation
        # Case 1: Univariate normal distribution
        pytest.param(
            norm(loc=0, scale=1),
            np.vectorize(
                lambda t, pdf=sps.norm.pdf: np.log(
                    quad(lambda x: pdf(x) * np.exp(t * x), a=-10, b=10)[0]
                ),
                signature="()->()",
            ),
            [0.2, 0.55],
            sps.norm(loc=0, scale=1),
            "numdifftools",
            marks=[
                pytest.mark.skipif(not has_numdifftools, reason="No numdifftools"),
                pytest.mark.slow,
            ],
            id="univariate normal numdifftools",
        ),
        pytest.param(
            norm(loc=0, scale=1),
            np.vectorize(
                lambda t, pdf=sps.norm.pdf: np.log(
                    quad(lambda x: pdf(x) * np.exp(t * x), a=-10, b=10)[0]
                ),
                signature="()->()",
            ),
            [0.2, 0.55],
            sps.norm(loc=0, scale=1),
            "findiff",
            marks=[
                pytest.mark.skipif(not has_findiff, reason="No findiff"),
                pytest.mark.slow,
            ],
            id="univariate normal findiff",
        ),
        pytest.param(
            multivariate_norm(loc=[0, 2], scale=[1, 3])[0],
            norm(loc=0, scale=1).K,
            [0.2, 0.55],
            sps.norm(loc=0, scale=1),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="univariate normal from multivariate findiff",
        ),
        pytest.param(
            multivariate_norm(loc=[0, 2], scale=[1, 3])[0],
            norm(loc=0, scale=1).K,
            [0.2, 0.55],
            sps.norm(loc=0, scale=1),
            "numdifftools",
            marks=pytest.mark.skipif(not has_numdifftools, reason="No numdifftools"),
            id="univariate normal from multivariate numdifftools",
        ),
        # Case 2: Sum of two univariate normal distributions
        pytest.param(
            norm(loc=0, scale=1) + norm(loc=0, scale=1),
            np.vectorize(
                lambda t, pdf=sps.norm(0, np.sqrt(2)).pdf: np.log(
                    quad(lambda x: pdf(x) * np.exp(t * x), a=-10, b=10)[0]
                ),
                signature="()->()",
            ),
            [0.2, 0.55],
            sps.norm(loc=0, scale=np.sqrt(2)),
            "findiff",
            marks=[pytest.mark.skipif(not has_findiff, reason="No findiff"), pytest.mark.slow],
            id="sum of two univariate normal distributions",
        ),
        pytest.param(
            (multivariate_norm(loc=0, scale=1) + multivariate_norm(loc=0, scale=1))[0],
            (norm(loc=0, scale=1) + norm(loc=0, scale=1)).K,
            [0.2, 0.55],
            sps.norm(loc=0, scale=np.sqrt(2)),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="sum of two univariate normal distributions from multivariate",
        ),
        # Case 3: Sum of two univariate normal distributions with different means
        pytest.param(
            norm(loc=1, scale=1) + norm(loc=2, scale=1),
            np.vectorize(
                lambda t, pdf=sps.norm(3, np.sqrt(2)).pdf: np.log(
                    quad(lambda x: pdf(x) * np.exp(t * x), a=-12, b=12)[0]
                )
            ),
            [0.2, 0.55],
            sps.norm(loc=3, scale=np.sqrt(2)),
            "findiff",
            marks=[pytest.mark.skipif(not has_findiff, reason="No findiff"), pytest.mark.slow],
            id="sum of two univariate normal distributions with different means",
        ),
        pytest.param(
            multivariate_norm(loc=[1, 2], scale=[1, 1])[0]
            + multivariate_norm(loc=[1, 2], scale=[1, 1])[1],
            (norm(loc=1, scale=1) + norm(loc=2, scale=1)).K,
            [0.2, 0.55],
            sps.norm(loc=3, scale=np.sqrt(2)),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="sum of two univariate normal distributions with different means from multivariate",
        ),
        # Case 4: Univariate normal distribution scaled by a constant
        pytest.param(
            1.1 * norm(loc=0, scale=1),
            np.vectorize(
                lambda t, pdf=sps.norm(0, 1.1).pdf: np.log(
                    quad(lambda x: pdf(x) * np.exp(t * x), a=-10, b=10)[0]
                ),
                signature="()->()",
            ),
            [0.2, 0.55],
            sps.norm(loc=0, scale=1.1),
            "findiff",
            marks=[
                pytest.mark.skipif(not has_findiff, reason="No findiff"),
                pytest.mark.slow,
            ],
            id="univariate normal distribution scaled by a constant",
        ),
        pytest.param(
            1.1 * multivariate_norm(loc=0, scale=1)[0],
            (1.1 * norm(loc=0, scale=1)).K,
            [0.2, 0.55],
            sps.norm(loc=0, scale=1.1),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="univariate normal distribution scaled by a constant from multivariate",
        ),
        # Case 5: Sum of two univariate normal distributions scaled by a constant and shifted
        pytest.param(
            1.1 * (norm(loc=0, scale=1) + norm(loc=1, scale=1)) - 0.3,
            np.vectorize(
                lambda t, pdf=sps.norm(0.8, 1.1 * np.sqrt(2)).pdf: np.log(
                    quad(lambda x: pdf(x) * np.exp(t * x), a=-10, b=10)[0]
                ),
                signature="()->()",
            ),
            [0.2, 0.55],
            sps.norm(loc=0.8, scale=1.1 * np.sqrt(2)),
            "findiff",
            marks=[pytest.mark.skipif(not has_findiff, reason="No findiff"), pytest.mark.slow],
            id="sum of two univariate normal distributions scaled by a constant and shifted",
        ),
        pytest.param(
            1.1 * (multivariate_norm(loc=0, scale=1)[0] + multivariate_norm(loc=1, scale=1)[0])
            - 0.3,
            (1.1 * (norm(loc=0, scale=1) + norm(loc=1, scale=1)) - 0.3).K,
            [0.2, 0.55],
            sps.norm(loc=0.8, scale=1.1 * np.sqrt(2)),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="sum of two univariate normal distributions scaled by a constant and shifted from multivariate",
        ),
        # Case 6: Univariate normal distribution with loc and scale
        pytest.param(
            norm(loc=1, scale=0.5),
            np.vectorize(
                lambda t: np.log(
                    quad(
                        lambda x, pdf=sps.norm(loc=1, scale=0.5).pdf: pdf(x) * np.exp(t * x),
                        a=-5,
                        b=5,
                    )[0],
                ),
                signature="()->()",
            ),
            [0.2, 0.55],
            sps.norm(loc=1, scale=0.5),
            "findiff",
            marks=[
                pytest.mark.skipif(not has_findiff, reason="No findiff"),
                pytest.mark.slow,
            ],
            id="univariate normal distribution with loc and scale",
        ),
        pytest.param(
            multivariate_norm(loc=1, scale=0.5, dim=2)[0],
            norm(loc=1, scale=0.5).K,
            [0.2, 0.55],
            sps.norm(loc=1, scale=0.5),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="univariate normal distribution with loc and scale from multivariate",
        ),
        # Case 7: Univariate normal manually specified
        pytest.param(
            UnivariateCumulantGeneratingFunction(
                K=lambda t, loc=0, scale=1: loc * t + scale**2 * t**2 / 2
            ),
            np.vectorize(
                lambda t, pdf=sps.norm.pdf: np.log(
                    quad(lambda x: pdf(x) * np.exp(t * x), a=-10, b=10)[0]
                ),
                signature="()->()",
            ),
            [0.2, 0.55],
            sps.norm(loc=0, scale=1),
            "findiff",
            marks=[pytest.mark.skipif(not has_findiff, reason="No findiff"), pytest.mark.slow],
            id="univariate normal manually specified",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(
                UnivariateCumulantGeneratingFunction(
                    K=lambda t, loc=0, scale=1: loc * t + scale**2 * t**2 / 2
                ),
            )[0],
            UnivariateCumulantGeneratingFunction(
                K=lambda t, loc=0, scale=1: loc * t + scale**2 * t**2 / 2
            ).K,
            [0.2, 0.55],
            sps.norm(loc=0, scale=1),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="univariate normal manually specified from multivariate",
        ),
        # Case 8: Univariate exponential
        pytest.param(
            exponential(scale=1),
            np.vectorize(
                lambda t, pdf=sps.expon.pdf: np.log(
                    quad(lambda x: pdf(x) * np.exp(t * x), a=0, b=100)[0]
                ),
                signature="()->()",
            ),
            [0.2, 0.55],
            sps.expon(scale=1),
            "findiff",
            marks=[pytest.mark.skipif(not has_findiff, reason="No findiff"), pytest.mark.slow],
            id="univariate exponential",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(
                norm(0, 1), 2 * exponential(scale=1) / 2
            )[1],
            exponential(scale=1).K,
            [0.2, 0.55],
            sps.expon(scale=1),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="univariate exponential from multivariate",
        ),
        # Case 9: Univariate exponential with scale
        pytest.param(
            exponential(scale=0.5),
            np.vectorize(
                lambda t, pdf=sps.expon(scale=0.5).pdf: np.log(
                    quad(lambda x: pdf(x) * np.exp(t * x), a=0, b=100)[0]
                ),
                signature="()->()",
            ),
            [0.2, 0.55],
            sps.expon(scale=0.5),
            "findiff",
            marks=[pytest.mark.skipif(not has_findiff, reason="No findiff"), pytest.mark.slow],
            id="univariate exponential with scale",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(
                exponential(scale=0.5), exponential(scale=0.5)
            ).ldot([1, 0]),
            exponential(scale=0.5).K,
            [0.2, 0.55],
            sps.expon(scale=0.5),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="univariate exponential with scale from multivariate",
        ),
        # Case 10: Univariate exponential cgf manually specified
        pytest.param(
            UnivariateCumulantGeneratingFunction(K=lambda t: np.log(1 / (1 - t))),
            exponential(scale=1).K,
            [0.2, 0.55],
            sps.expon(scale=1),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="univariate exponential cgf manually specified",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(
                UnivariateCumulantGeneratingFunction(
                    K=lambda t: np.log(1 / (1 - t)),
                )
            )[0],
            exponential(scale=1).K,
            [0.2, 0.55],
            sps.expon(scale=1),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="univariate exponential cgf manually specified from multivariate",
        ),
        # Case 11: Univariate gamma
        pytest.param(
            gamma(a=1.1, scale=0.9),
            np.vectorize(
                lambda t, pdf=sps.gamma(a=1.1, scale=0.9).pdf: np.log(
                    quad(lambda x: pdf(x) * np.exp(t * x), a=0, b=100)[0]
                ),
                signature="()->()",
            ),
            [0.2, 0.55],
            sps.gamma(a=1.1, scale=0.9),
            "findiff",
            marks=[
                pytest.mark.skipif(not has_findiff, reason="No findiff"),
                pytest.mark.slow,
            ],
            id="univariate gamma",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(
                gamma(a=1.1, scale=0.9), gamma(a=2, scale=3)
            ).ldot([1, 0]),
            gamma(a=1.1, scale=0.9).K,
            [0.2, 0.55],
            sps.gamma(a=1.1, scale=0.9),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="univariate gamma from multivariate",
        ),
        pytest.param(
            bivariate_gamma(a=[1.1, 1.2, 1.3], scale=1)[1],
            (gamma(a=1.1, scale=1) + gamma(a=1.3, scale=1)).K,
            [0.2, 0.55],
            sps.gamma(a=1.1 + 1.3, scale=1),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="marginal of bivariate gamma",
        ),
        # Case 12: Univariate chi2
        pytest.param(
            chi2(df=3),
            np.vectorize(
                lambda t, pdf=sps.chi2(df=3).pdf: np.log(
                    quad(lambda x: pdf(x) * np.exp(t * x), a=0, b=100)[0]
                ),
                signature="()->()",
            ),
            [0.2, 0.25],
            sps.chi2(df=3),
            "findiff",
            marks=[pytest.mark.skipif(not has_findiff, reason="No findiff"), pytest.mark.slow],
            id="univariate chi2",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(chi2(df=2), chi2(df=3)).ldot(
                [0, 1]
            ),
            chi2(df=3).K,
            [0.2, 0.25],
            sps.chi2(df=3),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="univariate chi2 from multivariate",
        ),
        # Case 13: Univariate laplace
        pytest.param(
            laplace(loc=0, scale=1),
            np.vectorize(
                lambda t, pdf=sps.laplace(loc=0, scale=1).pdf: np.log(
                    quad(lambda x: pdf(x) * np.exp(t * x), a=-50, b=50)[0]
                ),
                signature="()->()",
            ),
            [0.2, 0.55, -0.23],
            sps.laplace(loc=0, scale=1),
            "findiff",
            marks=[pytest.mark.skipif(not has_findiff, reason="No findiff"), pytest.mark.slow],
            id="univariate laplace",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(
                laplace(loc=0, scale=3), laplace(loc=0, scale=1)
            ).ldot([1, 0]),
            laplace(loc=0, scale=3).K,
            [0.2, 0.1, -0.1],
            sps.laplace(loc=0, scale=3),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="univariate laplace from multivariate",
        ),
        # Case 14: Univariate poisson
        pytest.param(
            poisson(mu=2),
            np.vectorize(
                lambda t, pmf=sps.poisson(mu=2).pmf: np.log(
                    np.sum([np.exp(t * x) * pmf(x) for x in range(100)])
                ),
                signature="()->()",
            ),
            [0.2, 0.55, -0.4],
            sps.poisson(mu=2),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="univariate poisson",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(poisson(mu=2), poisson(mu=2))[
                0
            ],
            lambda t, pmf=sps.poisson(mu=2).pmf: np.log(
                np.sum([np.exp(t * x) * pmf(x) for x in np.arange(100)], axis=0)
            ),
            [0.2, 0.55, -0.4],
            sps.poisson(mu=2),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="univariate poisson from multivariate",
        ),
        # Case 15: Univariate binomial
        pytest.param(
            binomial(n=10, p=0.5),
            lambda t, pmf=sps.binom(n=10, p=0.5).pmf: np.log(
                np.sum([np.exp(t * x) * pmf(x) for x in range(100)], axis=0)
            ),
            [0.2, 0.55],
            sps.binom(n=10, p=0.5),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="univariate binomial",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(
                binomial(n=10, p=0.5), binomial(n=10, p=0.5)
            )[0],
            binomial(n=10, p=0.5).K,
            [0.2, 0.55],
            sps.binom(n=10, p=0.5),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="univariate binomial from multivariate",
        ),
        pytest.param(
            bernoulli(p=0.3),
            lambda t: np.log(0.7 + 0.3 * np.exp(t)),
            [0.2, 0.55, -0.4],
            sps.bernoulli(p=0.3),
            "numdifftools",
            id="univariate bernoulli",
        ),
        # Case 16: Univariate sample mean
        pytest.param(
            univariate_sample_mean(norm(2, 1), 25),
            np.vectorize(
                lambda t, pdf=sps.norm(loc=2, scale=0.2).pdf: np.log(
                    quad(lambda x: pdf(x) * np.exp(t * x), a=-50, b=50)[0]
                ),
                signature="()->()",
            ),
            [0.2, 0.55, -0.23],
            sps.norm(loc=2, scale=0.2),
            "findiff",
            marks=[pytest.mark.skipif(not has_findiff, reason="No findiff"), pytest.mark.slow],
            id="univariate sample mean",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(
                univariate_sample_mean(norm(2, 1), 25), univariate_sample_mean(norm(2, 1), 25)
            )[0],
            univariate_sample_mean(norm(2, 1), 25).K,
            [0.2, 0.55, -0.23],
            sps.norm(loc=2, scale=0.2),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="univariate sample mean from multivariate",
        ),
        # Case 17: Univariate empirical
        pytest.param(
            univariate_empirical(np.arange(10)),
            np.vectorize(
                lambda t, x=np.arange(10): np.log(np.sum(np.exp(t * x) / len(x), axis=0))
            ),
            [0.2, 0.55, -0.23],
            np.arange(10),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="univariate empirical",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(
                univariate_empirical(np.arange(10)), univariate_empirical(np.arange(10))
            )[0],
            univariate_empirical(np.arange(10)).K,
            [0.2, 0.55, -0.23],
            np.arange(10),
            "findiff",
            marks=pytest.mark.skipif(not has_findiff, reason="No findiff"),
            id="univariate empirical from multivariate",
        ),
    ],
)
def test_basic(cgf_to_test, cgf, ts, dist, backend):
    # Test function evaluations
    assert isinstance(cgf_to_test, UnivariateCumulantGeneratingFunction)
    if backend == "numdifftools":
        dcgf = nd.Derivative(cgf, n=1)
        d2cgf = nd.Derivative(cgf, n=2)
        d3cgf = nd.Derivative(cgf, n=3)
    elif backend == "findiff":
        dcgf = PartialDerivative(cgf, 1)
        d2cgf = PartialDerivative(cgf, 2)
        d3cgf = PartialDerivative(cgf, 3)
    else:
        raise ValueError(f"Backend {backend} not supported in test")
    for t in ts:
        assert np.isclose(cgf(t), cgf_to_test.K(t), atol=1e-4)
        assert np.isclose(dcgf(t), cgf_to_test.dK(t))
        assert np.isclose(d2cgf(t), cgf_to_test.d2K(t), atol=1e-6)
        assert np.isclose(d3cgf(t), cgf_to_test.d3K(t), atol=5e-3)
    # Test vectorized evaluation
    assert np.isclose(cgf_to_test.mean, dist.mean())
    assert np.isclose(cgf_to_test.variance, dist.var())
    # Test addition scalar
    for t in ts:
        # Test cumulant generating function
        assert np.isclose(cgf(t) + t, (cgf_to_test + float(1)).K(t))
        assert np.isclose(cgf(t) - 2 * t, (cgf_to_test - int(2)).K(t), atol=1e-5)
        cgf_to_test.add(3, inplace=True)
        assert np.isclose(cgf(t) + 3 * t, cgf_to_test.K(t))
        cgf_to_test.add(-3, inplace=True)
        cgf_to_test.add(3, inplace=False)
        assert np.isclose(cgf(t), cgf_to_test.K(t))
        # Test first derivative
        if backend == "numdifftools":
            dcgf = nd.Derivative(cgf, n=1)
        elif backend == "findiff":
            dcgf = PartialDerivative(cgf, 1)
        else:
            raise ValueError(f"Backend {backend} not supported in test")
        cgf_to_test.add(3, inplace=True)
        assert np.isclose(dcgf(t) + 3, cgf_to_test.dK(t), atol=1e-4)
        assert np.isclose(cgf_to_test.dK0, dcgf(0) + 3)
        cgf_to_test.add(-3, inplace=True)
        assert np.isclose(cgf_to_test.dK0, dcgf(0))
        # Test stored derivatives
        assert np.isclose(cgf_to_test.dK0, dcgf(0))
        assert np.isclose(cgf_to_test.d2K0, d2cgf(0), atol=1e-5)
        assert np.isclose(cgf_to_test.d3K0, d3cgf(0), atol=1e-2)
    # Test multiplication and division with scalar
    for t in ts:
        # Test cumulant generating function
        assert np.isclose(cgf(1.01 * t), (1.01 * cgf_to_test).K(t))
        assert np.isclose(cgf(1.01 * t), (cgf_to_test / (1 / 1.01)).K(t), atol=1e-5)
        cgf_to_test.mul(1.01, inplace=True)
        assert np.isclose(cgf(1.01 * t), cgf_to_test.K(t))
        cgf_to_test.mul(1 / 1.01, inplace=True)
        cgf_to_test.mul(2, inplace=False)
        assert np.isclose(cgf(t), cgf_to_test.K(t))
        # Initialize derivatives
        if backend == "numdifftools":
            dcgf = nd.Derivative(cgf, n=1)
            d2cgf = nd.Derivative(cgf, n=2)
        elif backend == "findiff":
            dcgf = PartialDerivative(cgf, 1)
            d2cgf = PartialDerivative(cgf, 2)
        else:
            raise ValueError(f"Backend {backend} not supported in test")
        # Test first order derivative
        cgf_to_test.mul(1.01, inplace=True)
        assert np.isclose(dcgf(1.01 * t) / (1 / 1.01), cgf_to_test.dK(t), atol=1e-4)
        assert np.isclose(cgf_to_test.dK0, dcgf(0) * 1.01)
        cgf_to_test.mul(1 / 1.01, inplace=True)
        assert np.isclose(cgf_to_test.dK0, dcgf(0))
        # Test second order derivative
        cgf_to_test.mul(1.01, inplace=True)
        assert np.isclose(d2cgf(1.01 * t) / (1 / 1.01) ** 2, cgf_to_test.d2K(t), atol=1e-4)
        assert np.isclose(cgf_to_test.d2K0, d2cgf(0) * 1.01**2, atol=1e-5)
        cgf_to_test.mul(1 / 1.01, inplace=True)
        assert np.isclose(cgf_to_test.d2K0, d2cgf(0), atol=1e-5)
        # Test third order derivative
        cgf_to_test.mul(1.01, inplace=True)
        assert np.isclose(d3cgf(1.01 * t) / (1 / 1.01) ** 3, cgf_to_test.d3K(t), atol=1e-2)
        assert np.isclose(cgf_to_test.d3K0, d3cgf(0) * 1.01**3, atol=1e-2)
        cgf_to_test.mul(1 / 1.01, inplace=True)
        assert np.isclose(cgf_to_test.d3K0, d3cgf(0), atol=1e-2)
    # Test addition other cumulant generating function
    for t in ts:
        assert np.isclose(cgf(t) + cgf(t), (cgf_to_test + cgf_to_test).K(t))
        with pytest.raises(AssertionError):
            cgf_to_test.add(cgf_to_test, inplace=True)


def test_domain():
    # Test simple domain
    cgf = UnivariateCumulantGeneratingFunction(
        K=lambda t: np.power(t, 4),
        domain=Domain(l=1),
    )
    assert np.isclose(cgf.K(0.5), 0.0625)
    assert np.isnan(cgf.K(1.5))
    assert np.isclose(cgf.dK(0.5), 0.5)
    assert np.isnan(cgf.dK(1.5))
    assert np.isclose(cgf.d2K(0.5), 3)
    assert np.isnan(cgf.d2K(1.5))
    assert np.isclose(cgf.d3K(0.5), 12)
    assert np.isnan(cgf.d3K(1.5))
    # Test domain with bounds
    cgf = UnivariateCumulantGeneratingFunction(
        K=lambda t: np.power(t, 4),
        domain=Domain(g=1, l=2),
    )
    assert np.isnan(cgf.K(0.5))
    assert not np.isnan(cgf.K(1.5))
    assert np.isnan(cgf.dK(0.5))
    assert not np.isnan(cgf.dK(1.5))
    assert np.isnan(cgf.d2K(0.5))
    assert not np.isnan(cgf.d2K(1.5))
    assert np.isnan(cgf.d3K(0.5))
    assert not np.isnan(cgf.d3K(1.5))
    if has_findiff:
        # Test by indexing MultivariateCumulantGeneratingFunction
        mvcgf = MultivariateCumulantGeneratingFunction(
            K=np.vectorize(lambda t: np.sum(t**4), signature="(2)->()"),
            domain=Domain(ge=[1, 0], l=[2, 2], dim=2),
            dim=2,
            numdiff_backend="findiff",
        )
        cgf = mvcgf[0]
        assert np.allclose(cgf.K(1), cgf.K([1, 1]))
        assert np.allclose(cgf.K(1), mvcgf.K([1, 0]))
        assert np.isnan(cgf.K(0.5))
        assert not np.isnan(cgf.K(1.5))
        assert np.isnan(cgf.dK(0.5))
        assert not np.isnan(cgf.dK(1.5))
        assert np.isnan(cgf.d2K(0.5))
        assert not np.isnan(cgf.d2K(1.5))
        assert np.isnan(cgf.d3K(0.5))
        assert not np.isnan(cgf.d3K(1.5))
    # Test by indexing MultivariateCumulantGeneratingFunction
    mvcgf = MultivariateCumulantGeneratingFunction(
        K=np.vectorize(lambda t: np.sum(t**4), signature="(2)->()"),
        domain=Domain(ge=[1, 0], l=[2, 2], dim=2),
        dim=2,
        numdiff_backend="numdifftools",
    )
    cgf = mvcgf[0]
    assert np.allclose(cgf.K(1), cgf.K([1, 1]))
    assert np.allclose(cgf.K(1), mvcgf.K([1, 0]))
    assert np.isnan(cgf.K(0.5))
    assert not np.isnan(cgf.K(1.5))
    assert np.isnan(cgf.dK(0.5))
    assert not np.isnan(cgf.dK(1.5))
    # Another test
    cgf = UnivariateCumulantGeneratingFunction(
        K=lambda t: t**4,
        domain=Domain(g=0, l=2),
    )
    val = cgf.K([-1, 1])
    assert np.isnan(val[0])
    assert not np.isnan(val[1])


@pytest.mark.parametrize(
    "cgf",
    [
        UnivariateCumulantGeneratingFunction(
            K=lambda t: t**4,
            domain=Domain(l=1),
        ),
        univariate_empirical(np.arange(10)),
        multivariate_norm(np.zeros(2), np.eye(2))[0],
    ],
)
def test_return_type(cgf):
    for f in [cgf.K, cgf.dK]:
        assert np.isscalar(f(10))
        assert not np.isscalar(f([10]))
        assert not np.isscalar(f([10, 10]))
        if 10 not in cgf.domain:
            assert np.isnan(f(10))
            assert np.isnan(f([10])).all()
            assert np.isnan(f([10, 10])).all()
        assert np.isscalar(f(0)) and not np.isnan(f(0))
        assert not np.isscalar(f([0, 1]))
        if 1 not in cgf.domain:
            assert np.isnan(f([0, 1])).any() and not np.isnan(f([0, 1])).all()
            assert (
                not np.isscalar(f([1, 1], fillna=0))
                and not np.isnan(f([1, 1], fillna=0)).any()
                and np.allclose(f([1, 1], fillna=0), 0)
            )


@pytest.mark.parametrize(
    "cgf,ts",
    [
        pytest.param(
            norm(loc=0, scale=1),
            [0.2, 0.55],
            id="Standard normal",
        ),
        pytest.param(
            multivariate_norm(np.zeros(2), np.eye(2))[0],
            [0.2, 0.55],
            id="Standard normal from multivariate",
        ),
        pytest.param(
            norm(loc=1, scale=0.5),
            [0.2, 0.55],
            id="Transformed normal",
        ),
        pytest.param(
            multivariate_norm(np.ones(2), np.eye(2))[0],
            [0.2, 0.55],
            id="Transformed normal from multivariate",
        ),
        pytest.param(
            UnivariateCumulantGeneratingFunction(
                K=lambda t, loc=0, scale=1: loc * t + scale**2 * t**2 / 2
            ),
            [0.2, 0.55],
            id="Univariate manually specified",
        ),
        pytest.param(
            exponential(scale=1),
            [0.2, 0.55, 0.95],
            id="Univariate exponential",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(exponential(scale=1))[0],
            [0.2, 0.55, 0.95],
            id="Univariate exponential from multivariate",
        ),
        pytest.param(
            exponential(scale=0.5),
            [0.2, 0.55, 0.95],
            id="Scaled univariate exponential",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(exponential(scale=0.5))[0],
            [0.2, 0.55, 0.95],
            id="Scaled univariate exponential from multivariate",
        ),
        pytest.param(
            UnivariateCumulantGeneratingFunction(K=lambda t: np.log(1 / (1 - t))),
            [0.2, 0.55, 0.95],
            id="Manually specified univariate exponential",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(
                UnivariateCumulantGeneratingFunction(K=lambda t: np.log(1 / (1 - t)))
            )[0],
            [0.2, 0.55, 0.95],
            id="Manually specified univariate exponential from multivariate",
        ),
        pytest.param(
            gamma(a=2, scale=0.5),
            [0.2, 0.55],
            id="Scaled univariate gamma",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(gamma(a=2, scale=0.5))[0],
            [0.2, 0.55],
            id="Scaled univariate gamma from multivariate",
        ),
        pytest.param(
            bivariate_gamma([0, 1.1, 1.2])[0],
            [0.2, 0.55],
            id="Scaled univariate gamma from bivariate gamma",
        ),
        pytest.param(
            bivariate_gamma([1.3, 1.1, 1.2], loc=0.05, scale=1.05)[0],
            [0.2, 0.55],
            id="Sliced bivariate gamma",
        ),
        pytest.param(
            chi2(df=3),
            [0.2, 0.25],
            id="Univariate chi2",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(chi2(df=3))[0],
            [0.2, 0.25],
            id="Univariate chi2 from multivariate",
        ),
        pytest.param(
            laplace(loc=0, scale=1),
            [0.2, 0.55, -0.23],
            id="Univariate Laplace",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(laplace(loc=0, scale=1))[0],
            [0.2, 0.55, -0.23],
            id="Univariate Laplace from multivariate",
        ),
        pytest.param(
            poisson(mu=2),
            [0.2, 0.55, -0.4],
            id="Univariate poisson",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(poisson(mu=2))[0],
            [0.2, 0.55, -0.4],
            id="Univariate poisson from multivariate",
        ),
        pytest.param(
            binomial(n=10, p=0.5),
            [0.2, 0.55],
            id="Univariate binomial",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(binomial(n=10, p=0.5))[0],
            [0.2, 0.55],
            id="Univariate binomial from multivariate",
        ),
        pytest.param(bernoulli(p=0.3), [0.2, 0.55, -0.4], id="Univariate bernoulli"),
        pytest.param(
            univariate_sample_mean(norm(2, 1), 25),
            [0.2, 0.55, -0.23],
            id="Univariate sample mean",
        ),
        pytest.param(
            MultivariateCumulantGeneratingFunction.from_univariate(
                univariate_sample_mean(norm(2, 1), 25)
            )[0],
            [0.2, 0.55, -0.23],
            id="Univariate sample mean from multivariate",
        ),
    ],
)
def test_dKinv(cgf, ts):
    for t in ts:
        assert np.isclose(cgf.dK_inv(cgf.dK(t)), t)
    assert np.allclose(cgf.dK_inv(cgf.dK(ts[:1])), ts[:1])
    assert np.allclose(cgf.dK_inv(cgf.dK(ts)), ts)
    assert np.allclose(cgf.dK_inv(cgf.dK(ts)), [cgf.dK_inv(cgf.dK(t)) for t in ts])


def test_poisson_negative_t():
    mu = 1.5
    cgf = poisson(mu=mu)
    ts = np.array([-3.0, -1.0, -0.2])
    assert np.allclose(cgf.K(ts), mu * (np.exp(ts) - 1))
    assert np.allclose(cgf.dK(ts), mu * np.exp(ts))
    assert np.allclose(cgf.d2K(ts), mu * np.exp(ts))
    assert np.allclose(cgf.d3K(ts), mu * np.exp(ts))
    assert np.isclose(cgf.K(-1.0), mu * (np.exp(-1.0) - 1))


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(lambda scale: multivariate_norm(scale=scale), id="multivariate norm"),
        pytest.param(
            lambda scale: bivariate_gamma(a=[1.3, 1.1, 1.2], scale=scale), id="bivariate gamma"
        ),
    ],
)
def test_vector_scale_does_not_mutate_raw_cumulants(factory):
    scale = np.array([1.0, 2.0])
    unscaled = factory(1)
    d2K0 = unscaled.d2K0 * np.outer(scale, scale)
    d3K0 = unscaled.d3K0 * np.einsum("i,j,k->ijk", scale, scale, scale)
    cgf = factory(scale)
    for _ in range(3):
        assert np.allclose(cgf.d2K0, d2K0)
        assert np.allclose(cgf.d3K0, d3K0)
        assert np.allclose(cgf.cov, d2K0)
        cgf.scale = scale.copy()
    assert np.allclose(cgf._d2K0_raw, unscaled.d2K0)
    assert np.allclose(cgf._d3K0_raw, unscaled.d3K0)
    derived = cgf.mul(1.0)
    assert np.allclose(derived.d2K0, d2K0)
    assert np.allclose(derived.d3K0, d3K0)
    assert np.allclose(cgf.d2K0, d2K0)
    assert np.allclose(cgf.d3K0, d3K0)


@pytest.mark.parametrize(
    "cgf",
    [
        pytest.param(exponential(scale=2) + norm(), id="exp(2) + norm"),
        pytest.param(exponential(scale=0.5) + norm(), id="exp(0.5) + norm"),
        pytest.param(-1 * exponential(scale=2) + norm(), id="-exp(2) + norm"),
        pytest.param(exponential(scale=0.5) + gamma(a=3, scale=2), id="exp(0.5) + gamma"),
        pytest.param(univariate_sample_mean(exponential(scale=2), 5), id="mean exp(2)"),
        pytest.param(univariate_sample_mean(-1 * exponential(scale=0.5), 3), id="mean -exp(0.5)"),
        pytest.param(
            univariate_sample_mean(exponential(scale=2) + norm(), 4), id="mean exp(2) + norm"
        ),
    ],
)
def test_derived_domain_matches_K(cgf):
    ts = np.linspace(-6, 6, 241)
    with np.errstate(all="ignore"):
        finite = np.isfinite([cgf.K(t) for t in ts])
    assert np.array_equal([t in cgf.domain for t in ts], finite)


def test_derived_domain_scale_values():
    sm = univariate_sample_mean(exponential(scale=2), 5)
    assert 2.4 in sm.domain and 4.0 not in sm.domain
    s = exponential(scale=2) + norm()
    assert 0.4 in s.domain and 0.8 not in s.domain
    assert np.isclose((exponential(scale=0.5) + norm()).K(1.5), 1.5**2 / 2 - np.log(1 - 0.75))


def test_dKinv_with_t0():
    cgf = UnivariateCumulantGeneratingFunction(
        K=lambda t: t**2 / 2,
        dK=lambda t: t,
        d2K=lambda t: np.ones(np.asanyarray(t).shape),
    )
    assert np.allclose(cgf.dK_inv(np.array([0.5, -0.3]), t0=np.zeros(2)), [0.5, -0.3])


_DKINV_BRACKET_SCRIPT = """
import numpy as np
from spapprox import Domain, UnivariateCumulantGeneratingFunction

cgf = UnivariateCumulantGeneratingFunction(
    K=lambda t: -np.log(1 - t), domain=Domain(l=1), loc=5.0
)
t = cgf.dK_inv(5.01, method="brentq")
assert np.isclose(t, -99.0), t
assert np.isclose(cgf.dK(t), 5.01)
t = cgf.dK_inv(25.0, method="brentq")
assert np.isclose(t, 0.95), t
try:
    cgf.dK_inv(4.0, method="brentq")
except Exception as e:
    assert "Could not find valid lb" in str(e), e
else:
    raise AssertionError("expected failure for x below the infimum of dK")
"""


def test_dKinv_bracket_search_with_loc():
    # Run in a subprocess so a regression to an infinite loop fails instead of hanging
    import subprocess
    import sys

    try:
        res = subprocess.run(
            [sys.executable, "-c", _DKINV_BRACKET_SCRIPT],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("dK_inv bracket search did not terminate")
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(
            "numdifftools",
            marks=pytest.mark.skipif(not has_numdifftools, reason="No numdifftools"),
        ),
        pytest.param("findiff", marks=pytest.mark.skipif(not has_findiff, reason="No findiff")),
    ],
)
def test_cumulants_at_zero_without_analytic_derivatives(backend):
    # Gamma(3) cumulants: 3, 3, 6; X = 2 Z + 1 gives 7, 12, 48
    cgf = UnivariateCumulantGeneratingFunction(
        K=lambda t: -3 * np.log(1 - t), domain=Domain(l=1), numdiff_backend=backend
    )
    assert np.allclose([cgf.dK0, cgf.d2K0, cgf.d3K0], [3, 3, 6], rtol=1e-4)
    cgf = UnivariateCumulantGeneratingFunction(
        K=lambda t: -3 * np.log(1 - t), domain=Domain(l=1), loc=1, scale=2, numdiff_backend=backend
    )
    assert np.allclose([cgf.dK0, cgf.d2K0, cgf.d3K0], [7, 12, 48], rtol=1e-4)
    sample = np.array([1.0, 2.0, 4.0])
    assert np.isclose(univariate_empirical(sample).d2K0, np.var(sample), rtol=1e-6)


if __name__ == "__main__":
    if True:
        pytest.main(
            [
                str(Path(__file__)),
                # str(Path(__file__)) + "::test_dKinv",
                # "-k",
                # "test_basic",
                "--durations=10",
                # "--tb=auto",
                "--tb=no",
                "-v",
                # "--pdb",
                # "-W error",
                "-s",
                # "-m not slow",
                # "-m tofix",
            ]
        )


@pytest.mark.parametrize("loc, scale", [(0, 1), (2, 3)])
def test_laplace_dK_inv_at_mean(loc, scale):
    cgf = laplace(loc=loc, scale=scale)
    assert cgf.dK_inv(loc) == 0
    x = loc + scale * np.array([-1e8, -2.0, -1e-10, 1e-10, 0.5, 1e8])
    assert np.allclose(cgf.dK(cgf.dK_inv(x)), x, rtol=1e-8)
    spa = UnivariateSaddlePointApprox(cgf)
    assert np.isclose(spa.cdf(x=loc), 0.5)
    assert np.isclose(spa.pdf(x=loc), spa.pdf(t=0))


@pytest.mark.parametrize("other", [np.int64(2), np.float32(2.0), np.array(2.0)])
def test_numpy_scalar_algebra(other):
    cgf = norm(loc=1, scale=3)
    assert np.isclose((cgf + other).mean, 3)
    assert np.isclose((cgf - other).mean, -1)
    assert np.isclose((cgf * other).mean, 2)
    assert np.isclose((cgf * other).variance, 36)
    assert np.isclose((other * cgf).mean, 2)


def test_univariate_empirical_no_overflow():
    x = np.array([1000.0, 1001.0, 1003.0])
    cgf = univariate_empirical(x)
    t = np.array([-1.0, 0.0, 1.0, 50.0])
    # Exact values, shifted by the max to avoid overflow in the reference
    tx = np.outer(t, x - x.max())
    K = np.log(np.exp(tx).mean(axis=1)) + t * x.max()
    w = np.exp(tx) / np.exp(tx).sum(axis=1, keepdims=True)
    assert np.allclose(cgf.K(t), K)
    assert np.allclose(cgf.dK(t), w @ x)
    assert np.isclose(cgf.K(1.0), K[2])
    assert np.isclose(cgf.dK(1.0), (w @ x)[2])
    m = w @ x
    assert np.allclose(cgf.d2K(t), (w * (x - m[:, None]) ** 2).sum(axis=1), rtol=1e-10)
    assert np.allclose(cgf.d3K(t), (w * (x - m[:, None]) ** 3).sum(axis=1), rtol=1e-10)
    assert np.isclose(cgf.d3K(1.0), (w[2] * (x - m[2]) ** 3).sum(), rtol=1e-10)


@pytest.mark.parametrize("scale", [1e-2, 1, 50])
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("numdifftools", marks=pytest.mark.skipif(not has_numdifftools, reason="")),
        pytest.param("findiff", marks=pytest.mark.skipif(not has_findiff, reason="No findiff")),
    ],
)
def test_univariate_empirical_scale(scale, backend):
    # The sample is standardized, so numerical derivatives do not depend on its scale
    x = 3 + scale * np.random.default_rng(0).standard_normal(50)
    cgf = univariate_empirical(x)
    cgf._numdiff_backend = backend
    t = 0.7 / scale
    w = np.exp(t * x - (t * x).max())
    w /= w.sum()
    c = x - w @ x
    assert np.isclose(cgf.d2K(t), w @ c**2, rtol=1e-5)
    assert np.isclose(cgf.d3K(t), w @ c**3, rtol=1e-4)


def test_dK_inv_at_initial_bracket_end():
    # x equal to dK at the initial upper end of the bracket used to fail the bracket check
    cgf = MultivariateCumulantGeneratingFunction.from_univariate(gamma(a=3), gamma(a=2)).ldot(
        np.array([[1, 0], [0.5, 1]])
    )[0]
    assert np.isclose(cgf.dK_inv(cgf.dK(0.9)), 0.9)


@pytest.mark.parametrize(
    "cgf, dist, ts",
    [
        pytest.param(
            asymmetric_laplace(kappa=2, loc=1, scale=3),
            sps.laplace_asymmetric(2, loc=1, scale=3),
            [-0.1, 0.05, 0.6],
            id="asymmetric laplace",
        ),
        pytest.param(
            asymmetric_laplace(kappa=0.5), sps.laplace_asymmetric(0.5), [-1.5, 0.3], id="kappa<1"
        ),
        pytest.param(
            generalized_normal(beta=1.5, loc=1, scale=2),
            sps.gennorm(1.5, loc=1, scale=2),
            [-1, 0.2, 2],
            id="generalized normal beta=1.5",
        ),
        pytest.param(generalized_normal(beta=4), sps.gennorm(4), [-1, 4], id="beta=4"),
        pytest.param(negative_binomial(r=3, p=0.4), sps.nbinom(3, 0.4), [-1, 0.1, 0.4], id="nb"),
        pytest.param(geometric(p=0.2), sps.geom(0.2), [-1, 0.1, 0.2], id="geometric"),
    ],
)
def test_additional_distributions(cgf, dist, ts):
    mean, var, skew = dist.stats("mvs")
    assert np.allclose([cgf.dK0, cgf.d2K0, cgf.d3K0 / var**1.5], [mean, var, skew])
    for t in ts:
        K = cgf.K(t)
        if isinstance(dist.dist, sps.rv_discrete):
            k = np.arange(5000)
            assert np.isclose(logsumexp(t * k + dist.logpmf(k)), K)
        else:
            x, s = cgf.dK(t), np.sqrt(cgf.d2K(t))
            f = lambda y: np.exp(t * y + dist.logpdf(y) - K)
            assert np.isclose(quad(f, x - 40 * s, x + 40 * s, points=[x], limit=500)[0], 1)
        assert np.isclose(cgf.dK_inv(cgf.dK(t)), t)
    h = 1e-5
    t = np.asarray(ts, float)
    assert np.allclose((cgf.K(t + h) - cgf.K(t - h)) / (2 * h), cgf.dK(t), rtol=1e-5)
    assert np.allclose((cgf.dK(t + h) - cgf.dK(t - h)) / (2 * h), cgf.d2K(t), rtol=1e-5)
    assert np.allclose((cgf.d2K(t + h) - cgf.d2K(t - h)) / (2 * h), cgf.d3K(t), rtol=1e-4)
    discrete = isinstance(dist.dist, sps.rv_discrete)
    x = dist.ppf([0.05, 0.3, 0.7, 0.95]).astype(float)
    cdf = UnivariateSaddlePointApprox(cgf).cdf(x=x, **({"delta": 1} if discrete else {}))
    assert np.allclose(cdf, dist.cdf(x), atol=2e-2)


def test_generalized_normal_beta():
    assert generalized_normal(beta=1, scale=2).K(0.3) == laplace(scale=2).K(0.3)
    assert np.isclose(generalized_normal(beta=2).K(0.7), 0.7**2 / 4)
    with pytest.raises(ValueError):
        generalized_normal(beta=0.5)


@pytest.mark.parametrize(
    "beta, sigma, ts",
    [
        pytest.param((1.5, 3), (2, 0.5), [-1, 0.5, 3], id="beta > 1"),
        pytest.param(2, (2, 0.5), [-3, 0.7, 30], id="split normal"),
        pytest.param((1, 2.5), (0.5, 1.5), [-0.9, 0.3, 2], id="beta_L = 1"),
        pytest.param((4, 1), (1, 2), [-3, 0.1, 0.24], id="beta_R = 1"),
    ],
)
def test_asymmetric_generalized_normal(beta, sigma, ts):
    (bl, br), (sl, sr) = np.broadcast_to(beta, 2), sigma
    cgf = asymmetric_generalized_normal(beta=beta, sigma=sigma, loc=1, scale=2)

    def logpdf(x):
        z = (x - 1) / 2
        logf = -((z / sr) ** br) if z >= 0 else -((-z / sl) ** bl)
        return logf - np.log(2 * (sl * gamma_fn(1 + 1 / bl) + sr * gamma_fn(1 + 1 / br)))

    moments = [quad(lambda x, k=k: x**k * np.exp(logpdf(x)), -np.inf, np.inf)[0] for k in range(4)]
    assert np.isclose(moments[0], 1)
    m, v = moments[1], moments[2] - moments[1] ** 2
    assert np.allclose([cgf.dK0, cgf.d2K0], [m, v])
    assert np.isclose(cgf.d3K0, moments[3] - 3 * m * moments[2] + 2 * m**3)
    for t in ts:
        K = cgf.K(t)
        f = lambda y: np.exp(t * y + logpdf(y) - K)
        assert np.isclose(quad(f, -np.inf, 1)[0] + quad(f, 1, np.inf)[0], 1)
    h = 1e-5
    t = np.asarray(ts, float)
    assert np.allclose((cgf.K(t + h) - cgf.K(t - h)) / (2 * h), cgf.dK(t), rtol=1e-5)
    assert np.allclose((cgf.dK(t + h) - cgf.dK(t - h)) / (2 * h), cgf.d2K(t), rtol=1e-5)
    assert np.allclose((cgf.d2K(t + h) - cgf.d2K(t - h)) / (2 * h), cgf.d3K(t), rtol=1e-4)
    assert np.isclose(cgf.dK_inv(cgf.dK(ts[-1])), ts[-1])
    # Out of domain for a side with shape one
    if bl == 1:
        assert np.isnan(cgf.K(-1.01 / (2 * sl)))
    if br == 1:
        assert np.isnan(cgf.K(1.01 / (2 * sr)))


@pytest.mark.parametrize("beta, sigma", [(1.05, 1), (1.5, 1), (10, 1), ((1.2, 6), (1, 0.3))])
def test_asymmetric_generalized_normal_small_t(beta, sigma):
    # Close to zero, where the mode of the tilted density is tiny compared to its width, the
    # cgf is its cumulant expansion
    cgf = asymmetric_generalized_normal(beta=beta, sigma=sigma)
    t = np.array([-1e-3, -1e-6, 1e-6, 1e-3])
    expansion = cgf.dK0 * t + cgf.d2K0 * t**2 / 2 + cgf.d3K0 * t**3 / 6
    assert np.allclose(cgf.K(t), expansion, rtol=1e-6, atol=1e-10)
    assert np.allclose(cgf.dK(t), cgf.dK0 + cgf.d2K0 * t + cgf.d3K0 * t**2 / 2, rtol=1e-5)


@pytest.mark.parametrize("kappa", [0.5, 2])
@pytest.mark.parametrize("beta", [1, 1.5, 2, 4])
def test_asymmetric_generalized_normal_kappa(beta, kappa):
    # The density is the symmetric one, evaluated at x / kappa left and kappa x right of the peak
    loc, scale = 1, 2
    cgf = asymmetric_generalized_normal(beta=beta, kappa=kappa, loc=loc, scale=scale)

    def logpdf(x):
        z = (x - loc) / scale
        z = z * kappa if z >= 0 else z / kappa
        return np.log(2 / (kappa + 1 / kappa) / scale) + sps.gennorm.logpdf(z, beta)

    def integrate(f):
        return quad(f, -np.inf, loc)[0], quad(f, loc, np.inf)[0]

    left, right = integrate(lambda x: np.exp(logpdf(x)))
    assert np.isclose(left + right, 1)
    assert np.isclose(left, kappa**2 / (1 + kappa**2))
    for t in [-0.2, 0.1, 0.2]:
        mgf = sum(integrate(lambda x: np.exp(t * x + logpdf(x))))
        assert np.isclose(cgf.K(t), np.log(mgf))
    if beta == 1:
        ref = asymmetric_laplace(kappa=kappa, loc=loc, scale=scale)
        assert np.isclose(cgf.K(0.2), ref.K(0.2))


def test_asymmetric_generalized_normal_kappa_arguments():
    t = np.array([-1, 0.3, 2])
    # Two shapes can be combined with kappa
    cgf = asymmetric_generalized_normal(beta=(1.5, 3), kappa=2)
    ref = asymmetric_generalized_normal(beta=(1.5, 3), sigma=(2, 0.5))
    assert np.allclose(cgf.K(t), ref.K(t))
    cgf = asymmetric_generalized_normal(beta=1.5, kappa=1)
    assert np.allclose(cgf.K(t), generalized_normal(beta=1.5).K(t))
    with pytest.raises(ValueError, match="either sigma or kappa"):
        asymmetric_generalized_normal(beta=1.5, sigma=1, kappa=2)
    for kappa in [0, -1, np.nan, np.inf, (1, 2)]:
        with pytest.raises(ValueError, match="kappa"):
            asymmetric_generalized_normal(beta=1.5, kappa=kappa)


def test_asymmetric_generalized_normal_special_cases():
    cgf = asymmetric_generalized_normal(beta=3)
    assert np.isclose(cgf.K(1.2), generalized_normal(beta=3).K(1.2))
    # The exact split normal cgf is stable far into the tails, where the tilted density is a
    # single normal with variance sigma^2 / 2
    cgf = asymmetric_generalized_normal(beta=2, sigma=(2, 0.5))
    t = np.array([-1e4, 1e4])
    assert np.allclose(cgf.dK(t), t * np.array([4, 0.25]) / 2)
    assert np.allclose(cgf.d2K(t), [2, 0.125])
    # Far in the tail of a quadrature case the tilted density is close to normal, so its cgf
    # matches the Laplace approximation at the mode; here the mode is about 3e8 widths away
    # from the kink in zero
    b, s, t = 1.1, 1.5, 5.0
    cgf = asymmetric_generalized_normal(beta=(1, b), sigma=(0.5, s))
    mode = s * (t * s / b) ** (1 / (b - 1))
    w2 = s**b / (b * (b - 1) * mode ** (b - 2))
    lognorm = -np.log(0.5 + s * gamma_fn(1 + 1 / b))
    laplace_K = lognorm + (b - 1) * (mode / s) ** b + 0.5 * np.log(2 * np.pi * w2)
    assert np.isclose(cgf.K(t), laplace_K, rtol=1e-12)
    assert np.isclose(cgf.dK(t), mode, rtol=1e-6)
    assert np.isclose(cgf.d2K(t), w2, rtol=1e-6)
    cgf = asymmetric_generalized_normal(beta=1, sigma=(2, 0.5), loc=1, scale=3)
    ref = sps.laplace_asymmetric(2, loc=1, scale=3)
    assert np.allclose([cgf.dK0, cgf.d2K0], ref.stats("mv"))
    with pytest.raises(ValueError):
        asymmetric_generalized_normal(beta=(0.5, 2))


def test_dK_inv_bernoulli_sum_is_quiet():
    # The scalar saddle point search tries methods that overflow or hit a zero derivative
    # on the way; those are expected and must not reach the user
    p = np.random.default_rng(3).uniform(0.005, 0.05, 20)
    cgf = MultivariateCumulantGeneratingFunction.from_univariate(
        *[bernoulli(pi) for pi in p]
    ).ldot(np.ones(20))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = cgf.dK_inv(4.0)
    assert np.isclose(cgf.dK(t), 4.0)


# The safeguarded Newton iteration of dK_inv


def _gamma_sum_marginal():
    """A marginal of a sum of gammas through ldot: no analytic dK_inv, a linear domain and a
    convex K' that blows up at t = 1/2, where plain Newton from 0 steps out of the domain."""
    from spapprox import MultivariateCumulantGeneratingFunction, chi2

    cgf = MultivariateCumulantGeneratingFunction.from_univariate(
        *[chi2(df=m) for m in (4.0, 4.0, 1.0)]
    ).ldot([[1.0, 0, 1], [0, 1, 1]])
    return cgf[0]


def test_dK_inv_newton_near_domain_bound():
    c = _gamma_sum_marginal()
    x = np.array([0.01, 1.0, 5.0, 20.5, 35.9, 500.0])
    t = np.asarray(c.dK_inv(x))
    np.testing.assert_allclose(t, 0.5 - 2.5 / x, rtol=1e-10)  # K' = 5 / (1 - 2 t)
    for xx in x[[0, 3, 5]]:  # the scalar path as well
        assert c.dK_inv(xx) == pytest.approx(0.5 - 2.5 / xx, rel=1e-10)
    # Newton alone solves these: no fallback needed
    np.testing.assert_allclose(c._dK_inv_newton(x), t, rtol=1e-12)


def test_dK_inv_newton_t0_outside_domain_and_fallback():
    c = _gamma_sum_marginal()
    # a start outside the domain is pulled back towards 0
    assert c.dK_inv(20.5, t0=3.0) == pytest.approx(0.5 - 2.5 / 20.5, rel=1e-10)
    # where Newton gives up, the general root finders take over: same root
    assert c.dK_inv(20.5, _safeguard=False) == pytest.approx(0.5 - 2.5 / 20.5, rel=1e-8)
    assert np.isnan(c._dK_inv_newton(np.nan))


def test_dK_inv_newton_matches_root_finders():
    """For a numerically differentiated cgf, the same roots as the general solvers."""
    cgf = UnivariateCumulantGeneratingFunction(
        lambda t: -3.0 * np.log(1 - t) + 0.5 * t**2, domain=Domain(l=1)
    )
    x = np.array([-2.0, 0.5, 3.0, 10.0, 60.0])
    np.testing.assert_allclose(
        cgf.dK_inv(x), cgf.dK_inv(x, _safeguard=False), rtol=1e-7, atol=1e-9
    )


def test_dK_inv_newton_pole_inside_domain():
    """K' with a pole inside the declared domain: a tiny Newton step at the pole is no root."""
    cgf = UnivariateCumulantGeneratingFunction(
        lambda t: -np.log(1 - t / 0.3), dK=lambda t: 1 / (0.3 - t),
        d2K=lambda t: 1 / (0.3 - t) ** 2, domain=Domain(l=1),
    )
    assert cgf.dK_inv(10.0) == pytest.approx(0.2, rel=1e-10)
    assert np.isnan(cgf._dK_inv_newton(10.0)) or cgf._dK_inv_newton(10.0) == pytest.approx(0.2)


def test_dK_inv_newton_relative_tolerance_far_lower_tail():
    """Far in the lower tail of a positive variable x and K'' are tiny; an absolute residual
    tolerance stopped at a t where K'(t) was 50% off x."""
    from spapprox import equilibrium, exponential

    cgf = equilibrium(exponential())  # the exponential itself, without an exact dK_inv
    x = np.array([1e-4, 1e-8, 1e-12, 1e-15])
    t = cgf.dK_inv(x)
    np.testing.assert_allclose(t, 1 - 1 / x, rtol=1e-10)  # K' = 1 / (1 - t)
    np.testing.assert_allclose(cgf.dK(t), x, rtol=1e-10)


@pytest.mark.parametrize("p", [0, 1, -0.2, 1.5])
def test_geometric_invalid_p(p):
    with pytest.raises(ValueError):
        geometric(p)


def test_coupon_collector():
    """The number of draws to collect n coupons is one plus a sum of independent geometrics."""
    n = 20
    cgf = 1 + sum(geometric(k / n) for k in range(1, n))
    k = np.arange(1, n + 1)
    assert np.isclose(cgf.dK0, np.sum(n / k))
    assert np.isclose(cgf.d2K0, np.sum(n * (n - k) / k**2))
    # Exact cdf from the Markov chain of the number of distinct coupons
    state, cdf = np.eye(n + 1)[0], [0.0]
    new = 1 - np.arange(n + 1) / n
    for _ in range(300):
        state = state * (1 - new) + np.append(0, (state * new)[:-1])
        cdf.append(state[-1])
    cdf = np.array(cdf)
    x = np.array([35, 50, 70, 100, 150, 200])
    approx = UnivariateSaddlePointApprox(cgf)
    assert np.allclose(approx.cdf(x=x, delta=1, order=2), cdf[x], atol=1e-3)
    sf = approx.cdf(x=x, delta=1, order=2, tail="upper")
    assert np.allclose(sf, 1 - cdf[x], rtol=2e-2)


@pytest.mark.parametrize(
    "transform", [lambda c: c, lambda c: c + 3, lambda c: -2 * c, lambda c: 3 - c / 2]
)
def test_dK_inv_beyond_range_of_data_is_immediate(transform):
    # Newton's method used to take all its 100 steps before it gave up on these points
    sample = np.random.default_rng(1).exponential(size=20)
    cgf = transform(univariate_empirical(sample))
    lower, upper = cgf._dK_limits()
    calls = []
    dK = cgf._dK
    cgf._dK = lambda t: calls.append(1) or dK(t)
    assert np.isnan(cgf.dK_inv(upper + 1))
    assert np.all(np.isnan(cgf.dK_inv([lower - 1, upper + 1e-6])))
    assert not calls
    # Points inside the range still have their saddle point, also next to one outside
    x = np.array([lower - 1, lower + 0.1, cgf.dK0, upper - 0.1, upper + 1])
    t = cgf.dK_inv(x)
    assert np.array_equal(np.isnan(t), [True, False, False, False, True])
    assert np.allclose(cgf.dK(t[1:-1]), x[1:-1])


def test_dK_inv_range_not_carried_over_to_sums():
    # The range of a sum is not that of one of its terms
    cgf = univariate_empirical([0.0, 1.0, 3.0]) + univariate_empirical([0.0, 2.0, 5.0])
    assert np.isclose(cgf.dK(cgf.dK_inv(7.0)), 7.0)


@pytest.mark.parametrize("p", [1e-9, 0.3, 1 - 1e-9])
def test_binomial_extreme_t(p):
    cgf = binomial(10, p)
    with np.errstate(all="raise", under="ignore"):
        # Far out the tilted variable is a count of rare failures or successes
        t = np.array([400.0, 710.0, 1e6])
        assert np.allclose(cgf.K(t), 10 * (t + np.log(p)), rtol=1e-14)
        assert np.allclose(cgf.dK(t), 10, rtol=1e-14)
        t = np.array([-650.0, -400.0])
        for f in (cgf.dK, cgf.d2K, cgf.d3K, cgf.d4K):
            assert np.allclose(f(t) / np.exp(t), 10 * p / (1 - p), rtol=1e-6, atol=0)
        assert np.allclose(cgf.K(t), 10 * np.log1p(-p), rtol=1e-14)
    assert np.allclose(cgf.dK(cgf.dK_inv([1e-5, 5, 9.9])), [1e-5, 5, 9.9], rtol=1e-8)
