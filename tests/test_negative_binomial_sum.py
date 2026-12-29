"""
Sums of independent, non-identical negative binomials: the two cases of Modrak (2019),
https://www.martinmodrak.cz/2019/06/20/approximate-densities-for-sums-of-variables-negative-binomials-and-saddlepoint/

The post compares the saddle point mass, and that of a negative binomial with the same mean and
variance, with simulated sums, in plots only. Here the reference is the exact mass function, by
convolution.
"""

from functools import reduce

import numpy as np
import pytest
import scipy.stats as sps

import spapprox as spa

LEVELS = [0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]

# Means and precisions, Var(X) = mu + mu**2 / phi, and the number of masses to compute
CASES = {
    "different": ([800, 1600], [10, 1], 20001),
    "similar": ([50, 100, 1300, 2000], [10, 10, 10, 10], 10001),
}


@pytest.fixture(scope="module", params=CASES)
def case(request):
    mu, phi, size = CASES[request.param]
    mu, phi = np.array(mu, dtype=float), np.array(phi, dtype=float)
    p = phi / (phi + mu)
    k = np.arange(size)
    # Cutting the convolution off at size leaves the masses below it exact
    pmf = reduce(
        lambda a, b: np.convolve(a, b)[:size], [sps.nbinom(*rp).pmf(k) for rp in zip(phi, p)]
    )
    cgf = reduce(lambda a, b: a + b, [spa.negative_binomial(r=r, p=q) for r, q in zip(phi, p)])
    # The method of moments of the post
    m, r = mu.sum(), mu.sum() ** 2 / np.sum(mu**2 / phi)
    moments = sps.nbinom(r, r / (r + m))
    return request.param, spa.UnivariateSaddlePointApprox(cgf), pmf, moments


# The errors are about 8.4e-2 and 2.3e-2 for the different, and 3.5e-3 and 6.7e-5 for the
# similar variables
@pytest.mark.parametrize(
    "order, rtol",
    [(1, {"different": 0.09, "similar": 4e-3}), (2, {"different": 0.025, "similar": 1e-4})],
)
def test_pmf(case, order, rtol):
    name, approx, pmf, _ = case
    x = np.searchsorted(np.cumsum(pmf), LEVELS)
    np.testing.assert_allclose(approx.pdf(x, delta=1, order=order), pmf[x], rtol=rtol[name])


@pytest.mark.parametrize("order", [1, 2])
def test_cdf(case, order):
    name, approx, pmf, _ = case
    cdf = np.cumsum(pmf)
    x = np.searchsorted(cdf, LEVELS)
    atol = {"different": 7e-3, "similar": 1e-4}[name]
    np.testing.assert_allclose(approx.cdf(x, delta=1, order=order), cdf[x], rtol=0, atol=atol)


def test_closer_than_method_of_moments(case):
    """
    The finding of the post: the saddle point mass follows the exact one more closely, notably
    so for a few variables that differ a lot. In total variation it is 0.023 against 0.113
    there, and 0.0016 against 0.0045 for the similar variables.
    """
    _, approx, pmf, moments = case
    x = np.arange(1, len(pmf))  # at 0, the end of the support, there is no saddle point
    distance = np.abs(approx.pdf(x, delta=1) - pmf[1:]).sum() / 2
    assert distance < np.abs(moments.pmf(x) - pmf[1:]).sum() / 2 / 2.5
