"""
The normalizing constant of the multivariate pdf: a box around the marginal ranges of ``t`` cut
off mass under dependence.
"""

import numpy as np
import pytest

import spapprox as spa

MCGF = spa.MultivariateCumulantGeneratingFunction


def normalization(cgf, order=1):
    return spa.MultivariateSaddlePointApprox(cgf)._integrate_pdf(order=order)


def univariate_normalization(cgf):
    """The integral over t by a fine sum, t = sinh(v)."""
    v = np.linspace(-60, 60, 200001)
    t = np.sinh(v)
    with np.errstate(all="ignore"):
        f = np.exp(cgf.K(t) - t * cgf.dK(t)) * np.sqrt(cgf.d2K(t) / (2 * np.pi)) * np.cosh(v)
    return np.sum(f[np.isfinite(f)]) * (v[1] - v[0])


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("r", [0.0, 0.5, 0.95, -0.95, 0.9999])
def test_correlated_normal(r, order):
    cov = np.array([[1.0, 2 * r], [2 * r, 4.0]])
    cgf = spa.multivariate_norm(np.array([100.0, -3.0]), cov=cov)
    assert normalization(cgf, order) == pytest.approx(1, abs=1e-6)


def test_pdf_at_the_mean():
    """Item 85: 1.347 times the exact density at correlation 0.95."""
    cov = np.array([[1.0, 0.95], [0.95, 1.0]])
    approx = spa.MultivariateSaddlePointApprox(spa.multivariate_norm(np.zeros(2), cov=cov))
    exact = 1 / (2 * np.pi * np.sqrt(np.linalg.det(cov)))
    assert approx.pdf(x=np.zeros(2)) == pytest.approx(exact, rel=1e-6)


def test_three_dimensions():
    cov = 0.1 * np.eye(3) + 0.9
    assert normalization(spa.multivariate_norm(np.zeros(3), cov=cov)) == pytest.approx(1, abs=1e-5)


@pytest.mark.parametrize(
    "x, y", [(spa.gamma(2.0), spa.gamma(3.0)), (spa.binomial(10, 0.3), spa.binomial(10, 0.4))]
)
def test_linear_map_keeps_the_constant(x, y):
    """Independent variables give the product of the constants; a linear map changes nothing."""
    cgf = MCGF.from_univariate(x, y)
    expected = univariate_normalization(x) * univariate_normalization(y)
    assert normalization(cgf) == pytest.approx(expected, rel=1e-4)
    mapped = cgf.ldot(np.array([[1.0, 0.0], [0.95, 0.1]]))
    assert normalization(mapped) == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("order, expected, atol", [(1, 1.00283, 1e-4), (2, 1.0, 1e-3)])
def test_empirical_mean(order, expected, atol):
    x = np.random.default_rng(0).normal(size=(30, 2))
    cgf = spa.multivariate_sample_mean(spa.multivariate_empirical(x), 30)
    assert normalization(cgf, order) == pytest.approx(expected, abs=atol)


def test_warns_if_not_converged():
    cgf = MCGF.from_univariate(spa.gamma(0.1), spa.gamma(3.0))
    with pytest.warns(RuntimeWarning, match="may be inaccurate"):
        normalization(cgf)


def test_singular_covariance():
    X = MCGF.from_univariate(spa.norm(), spa.norm()).ldot(np.array([[1.0, 1.0], [1.0, 1.0]]))
    with pytest.raises(ValueError, match="not finite and positive definite"):
        normalization(X)


def test_adding_a_vector_keeps_the_dimension():
    cgf = spa.multivariate_norm(np.zeros(3), cov=np.eye(3))
    for shifted in (cgf + np.array([1.0, 2.0, 3.0]), cgf - np.array([-1.0, -2.0, -3.0])):
        assert shifted.dim == 3
        np.testing.assert_allclose(shifted.dK0, [1.0, 2.0, 3.0])
