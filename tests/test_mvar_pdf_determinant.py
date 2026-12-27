"""
The multivariate pdf for covariance matrices with a small or a large determinant, which is not
the same as singular ones.
"""

import numpy as np
import pytest
import scipy.stats as sps

import spapprox as spa


@pytest.mark.parametrize("dim, var", [(5, 0.01), (100, 1e4), (2, 1e-12)])
def test_small_and_large_determinants(dim, var):
    cov, mean = var * np.eye(dim), np.zeros(dim)
    approx = spa.MultivariateSaddlePointApprox(spa.multivariate_norm(mean, cov=cov))
    np.testing.assert_allclose(
        approx.pdf(x=mean, normalize_pdf=False),
        sps.multivariate_normal(mean, cov).pdf(mean),
        rtol=1e-10,
    )


def test_units_and_strong_correlation():
    for sd, r in [((1e-7, 1e5), 0.0), ((1.0, 1.0), 1 - 1e-10)]:
        cov = np.outer(sd, sd) * np.array([[1, r], [r, 1]])
        approx = spa.MultivariateSaddlePointApprox(spa.multivariate_norm(np.zeros(2), cov=cov))
        exact = 1 / (2 * np.pi * sd[0] * sd[1] * np.sqrt((1 - r) * (1 + r)))
        f = approx.pdf(t=np.zeros(2), normalize_pdf=False)
        np.testing.assert_allclose(f, exact, rtol=1e-6)


@pytest.mark.parametrize("dim", [2, 5])
def test_singular_covariance_is_nan(dim):
    """Linear combinations of two variables have no joint density in more dimensions, or if they
    are proportional, whatever the sign that rounding gives to the determinant."""
    A = np.random.default_rng(0).normal(size=(dim, 2))
    if dim == 2:
        A[1] = 0.7 * A[0]
    X = spa.MultivariateCumulantGeneratingFunction.from_univariate(spa.norm(), spa.norm()).ldot(A)
    approx = spa.MultivariateSaddlePointApprox(X)
    t = 0.1 * np.arange(3 * dim).reshape(3, dim)
    assert np.isnan(approx.pdf(t=t, normalize_pdf=False)).all()


def test_far_tail_next_to_points_outside_the_domain():
    X = spa.MultivariateCumulantGeneratingFunction.from_univariate(spa.gamma(2.0), spa.gamma(3.0))
    f = spa.MultivariateSaddlePointApprox(X).pdf(
        t=np.array([[-1e3, -1e3], [2.0, 0.0]]), normalize_pdf=False
    )
    x = 1 / 1001 * np.array([2.0, 3.0])
    np.testing.assert_allclose(f[0], sps.gamma(2).pdf(x[0]) * sps.gamma(3).pdf(x[1]), rtol=0.1)
    assert np.isnan(f[1])
