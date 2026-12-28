"""
The multivariate pdf on the boundary of the convex hull of the support, where the saddle point
equation has no solution, and far out in a tail, where it has one.
"""

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps

import spapprox as spa

from_univariate = spa.MultivariateCumulantGeneratingFunction.from_univariate


def binomials():
    return from_univariate(spa.binomial(10, 0.3), spa.binomial(10, 0.4))


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("A", [np.eye(2), np.array([[1.0, 1.0], [1.0, -1.0]])])
def test_nan_on_the_boundary_of_binomials(A, order):
    approx = spa.MultivariateSaddlePointApprox(binomials().ldot(A))
    edge = np.array([[0, 0], [0, 4], [10, 4], [10, 10], [3, 0]], dtype=float) @ A.T
    inside = np.array([[1, 1], [3, 4], [9, 9]], dtype=float) @ A.T
    f = approx.pdf(x=np.vstack([edge, inside]), normalize_pdf=False, order=order)
    assert np.isnan(f[: len(edge)]).all()
    t = approx.cgf.dK_inv(inside)
    np.testing.assert_allclose(f[len(edge) :], approx.pdf(t=t, normalize_pdf=False, order=order))


def test_single_point_fillna_and_pandas():
    approx = spa.MultivariateSaddlePointApprox(binomials())
    assert np.isnan(approx.pdf(x=np.zeros(2), normalize_pdf=False))
    assert approx.pdf(x=np.zeros(2), normalize_pdf=False, fillna=0.0) == 0.0
    f = approx.pdf(x=pd.DataFrame([[0.0, 4.0], [3.0, 4.0]]), normalize_pdf=False)
    np.testing.assert_array_equal(np.isnan(np.asarray(f)), [True, False])


def test_infection_data():
    """Kolassa (2003): sums of positive Poisson variables, whose cgf is cut off in the far tail."""
    Z = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]])
    m = np.array([31, 13, 25, 16])
    one = spa.compound_poisson(1.0, spa.discrete([1.0], [1.0]), given_positive=True)
    means = [spa.univariate_sample_mean(one, int(k)) for k in m]
    approx = spa.MultivariateSaddlePointApprox(
        from_univariate(*means).ldot((Z.T * m).astype(float))
    )
    x = np.array([[42, 50, 112], [30, 50, 112], [29, 50, 112], [29, 41, 112]], dtype=float)
    f = approx.pdf(x=x, normalize_pdf=False)
    np.testing.assert_allclose(f[:2], [6.4570e-07, 7.2976e-09], rtol=1e-4)
    assert np.isnan(f[2:]).all()


@pytest.mark.parametrize("x", [1e-3, 1e-9, 1e-30])
def test_genuine_far_tail(x):
    """A tiny variance alone does not mean that the saddle point has diverged."""
    gammas = from_univariate(spa.gamma(2.0), spa.gamma(3.0))
    # The saddle point density of a gamma is exact up to Stirling's formula
    ratio = [
        spa.UnivariateSaddlePointApprox(spa.gamma(a)).pdf(t=0.0, normalize_pdf=False)
        / sps.gamma(a).pdf(a)
        for a in (2.0, 3.0)
    ]
    exact = np.prod(ratio) * sps.gamma(2).pdf(x) * sps.gamma(3).pdf(3 * x)
    A = np.array([[1.0, 0.5], [0.3, 1.0]])
    for B in (np.eye(2), A):
        approx = spa.MultivariateSaddlePointApprox(gammas.ldot(B))
        f = approx.pdf(x=B @ np.array([x, 3 * x]), normalize_pdf=False)
        np.testing.assert_allclose(f * np.linalg.det(B), exact, rtol=1e-6)


def test_near_the_hull_of_a_sample():
    X = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.4, 0.7]], dtype=float)
    approx = spa.MultivariateSaddlePointApprox(spa.multivariate_empirical(X))
    f = approx.pdf(x=np.array([[0, 0], [0.5, 0], [0.5, 1e-5]]), normalize_pdf=False)
    np.testing.assert_array_equal(np.isnan(f), [True, True, False])
