"""
Tests for the second-order multivariate density, MultivariateSaddlePointApprox.pdf(order=2).
"""

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps
from scipy.integrate import quad

import spapprox as spa
from spapprox import MultivariateCumulantGeneratingFunction as MCGF

_T = np.array([[0.0, 0.0], [-0.5, 0.2], [0.3, -1.0], [0.3, 0.3], [-1.5, -1.5]])


def test_independent_corrections_add():
    g1, g2 = spa.gamma(3), spa.noncentral_chi2(3, 2)
    approx = spa.MultivariateSaddlePointApprox(MCGF.from_univariate(g1, g2))
    t = np.array([[0.1, -0.2], [-1.0, 0.3], [0.4, 0.1]])
    k1 = spa.UnivariateSaddlePointApprox(g1)._second_order_terms(t[:, 0])[1]
    k2 = spa.UnivariateSaddlePointApprox(g2)._second_order_terms(t[:, 1])[1]
    assert np.allclose(approx._second_order_correction(t), k1 + k2, rtol=1e-10)
    ratio = np.asarray(approx.pdf(t=t, normalize_pdf=False, order=2)) / np.asarray(
        approx.pdf(t=t, normalize_pdf=False)
    )
    assert np.allclose(ratio, 1 + k1 + k2, rtol=1e-10)


def test_one_dimension_equals_univariate():
    cgf = spa.noncentral_chi2(3, 2)
    approx = spa.MultivariateSaddlePointApprox(MCGF.from_univariate(cgf))
    t = np.array([-1.0, 0.0, 0.2])
    kappa = spa.UnivariateSaddlePointApprox(cgf)._second_order_terms(t)[1]
    assert np.allclose(approx._second_order_correction(t[:, None]), kappa, rtol=1e-10)


def test_normal_unchanged():
    cov = np.array([[1.0, 0.3], [0.3, 2.0]])
    approx = spa.MultivariateSaddlePointApprox(spa.multivariate_norm(loc=[1, -1], cov=cov))
    assert np.allclose(approx._second_order_correction(_T), 0, atol=1e-12)
    assert np.allclose(
        approx.pdf(t=_T, normalize_pdf=False, order=2), approx.pdf(t=_T, normalize_pdf=False)
    )


def test_invariant_under_linear_maps():
    cgf = spa.bivariate_gamma(a=[1.5, 2.0, 3.0])
    A = np.array([[1.0, 0.5], [-0.3, 2.0]])
    approx = spa.MultivariateSaddlePointApprox(cgf)
    mapped = spa.MultivariateSaddlePointApprox(cgf.ldot(A))
    S = np.linalg.solve(A.T, _T.T).T  # the saddle point of A X, as t = A^T s
    assert np.allclose(mapped._second_order_correction(S), approx._second_order_correction(_T))
    assert np.allclose(
        np.asarray(mapped.pdf(t=S, normalize_pdf=False, order=2)) * abs(np.linalg.det(A)),
        approx.pdf(t=_T, normalize_pdf=False, order=2),
        rtol=1e-10,
    )


def _bivariate_gamma_pdf(a, x1, x2):
    g = [sps.gamma(ai) for ai in a]
    return quad(
        lambda y: g[0].pdf(y) * g[1].pdf(x1 - y) * g[2].pdf(x2 - y),
        0,
        min(x1, x2),
        epsabs=0,
        epsrel=1e-12,
        limit=200,
    )[0]


def test_bivariate_gamma_order_of_error():
    # The sum of n copies is a bivariate gamma with shapes n a, with the same saddle point at
    # n times the point; the relative error falls like 1/n at order 1 and 1/n^2 at order 2
    ns = np.array([1, 2, 4, 8, 16])
    err = {1: [], 2: []}
    for n in ns:
        a = n * np.array([1.5, 2.0, 3.0])
        cgf = spa.bivariate_gamma(a=a)
        approx = spa.MultivariateSaddlePointApprox(cgf)
        exact = np.array([_bivariate_gamma_pdf(a, *x) for x in np.asarray(cgf.dK(_T))])
        for o in (1, 2):
            y = np.asarray(approx.pdf(t=_T, normalize_pdf=False, order=o))
            err[o].append(np.abs(y / exact - 1))
    E1, E2 = np.array(err[1]), np.array(err[2])
    assert np.all(E2[-1] < E1[-1] / 10)
    slope = {
        o: np.polyfit(np.log(ns), np.log(np.max(E, axis=1)), 1)[0] for o, E in ((1, E1), (2, E2))
    }
    assert -1.3 < slope[1] < -0.8
    assert slope[2] < -1.7


def test_outside_domain_and_shapes():
    approx = spa.MultivariateSaddlePointApprox(spa.bivariate_gamma(a=[1.5, 2.0, 3.0]))
    y = np.asarray(approx.pdf(t=[[0.1, 0.1], [0.6, 0.6]], normalize_pdf=False, order=2))
    assert np.isfinite(y[0]) and np.isnan(y[1])
    assert isinstance(approx.pdf(t=[0.1, 0.1], normalize_pdf=False, order=2), float)
    x = pd.DataFrame(np.asarray(approx.cgf.dK(_T[:2])), index=["a", "b"])
    y = approx.pdf(x=x, normalize_pdf=False, order=2)
    assert list(y.index) == ["a", "b"]
    with pytest.raises(ValueError):
        approx.pdf(t=[0.1, 0.1], order=3)


@pytest.mark.slow
def test_normalization_normal():
    cov = np.array([[1.0, 0.3], [0.3, 2.0]])
    approx = spa.MultivariateSaddlePointApprox(spa.multivariate_norm(loc=[1, -1], cov=cov))
    assert np.isclose(approx._pdf_normalization_order2, 1, atol=5e-4)
    assert hasattr(approx, "_pdf_normalization_order2_cache")
    approx.clear_cache()
    assert not hasattr(approx, "_pdf_normalization_order2_cache")
