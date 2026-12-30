"""The logarithm of the saddle point density, and the likelihood it gives."""

import numpy as np
import pandas as pd
import pytest
import scipy.optimize as spo
import scipy.stats as sps

import spapprox as spa

MCGF = spa.MultivariateCumulantGeneratingFunction


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("normalize_pdf", [True, False])
def test_is_the_log_of_the_pdf(order, normalize_pdf):
    kwargs = {"order": order, "normalize_pdf": normalize_pdf}
    approx = spa.UnivariateSaddlePointApprox(3 * spa.gamma(a=2) + spa.norm() - 1)
    x = np.array([-2.0, 0.0, 5.0, 20.0])
    np.testing.assert_allclose(approx.logpdf(x, **kwargs), np.log(approx.pdf(x, **kwargs)))
    t = np.array([-1.0, 0.0, 0.2])
    np.testing.assert_allclose(approx.logpdf(t=t, **kwargs), np.log(approx.pdf(t=t, **kwargs)))
    approx = spa.MultivariateSaddlePointApprox(spa.bivariate_gamma(a=[0.7, 1.3, 2.1]))
    x = np.array([[1.0, 2.0], [3.0, 3.0], [6.0, 1.5]])
    np.testing.assert_allclose(approx.logpdf(x, **kwargs), np.log(approx.pdf(x, **kwargs)))
    assert approx.logpdf(x[0], **kwargs) == pytest.approx(np.log(approx.pdf(x[0], **kwargs)))


@pytest.mark.parametrize("order", [1, 2])
def test_lattice(order):
    approx = spa.UnivariateSaddlePointApprox(0.5 * spa.poisson(3))
    x = np.array([0.5, 1, 4])
    got = approx.logpdf(x, delta=0.5, order=order)
    np.testing.assert_allclose(got, np.log(approx.pdf(x, delta=0.5, order=order)))
    np.testing.assert_allclose(got, sps.poisson(3).logpmf(2 * x), atol=0.1 if order == 1 else 0.01)


def test_far_tail():
    """The density underflows to 0 there."""
    x = np.array([800.0, 1e4, 1e6])
    approx = spa.UnivariateSaddlePointApprox(spa.gamma(a=2))
    assert np.all(approx.pdf(x) == 0)
    np.testing.assert_allclose(approx.logpdf(x), sps.gamma(2).logpdf(x), atol=1e-6)
    approx = spa.MultivariateSaddlePointApprox(MCGF.from_univariate(spa.gamma(2), spa.norm()))
    y = np.array([[900.0, 60.0]])
    exact = sps.gamma(2).logpdf(900) + sps.norm.logpdf(60)
    assert approx.pdf(y)[0] == 0
    np.testing.assert_allclose(approx.logpdf(y, normalize_pdf=False), exact, atol=0.05)


def test_outside_the_support_and_containers():
    approx = spa.UnivariateSaddlePointApprox(spa.gamma(a=2))
    s = pd.Series([0.0, 1.0, 2.0], index=list("abc"))
    y = approx.logpdf(s)
    assert isinstance(y, pd.Series) and list(y.index) == list("abc")
    assert np.isnan(y["a"]) and np.isfinite(y["b"])
    assert approx.logpdf(s, fillna=-np.inf)["a"] == -np.inf
    assert isinstance(approx.logpdf(1.0), float)
    counts = spa.MultivariateSaddlePointApprox(MCGF.from_univariate(spa.poisson(2), spa.norm()))
    assert np.isnan(counts.logpdf([[0.0, 1.0]], normalize_pdf=False)[0])
    with pytest.raises(ValueError, match="either x or t"):
        approx.logpdf()
    with pytest.raises(ValueError, match="delta must be positive"):
        approx.logpdf(1.0, delta=0)
    with pytest.raises(ValueError, match="order"):
        approx.logpdf(1.0, order=3)


@pytest.mark.parametrize("order, atol", [(1, 0.02), (2, 5e-4)])
def test_likelihood_of_a_gamma_shape(order, atol):
    """The maximum likelihood estimate of the shape, 5.9 +- 0.27, against the exact one."""
    x = np.random.default_rng(1).gamma(6, size=80)

    def argmax(loglik):
        res = spo.minimize_scalar(
            lambda a: -np.sum(loglik(a)), bounds=(1, 20), method="bounded", options={"xatol": 1e-8}
        )
        return res.x

    exact = argmax(lambda a: sps.gamma(a).logpdf(x))
    got = argmax(
        lambda a: spa.UnivariateSaddlePointApprox(spa.gamma(a=a)).logpdf(
            x, normalize_pdf=False, order=order
        )
    )
    assert got == pytest.approx(exact, abs=atol)
