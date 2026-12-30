"""
Tests of the second-order approximations, ``order=2`` of ``pdf``, ``cdf``, ``ppf``,
``partial_expectation`` and ``expected_shortfall`` of ``UnivariateSaddlePointApprox``.
"""

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps

import spapprox as spa


def test_normal_exact():
    approx = spa.UnivariateSaddlePointApprox(spa.norm(1, 2))
    t = np.linspace(-2, 2, 9)
    x = approx.cgf.dK(t)
    z = (x - 1) / 2
    assert np.allclose(approx.pdf(t=t, order=2), sps.norm(1, 2).pdf(x))
    assert np.allclose(approx.pdf(t=t, order=2, normalize_pdf=False), sps.norm(1, 2).pdf(x))
    assert np.allclose(approx.cdf(t=t, order=2), sps.norm.cdf(z))
    lower = sps.norm.cdf(z) - 2 * sps.norm.pdf(z)
    assert np.allclose(approx.partial_expectation(t=t, order=2), lower)
    assert np.allclose(approx.partial_expectation(t=t, order=2, tail="upper"), 1 - lower)


def test_gamma_normalized_pdf_unchanged():
    """For the gamma, the correction is the constant -1 / (12 a): normalizing removes it."""
    a = 3
    approx = spa.UnivariateSaddlePointApprox(spa.gamma(a))
    t = np.array([-2, -0.5, 0, 0.5, 0.9])
    first = np.asarray(approx.pdf(t=t))
    assert np.allclose(approx.pdf(t=t, order=2), first)
    raw = np.asarray(approx.pdf(t=t, normalize_pdf=False))
    raw2 = np.asarray(approx.pdf(t=t, order=2, normalize_pdf=False))
    assert np.allclose(raw2 / raw, 1 - 1 / (12 * a))


def test_noncentral_chi2_pdf():
    """There the correction varies with x, and the order 2 density is far more accurate."""
    approx = spa.UnivariateSaddlePointApprox(spa.noncentral_chi2(3, 4))
    t = np.array([-3, -1, -0.2, 0.15, 0.3, 0.4, 0.45])
    exact = sps.ncx2(3, 4).pdf(approx.cgf.dK(t))
    for normalize, tol in [(False, 3e-3), (True, 5e-3)]:
        err1 = np.abs(np.asarray(approx.pdf(t=t, normalize_pdf=normalize)) / exact - 1)
        err2 = np.abs(np.asarray(approx.pdf(t=t, order=2, normalize_pdf=normalize)) / exact - 1)
        assert np.max(err2) < tol
        assert np.max(err2) < np.max(err1) / 3


def test_noncentral_chi2_right_tail():
    approx = spa.UnivariateSaddlePointApprox(spa.noncentral_chi2(3, 4))
    t = np.array([0.1, 0.2, 0.3, 0.35])
    exact = sps.ncx2(3, 4).sf(approx.cgf.dK(t))
    err1 = np.abs((1 - np.asarray(approx.cdf(t=t))) / exact - 1)
    err2 = np.abs((1 - np.asarray(approx.cdf(t=t, order=2))) / exact - 1)
    assert np.all(err2 < err1 / 4)


@pytest.mark.parametrize("z", [0.0, 1.0, 3.0])
def test_cdf_order_of_error(z):
    """
    For the mean of n exponentials (a gamma), the relative error of the tail probability
    falls like n^(-3/2) at order 1, and like n^(-5/2) at order 2.
    """
    ns = np.array([8, 16, 32, 64, 128])
    err = {1: [], 2: []}
    for n in ns:
        approx = spa.UnivariateSaddlePointApprox(spa.gamma(n))
        x = n + z * np.sqrt(n)
        t = 1 - n / x
        exact = sps.gamma(n).sf(x)
        for order in (1, 2):
            err[order].append(abs((1 - approx.cdf(t=t, order=order)) / exact - 1))
    slope = {o: np.polyfit(np.log(ns), np.log(err[o]), 1)[0] for o in (1, 2)}
    assert -1.7 < slope[1] < -1.2
    assert slope[2] < -2.2


@pytest.mark.parametrize("tail", ["lower", "upper"])
def test_partial_expectation_gamma(tail):
    a = 3
    approx = spa.UnivariateSaddlePointApprox(spa.gamma(a))
    t = np.array([-3, -1, -0.3, 0, 0.3, 0.6, 0.8, 0.9])
    x = approx.cgf.dK(t)
    lower = a * sps.gamma(a + 1).cdf(x)
    exact = lower if tail == "lower" else a - lower
    err = {
        o: np.abs(np.asarray(approx.partial_expectation(t=t, tail=tail, order=o)) / exact - 1)
        for o in (1, 2)
    }
    assert np.all(err[2] <= err[1] + 1e-12)
    assert np.max(err[2]) < (7e-3 if tail == "lower" else 6e-4)


def _kim_kim_6(cgf, t):
    """Second-order upper partial expectation of Martin (2006), Kim and Kim (2015), (6)."""
    mu = cgf.dK0
    x, K, d2, d3, d4 = cgf.dK(t), cgf.K(t), cgf.d2K(t), cgf.d3K(t), cgf.d4K(t)
    w = np.sign(t) * np.sqrt(2 * (t * x - K))
    u = t * np.sqrt(d2)
    rho3, rho4 = d3 / d2**1.5, d4 / d2**2
    kappa = rho4 / 8 - 5 * rho3**2 / 24
    bracket = (
        x / u - mu / w + mu / w**3 - x / u**3 - x * rho3 / (2 * u**2) + x * kappa / u + 1 / (t * u)
    )
    return mu * sps.norm.sf(w) + sps.norm.pdf(w) * bracket


@pytest.mark.parametrize("cgf", [spa.gamma(3, 2), spa.noncentral_chi2(3, 2)])
def test_partial_expectation_order2_equals_martin(cgf):
    # Away from t = 0, where both are evaluated directly rather than interpolated
    approx = spa.UnivariateSaddlePointApprox(cgf)
    t = np.array([-1.5, -0.5, -0.2, 0.2, 0.3]) / cgf.scale
    reference = _kim_kim_6(cgf, t)
    upper = np.asarray(approx.partial_expectation(t=t, tail="upper", order=2))
    lower = np.asarray(approx.partial_expectation(t=t, tail="lower", order=2))
    assert np.allclose(upper, reference, rtol=1e-12, atol=0)
    assert np.allclose(lower, cgf.dK0 - reference, rtol=1e-12, atol=1e-12)


def test_partial_expectation_order2_equals_bw_at_mean():
    approx = spa.UnivariateSaddlePointApprox(spa.noncentral_chi2(3, 4))
    for tail in ["lower", "upper"]:
        bw = approx.partial_expectation(t=0.0, tail=tail, backend="BW")
        second = approx.partial_expectation(t=0.0, tail=tail, order=2)
        cdf_shift = approx.cdf(t=0.0, order=2) - approx.cdf(t=0.0)
        sign = 1 if tail == "lower" else -1
        assert np.isclose(second, bw + sign * approx.cgf.dK0 * cdf_shift, rtol=1e-6)


@pytest.mark.parametrize("method", ["cdf", "partial_expectation"])
def test_smooth_at_mean(method):
    """No jump where the windows around t = 0 start."""
    approx = spa.UnivariateSaddlePointApprox(spa.gamma(a=3, scale=2))
    t = np.linspace(-0.1, 0.1, 401)
    g = np.asarray(getattr(approx, method)(t=t, order=2))
    assert np.all(np.isfinite(g))
    assert np.all(np.diff(g) > 0)
    assert np.max(np.abs(np.diff(g, 2))) < 1e-4


def test_ppf_and_expected_shortfall():
    a = 3
    approx = spa.UnivariateSaddlePointApprox(spa.gamma(a))
    q = 0.99
    var = approx.ppf(q, order=2)
    assert np.isclose(approx.cdf(x=var, order=2), q, atol=1e-8)
    exact_var = sps.gamma(a).ppf(q)
    assert abs(var - exact_var) < abs(approx.ppf(q) - exact_var)
    es = approx.expected_shortfall(q, order=2)
    exact_es = a * sps.gamma(a + 1).sf(exact_var) / (1 - q)
    assert abs(es / exact_es - 1) < 2e-4
    assert abs(es / exact_es - 1) < abs(approx.expected_shortfall(q, backend="Martin") / exact_es - 1)


def test_sample_mean():
    approx = spa.UnivariateSaddlePointApproxMean(spa.exponential(), 10)
    x = np.array([0.5, 1.0, 1.8])
    exact = sps.gamma(10, scale=0.1)
    assert np.allclose(approx.cdf(x=x, order=2), exact.cdf(x), rtol=1e-4)
    assert np.allclose(approx.pdf(x=x, order=2), exact.pdf(x), rtol=1e-6)


def test_pandas():
    approx = spa.UnivariateSaddlePointApprox(spa.gamma(3))
    x = pd.Series([2.0, 3.0, 5.0], index=["a", "b", "c"])
    for method in ["pdf", "cdf", "partial_expectation"]:
        y = getattr(approx, method)(x=x, order=2)
        assert isinstance(y, pd.Series)
        assert list(y.index) == ["a", "b", "c"]
        assert isinstance(getattr(approx, method)(x=2.0, order=2), float)


def test_refused_options():
    approx = spa.UnivariateSaddlePointApprox(spa.gamma(3))
    with pytest.raises(ValueError):
        approx.cdf(x=2.0, order=3)
    with pytest.raises(ValueError):
        approx.pdf(x=2.0, order=0)
    with pytest.raises(ValueError):
        approx.cdf(x=2.0, order=2, backend="BN")
    with pytest.raises(ValueError):
        approx.cdf(x=2.0, order=2, delta=1, backend="BN")
    with pytest.raises(ValueError):
        approx.partial_expectation(x=2.0, order=2, backend="BW")
    with pytest.raises(ValueError):
        approx.expected_shortfall(0.99, order=2, backend="BW")


@pytest.mark.parametrize("correction", [1, 2])
@pytest.mark.parametrize(
    "cgf, dist, ks",
    [
        (spa.poisson(5), sps.poisson(5), [2, 4, 7, 10, 14, 20]),
        (spa.binomial(30, 0.2), sps.binom(30, 0.2), [3, 5, 6, 9, 13, 18]),
    ],
)
def test_lattice_cdf_order2(cgf, dist, ks, correction):
    # Away from the first lattice points, order 2 is several times more accurate
    approx = spa.UnivariateSaddlePointApprox(cgf)
    ks = np.array(ks, dtype=float)
    left = ks < dist.mean()
    err = {}
    for o in (1, 2):
        F = np.asarray(approx.cdf(x=ks, delta=1, correction=correction, order=o))
        err[o] = np.abs(np.where(left, F / dist.cdf(ks), (1 - F) / dist.sf(ks)) - 1)
    assert np.all(err[2] < err[1])
    assert np.max(err[2]) < 4e-4
    assert np.median(err[2]) < np.median(err[1]) / 5


@pytest.mark.parametrize("correction", [1, 2])
@pytest.mark.parametrize("ratio", [0.45, 0.2])
def test_lattice_cdf_order_of_error(ratio, correction):
    # Binomial(n, 0.3) at k = ratio n, in the large deviation region: the relative error falls
    # like 1/n at order 1 and 1/n^2 at order 2
    ns = np.array([20, 40, 80, 160, 320])
    err = {1: [], 2: []}
    for n in ns:
        k = ratio * n
        approx = spa.UnivariateSaddlePointApprox(spa.binomial(n, 0.3))
        dist = sps.binom(n, 0.3)
        for o in (1, 2):
            F = approx.cdf(x=k, delta=1, correction=correction, order=o)
            err[o].append(abs((1 - F) / dist.sf(k) - 1 if ratio > 0.3 else F / dist.cdf(k) - 1))
    slope = {o: np.polyfit(np.log(ns), np.log(err[o]), 1)[0] for o in (1, 2)}
    assert -1.3 < slope[1] < -0.8
    assert slope[2] < -1.8


@pytest.mark.parametrize("correction", [1, 2])
def test_lattice_cdf_order2_smooth_at_mean(correction):
    approx = spa.UnivariateSaddlePointApprox(spa.poisson(5))
    t = np.linspace(-0.05, 0.05, 41)
    F = np.asarray(approx.cdf(t=t, delta=1, correction=correction, order=2))
    assert np.all(np.isfinite(F))
    assert np.max(np.abs(np.diff(F, 2))) < 1e-5


def test_lattice_order2_term_tends_to_continuous():
    # As delta -> 0 the amplitudes tend to 1/s: the first correction as O(delta), the second
    # as O(delta^2)
    approx = spa.UnivariateSaddlePointApprox(spa.gamma(3))
    t = np.array([-1.0, -0.3, 0.2, 0.5])
    x = approx.cgf.dK(t)
    continuous = np.asarray(approx._cdf_order2_term(x, t))
    for correction, tol in ((1, 1e-6), (2, 1e-9)):
        lattice = np.asarray(approx._cdf_order2_term(x, t, delta=1e-4, correction=correction))
        assert np.allclose(lattice, continuous, rtol=0, atol=tol)
