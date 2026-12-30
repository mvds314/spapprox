"""
Tests for skewed versions of symmetric distributions: ``half_normal``, ``folded``, ``two_piece``.
"""

import warnings

import numpy as np
import pytest
import scipy.stats as sps
from scipy.integrate import quad

import spapprox as spa

DERIVATIVES = ["K", "dK", "d2K", "d3K", "d4K"]


def assert_same_cgf(cgf, ref, t, rtol=1e-8, atol=1e-10):
    t = np.asarray(t, float)
    for name in DERIVATIVES:
        val, expected = getattr(cgf, name)(t), getattr(ref, name)(t)
        assert np.allclose(val, expected, rtol=rtol, atol=atol), name


def test_half_normal():
    cgf, dist = spa.half_normal(scale=2), sps.halfnorm(scale=2)
    mean, var, skew, kurt = dist.stats("mvsk")
    assert np.allclose(
        [cgf.K(0), cgf.dK0, cgf.d2K0, cgf.d3K0, cgf.d4K0],
        [0, mean, var, skew * var**1.5, kurt * var**2],
    )
    # Across the switch to the asymptotic series at t = -15
    t = np.array([-200, -50, -16, -14.9, -3, 0.3, 4])
    cgf = spa.half_normal()
    ref = spa.folded(sps.norm())
    for name in DERIVATIVES:
        assert np.allclose(getattr(cgf, name)(t), getattr(ref, name)(t), rtol=1e-5, atol=0)


def test_folded_laplace():
    # Its scipy log density underflows in the tail, which matters for t close to 1
    cgf = spa.folded(sps.laplace())
    assert np.isclose(cgf.domain.l, 1)
    assert_same_cgf(cgf, spa.exponential(), [-50, -3, -0.5, 0.3, 0.9, 0.9999])
    assert np.isnan(cgf.K(1.1))


@pytest.mark.parametrize(
    "dist, kwargs, K, t",
    [
        pytest.param(
            sps.logistic(),
            {},
            lambda t: np.log(np.pi * t / np.sin(np.pi * t)),
            [-0.99, -0.3, 0.5, 0.9],
            id="logistic",
        ),
        pytest.param(
            sps.hypsecant(),
            {},
            lambda t: -np.log(np.cos(np.pi * t / 2)),
            [-0.9, 0.5],
            id="hyperbolic secant",
        ),
        pytest.param(
            sps.uniform(-1, 2), {}, lambda t: np.log(np.sinh(t) / t), [-50, 0.3, 50], id="uniform"
        ),
        pytest.param(
            sps.norminvgauss(2, 0),
            {"rate": 2},
            lambda t: 2 - np.sqrt(4 - t**2),
            [-1.9, -0.3, 1],
            id="normal inverse gaussian",
        ),
        pytest.param(
            lambda x: -(x**2) / 2 - np.log(2 * np.pi) / 2,
            {},
            lambda t: t**2 / 2,
            [-5, 0.1, 20],
            id="callable",
        ),
    ],
)
def test_two_piece_symmetric(dist, kwargs, K, t):
    t = np.asarray(t, float)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cgf = spa.two_piece(dist, **kwargs)
        assert np.allclose(cgf.K(t), K(t), rtol=1e-9, atol=1e-10)
    assert np.isclose(cgf.dK0, 0, atol=1e-10)


@pytest.mark.parametrize("kappa", [0.5, 2])
def test_two_piece_special_cases(kappa):
    t = np.array([-0.45, -0.1, 0.2, 0.45])
    ref = spa.asymmetric_laplace(kappa, loc=1, scale=0.9)
    assert_same_cgf(spa.two_piece(sps.laplace(), kappa, loc=1, scale=0.9), ref, t)
    assert_same_cgf(spa.two_piece(spa.exponential(), kappa, loc=1, scale=0.9), ref, t)
    sigma = (kappa, 1 / kappa)
    t = np.array([-2, -0.3, 0.4, 3])
    ref = spa.asymmetric_generalized_normal(1.5, sigma)
    assert_same_cgf(spa.two_piece(sps.gennorm(1.5), kappa), ref, t, rtol=1e-7)
    ref = spa.asymmetric_generalized_normal(2, sigma, scale=np.sqrt(2))
    assert_same_cgf(spa.two_piece(spa.half_normal(), kappa), ref, t)


def test_two_piece_skewed_logistic():
    kappa, loc, scale = 1.5, 1, 2
    cgf = spa.two_piece(sps.logistic(), kappa, loc=loc, scale=scale)

    def logpdf(x):
        z = (x - loc) / scale
        z = z / kappa if z < 0 else z * kappa
        return np.log(2 / (kappa + 1 / kappa) / scale) + sps.logistic.logpdf(z)

    for t in [-0.2, 0.1, 0.5]:
        f = lambda x: np.exp(t * x + logpdf(x) - cgf.K(t))
        assert np.isclose(quad(f, -np.inf, loc)[0] + quad(f, loc, np.inf)[0], 1)
    assert np.isclose(cgf.dK_inv(cgf.dK(0.3)), 0.3)
    # Domain: rate / kappa on the left, rate * kappa on the right, for scale one
    assert np.isnan(cgf.K(-1.01 / kappa / scale)) and np.isfinite(cgf.K(-0.99 / kappa / scale))
    assert np.isnan(cgf.K(1.01 * kappa / scale)) and np.isfinite(cgf.K(0.99 * kappa / scale))


def test_two_piece_sum_tail():
    # Two skewed logistics, reference by numerical convolution
    cgf = spa.two_piece(sps.logistic(), 1.5)
    approx = spa.UnivariateSaddlePointApprox(cgf + cgf)
    with warnings.catch_warnings():
        # The solver probes the ends of the domain, which should not warn about the quadrature
        warnings.filterwarnings("error", message="The quadrature")
        assert np.isclose(approx.cdf(-5), 0.166187, rtol=2e-2)
        assert np.isclose(approx.cdf(5, tail="upper"), 0.00137900, rtol=2e-2)


@pytest.mark.parametrize(
    "make, match",
    [
        (lambda: spa.two_piece(sps.t(5), 2), "heavier than exponential"),
        (lambda: spa.folded(sps.gennorm(0.9)), "heavier than exponential"),
        (lambda: spa.folded(sps.norm(1)), "symmetric"),
        (lambda: spa.folded(lambda x: -(x**2)), "integrate to one"),
        (lambda: spa.folded(sps.norminvgauss(2, 0)), "specify rate"),
        (lambda: spa.two_piece(spa.norm(), 2), "absolute value"),
        (lambda: spa.two_piece(spa.half_normal(), 2, rate=1), "rate"),
        (lambda: spa.two_piece(spa.half_normal(), 0), "kappa"),
        (lambda: spa.two_piece(spa.half_normal(), np.nan), "kappa"),
    ],
)
def test_errors(make, match):
    with pytest.raises(ValueError, match=match):
        make()
