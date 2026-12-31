"""The beta distribution, `beta`; reference values from Johnson, Kotz and Balakrishnan (1995)."""

import numpy as np
import pytest
import scipy.stats as sps
import spapprox as spa
from scipy.integrate import quad
from scipy.special import hyp1f1, ive

NAMES = ("K", "dK", "d2K", "d3K")


# In 40 digits, with mpmath
@pytest.mark.parametrize(
    "a, b, t, expected",
    [
        (2.3, 3.7, 1.5, (0.613958233015, 0.435820571395, 0.035932048699, 0.000849970075504)),
        (2.3, 3.7, -20, (-3.8443592242, 0.0992536081387, 0.00417841185175, 0.000341294624199)),
        (0.5, 1.5, 800, (789.40165673, 0.998123823707, 2.34669628471e-6, -5.87044446255e-9)),
    ],
)
def test_values(a, b, t, expected):
    cgf = spa.beta(a, b)
    np.testing.assert_allclose([getattr(cgf, n)(t) for n in NAMES], expected, rtol=1e-10)


@pytest.mark.parametrize("a, b", [(0.01, 0.01), (0.2, 8), (1, 1), (30, 50), (2000, 1000)])
def test_cumulants(a, b):
    cgf = spa.beta(a, b, loc=-1, scale=3)
    m, v, skew, kurt = (float(s) for s in sps.beta(a, b, -1, 3).stats("mvsk"))
    np.testing.assert_allclose([cgf.dK0, cgf.d2K0], [m, v], rtol=1e-11)
    np.testing.assert_allclose(cgf.d3K0 / v**1.5, skew, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(cgf.d4K0 / v**2, kurt, rtol=1e-8)
    assert np.isclose(cgf.K(0), 0, atol=1e-10)


@pytest.mark.parametrize("a, b", [(0.01, 0.02), (0.2, 8), (2.3, 3.7), (30, 50)])
def test_kummer(a, b):
    t = -np.array([0.1, 1, 10, 100, 700])
    np.testing.assert_allclose(spa.beta(a, b).K(t), np.log(hyp1f1(a, a + b, t)), rtol=1e-9)
    # 1 - X is beta(b, a), and the arc-sine law has a Bessel function
    np.testing.assert_allclose(spa.beta(a, b).K(-t), -t + spa.beta(b, a).K(t), rtol=1e-12)
    t = np.array([-5, 0.3, 40])
    arcsine = t / 2 + np.log(ive(0, t / 2)) + np.abs(t) / 2
    np.testing.assert_allclose(spa.beta(0.5, 0.5).K(t), arcsine, rtol=1e-12)


@pytest.mark.parametrize("a, b", [(0.01, 0.01), (0.2, 8), (1, 1), (2.3, 3.7), (2000, 1000)])
def test_dK_inv(a, b):
    cgf = spa.beta(a, b)
    x = np.array([1e-12, 1e-4, 0.01, 0.3, 0.5, 0.8, 0.99, 0.9999])
    np.testing.assert_allclose(cgf.dK(cgf.dK_inv(x)), x, rtol=1e-12)
    assert np.isnan(cgf.dK_inv(np.array([-0.1, 0.0, 1.0, 1.1]))).all()
    assert np.isclose(cgf.dK_inv(cgf.dK(2.0)), 2.0)
    assert spa.UnivariateSaddlePointApprox(2 + 3 * cgf).support() == pytest.approx((2, 5))


def test_blocks():
    # More points than fit in one block of the quadrature
    cgf, t = spa.beta(0.01, 0.02), np.linspace(-50, 50, 501)
    np.testing.assert_array_equal(cgf.dK(t), np.concatenate([cgf.dK(t[:100]), cgf.dK(t[100:])]))


def test_uniform_sum():
    # Irwin-Hall: P(U_1 + U_2 + U_3 <= x) = x^3 / 6 on [0, 1]
    approx = spa.UnivariateSaddlePointApprox(3 * spa.univariate_sample_mean(spa.beta(), 3))
    x = np.array([0.05, 0.2, 0.6, 1.0])
    np.testing.assert_allclose(approx.cdf(x), x**3 / 6, rtol=0.035)
    assert np.isclose(approx.cdf(1.5), 0.5)


@pytest.mark.parametrize("x", [0.2, 0.9, 1.8])
def test_sum(x):
    one, two = sps.beta(2.3, 1.7), sps.beta(3.1, 2.4)
    exact = quad(lambda u: one.pdf(u) * two.cdf(x - u), 0, 1, points=[max(x - 1, 0)])[0]
    approx = spa.UnivariateSaddlePointApprox(spa.beta(2.3, 1.7) + spa.beta(3.1, 2.4))
    assert np.isclose(min(approx.cdf(x), 1 - approx.cdf(x)), min(exact, 1 - exact), rtol=0.025)


@pytest.mark.parametrize("kwargs", [{"a": 0}, {"b": -1}, {"scale": 0}, {"a": np.inf}])
def test_invalid(kwargs):
    with pytest.raises(ValueError, match="positive and finite"):
        spa.beta(**kwargs)
