"""`hyperbolic_secant` and `half_logistic`; formulas around Johnson, Kotz and Balakrishnan (1995)."""

import numpy as np
import pytest
import scipy.stats as sps
import spapprox as spa
from scipy.integrate import quad

NAMES = ("K", "dK", "d2K", "d3K", "d4K")


def values(cgf, t, names=NAMES):
    return [float(getattr(cgf, n)(t)) for n in names]


def test_hyperbolic_secant_values():
    # sech(theta t)^rho with rho = 1.7 and theta = 0.8, from high-precision differences
    cgf = spa.hyperbolic_secant(1.7, scale=1.6 / np.pi)
    expected = (0.9451362393, -1.942566188, 3.307743173, -7.559423582)
    np.testing.assert_allclose(values(cgf, -1.2, NAMES[:4]), expected, rtol=1e-9)


def test_hyperbolic_secant_moments():
    cgf, dist = spa.hyperbolic_secant(loc=-1, scale=3), sps.hypsecant(-1, 3)
    m, v, skew, kurt = (float(s) for s in dist.stats("mvsk"))
    np.testing.assert_allclose([cgf.dK0, cgf.d2K0], [m, v], rtol=1e-12)
    np.testing.assert_allclose([cgf.d3K0, cgf.d4K0 / v**2], [skew, kurt], rtol=1e-12, atol=1e-12)


def test_hyperbolic_secant_near_the_bounds():
    """K = -log(cos(pi t / 2)) loses its digits for tiny t and near |t| = 1."""
    cgf = spa.hyperbolic_secant()
    assert cgf.K(1e-9) == pytest.approx(np.pi**2 / 8 * 1e-18, rel=1e-9, abs=0)
    eps = 2.0**-40
    for sign in (-1, 1):
        assert cgf.K(sign * (1 - eps)) == pytest.approx(-np.log(np.pi / 2 * eps), rel=1e-14)
        assert cgf.dK(sign * (1 - eps)) == pytest.approx(sign / eps, rel=1e-13)
    assert np.isnan(cgf.K(1.0))
    np.testing.assert_allclose(cgf.K(0.5 + np.array([-1e-12, 1e-12])), np.log(2) / 2, rtol=1e-11)
    x = np.array([-1e3, -2, 0, 1e-8, 0.3, 50])
    np.testing.assert_allclose(cgf.dK(cgf.dK_inv(x)), x, rtol=1e-11)


def test_hyperbolic_secant_sum():
    one, three = spa.hyperbolic_secant(), spa.hyperbolic_secant(3)
    t = np.array([-0.9, 0.2, 0.7])
    for n in NAMES:
        np.testing.assert_allclose(getattr(one + one + one, n)(t), getattr(three, n)(t))


@pytest.mark.parametrize("x", [0.5, 2, 6, 12, 40])
def test_hyperbolic_secant_tail(x):
    approx = spa.UnivariateSaddlePointApprox(spa.hyperbolic_secant())
    exact = 2 / np.pi * np.arctan(np.exp(-x))
    assert approx.cdf(-x) == pytest.approx(exact, rel=0.035)
    assert approx.cdf(x, tail="upper") == pytest.approx(exact, rel=0.035)


@pytest.mark.parametrize(
    "t, expected",
    [
        (0.5, (0.9442157057, 2.647216724, 4.723467725, 17.04938429)),
        (-3, (-1.839586672, 0.3053052496, 0.08707218178, 0.04706104966)),
    ],
)
def test_half_logistic_values(t, expected):
    np.testing.assert_allclose(values(spa.half_logistic(), t, NAMES[:4]), expected, rtol=1e-9)


# In 60 digits, with mpmath, from the formula with the digamma functions
REFERENCE = [
    (
        -18.5,
        (
            -3.6123714555764,
            0.053897702044197,
            0.0028966546339763,
            0.00031047384343394,
            4.9777527265997e-5,
        ),
    ),
    (
        -19.5,
        (
            -3.664870586565,
            0.051148407915597,
            0.0026094113957809,
            0.00026556695401292,
            4.0439114179091e-5,
        ),
    ),
    (
        -1000,
        (
            -7.6009029595412,
            0.0009999990000035,
            9.999970000175e-7,
            1.999988000105e-9,
            5.999940000735e-12,
        ),
    ),
    (
        -1e9,
        (
            -21.416413017506,
            1.0e-9,
            1.0e-18,
            2.0e-27,
            6.0e-36,
        ),
    ),
    (
        0.999,
        (
            7.5997101156941,
            1001.1915409967,
            1000001.6047407,
            2000000002.884,
            6000000000007.0,
        ),
    ),
]


@pytest.mark.parametrize("t, expected", REFERENCE)
def test_half_logistic_far(t, expected):
    """The closed form loses its digits for very negative t; both sides of the switch at -19."""
    np.testing.assert_allclose(values(spa.half_logistic(), t), expected, rtol=1e-10)


def test_half_logistic_moments():
    cgf, dist = spa.half_logistic(loc=-1, scale=3), sps.halflogistic(-1, 3)
    m, v, skew, kurt = (float(s) for s in dist.stats("mvsk"))
    np.testing.assert_allclose([cgf.dK0, cgf.d2K0], [m, v], rtol=1e-12)
    np.testing.assert_allclose([cgf.d3K0 / v**1.5, cgf.d4K0 / v**2], [skew, kurt], rtol=1e-10)
    assert cgf.K(0) == pytest.approx(0, abs=1e-14)


def test_half_logistic_dK_inv():
    cgf = spa.half_logistic()
    x = np.array([1e-12, 1e-4, 0.04, 0.05, 0.3, 1.4, 20, 1e4])
    np.testing.assert_allclose(cgf.dK(cgf.dK_inv(x)), x, rtol=1e-11)
    assert np.isnan(cgf.dK_inv(np.array([-1.0, 0.0]))).all()
    assert cgf.dK_inv(cgf.dK(-2.0)) == pytest.approx(-2)
    approx = spa.UnivariateSaddlePointApprox(spa.half_logistic(2, 3))
    assert approx.support() == pytest.approx((2, np.inf))
    assert approx._end_atoms()[2] == 0


@pytest.mark.parametrize("x", [0.1, 0.5, 2, 6, 12, 40])
def test_half_logistic_sum(x):
    one = sps.halflogistic()
    tail = "lower" if x < 3 else "upper"
    other = one.cdf if x < 3 else one.sf
    exact = quad(lambda u: one.pdf(u) * other(x - u), 0, x, epsabs=0, epsrel=1e-10)[0]
    exact += one.sf(x) if x > 3 else 0
    approx = spa.UnivariateSaddlePointApprox(spa.half_logistic() + spa.half_logistic())
    assert approx.cdf(x, tail=tail) == pytest.approx(exact, rel=0.02)


@pytest.mark.parametrize("kwargs", [{"rho": 0}, {"rho": np.inf}, {"scale": -1}])
def test_invalid_hyperbolic_secant(kwargs):
    with pytest.raises(ValueError, match="positive and finite"):
        spa.hyperbolic_secant(**kwargs)


@pytest.mark.parametrize("scale", [0, -1, np.inf])
def test_invalid_half_logistic(scale):
    with pytest.raises(ValueError, match="positive and finite"):
        spa.half_logistic(scale=scale)
