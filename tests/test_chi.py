"""
Tests for the chi distribution, ``spa.chi``, with the Rayleigh and Maxwell laws as special cases.
"""

import numpy as np
import pytest
import scipy.stats as sps
from scipy.integrate import quad

import spapprox as spa

NAMES = ("K", "dK", "d2K", "d3K", "d4K")


@pytest.mark.parametrize(
    "df, t, ref",
    [
        (2, 1.5, (2.468753089967, 2.110206403671, 0.7123385394131, 0.1723515178885, -0.05904258726886)),
        (2, -3, (-2.450747526398, 0.5323375176252, 0.1196042144532, 0.04618525302651, 0.02287004770289)),
        (3, 0.8, (1.434689284103, 2.007375139365, 0.576345161352, 0.154569371264, -0.00855909667769)),
        (2.5, -4, (-3.481122724533, 0.5301415572167, 0.09838370044526, 0.03229217911802, 0.01400112714473)),
    ],
)  # fmt: skip
def test_reference_values(df, t, ref):
    """Values from 60-digit arithmetic."""
    cgf = spa.chi(df)
    np.testing.assert_allclose([getattr(cgf, name)(t) for name in NAMES], ref, rtol=1e-11)


@pytest.mark.parametrize("scale", [1, 2.5])
def test_half_normal(scale):
    cgf, ref = spa.chi(scale=scale), spa.half_normal(scale)
    t = np.array([-100, -20, -5, -1, -0.01, 0, 0.01, 1, 5, 20]) / scale
    for name in NAMES:
        np.testing.assert_allclose(
            getattr(cgf, name)(t), getattr(ref, name)(t), rtol=1e-9, atol=1e-11, err_msg=name
        )


@pytest.mark.parametrize("df", [0.05, 0.7, 1, 2, 3, 7.5, 400, 1e5])
@pytest.mark.parametrize("scale", [1, 3])
def test_moments(df, scale):
    cgf, dist = spa.chi(df, scale), sps.chi(df, scale=scale)
    sd = np.sqrt(cgf.d2K0)
    assert cgf.K(0) == 0
    assert cgf.dK0 == pytest.approx(dist.mean(), rel=1e-11)
    # E[X^2] = df, without the cancellation in scipy's variance
    assert cgf.d2K0 + cgf.dK0**2 == pytest.approx(df * scale**2, rel=1e-12)
    if df < 1000:  # scipy's own formulas cancel for a large df
        skew, kurt = dist.stats("sk")
        assert cgf.d3K0 / sd**3 == pytest.approx(skew, abs=1e-7)
        assert cgf.d4K0 / sd**4 == pytest.approx(kurt, abs=1e-4)


@pytest.mark.parametrize("df", [0.05, 1, 2, 3, 7.5, 50])
def test_recursion(df):
    """Integration by parts ties the derivatives together, and cancels little for these t."""
    t = np.linspace(-4, 4, 17)
    K, m, v, k3, k4 = (getattr(spa.chi(df), name)(t) for name in NAMES)
    np.testing.assert_allclose(v, df + t * m - m**2, atol=1e-10)
    np.testing.assert_allclose(k3, m + t * v - 2 * m * v, atol=1e-10)
    np.testing.assert_allclose(k4, 2 * v + t * k3 - 2 * v**2 - 2 * m * k3, atol=1e-9)


@pytest.mark.parametrize("df", [0.5, 2, 3, 30])
def test_far_out(df):
    cgf = spa.chi(df)
    # The gamma limit on the left
    for t in (-1e5, -1e8, -1e30):
        ref = [df / -t, df / t**2, 2 * df / -(t**3), 6 * df / t**4]
        np.testing.assert_allclose(
            [getattr(cgf, name)(t) for name in NAMES[1:]], ref, rtol=3e-7 if t == -1e5 else 1e-11
        )
    # The normal limit on the right
    for t in (1e4, 1e8, 1e30):
        assert cgf.dK(t) == pytest.approx(t + (df - 1) / t, rel=1e-13)
        assert cgf.d2K(t) == pytest.approx(1 - (df - 1) / t**2, rel=1e-12)
        assert cgf.d3K(t) == pytest.approx(0, abs=1e-9)
        assert cgf.d4K(t) == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("df", [0.05, 1, 2, 3, 30, 1e4])
@pytest.mark.parametrize("scale", [1, 3])
def test_dK_inv(df, scale):
    cgf = spa.chi(df, scale)
    mean = float(cgf.dK0)
    x = mean * np.array([1e-12, 1e-3, 0.1, 0.5, 0.99, 1, 1.01, 2, 10, 1e6])
    t = cgf.dK_inv(x)
    np.testing.assert_allclose(cgf.dK(t), x, rtol=1e-12)
    assert cgf.dK_inv(mean) == pytest.approx(0, abs=1e-10)
    assert np.all(np.isnan(cgf.dK_inv(np.array([0.0, -1.0]))))


def test_shapes_and_support():
    cgf = spa.chi(2)
    assert np.shape(cgf.K(0.3)) == ()
    assert cgf.d2K(np.zeros(3)).shape == (3,)
    assert cgf.K(np.array([])).shape == (0,)
    assert np.isnan(cgf.K(np.nan))
    for df in (0.5, 2, 30):
        assert spa.UnivariateSaddlePointApprox(spa.chi(df, 2)).support() == (0, np.inf)


@pytest.mark.parametrize("df", [0, -1, np.nan, np.inf, [1, 2], "a", None])
def test_invalid_df(df):
    with pytest.raises(ValueError, match="df"):
        spa.chi(df)


@pytest.mark.parametrize("df", [2, 3])
def test_one_variable(df):
    dist = sps.chi(df, scale=2)
    x = dist.ppf([0.01, 0.1, 0.5, 0.9, 0.999])
    approx = spa.UnivariateSaddlePointApprox(spa.chi(df, 2))
    np.testing.assert_allclose(approx.cdf(x=x, tail="upper"), dist.sf(x), rtol=0.01)
    np.testing.assert_allclose(approx.pdf(x=x), dist.pdf(x), rtol=0.05)


def _sum_of_three_sf(x):
    """P(R1 + R2 + R3 > x) for Rayleigh variables, by a closed form for two of them."""

    def sf2(y):
        # P(R1 + R2 > y)
        erf = 2 * sps.norm.cdf(y / np.sqrt(2)) - 1
        return np.exp(-(y**2) / 2) + np.sqrt(np.pi) / 2 * y * np.exp(-(y**2) / 4) * erf

    val = quad(lambda r: r * np.exp(-(r**2) / 2) * sf2(x - r), 0, x, epsabs=0, epsrel=1e-10)[0]
    return val + np.exp(-(x**2) / 2)


def test_sum_of_rayleighs():
    x = np.array([2, 4, 6, 8, 10])
    exact = np.array([_sum_of_three_sf(v) for v in x])
    cgf = spa.chi(2) + spa.chi(2) + spa.chi(2)
    sf = spa.UnivariateSaddlePointApprox(cgf).cdf(x=x, tail="upper")
    np.testing.assert_allclose(sf, exact, rtol=2.5e-3)
