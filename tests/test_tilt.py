"""
Tests for the exponential tilt of a cgf, ``cgf.tilt(s)``, with cgf ``K(t + s) - K(s)``.
"""

import numpy as np
import pytest
import scipy.stats as sps

import spapprox as spa
from spapprox.cgf_base import has_numdifftools

NAMES = ("K", "dK", "d2K", "d3K", "d4K")


def _check_same(cgf, ref, t, rtol=1e-9):
    for name in NAMES:
        np.testing.assert_allclose(
            getattr(cgf, name)(t), getattr(ref, name)(t), rtol=rtol, atol=1e-10, err_msg=name
        )
    for name in ("dK0", "d2K0", "d3K0", "d4K0"):
        np.testing.assert_allclose(
            getattr(cgf, name), getattr(ref, name), rtol=rtol, atol=1e-10, err_msg=name
        )


@pytest.mark.parametrize(
    "cgf, s, ref, t",
    [
        pytest.param(
            lambda: spa.norm(1, 2), 0.5, lambda: spa.norm(3, 2), np.linspace(-2, 2, 7), id="norm"
        ),
        pytest.param(
            lambda: spa.gamma(a=3, scale=2),
            0.25,
            lambda: spa.gamma(a=3, scale=4),
            np.linspace(-2, 0.24, 7),
            id="gamma",
        ),
        pytest.param(
            lambda: spa.gamma(a=3, scale=2),
            -1.0,
            lambda: spa.gamma(a=3, scale=2 / 3),
            np.linspace(-2, 1.4, 7),
            id="gamma, s < 0",
        ),
        pytest.param(
            lambda: -2 * spa.exponential() + 1,
            0.5,
            lambda: -1 * spa.exponential() + 1,
            np.linspace(-0.9, 3, 7),
            id="negative scale",
        ),
        pytest.param(
            lambda: spa.poisson(2.5),
            0.7,
            lambda: spa.poisson(2.5 * np.exp(0.7)),
            np.linspace(-2, 2, 7),
            id="poisson",
        ),
        pytest.param(
            lambda: (spa.norm(1, 2) + spa.gamma(a=3)) * 0.5,
            0.8,
            lambda: (spa.norm(2.6, 2) + spa.gamma(a=3, scale=1 / 0.6)) * 0.5,
            np.linspace(-2, 1.1, 7),
            id="scaled sum",
        ),
    ],
)
def test_known_tilts(cgf, s, ref, t):
    cgf, ref = cgf().tilt(s), ref()
    assert cgf.K(0) == 0
    _check_same(cgf, ref, t)
    x = ref.dK(t)
    np.testing.assert_allclose(cgf.dK_inv(x), t, atol=1e-8)


def test_domain_shifts():
    cgf = spa.gamma(a=2, scale=2).tilt(0.25)  # t < 1/2 becomes t < 1/4
    assert np.isfinite(cgf.K(0.249))
    assert np.isnan(cgf.K(0.251))
    cgf = spa.laplace(scale=0.5).tilt(1.0)  # -2 < t < 2 becomes -3 < t < 1
    np.testing.assert_array_equal(
        np.isfinite(cgf.K(np.array([-3.01, -2.99, 0.99, 1.01]))), [False, True, True, False]
    )


@pytest.mark.parametrize("s", [0.5, 0.6, np.nan, np.inf])
def test_outside_domain_raises(s):
    with pytest.raises(ValueError, match="finite"):
        spa.gamma(a=2, scale=2).tilt(s)


def test_invalid_s_raises():
    with pytest.raises(ValueError, match="scalar"):
        spa.norm().tilt([0.1, 0.2])


def test_round_trip_and_composition():
    cgf, t = spa.gamma(a=3, scale=2), np.linspace(-1, 0.45, 7)
    _check_same(cgf.tilt(0.0), cgf, t)
    _check_same(cgf.tilt(-1.5).tilt(1.5), cgf, t)
    _check_same(cgf.tilt(-1.5).tilt(1.0), cgf.tilt(-0.5), t)


def test_original_is_untouched():
    cgf = spa.norm(1, 2)
    tilted = cgf.tilt(0.5)
    cgf.mul(3, inplace=True)
    assert tilted.dK0 == pytest.approx(3.0)
    assert cgf.dK0 == pytest.approx(3.0)
    tilted.add(1, inplace=True)
    assert tilted.dK0 == pytest.approx(4.0)
    assert cgf.dK0 == pytest.approx(3.0)


def test_discrete_points_are_reweighted():
    x, p, s = np.array([0.0, 1.0, 4.0]), np.array([0.5, 0.3, 0.2]), 0.4
    q = p * np.exp(s * x) / np.sum(p * np.exp(s * x))
    cgf = spa.discrete(x, p).tilt(s)
    _check_same(cgf, spa.discrete(x, q), np.linspace(-2, 2, 7))
    # The atom at 0 of a compound sum is read from these probabilities
    mix = spa.MixtureSaddlePointApprox.from_compound(spa.poisson(1.5), cgf)
    assert mix.cdf(0.0) == pytest.approx(np.exp(-1.5 * (1 - q[0])))
    # No saddle point outside the data
    assert np.isnan(cgf.dK_inv(4.5))


def test_sum_keeps_its_terms():
    cgf = sum((spa.gamma(a=1 + i / 400) for i in range(400)), start=spa.norm()).tilt(0.3)
    assert len(cgf._terms) == 401
    a = sum(1 + i / 400 for i in range(400))
    assert cgf.dK(0.2) == pytest.approx(0.5 + a / 0.5)


@pytest.mark.skipif(not has_numdifftools, reason="No numdifftools")
def test_numerical_derivatives():
    cgf = spa.UnivariateCumulantGeneratingFunction(
        lambda t: -3 * np.log(1 - t), domain=spa.Domain(l=1), scale=2
    )
    tilted, ref = cgf.tilt(0.25), spa.gamma(a=3, scale=4)
    t = np.linspace(-1, 0.15, 5)
    for name in NAMES[:4]:
        np.testing.assert_allclose(getattr(tilted, name)(t), getattr(ref, name)(t), rtol=1e-5)
    # The approximations ask for this before they rely on d4K
    assert not tilted._has_analytic_d4K()
    assert not (cgf + spa.norm()).tilt(0.25)._has_analytic_d4K()
    assert spa.gamma(a=3).tilt(0.25)._has_analytic_d4K()
    assert (spa.gamma(a=3) + spa.norm()).tilt(0.25)._has_analytic_d4K()


# ------------------------------------------------------------------------------------------
# Multivariate
# ------------------------------------------------------------------------------------------

_COV = np.array([[1.0, 0.5], [0.5, 2.0]])
_POINTS = np.array([[0.0, 0.0], [0.2, -0.3], [-0.4, 0.1]])


def test_multivariate_norm():
    s = np.array([0.3, -0.7])
    cgf = spa.multivariate_norm(loc=[1, 2], cov=_COV).tilt(s)
    ref = spa.multivariate_norm(loc=np.array([1, 2]) + _COV @ s, cov=_COV)
    _check_same(cgf, ref, _POINTS)
    np.testing.assert_allclose(cgf.dK_inv(ref.dK(_POINTS)), _POINTS, atol=1e-8)


def test_multivariate_matrix_scale_and_domain():
    A = np.array([[1.0, 1.0], [0.0, 2.0]])
    s = np.array([0.3, 0.1])
    gammas = spa.MultivariateCumulantGeneratingFunction.from_univariate
    cgf = gammas(spa.gamma(a=2), spa.gamma(a=3)).ldot(A).tilt(s)
    u = A.T @ s
    ref = gammas(spa.gamma(a=2, scale=1 / (1 - u[0])), spa.gamma(a=3, scale=1 / (1 - u[1])))
    ref = ref.ldot(A)
    _check_same(cgf, ref, _POINTS)
    np.testing.assert_allclose(cgf.dK_inv(ref.dK(_POINTS)), _POINTS, atol=1e-7)
    # t1 < 0.7 and t1 + 2 t2 < 0.5
    t = np.array([[0.69, -0.2], [0.71, -0.2], [0.0, 0.24], [0.0, 0.26]])
    np.testing.assert_array_equal(np.isfinite(cgf.K(t)), [True, False, True, False])


def test_multivariate_projections():
    """A tilt by ``a * w`` of the vector is a tilt by ``a`` of ``<w, X>``."""
    cgf = spa.bivariate_gamma(a=[1, 2, 3])
    w, t = np.array([1.0, 0.5]), np.linspace(-1, 0.2, 5)
    _check_same(cgf.tilt(0.3 * w).ldot(w), cgf.ldot(w).tilt(0.3), t)
    _check_same(cgf.tilt([0.3, 0.0])[0], cgf[0].tilt(0.3), t)


def test_multivariate_dim_one():
    cgf = spa.MultivariateCumulantGeneratingFunction.from_univariate(spa.gamma(a=2)).tilt([0.5])
    np.testing.assert_allclose(cgf.dK(np.array([0.1])), [2 / 0.4])


def test_multivariate_outside_domain_raises():
    with pytest.raises(ValueError, match="finite"):
        spa.bivariate_gamma(a=[1, 2, 3]).tilt([0.6, 0.6])


# ------------------------------------------------------------------------------------------
# Option prices as two tails, Rogers and Zane (1999)
# ------------------------------------------------------------------------------------------


def _put(cgf, alpha, r, T, **kwargs):
    """Rogers and Zane (1.4): a put with log strike ``alpha`` on ``exp(X)``."""
    spot = spa.UnivariateSaddlePointApprox(cgf)
    share = spa.UnivariateSaddlePointApprox(cgf.tilt(1.0))
    discount = np.exp(-r * T)
    return discount * (
        np.exp(alpha) * spot.cdf(x=alpha, **kwargs)
        - np.exp(cgf.K(1.0)) * share.cdf(x=alpha, **kwargs)
    )


def test_put_black_scholes():
    r, T, sigma, alpha = 0.05, 0.5, 0.2, np.linspace(-0.4, 0.4, 9)
    cgf = spa.norm((r - sigma**2 / 2) * T, sigma * np.sqrt(T))
    d2 = ((r - sigma**2 / 2) * T - alpha) / (sigma * np.sqrt(T))
    d1 = d2 + sigma * np.sqrt(T)
    ref = np.exp(alpha - r * T) * sps.norm.cdf(-d2) - sps.norm.cdf(-d1)
    np.testing.assert_allclose(_put(cgf, alpha, r, T), ref, atol=1e-12)


@pytest.mark.parametrize(
    "T, prices", [(0.25, [0.0211, 0.0393, 0.0688]), (1, [0.0515, 0.0711, 0.0959])]
)
def test_put_jump_diffusion(T, prices):
    """The Lugannani-Rice column of Table 1, whose 0.0210 is a misprint of 0.0211."""
    r, sigma, lam, a, gamma = 0.05, 0.1, 5.0, -0.001, 0.1
    drift = r - sigma**2 / 2 - lam * (np.exp(a + gamma**2 / 2) - 1)
    cgf = spa.norm(drift * T, sigma * np.sqrt(T)) + spa.compound_poisson(
        lam * T, spa.norm(a, gamma)
    )
    assert cgf.K(1.0) == pytest.approx(r * T)
    alpha = np.array([-0.05, 0.0, 0.05])
    np.testing.assert_allclose(_put(cgf, alpha, r, T, backend="LR"), prices, atol=5.1e-5)
