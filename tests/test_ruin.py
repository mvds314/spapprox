"""
Tests for the equilibrium cgf, ``spa.equilibrium``, and the ruin probability in the
Cramér-Lundberg model, ``spa.RuinProbability``.
"""

import numpy as np
import pandas as pd
import pytest
import scipy.linalg as spl
import scipy.optimize as spo

import spapprox as spa
from spapprox.cgf_base import has_numdifftools

if has_numdifftools:
    import numdifftools as nd


def _hyperexponential(p, scales):
    return spa.mixture([spa.exponential(scale=s) for s in scales], p)


def _phase_type_psi(pi, T, lam, c, u):
    r"""
    Exact ruin probability for phase-type claims ``(pi, T)``, Asmussen and Albrecher (2010),
    Corollary IX.3.1: :math:`\psi(u)=\pi_+e^{(T+t\pi_+)u}\mathbf{1}`, with
    :math:`\pi_+=-(\lambda/c)\pi T^{-1}` and :math:`t=-T\mathbf{1}`.
    """
    pi, T = np.asarray(pi, dtype=float), np.asarray(T, dtype=float)
    one = np.ones(len(pi))
    pi_plus = -(lam / c) * pi @ np.linalg.inv(T)
    Q = T + np.outer(-T @ one, pi_plus)
    return np.array([pi_plus @ spl.expm(Q * uu) @ one for uu in np.atleast_1d(u)])


# ---------------------------------------------------------------------------------------------
# equilibrium
# ---------------------------------------------------------------------------------------------


T_GRID = np.array([-3.0, -0.5, -0.03, -1e-3, 0.0, 1e-3, 0.024, 0.026, 0.1, 0.3, 0.45])


@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_equilibrium_exponential_is_exponential(scale):
    e = spa.exponential(scale=scale)
    q = spa.equilibrium(e)
    t = T_GRID / scale
    for name in ("K", "dK", "d2K", "d3K"):
        np.testing.assert_allclose(getattr(q, name)(t), getattr(e, name)(t), rtol=1e-8, atol=1e-14)
    assert q.domain.l == pytest.approx(1 / scale)


def test_equilibrium_gamma2_is_mixture():
    # the equilibrium distribution of a gamma(2, s) is the mixture of gamma(1, s) and gamma(2, s)
    g = spa.gamma(a=2, scale=1.5)
    q = spa.equilibrium(g)
    m = spa.mixture([spa.gamma(a=1, scale=1.5), spa.gamma(a=2, scale=1.5)], [0.5, 0.5])
    t = np.linspace(-2, 0.6, 27)
    for name in ("K", "dK", "d2K", "d3K", "d4K"):
        np.testing.assert_allclose(getattr(q, name)(t), getattr(m, name)(t), rtol=1e-8, atol=1e-12)
    for name in ("dK0", "d2K0", "d3K0", "d4K0"):
        assert getattr(q, name) == pytest.approx(getattr(m, name), rel=1e-8)


def test_equilibrium_moments():
    # E X_e^k = E Y^(k+1) / ((k + 1) mu); for a gamma(a, s), E Y^k = s^k a (a+1) ... (a+k-1)
    a, s = 3.0, 0.7
    q = spa.equilibrium(spa.gamma(a=a, scale=s))
    raw = [s**k * np.prod(a + np.arange(k)) for k in range(1, 5)]
    mu = raw[0]
    m1, m2, m3 = (raw[k] / ((k + 1) * mu) for k in (1, 2, 3))
    assert q.dK0 == pytest.approx(m1, rel=1e-10)
    assert q.d2K0 == pytest.approx(m2 - m1**2, rel=1e-10)
    assert q.d3K0 == pytest.approx(m3 - 3 * m2 * m1 + 2 * m1**3, rel=1e-10)


def test_equilibrium_continuous_at_switch():
    # the quadrature is used for |t| < h = 0.05 / sd, the recursion beyond
    g = spa.gamma(a=2, scale=1.5)
    q = spa.equilibrium(g)
    h = 0.05 / np.sqrt(float(g.d2K0))
    for sign in (1, -1):
        for name in ("K", "dK", "d2K", "d3K"):
            f = getattr(q, name)
            lo, hi = f(sign * h * (1 - 1e-9)), f(sign * h * (1 + 1e-9))
            assert lo == pytest.approx(hi, rel=1e-8)


@pytest.mark.skipif(not has_numdifftools, reason="No numdifftools")
def test_equilibrium_derivatives_numerical():
    q = spa.equilibrium(_hyperexponential([0.6, 0.4], [1.0, 4.0]))
    for t in (-1.0, -0.02, 0.0, 0.01, 0.1, 0.2):
        assert q.dK(t) == pytest.approx(nd.Derivative(q.K)(t), rel=1e-6)
        assert q.d2K(t) == pytest.approx(nd.Derivative(q.dK)(t), rel=1e-6)
        assert q.d3K(t) == pytest.approx(nd.Derivative(q.d2K)(t), rel=1e-6)


def test_equilibrium_validation():
    with pytest.raises(ValueError, match="positive mean"):
        spa.equilibrium(spa.norm())
    with pytest.raises(TypeError):
        spa.equilibrium(spa.multivariate_norm(dim=2))


def test_equilibrium_pandas():
    q = spa.equilibrium(spa.exponential(scale=2))
    t = pd.Series([-0.1, 0.0, 0.1])
    out = q.K(t)
    assert isinstance(out, pd.Series)


# ---------------------------------------------------------------------------------------------
# RuinProbability
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("rho, mu", [(0.7, 2.0), (0.3, 1.0), (0.95, 1.0)])
def test_ruin_exponential(rho, mu):
    lam, c = rho, mu
    ruin = spa.RuinProbability(spa.exponential(scale=mu), intensity=lam, premium=c)
    R = (1 - rho) / mu
    u = np.array([0.0, 0.5, 1, 2, 5, 10, 20, 40]) / R * 0.15
    exact = rho * np.exp(-R * u)
    np.testing.assert_allclose(ruin.psi(u), exact, rtol=2e-2)
    assert ruin.adjustment_coefficient == pytest.approx(R, rel=1e-12)
    assert ruin.lundberg_constant == pytest.approx(rho, rel=1e-10)
    np.testing.assert_allclose(ruin.lundberg(u), exact, rtol=1e-10)


@pytest.mark.parametrize(
    "claims, pi, T",
    [
        pytest.param(
            _hyperexponential([0.6, 0.4], [1.0, 4.0]),
            [0.6, 0.4],
            [[-1.0, 0.0], [0.0, -0.25]],
            id="hyperexponential",
        ),
        pytest.param(
            spa.gamma(a=2, scale=1.5),
            [1.0, 0.0],
            [[-1 / 1.5, 1 / 1.5], [0.0, -1 / 1.5]],
            id="erlang2",
        ),
    ],
)
def test_ruin_phase_type(claims, pi, T):
    mu = float(claims.dK0)
    lam, c = 1.0, 1.25 * mu  # rho = 0.8
    ruin = spa.RuinProbability(claims, intensity=lam, premium=c)
    R = ruin.adjustment_coefficient
    u = np.array([0.0, 0.1, 0.5, 1, 2, 5, 10, 20, 40]) / R * 0.15
    exact = _phase_type_psi(pi, T, lam, c, u)
    assert exact[0] == pytest.approx(0.8)
    np.testing.assert_allclose(ruin.psi(u), exact, rtol=2e-2)
    # the Cramér-Lundberg approximation is exact in the limit
    assert ruin.lundberg(u[-1]) == pytest.approx(exact[-1], rel=1e-6)


def test_ruin_adjustment_coefficient_brentq():
    claims = _hyperexponential([0.6, 0.4], [1.0, 4.0])
    lam, c = 1.0, 2.5
    ruin = spa.RuinProbability(claims, intensity=lam, premium=c)

    def f(r):
        return lam * np.expm1(float(claims.K(r))) - c * r

    R = spo.brentq(f, 1e-6, 0.25 - 1e-9)
    assert ruin.adjustment_coefficient == pytest.approx(R, rel=1e-10)


def test_ruin_edge_cases():
    ruin = spa.RuinProbability(spa.exponential(scale=2), intensity=0.7, premium=2)
    assert ruin.psi(0.0) == 0.7
    assert ruin.psi(-1.0) == 1.0
    out = ruin.psi(pd.Series([0.0, 1.0, 5.0]))
    assert isinstance(out, pd.Series)
    with pytest.raises(ValueError, match="Ruin is certain"):
        spa.RuinProbability(spa.exponential(scale=2), intensity=1.0, premium=2)
    with pytest.raises(ValueError, match="positive"):
        spa.RuinProbability(spa.exponential(scale=2), intensity=-1.0, premium=2)


# ---------------------------------------------------------------------------------------------
# RuinProbability.sensitivity
# ---------------------------------------------------------------------------------------------


def _point_mass(x):
    zero = lambda t: np.zeros(np.shape(t))  # noqa: E731
    return spa.UnivariateCumulantGeneratingFunction(
        K=lambda t: x * np.asarray(t, dtype=float),
        dK=lambda t: x + zero(t),
        d2K=zero,
        d3K=zero,
        d4K=zero,
    )


def _psi_fd(claims, direction, lam, c, u, eps=1e-4):
    """Second-order forward difference in eps of the saddle point psi under (1 - eps) H + eps G."""

    def f(e):
        mixed = claims if e == 0 else spa.mixture([claims, direction], [1 - e, e])
        return spa.RuinProbability(mixed, intensity=lam, premium=c).psi(u)

    return (-3 * f(0) + 4 * f(eps) - f(2 * eps)) / (2 * eps)


@pytest.mark.parametrize(
    "claims",
    [
        pytest.param(spa.exponential(scale=2.0), id="exponential"),
        pytest.param(spa.gamma(a=2, scale=1.0), id="gamma"),
    ],
)
def test_sensitivity_against_finite_differences(claims):
    lam, c = 1.0, 1.25 * float(claims.dK0)
    ruin = spa.RuinProbability(claims, intensity=lam, premium=c)
    u = np.array([1.0, 5.0, 20.0])
    for x in (0.5, 3.0, 8.0):
        fd = _psi_fd(claims, _point_mass(x), lam, c, u)
        np.testing.assert_allclose(ruin.sensitivity(u, x=x), fd, rtol=1e-5)
    G = spa.exponential(scale=4.0)
    fd = _psi_fd(claims, G, lam, c, u)
    np.testing.assert_allclose(ruin.sensitivity(u, cgf=G), fd, rtol=1e-5)


def test_sensitivity_exact_hyperexponential():
    # H_eps = (1 - eps) Exp(2) + eps Exp(5) is hyperexponential: exact psi_eps, analytic in eps
    lam, c = 1.0, 2.5
    ruin = spa.RuinProbability(spa.exponential(scale=2.0), intensity=lam, premium=c)
    T = [[-0.5, 0.0], [0.0, -0.2]]
    u = np.array([1.0, 5.0, 20.0])
    e = 1e-5
    exact = (
        _phase_type_psi([1 - e, e], T, lam, c, u) - _phase_type_psi([1 + e, -e], T, lam, c, u)
    ) / (2 * e)
    approx = ruin.sensitivity(u, cgf=spa.exponential(scale=5.0))
    np.testing.assert_allclose(approx, exact, rtol=3e-2)


def test_sensitivity_point_mass_closed_form():
    # the closed form for a point mass equals the general route through equilibrium
    ruin = spa.RuinProbability(spa.gamma(a=2, scale=1.0), intensity=1.0, premium=2.5)
    u = np.array([0.5, 3.0, 15.0])
    for x in (0.2, 2.0, 12.0):
        np.testing.assert_allclose(
            ruin.sensitivity(u, x=x), ruin.sensitivity(u, cgf=_point_mass(x)), rtol=1e-8
        )


def test_sensitivity_near_mean():
    # u = E[Z | N > 0] = 10 has saddle point t = 0, where the formula is interpolated
    ruin = spa.RuinProbability(spa.exponential(scale=2.0), intensity=1.0, premium=2.5)
    G = spa.exponential(scale=5.0)
    u = 10.0 + np.array([-0.5, -0.1, -1e-3, 0.0, 1e-3, 0.1, 0.5])
    out = ruin.sensitivity(u, cgf=G)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, out[3], rtol=2e-3)


def test_sensitivity_edge_cases():
    lam, c = 1.0, 2.5
    ruin = spa.RuinProbability(spa.exponential(scale=2.0), intensity=lam, premium=c)
    # u = 0: psi(0) = rho, so the derivative is rho_dot = lam (x - mu) / c
    assert ruin.sensitivity(0.0, x=3.0) == pytest.approx(lam * (3.0 - 2.0) / c)
    assert ruin.sensitivity(-1.0, x=3.0) == 0.0
    out = ruin.sensitivity(np.array([[1.0], [5.0]]), x=np.array([1.0, 3.0, 30.0]))
    assert out.shape == (2, 3)
    assert out[1, 2] == pytest.approx(ruin.sensitivity(5.0, x=30.0))
    assert isinstance(ruin.sensitivity(pd.Series([1.0, 2.0]), x=3.0), pd.Series)
    # a direction with a heavier tail than the adjustment coefficient allows
    assert ruin.sensitivity(20.0, cgf=spa.exponential(scale=50.0)) == np.inf
    with pytest.raises(ValueError, match="either x or cgf"):
        ruin.sensitivity(1.0)
    with pytest.raises(ValueError, match="positive"):
        ruin.sensitivity(1.0, x=-1.0)


def test_equilibrium_point_mass_is_uniform():
    # Gatto (2020), Lemma 3.2: the equilibrium distribution of a point mass at x is U(0, x)
    x = 3.0
    q = spa.equilibrium(_point_mass(x))
    t = np.array([-2.0, -0.1, 0.0, 0.05, 1.0])
    with np.errstate(divide="ignore", invalid="ignore"):
        exact = np.where(t == 0, 0.0, np.log(np.expm1(x * t) / (x * t)))
    np.testing.assert_allclose(q.K(t), exact, atol=1e-12)
    assert q.dK0 == pytest.approx(x / 2)
    assert q.d2K0 == pytest.approx(x**2 / 12)


def test_sensitivity_order2_exact_hyperexponential():
    # the derivative of the second-order approximation is closer to the exact derivative
    lam, c = 1.0, 2.5
    ruin = spa.RuinProbability(spa.exponential(scale=2.0), intensity=lam, premium=c)
    T = [[-0.5, 0.0], [0.0, -0.2]]
    u = np.array([0.5, 1.0, 5.0, 20.0, 50.0])
    e = 1e-5
    exact = (
        _phase_type_psi([1 - e, e], T, lam, c, u) - _phase_type_psi([1 + e, -e], T, lam, c, u)
    ) / (2 * e)
    G = spa.exponential(scale=5.0)
    err1 = np.abs(ruin.sensitivity(u, cgf=G) / exact - 1)
    err2 = np.abs(ruin.sensitivity(u, cgf=G, order=2) / exact - 1)
    assert err2.max() < 1.2e-2
    assert err2.max() < err1.max()


def test_sensitivity_order2_point_mass():
    ruin = spa.RuinProbability(spa.gamma(a=2, scale=1.0), intensity=1.0, premium=2.5)
    u = np.array([[1.0], [5.0]])
    x = np.array([0.5, 4.0])
    out = ruin.sensitivity(u, x=x, order=2)
    assert out.shape == (2, 2)
    np.testing.assert_allclose(
        out[:, 1], ruin.sensitivity(u[:, 0], cgf=_point_mass(4.0), order=2), rtol=1e-7
    )
    # close to the first-order derivative, but not equal
    np.testing.assert_allclose(out, ruin.sensitivity(u, x=x), rtol=5e-2)
    assert ruin.sensitivity(0.0, x=3.0, order=2) == pytest.approx(1.0 / 2.5)
    with pytest.raises(ValueError, match="order"):
        ruin.sensitivity(1.0, x=3.0, order=3)
