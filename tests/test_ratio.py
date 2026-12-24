"""Tests of RatioSaddlePointApprox, see docs/ratio_plan.md."""

import itertools
from math import factorial

import numpy as np
import pandas as pd
import pytest
import scipy.integrate as si
import scipy.stats as sps

from spapprox import (
    Domain,
    EstimatingEquationSaddlePointApprox,
    MultivariateCumulantGeneratingFunction,
    RatioSaddlePointApprox,
    multivariate_empirical,
    multivariate_norm,
    multivariate_sample_mean,
)
from spapprox.cgf_base import has_numdifftools

if has_numdifftools:
    from spapprox.cgf_base import nd

MU = np.array([1.0, 0.5])
COV = np.array([[1.0, 0.3], [0.3, 0.8]])  # P(Y < 0) = 29%

# Cushny and Peebles (1905), Broda and Kan (2016) Table 1: x is drug B, y is drug A
SLEEP_Y = np.array([1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4])
SLEEP_X = np.array([0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0])


def gaussian_ratio(mu=MU, cov=COV):
    return RatioSaddlePointApprox(multivariate_norm(loc=mu, scale=np.linalg.cholesky(cov)))


def exact_gaussian_pdf(r, mu=MU, cov=COV):
    mvn = sps.multivariate_normal(mu, cov)
    return si.quad(lambda y: abs(y) * mvn.pdf([r * y, y]), -np.inf, np.inf)[0]


def exact_gaussian_cdf(r, mu=MU, cov=COV):
    """P(X / Y < r) = P(W < 0) + P(Y < 0) - 2 P(W < 0, Y < 0) with W = X - rY."""
    T = np.array([[1.0, -r], [0.0, 1.0]])
    m, S = T @ mu, T @ cov @ T.T
    joint = sps.multivariate_normal(m, S).cdf([0.0, 0.0])
    return sps.norm.cdf(0, m[0], np.sqrt(S[0, 0])) + sps.norm.cdf(0, m[1], np.sqrt(S[1, 1])) - 2 * joint


def bootstrap_mean_cgf(x, y):
    return multivariate_sample_mean(multivariate_empirical(np.column_stack([x, y])), len(x))


def exact_bootstrap_ratio_cdf(x, y, r):
    """The bootstrap cdf of mean(x*) / mean(y*), by enumerating all resamples."""
    n = len(x)
    counts = np.array(
        [
            np.bincount(c, minlength=n)
            for c in itertools.combinations_with_replacement(range(n), n)
        ]
    )
    probs = np.array(
        [factorial(n) / np.prod([factorial(int(k)) for k in row]) / n**n for row in counts]
    )
    R = (counts @ x) / (counts @ y)
    return np.array([probs[R < rr].sum() for rr in r])


def bebu_cgf(bi, bj, si_, sj, rho, nu):
    r"""
    Bebu et al. (2009) as in Broda and Kan (2016), Section 5.1: the generalized confidence
    interval for :math:`\beta_i/\beta_j` uses the quantiles of :math:`R=\tilde X/\tilde Y+q`.
    Returns the cgf of :math:`(\tilde X,\tilde Y)`,
    :math:`K(s,t)=-\nu/2\log[1-\{b^2s^2+d^2t^2+2(as+ct)\}/\nu]`, and :math:`q`.
    """
    q = rho * si_ / sj
    a, b, c, d = bi - q * bj, -si_ * np.sqrt(1 - rho**2), bj, -sj
    Q = np.diag([2 * b**2, 2 * d**2]) / nu

    def parts(t):
        t = np.asanyarray(t, float)
        s, tt = t[..., 0], t[..., 1]
        u = 1 - (b**2 * s**2 + d**2 * tt**2 + 2 * (a * s + c * tt)) / nu
        g = np.stack([2 * (b**2 * s + a), 2 * (d**2 * tt + c)], -1) / nu
        return np.where(u > 0, u, np.nan), g

    def d2K(t):
        u, g = parts(t)
        u = u[..., None, None]
        return nu / 2 * (Q / u + g[..., :, None] * g[..., None, :] / u**2)

    def d3K(t):
        u, g = parts(t)
        u = u[..., None, None, None]
        Qg = np.einsum("ij,...k->...ijk", Q, g)
        sym = Qg + np.einsum("...ijk->...ikj", Qg) + np.einsum("...ijk->...kij", Qg)
        return nu / 2 * (sym / u**2 + 2 * np.einsum("...i,...j,...k->...ijk", g, g, g) / u**3)

    # The domain u > 0 is an ellipse: declare its bounding box, K is NaN beyond the ellipse
    centre = np.array([-a / b**2, -c / d**2])
    half = np.sqrt(nu + a**2 / b**2 + c**2 / d**2) / np.abs([b, d])
    cgf = MultivariateCumulantGeneratingFunction(
        K=lambda t: -nu / 2 * np.log(parts(t)[0]),
        dK=lambda t: nu / 2 * parts(t)[1] / parts(t)[0][..., None],
        d2K=d2K,
        d3K=d3K,
        dim=2,
        domain=Domain(g=centre - half, l=centre + half, dim=2),
    )
    return cgf, q


@pytest.mark.parametrize("r", [-2.0, 0.3, 1.0, 2.0, 5.0])
def test_gaussian_exact(r):
    R = gaussian_ratio()
    assert R.pdf(r) == pytest.approx(exact_gaussian_pdf(r), rel=1e-8)
    assert R.cdf(r) == pytest.approx(exact_gaussian_cdf(r), abs=1e-8)


def test_gaussian_removable_singularity():
    R = gaussian_ratio()
    sh, th = R._outer
    r0 = -th / sh
    for r in [r0, r0 + 1e-7, r0 - 1e-4, r0 + 1e-2]:
        assert R.pdf(r) == pytest.approx(exact_gaussian_pdf(r), rel=1e-7)
        assert R.cdf(r) == pytest.approx(exact_gaussian_cdf(r), abs=1e-8)


def test_gaussian_zero_means():
    mu = np.zeros(2)
    R = gaussian_ratio(mu=mu)
    for r in [-1.0, 0.4, 3.0]:
        assert R.pdf(r) == pytest.approx(exact_gaussian_pdf(r, mu=mu), rel=1e-8)
        assert R.cdf(r) == pytest.approx(exact_gaussian_cdf(r, mu=mu), abs=1e-8)


@pytest.mark.parametrize("backend", ["Kolassa", "KL", "Wang"])
@pytest.mark.parametrize("univariate_backend", ["LR", "BN"])
def test_backends(backend, univariate_backend):
    R = gaussian_ratio()
    got = R.cdf([0.3, 2.0], backend=backend, univariate_backend=univariate_backend)
    assert got == pytest.approx([exact_gaussian_cdf(0.3), exact_gaussian_cdf(2.0)], abs=1e-6)


def test_gaussian_ppf_and_normalization():
    R = gaussian_ratio()
    q = np.array([0.05, 0.5, 0.95])
    r = R.ppf(q)
    assert R.cdf(r) == pytest.approx(q, abs=1e-9)
    # The exact cdf needs the bivariate normal cdf far in the tails, accurate to about 1e-8
    assert [exact_gaussian_cdf(rr) for rr in r] == pytest.approx(q, abs=1e-6)
    assert R._pdf_normalization == pytest.approx(1.0, abs=1e-6)
    assert R.pdf(0.3, normalize_pdf=True) == pytest.approx(R.pdf(0.3), rel=1e-6)


def sleep_exact_cdf(r):
    """P(R < r) and P(R <= r) for the bootstrap of the sleep data, by enumeration in tenths."""
    n = len(SLEEP_X)
    counts = np.array(
        [
            np.bincount(c, minlength=n)
            for c in itertools.combinations_with_replacement(range(n), n)
        ]
    )
    probs = np.array(
        [factorial(n) / np.prod([factorial(int(k)) for k in row]) / n**n for row in counts]
    )
    sx = counts @ np.round(10 * SLEEP_X).astype(int)
    sy = counts @ np.round(10 * SLEEP_Y).astype(int)
    lt, le = [], []
    for rr in r:
        lhs, rhs = 10 * sx * np.sign(sy), int(round(10 * rr)) * sy * np.sign(sy)
        lt.append(probs[lhs < rhs].sum())
        le.append(probs[lhs <= rhs].sum())
    return np.array(lt), np.array(le)


@pytest.mark.slow
def test_sleep_data_table2():
    """
    Broda and Kan (2016) Table 2. The bootstrap distribution has atoms (P(R = 0) = 0.3%), so
    the continuous approximation should lie between P(R < r) and P(R <= r).
    """
    cgf = bootstrap_mean_cgf(SLEEP_X, SLEEP_Y)
    with pytest.raises(ValueError, match="definite pair"):
        RatioSaddlePointApprox(cgf).cdf(0.0)
    # x_i <= y_i for all i: X - Y < 0 almost surely, a definite pair with beta = 1, delta = 1
    R = RatioSaddlePointApprox(cgf, definite_pair=(1.0, 1))
    r = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]
    F = np.asarray(R.cdf(r))
    lt, le = sleep_exact_cdf(r)
    assert np.all(F > lt - 2e-4) and np.all(F < le + 2e-4)
    # The paper's exact column, in percent
    exact = np.array([0.28, 0.73, 2.22, 7.87, 26.89, 68.40, 98.24]) / 100
    assert F == pytest.approx(exact, abs=1.5e-3)


def test_sleep_data_interval_and_support():
    R = RatioSaddlePointApprox(bootstrap_mean_cgf(SLEEP_X, SLEEP_Y), definite_pair=(1.0, 1))
    assert R.ppf([0.025, 0.975], bracket=(-0.5, 0.7)) == pytest.approx(
        [-0.1812, 0.5866], abs=2e-3
    )
    # Outside the support: every x_i - 0.8 y_i is negative
    assert R.pdf(0.8) == 0.0
    assert R.cdf(0.8) == pytest.approx(1.0, abs=1e-6)


def test_bootstrap_not_definite_vs_enumeration():
    x = np.array([0.8, -0.6, 1.9, 0.2, -1.1, 2.4])
    y = np.array([1.31, 0.43, -0.71, 2.23, -0.97, 1.61])  # no resample has mean(y*) = 0
    R = RatioSaddlePointApprox(bootstrap_mean_cgf(x, y))
    r = [-3.0, -1.0, -0.3, 0.0, 0.3, 0.6, 1.0, 2.0, 5.0]
    assert np.asarray(R.cdf(r)) == pytest.approx(exact_bootstrap_ratio_cdf(x, y, r), abs=0.02)


def test_positive_denominator_equals_estimating_equation():
    rng = np.random.default_rng(0)
    x, y = rng.normal(1, 1, 15), rng.gamma(3, 1, 15)
    cgf = bootstrap_mean_cgf(x, y)
    R = RatioSaddlePointApprox(cgf, definite_pair=(np.inf, 1))
    E = EstimatingEquationSaddlePointApprox(lambda r: cgf.ldot(np.array([1.0, -r])))
    r = np.array([-0.2, 0.1, 0.3, 0.6])
    assert np.asarray(R.cdf(r)) == pytest.approx(np.asarray(E.cdf(r)), abs=1e-12)
    assert np.asarray(R.pdf(r)) == pytest.approx(
        np.asarray(E.pdf(r, normalize_pdf=False)), rel=1e-6
    )


@pytest.mark.skipif(not has_numdifftools, reason="No numdifftools")
def test_bebu_cgf_derivatives():
    cgf, _ = bebu_cgf(-34.84, 21.86, 11.40, 5.93, -0.93, 30)
    t = np.array([0.05, -0.1])
    assert cgf.dK(t) == pytest.approx(nd.Gradient(cgf.K)(t), rel=1e-8)
    assert cgf.d2K(t) == pytest.approx(nd.Hessian(cgf.K)(t), rel=1e-6)
    assert cgf.d3K(t) == pytest.approx(nd.Jacobian(cgf.d2K)(t).reshape(2, 2, 2), rel=1e-6)


def test_bebu_generalized_confidence_intervals():
    """Broda and Kan (2016) Section 5.1. Reference: Monte Carlo with 2e7 draws."""
    # Estrogen parallel line assay, gamma = exp(beta_3 / beta_2), n = 33, p = 3
    cgf, q = bebu_cgf(-34.84, 21.86, 11.40, 5.93, -0.93, nu=30)
    R = RatioSaddlePointApprox(cgf)
    # The outer saddle point is explicit
    a = -34.84 - q * 21.86
    b2 = 11.40**2 * (1 - 0.93**2)
    assert R._outer == pytest.approx([-a / b2, -21.86 / 5.93**2], rel=1e-8)
    assert R._prob_Y_negative("LR") == pytest.approx(0.000449, rel=0.01)
    assert np.exp(np.asarray(R.ppf([0.025, 0.975])) + q) == pytest.approx(
        [0.1348, 0.3622], abs=5e-4
    )
    # Cox (1985): 7 + 7 observations and two dummies, so nu = 12; P(Y < 0) = 2.63%
    cgf, q = bebu_cgf(10.91, 3.94, 1.83, 1.83, 0.0, nu=12)
    R = RatioSaddlePointApprox(cgf)
    r = [-3.31, -2.24, 0.0, 2.77, 10.0, 15.68]
    mc = [0.02495, 0.02581, 0.02627, 0.52636, 0.95245, 0.97502]
    assert np.asarray(R.cdf(r)) == pytest.approx(mc, abs=5e-4)


def test_arguments_and_types():
    with pytest.raises(TypeError):
        RatioSaddlePointApprox(multivariate_norm(loc=[0, 0, 0]))
    with pytest.raises(ValueError):
        RatioSaddlePointApprox(multivariate_norm(loc=[0, 0]), definite_pair=(1.0, 0.5))
    R = gaussian_ratio()
    assert isinstance(R.pdf(0.3), float) and isinstance(R.cdf(0.3), float)
    assert R.cdf(np.inf) == 1.0 and R.cdf(-np.inf) == 0.0 and R.pdf(np.inf) == 0.0
    s = pd.Series([0.3, 1.0], index=["a", "b"], name="r")
    out = R.cdf(s)
    assert isinstance(out, pd.Series) and list(out.index) == ["a", "b"]
    assert R.pdf(np.array([[0.3, 1.0]])).shape == (1, 2)
    with pytest.raises(ValueError):
        R.ppf(1.5)
    R.clear_cache()
    assert not hasattr(R, "_outer_cache")


@pytest.mark.parametrize(
    "x, y, expected",
    [
        ([1.0, -2.0, 3.0], [1.0, 2.0, 3.0], (np.inf, 1)),  # positive denominators
        ([1.0, -2.0, 3.0], [-1.0, -2.0, -3.0], (np.inf, 0)),  # negative denominators
        ([0.8, -0.6, 1.9, 0.2, -1.1, 2.4], [1.31, 0.43, -0.71, 2.23, -0.97, 1.61], None),
        ([0.0, 0.0], [0.0, 0.0], None),  # only the origin
    ],
)
def test_definite_pair_of_sample_cases(x, y, expected):
    assert RatioSaddlePointApprox.definite_pair_of_sample(x, y) == expected


def test_definite_pair_of_sample_half_plane():
    """The detected beta puts every x_i - beta y_i on the side delta says."""
    rng = np.random.default_rng(1)
    for _ in range(50):
        angle = rng.uniform(0, 2 * np.pi)
        # Points in the open half-plane with inward normal (cos angle, sin angle)
        pts = rng.normal(size=(20, 2))
        n = np.array([np.cos(angle), np.sin(angle)])
        pts[pts @ n <= 0] *= -1
        beta, delta = RatioSaddlePointApprox.definite_pair_of_sample(pts[:, 0], pts[:, 1])
        w = pts[:, 0] - beta * pts[:, 1] if np.isfinite(beta) else pts[:, 1]
        assert np.all(w < 0) if delta == 1 else np.all(w > 0)
    # Points in all four quadrants around the origin: not definite
    pts = rng.normal(size=(50, 2))
    assert RatioSaddlePointApprox.definite_pair_of_sample(pts[:, 0], pts[:, 1]) is None


def test_from_sample_detects_sleep_data():
    R = RatioSaddlePointApprox.from_sample(SLEEP_X, SLEEP_Y)
    beta, delta = R.definite_pair
    assert delta == 1 and np.all(SLEEP_X - beta * SLEEP_Y < 0)
    # Lemma 1 holds for any valid beta: the cdf agrees with the one for beta = 1
    hand = RatioSaddlePointApprox(bootstrap_mean_cgf(SLEEP_X, SLEEP_Y), definite_pair=(1.0, 1))
    r = [-0.6, -0.2, 0.0, 0.2, 0.6]
    assert np.asarray(R.cdf(r)) == pytest.approx(np.asarray(hand.cdf(r)), abs=1e-12)
    # A definite pair given by hand is kept
    assert RatioSaddlePointApprox.from_sample(
        SLEEP_X, SLEEP_Y, definite_pair=(1.0, 1)
    ).definite_pair == (1.0, 1)


def test_from_sample_not_definite():
    x = np.array([0.8, -0.6, 1.9, 0.2, -1.1, 2.4])
    y = np.array([1.31, 0.43, -0.71, 2.23, -0.97, 1.61])
    R = RatioSaddlePointApprox.from_sample(x, y)
    assert R.definite_pair is None
    assert np.asarray(R.cdf([-1.0, 0.3])) == pytest.approx(
        np.asarray(RatioSaddlePointApprox(bootstrap_mean_cgf(x, y)).cdf([-1.0, 0.3])), abs=1e-12
    )


@pytest.mark.parametrize("mu, sd", [([1000.0, 1.0], [1.0, 1e-6]), ([5.0, 1.0], [1e-4, 1e-6])])
def test_normalization_narrow_peak_away_from_zero(mu, sd):
    """The normalizing integral over the real line missed the peak and was 0."""
    R = gaussian_ratio(np.array(mu), np.diag(np.square(sd)))
    assert R._pdf_normalization == pytest.approx(1.0, abs=1e-6)
