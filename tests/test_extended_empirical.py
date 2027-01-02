"""Extended empirical saddle point approximation, Fasiolo, Wood, Hartig and Bravington (2018)."""

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps
from scipy.integrate import trapezoid

import spapprox as spa
from spapprox import ExtendedEmpiricalSaddlePointApprox as EES


def _expon(n=500, seed=1):
    return np.random.default_rng(seed).exponential(size=n)


def _two_humps(n=400, seed=5):
    rng = np.random.default_rng(seed)
    return np.where(rng.random(n) < 0.5, -2, 2) + rng.standard_normal(n)


def _skewed2(n=800, seed=3):
    rng = np.random.default_rng(seed)
    a = rng.gamma(2, size=n)
    return np.c_[a, 0.6 * a + rng.exponential(size=n)]


def _skewed2_logpdf(x):
    b = x[:, 1] - 0.6 * x[:, 0]
    return sps.gamma.logpdf(x[:, 0], 2) + sps.expon.logpdf(b)


def test_weight():
    # Eq. (11), the power covers the whole fraction
    x = _expon()
    z = np.array([0.0, 0.5, 2.0, 10.0])
    for gamma in [1e-3, 0.5, 5.0]:
        w = EES(x, gamma=gamma).weight(x.mean() + z * x.std())
        np.testing.assert_allclose(w, ((1 + z**2 + z**4 / 2) / np.exp(z**2)) ** gamma, rtol=1e-10)
        assert w[0] == 1 and np.all(np.diff(w) < 0)


def test_infinite_gamma_is_normal():
    x = _expon()
    approx = EES(x, gamma=np.inf)
    ref = sps.norm(x.mean(), x.std())
    v = x.mean() + x.std() * np.array([-30, -3, -0.001, 0, 0.5, 4, 30])
    np.testing.assert_allclose(approx.logpdf(v), ref.logpdf(v), rtol=1e-8)
    np.testing.assert_allclose(approx.cdf(v), ref.cdf(v), rtol=1e-7)
    np.testing.assert_allclose(approx.cdf(v, tail="upper"), ref.sf(v), rtol=1e-7)
    q = np.array([1e-6, 0.3, 0.5, 0.999])
    np.testing.assert_allclose(approx.ppf(q), ref.ppf(q), rtol=1e-7)
    # Within rounding of the mean, where log g(x) is infinity times almost zero
    near = x.mean() + x.std() * np.array([-1e-5, 1e-9, 1e-3])
    np.testing.assert_allclose(approx.logpdf(near), ref.logpdf(near), rtol=1e-12)
    np.testing.assert_array_equal(approx.weight(near), 0)
    X = _skewed2()
    v = np.array([[0.0, 0.0], [2.0, 3.0], [50.0, -50.0]])
    ref = sps.multivariate_normal(X.mean(axis=0), np.cov(X.T, bias=True))
    np.testing.assert_allclose(EES(X, gamma=np.inf).logpdf(v), ref.logpdf(v), rtol=1e-8)


def test_small_gamma_is_empirical():
    x = _expon()
    ref = spa.UnivariateSaddlePointApprox(spa.univariate_empirical(x))
    v = x.mean() + x.std() * np.array([-0.7, -0.3, 0.004, 0.4, 2.0])
    approx = EES(x, gamma=1e-12)
    np.testing.assert_allclose(
        approx.pdf(v, normalize_pdf=False), ref.pdf(v, normalize_pdf=False), rtol=1e-7
    )
    np.testing.assert_allclose(approx.cdf(v), ref.cdf(v, backend="LR"), rtol=1e-6)
    X = _skewed2()
    ref = spa.MultivariateSaddlePointApprox(spa.multivariate_empirical(X))
    for v in X.mean(axis=0) + np.array([[0.0, 0.0], [0.5, 0.2], [-0.4, 0.3]]):
        np.testing.assert_allclose(
            EES(X, gamma=1e-12).pdf(v, normalize_pdf=False),
            ref.pdf(v, normalize_pdf=False),
            rtol=1e-6,
        )


@pytest.mark.parametrize("sample", [_expon, _two_humps])
@pytest.mark.parametrize("gamma", [1e-4, 5e-4, 0.01, 1.0])
def test_saddle_point_equation(sample, gamma):
    # Also around the edges of the data, where K'' is almost zero for a small gamma
    x = sample()
    approx = EES(x, gamma=gamma)
    v = x.mean() + x.std() * np.linspace(-12, 12, 401)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.all(np.isfinite(approx.logpdf(v)))
    z = (x - x.mean()) / x.std()
    y = (v - x.mean()) / x.std()
    g = approx.weight(v)
    t = approx._saddle(y[:, None])[0][:, 0]
    a = np.outer(t, z)
    w = np.exp(a - a.max(axis=1, keepdims=True))
    dK = g * (w @ z) / w.sum(axis=1) + (1 - g) * t
    np.testing.assert_allclose(dK, y, atol=1e-6)


@pytest.mark.parametrize(
    "sample, gamma", [(_expon, 5e-4), (_expon, 0.05), (_two_humps, 5e-4), (_two_humps, 0.05)]
)
def test_pdf_integrates_to_one(sample, gamma):
    x = sample()
    approx = EES(x, gamma=gamma)
    edges = [x.mean() - 12 * x.std(), x.min(), x.mean(), x.max(), x.mean() + 15 * x.std()]
    val = 0.0
    for a, b in zip(edges[:-1], edges[1:]):  # the density is steep at the edges of the sample
        u = np.linspace(0, 1, 4001)
        xs = a + (b - a) * u**2 * (3 - 2 * u)
        val += trapezoid(approx.pdf(xs), xs)
    np.testing.assert_allclose(val, 1, rtol=1e-4)


def test_pdf_integrates_to_one_2d():
    X = _skewed2()
    approx = EES(X, gamma=0.01)
    s = X.std(axis=0)
    u, v = (np.linspace(m - 7 * s_, m + 10 * s_, 81) for m, s_ in zip(X.mean(axis=0), s))
    grid = np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1).reshape(-1, 2)
    val = np.sum(approx.pdf(grid)) * (u[1] - u[0]) * (v[1] - v[0])
    np.testing.assert_allclose(val, 1, atol=0.06)  # Monte Carlo normalization


def test_equivariance():
    x = _expon()
    v = np.array([-1.0, 0.2, 1.0, 5.0, 20.0])
    a, b = EES(x, gamma=0.01), EES(-100 * x + 7, gamma=0.01)
    np.testing.assert_allclose(b.logpdf(-100 * v + 7), a.logpdf(v) - np.log(100), atol=1e-5)
    np.testing.assert_allclose(b.cdf(-100 * v + 7, tail="upper"), a.cdf(v), rtol=1e-6)
    X = _skewed2()
    A = np.array([[2.0, -1.0], [0.5, 3.0]])
    V = np.array([[1.0, 1.0], [3.0, 4.0], [-5.0, 9.0]])
    np.testing.assert_allclose(
        EES(X @ A.T + 3, gamma=0.01).logpdf(V @ A.T + 3, normalize_pdf=False),
        EES(X, gamma=0.01).logpdf(V, normalize_pdf=False) - np.log(np.linalg.det(A)),
        rtol=1e-7,
    )


@pytest.mark.parametrize("sample", [_expon, _two_humps])
@pytest.mark.parametrize("gamma", [5e-4, 0.01, 1.0])
def test_cdf_ppf(sample, gamma):
    x = sample()
    approx = EES(x, gamma=gamma)
    v = x.mean() + x.std() * np.linspace(-2.5, 4, 14)
    F, S = approx.cdf(v), approx.cdf(v, tail="upper")
    np.testing.assert_allclose(F + S, 1, atol=1e-10)
    # Lugannani-Rice is not the integral of the density, but close to it
    xs = np.linspace(x.mean() - 12 * x.std(), x.mean() + 15 * x.std(), 5001)
    f = approx.pdf(xs)
    cum = np.r_[0, np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(xs))]
    np.testing.assert_allclose(F, np.interp(v, xs, cum), atol=0.06)
    q = np.array([1e-8, 0.001, 0.2, 0.5, 0.95, 0.9999])
    np.testing.assert_allclose(approx.cdf(approx.ppf(q)), q, rtol=1e-6)
    np.testing.assert_allclose(approx.cdf(approx.ppf(q, tail="upper"), tail="upper"), q, rtol=1e-6)


def test_cdf_at_mean():
    x = _expon()
    approx = EES(x, gamma=0.01)
    skew = sps.skew(x)
    m, s = x.mean(), x.std()
    np.testing.assert_allclose(approx.cdf(m), 0.5 + skew / 6 / np.sqrt(2 * np.pi), rtol=1e-12)
    # Smooth through the window that is interpolated
    F = approx.cdf(m + s * np.linspace(-0.02, 0.02, 41))
    assert np.all(np.diff(F) > 0)
    assert np.max(np.abs(np.diff(F, 2))) < 1e-5


def test_cdf_dips_are_small():
    # The cgf changes with x, so for a tiny gamma the cdf can decrease near the edge of the data
    worst = 0.0
    for seed in range(4):
        x = np.random.default_rng(seed).gamma(2, size=300)
        approx = EES(x, gamma=1e-4)
        F = approx.cdf(np.linspace(x.min() - 1, x.max() + 2, 1000))
        assert F.min() >= -1e-12 and F.max() <= 1 + 1e-12
        worst = max(worst, np.max(np.maximum.accumulate(F) - F))
        np.testing.assert_allclose(approx.cdf(approx.ppf([0.01, 0.99])), [0.01, 0.99], rtol=1e-6)
    assert worst < 0.01


def test_ppf_edge_cases():
    approx = EES(_expon(), gamma=0.01)
    assert approx.ppf(0) == -np.inf and approx.ppf(1) == np.inf
    assert approx.ppf(0, tail="upper") == np.inf
    assert np.isnan(approx.ppf(-0.1)) and np.isnan(approx.ppf(1.1))
    assert approx.ppf(np.nan, fillna=3.0) == 3.0


def test_container_types():
    x = pd.Series(_expon(), name="loss")
    approx = EES(x, gamma=0.01)
    v = pd.Series([0.5, np.nan, 2.0], index=list("abc"))
    for f in [approx.pdf, approx.logpdf, approx.cdf, approx.ppf, approx.weight]:
        out = f(v)
        assert isinstance(out, pd.Series) and list(out.index) == list("abc")
        assert np.isnan(out["b"])
        assert isinstance(f(0.5), float)
    assert approx.pdf(v, fillna=0.0)["b"] == 0
    X = pd.DataFrame(_skewed2(), columns=["u", "v"])
    approx = EES(X, gamma=np.inf)
    out = approx.pdf(X.iloc[5:9])
    assert isinstance(out, pd.Series) and list(out.index) == [5, 6, 7, 8]
    assert isinstance(approx.pdf([1.0, 2.0]), float)


def test_validation():
    x = _expon(50)
    for bad in [[1.0], [1.0, np.nan, 2.0], np.ones(20), np.ones((4, 3, 2))]:
        with pytest.raises(ValueError):
            EES(bad, gamma=1)
    with pytest.raises(ValueError):  # collinear columns
        EES(np.c_[x, 2 * x], gamma=1)
    for gamma in [0, -1, np.nan]:
        with pytest.raises(ValueError):
            EES(x, gamma=gamma)
    with pytest.raises(ValueError):
        EES.select_gamma(x, folds=1)
    approx = EES(_skewed2(), gamma=1)
    with pytest.raises(NotImplementedError):
        approx.cdf([1.0, 2.0])
    with pytest.raises(NotImplementedError):
        approx.ppf(0.5)
    with pytest.raises(ValueError):
        approx.pdf([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        EES(x, gamma=1).cdf(1.0, tail="left")


def test_select_gamma():
    gammas = [1e-3, 1e-2, 0.1, 1, np.inf]
    x = _expon(300)
    scores = EES.select_gamma(x, gammas=gammas)
    assert list(scores.index) == gammas and np.all(np.isfinite(scores))
    assert scores.idxmin() < 1  # skewed: far from normal
    pd.testing.assert_series_equal(scores, EES.select_gamma(x, gammas=gammas))  # reproducible
    # The score of the normal is its cross-validated log-likelihood, close to the fitted one
    ref = -sps.norm(x.mean(), x.std()).logpdf(x).mean()
    np.testing.assert_allclose(scores[np.inf], ref, rtol=0.02)
    approx = EES(x)
    assert approx.gamma == approx.gamma_scores.idxmin()


def test_beats_normal_out_of_sample():
    x, new = _expon(500), _expon(4000, seed=2)
    ll = sps.expon.logpdf(new).mean()
    kl = ll - EES(x, gamma=0.005).logpdf(new).mean()
    assert 0 < kl < 0.06
    assert ll - sps.norm(x.mean(), x.std()).logpdf(new).mean() > 0.3
    X, new = _skewed2(), _skewed2(4000, seed=4)
    ll = _skewed2_logpdf(new).mean()
    assert ll - EES(X, gamma=0.005).logpdf(new).mean() < 0.08
    kde = np.log(sps.gaussian_kde(X.T)(new.T))
    assert ll - kde.mean() > 0.15


def test_cdf_with_a_far_outlier_is_a_probability():
    """The sample has a skewness of 14; the cdf reached 18, and was 1.43 at the mean."""
    x = np.append(np.random.default_rng(0).normal(size=200) * 0.01, 5.0)
    approx = EES(x, gamma=0.5)
    points = np.append(np.linspace(-0.1, 0.3, 9), x.mean())
    lower, upper = approx.cdf(points), approx.cdf(points, tail="upper")
    assert np.all((lower >= 0) & (lower <= 1)), lower
    np.testing.assert_allclose(lower + upper, 1, atol=1e-10)
