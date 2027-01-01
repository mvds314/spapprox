"""Regression tests for items 86, 89, 96 and 99 of docs/TODO.md."""

import warnings

import numpy as np
import pytest
import scipy.stats as sps
from scipy.integrate import quad

import spapprox as sp
from spapprox.spa import (
    BivariateSaddlePointApprox,
    EstimatingEquationSaddlePointApprox,
    MultivariateEstimatingEquationSaddlePointApprox,
    UnivariateSaddlePointApprox,
)

# --- Item 96: the lower end of a zero-truncated lattice sum ---


@pytest.mark.parametrize(
    "count, severity, end",
    [
        (lambda: sp.poisson(2), lambda: sp.geometric(0.4), 1.0),
        (lambda: sp.binomial(5, 0.3), lambda: sp.geometric(0.4), 1.0),
        (lambda: sp.negative_binomial(3, 0.4), lambda: 2 * sp.geometric(0.4), 2.0),
    ],
)
def test_truncated_lattice_sum_lower_end(count, severity, end):
    cgf = sp.compound(count(), severity(), given_positive=True)
    approx = UnivariateSaddlePointApprox(cgf)
    assert np.isclose(approx.support()[0], end, rtol=1e-14, atol=0)
    assert np.isnan(approx.pdf(end, delta=end))
    assert approx.pdf(end, delta=end, fillna=0.0) == 0
    assert 0 < approx.pdf(2 * end, delta=end) < 1


def test_truncated_count_derivatives_below_floor():
    cgf = sp.compound(sp.poisson(2), sp.geometric(0.4), given_positive=True)
    t = np.array([-40.0, -100.0, -300.0])
    np.testing.assert_allclose(cgf.dK(t), 1, rtol=1e-14)
    np.testing.assert_allclose(cgf.d2K(t), 0, atol=1e-16)
    # P(S = 1 | N > 0), the limit of exp(K(t) - t)
    exact = 2 * np.exp(-2) * 0.4 / -np.expm1(-2)
    np.testing.assert_allclose(np.exp(cgf.K(t) - t), exact, rtol=1e-7)


# --- Item 86: the order of integration of the Wang backend ---


def _dependent_cgf(swap):
    """Y0 ~ gamma(6), X1 ~ Poisson(Y0), X2 = Y0 + gamma(3), as (X1, X2) or (X2, X1)."""

    def K(t):
        t = np.asarray(t, dtype=float)
        t1, t2 = (t[..., 1], t[..., 0]) if swap else (t[..., 0], t[..., 1])
        s = np.expm1(t1) + t2
        ok = (s < 1) & (t2 < 1)
        s, t2 = np.where(ok, s, 0), np.where(ok, t2, 0)
        return np.where(ok, -6 * np.log1p(-s) - 3 * np.log1p(-t2), np.nan)

    return sp.MultivariateCumulantGeneratingFunction(K=K, dim=2)


def test_wang_uses_the_order_that_exists():
    exact = quad(
        lambda y: sps.gamma.pdf(y, 6) * sps.poisson.cdf(12, y) * sps.gamma.cdf(8 - y, 3), 0, 8
    )[0]
    values = []
    for x, delta, swap in [([12.0, 8.0], [1, 0], False), ([8.0, 12.0], [0, 1], True)]:
        approx = BivariateSaddlePointApprox(_dependent_cgf(swap))
        with pytest.warns(RuntimeWarning, match="one order only"):
            values.append(approx.cdf(x=x, delta=delta, backend="Wang"))
        assert np.isclose(approx.cdf(x=x, delta=delta, backend="KL"), exact, rtol=2e-3)
    # The value itself is poor, which the warning says; it was NaN with the variables swapped
    assert np.isfinite(values).all()
    assert np.isclose(values[0], values[1], rtol=1e-6)


# --- Item 89: a score with jumps ---

SAMPLE = np.array([-1.3, -0.6, -0.1, 0.2, 0.9, 1.4, 2.2])


def _multivariate(psi, **kwargs):
    return MultivariateEstimatingEquationSaddlePointApprox(
        psi, SAMPLE, sp.poisson(1), given=len(SAMPLE), **kwargs
    )


def test_score_with_jumps_warns():
    approx = _multivariate(lambda x, tau: np.sign(x[:, None] - tau))
    with pytest.warns(RuntimeWarning, match="psi has jumps"):
        assert approx.pdf([0.4], normalize_pdf=False) == 0

    scalar = EstimatingEquationSaddlePointApprox.from_resampling(
        lambda x, tau: np.sign(x - tau), SAMPLE, sp.poisson(1), given=len(SAMPLE)
    )
    with pytest.warns(RuntimeWarning, match="psi has jumps"):
        assert scalar.pdf(0.4, normalize_pdf=False) == 0


def test_score_with_one_jumping_component_warns():
    def psi(x, tau):
        return np.stack([x - tau[0], np.sign(x - tau[1])], axis=1)

    with pytest.warns(RuntimeWarning, match="psi has jumps"):
        _multivariate(psi).pdf([0.4, 0.4], normalize_pdf=False)


def test_continuous_score_does_not_warn():
    def huber(x, tau):
        return np.clip(x[:, None] - tau, -1, 1)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _multivariate(huber).pdf([0.4], normalize_pdf=False) > 0
        # A dpsi of the caller is trusted, also if it is zero
        flat = _multivariate(huber, dpsi=lambda x, tau: np.zeros((len(x), 1, 1)))
        assert flat.pdf([0.4], normalize_pdf=False) == 0


def _skipped(u):
    """Moves between its jumps: a mean without the observations further than 1.5 away."""
    return u * (np.abs(u) < 1.5)


@pytest.mark.parametrize("bracket", [None, (-2, 3)])
@pytest.mark.parametrize("score", [_skipped, lambda u: u + 0.3 * np.sign(u)])
def test_score_that_jumps_and_moves_warns(score, bracket):
    approx = _multivariate(
        lambda x, tau: score(x[:, None] - tau), bracket=None if bracket is None else [bracket]
    )
    with pytest.warns(RuntimeWarning, match="psi has jumps in tau"):
        assert approx.pdf([0.4], normalize_pdf=False) > 0
    scalar = EstimatingEquationSaddlePointApprox.from_resampling(
        lambda x, tau: score(x - tau), SAMPLE, sp.poisson(1), given=len(SAMPLE), bracket=bracket
    )
    by_cgf = EstimatingEquationSaddlePointApprox(scalar.cgf, given=len(SAMPLE), bracket=bracket)
    for approx in (scalar, by_cgf):
        for _ in range(2):
            with pytest.warns(RuntimeWarning, match="psi has jumps in tau"):
                assert approx.pdf(0.4, normalize_pdf=False) > 0


@pytest.mark.parametrize(
    "score",
    [
        lambda x, tau: x - tau,
        lambda x, tau: np.clip(x - tau, -0.2, 0.2),
        lambda x, tau: np.tanh(50 * (x - tau)),
        lambda x, tau: (x / tau) ** 2 - 1,
        lambda x, tau: x - np.exp(tau),
        lambda x, tau: (x - tau) * np.maximum(1 - (x - tau) ** 2 / 9, 0) ** 2,
    ],
    ids=["mean", "huber", "steep", "scale", "log", "biweight"],
)
def test_continuous_scores_do_not_warn(score):
    approx = _multivariate(lambda x, tau: score(x[:, None], tau))
    scalar = EstimatingEquationSaddlePointApprox.from_resampling(
        score, SAMPLE, sp.poisson(1), given=len(SAMPLE)
    )
    by_cgf = EstimatingEquationSaddlePointApprox(scalar.cgf, given=len(SAMPLE))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="psi has jumps in tau")
        approx.pdf([0.9], normalize_pdf=False)
        scalar.pdf(np.array([0.8, 1.0]), normalize_pdf=False)
        by_cgf.pdf(0.9, normalize_pdf=False)


# --- Item 99: statistics with a kink in the weights ---


def _trimmed_mean(x, w, alpha=0.1):
    order = np.argsort(x)
    c = np.clip(np.concatenate([[0], np.cumsum(w[order])]), alpha, 1 - alpha)
    return np.diff(c) @ x[order] / (1 - 2 * alpha)


def _studentized(x, w):
    return (w @ x) / np.sqrt(w @ (x - w @ x) ** 2)


@pytest.mark.parametrize("step", [0.01, 0.05, 0.25])
def test_von_mises_cumulants_kink_warns(step):
    x = np.random.default_rng(0).exponential(size=10)
    with pytest.warns(RuntimeWarning, match="not smooth"):
        sp.von_mises_cumulants(_trimmed_mean, x, step=step)


@pytest.mark.parametrize("step", [0.001, 0.01, 0.05, 0.25])
@pytest.mark.parametrize(
    "statistic", [lambda x, w: w @ x, lambda x, w: w @ (x - w @ x) ** 2, _studentized]
)
def test_von_mises_cumulants_smooth_does_not_warn(statistic, step):
    for seed in range(3):
        x = np.random.default_rng(seed).exponential(size=12)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sp.von_mises_cumulants(statistic, x, step=step)


@pytest.mark.parametrize("n", [11, 15, 35])
@pytest.mark.parametrize("trim", [0.1, 0.25])
def test_kink_away_from_the_equal_weights_warns(n, trim):
    def trimmed_mean(x, w):
        order = np.argsort(x)
        x, w = x[order], w[order]
        W = np.cumsum(w)
        part = np.minimum(W, 1 - trim) - np.maximum(W - w, trim)
        return np.clip(part, 0, None) @ x / (1 - 2 * trim)

    x = np.random.default_rng(0).exponential(size=n)
    with pytest.warns(RuntimeWarning, match="has a kink within the range"):
        sp.von_mises_cumulants(trimmed_mean, x)


def _variance(x, w):
    return w @ (x - w @ x) ** 2


@pytest.mark.parametrize(
    "statistic",
    [
        lambda x, w: w @ x,
        lambda x, w: np.log(_variance(x, w)),
        lambda x, w: w @ (x - w @ x) ** 3 / _variance(x, w) ** 1.5,
        lambda x, w: np.sqrt(_variance(x, w)) / (w @ x),
    ],
    ids=["mean", "log variance", "skewness", "coefficient of variation"],
)
@pytest.mark.parametrize("n", [6, 15, 35])
def test_smooth_statistics_do_not_warn(statistic, n):
    x = np.append(np.random.default_rng(1).exponential(size=n - 1), 12.0)  # with an outlier
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp.von_mises_cumulants(statistic, x)
