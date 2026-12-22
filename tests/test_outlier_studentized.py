"""Studentized bootstrap with outliers split off, ``outlier=`` of the studentized classes
(docs/outlier_studentized_plan.md), against Monte Carlo bootstraps."""

import numpy as np
import pytest
import scipy.stats as sps

from spapprox import StudentizedHuberSaddlePointApprox, StudentizedMeanSaddlePointApprox
from test_studentized_huber import COPPER, EMT6, _monte_carlo

# Daniels and Young (1991), the sample of Kuonen (2001), section 5.2: one outlier, 2.0723
DY = np.array(
    [-0.4621, -0.4608, -0.4492, -0.3830, -0.3109, -0.2282, -0.0896, 0.0927, 0.2183, 2.0723]
)


def _studentized_mean(x, B=200_000, seed=0):
    X = x[np.random.default_rng(seed).integers(0, len(x), (B, len(x)))]
    s = X.std(axis=1)
    return (X.mean(axis=1) - x.mean())[s > 0] / s[s > 0]


def _max_cdf_error(h, Z):
    z = np.quantile(Z, np.linspace(0.01, 0.99, 25))
    F = np.searchsorted(np.sort(Z), z, side="right") / len(Z)
    return np.max(np.abs(h.cdf(z) - F))


def test_mean_against_monte_carlo():
    Z = _studentized_mean(EMT6)
    h = StudentizedMeanSaddlePointApprox(EMT6, outlier=19)
    assert _max_cdf_error(h, Z) < 0.005
    # The one approximation for all counts of the outlier misses by more than ten times that
    assert _max_cdf_error(StudentizedMeanSaddlePointApprox(EMT6), Z) > 0.05
    q = h.ppf([0.025, 0.975])
    np.testing.assert_allclose(q, np.quantile(Z, [0.025, 0.975]), atol=0.02)
    np.testing.assert_allclose(h.cdf(q), [0.025, 0.975], atol=1e-8)
    assert h.interval(0.95) == pytest.approx((h.xbar - h.s * q[1], h.xbar - h.s * q[0]))
    t = np.linspace(q[0], q[1], 2001)
    assert np.trapezoid(h.pdf(t), t) == pytest.approx(0.95, abs=1e-3)
    assert isinstance(h.pdf(0.1), float) and isinstance(h.cdf(0.1), float)


@pytest.mark.parametrize("r", [3, 6])
def test_component_follows_the_ridge(r):
    """Given the count of the outlier, z and the variance are almost perfectly correlated: a
    marginal grid that keeps the variance while z moves loses half of the density."""
    x = np.sort(COPPER)
    h = StudentizedMeanSaddlePointApprox(x, outlier=23)
    component = h._outlier_component(np.array([r]))
    rest = x[:23][np.random.default_rng(0).integers(0, 23, (100_000, 24 - r))]
    X = np.hstack([rest, np.full((len(rest), r), x[23])])
    Z = (X.mean(axis=1) - x.mean()) / X.std(axis=1)
    q = np.linspace(0.01, 0.99, 25)
    cdf = component.marginal_cdf(0, np.quantile(Z, q), backend="integrate")
    np.testing.assert_allclose(cdf, q, atol=0.01)


@pytest.mark.parametrize(
    "approx",
    [
        lambda: StudentizedMeanSaddlePointApprox(EMT6, outlier=[0, 19]),
        lambda: StudentizedHuberSaddlePointApprox(EMT6, scale="mad", outlier=[0, 19]),
        lambda: StudentizedHuberSaddlePointApprox(EMT6, k=2.5, outlier=[0, 19]),
    ],
    ids=["mean", "huber-mad", "huber-proposal2"],
)
def test_component_estimate_and_jacobian(approx):
    """The observed estimate of a component solves its estimating equation, and its ``dpsi``
    is the derivative of its ``psi``."""
    h = approx()
    component = h._outlier_component(np.array([1, 2]))
    tau = component.tau_hat
    assert component.given == 17
    np.testing.assert_allclose(component._psi(tau).mean(axis=0), 0, atol=1e-7 * h.n)
    tau = tau + 0.01
    num = np.empty((18, 2, 2))
    for j in range(2):
        e = 1e-6 * np.eye(2)[j]
        num[:, :, j] = (component._psi(tau + e) - component._psi(tau - e)) / 2e-6
    np.testing.assert_allclose(component._dpsi(tau), num, atol=1e-5)


def test_equal_outliers_are_counted_together():
    x = np.append(EMT6, 22.2)
    h = StudentizedMeanSaddlePointApprox(x, outlier=[19, 20], tail_tol=0)
    assert h._counts_pmf == pytest.approx(sps.binom.pmf(np.arange(21), 21, 2 / 21))


def _slow(*args, **kwargs):
    return pytest.param(*args, marks=pytest.mark.slow, **kwargs)


@pytest.mark.parametrize(
    "x, k, scale, count, tol",
    [
        pytest.param(EMT6, 2.5, "proposal2", "fixed", 0.005, id="emt6-fixed"),
        _slow(EMT6, 2.5, "proposal2", "random", 0.008, id="emt6-random"),
        _slow(DY, 1.345, "proposal2", "random", 0.03, id="dy-random"),
    ],
)
def test_huber_against_monte_carlo(x, k, scale, count, tol):
    j = len(x) - 1
    plain = StudentizedHuberSaddlePointApprox(x, k=k, scale=scale, count=count)
    h = StudentizedHuberSaddlePointApprox(x, k=k, scale=scale, count=count, outlier=j)
    if count == "random":
        Z, _ = _monte_carlo(plain, full=True)
        assert _max_cdf_error(plain, Z) > 0.03
        assert sum(h.count_probabilities.values()) == pytest.approx(1)
    else:
        Z = _monte_carlo(plain)
    assert _max_cdf_error(h, Z) < tol


@pytest.mark.slow
def test_random_count_parts_that_start_at_an_edge():
    """Without outliers: parts whose sweep fails restart from a table, else they were lost."""
    h = StudentizedHuberSaddlePointApprox(DY, scale="mad")
    Z, _ = _monte_carlo(h, full=True)
    assert _max_cdf_error(h, Z) < 0.03


def test_warns_about_lost_counts():
    """Counts that leave too few other draws have no density: 0.2% of the resamples here."""
    h = StudentizedMeanSaddlePointApprox(DY, outlier=9)
    with pytest.warns(UserWarning, match="left out"):
        assert _max_cdf_error(h, _studentized_mean(DY)) < 0.02
    assert sum(w for _, w in h._parts) == pytest.approx(1)


def test_count_without_convergence_is_left_out(monkeypatch):
    """A count for which Huber's iterations do not converge is left out, with a warning."""
    h = StudentizedHuberSaddlePointApprox(
        EMT6, scale="mad", count="fixed", outlier=19, tail_tol=0.1
    )
    estimate = h._weighted_estimate

    def fail_at_two(x, w):
        if w[-1] == 2:
            raise RuntimeError("did not converge")
        return estimate(x, w)

    monkeypatch.setattr(h, "_weighted_estimate", fail_at_two)
    with pytest.warns(UserWarning, match="left out"):
        parts = h._parts
    assert len(parts) == len(h._counts) - 1
    assert sum(w for _, w in parts) == pytest.approx(1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"outlier": 20},
        {"outlier": 1.5},
        {"outlier": []},
        {"outlier": [3, 3]},
        {"outlier": list(range(18))},
        {"outlier": 19, "tail_tol": 1},
        {"outlier": 19, "tail_tol": -1},
    ],
)
def test_invalid_input(kwargs):
    for cls in (StudentizedMeanSaddlePointApprox, StudentizedHuberSaddlePointApprox):
        with pytest.raises(ValueError):
            cls(EMT6, **kwargs)


def test_only_integrate():
    h = StudentizedMeanSaddlePointApprox(DY, outlier=9, tail_tol=0.3)
    for f in (h.pdf, h.cdf, h.ppf):
        with pytest.raises(ValueError, match="integrate"):
            f(0.1, backend="laplace")
    with pytest.raises(ValueError, match="q must lie"):
        h.ppf(1.1)
