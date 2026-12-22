"""Studentized bootstrap of Huber M-estimates of location (docs/studentized_bootstrap_plan.md,
step 5), against Monte Carlo bootstraps of the statistic with the count fixed, and with the
count random (docs/huber_random_count_plan.md), the default."""

import numpy as np
import pytest
import scipy.stats as sps

from spapprox import StudentizedHuberSaddlePointApprox

K = 1.345
# Kuonen (2001), Tables 6.2, 6.4 and 6.6
EMT6 = np.array(
    [7.7, 7.8, 8.2, 8.4, 8.5, 8.7, 8.8, 8.9, 9.0, 9.1]
    + [9.1, 9.5, 9.8, 10.3, 10.4, 10.4, 10.4, 10.5, 10.9, 22.2]
)
MICHELSON = np.array(
    [573, 578, 599, 611, 682, 696, 711, 723, 748, 748, 772, 774]
    + [778, 781, 796, 796, 797, 809, 816, 820, 851, 883, 1051.0]
)
COPPER = np.array(
    [2.20, 2.20, 2.40, 2.40, 2.50, 2.70, 2.80, 2.90, 3.03, 3.03, 3.10, 3.37]
    + [3.40, 3.40, 3.40, 3.50, 3.60, 3.70, 3.70, 3.70, 3.70, 3.77, 5.28, 28.95]
)


def _huber(X, k, sigma=None, gamma=None, iters=None):
    """Huber's location (fixed sigma) or proposal 2 (gamma) for each row of X. Proposal 2
    converges slower: after 300 iterations to 1e-7 standard deviations in these data."""
    iters = (60 if sigma is not None else 300) if iters is None else iters
    th = np.median(X, axis=1)
    if sigma is None:
        sg = np.median(np.abs(X - th[:, None]), axis=1) / sps.norm.ppf(0.75)
        sg = np.where(sg > 0, sg, X.std(axis=1) + 1e-12)
    else:
        sg = np.full(len(X), float(sigma))
    for _ in range(iters):
        if sigma is None:
            e = (X - th[:, None]) / sg[:, None]
            sg = sg * np.sqrt((np.clip(e, -k, k) ** 2).mean(axis=1) / gamma)
        e = (X - th[:, None]) / sg[:, None]
        count = (np.abs(e) < k).sum(axis=1)
        th = th + sg * np.clip(e, -k, k).sum(axis=1) / np.maximum(count, 1)
    return th, sg


def _monte_carlo(h, B=100_000, seed=0, full=False):
    """The bootstrap statistic: with the count fixed at nc, which the approximation targets with
    count="fixed", or with the count of the resample (``full``). With ``full``, also returns the
    counts."""
    rng = np.random.default_rng(seed)
    X = h.x[rng.integers(0, h.n, (B, h.n))]
    if h.proposal2:
        th, sg = _huber(X, h.k, gamma=h.gamma)
    else:
        th, sg = _huber(X, h.k, sigma=h.sigma)
    e = (X - th[:, None]) / sg[:, None]
    A = h.gamma if h.proposal2 else (np.clip(e, -h.k, h.k) ** 2).mean(axis=1)
    c = (np.abs(e) < h.k).mean(axis=1) if full else h.c
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = (th - h.theta) / sg * c * np.sqrt(h.n) / np.sqrt(A)
    keep = np.isfinite(Z)
    return (Z[keep], np.rint(c * h.n)[keep].astype(int)) if full else Z[keep]


def _max_cdf_error(h, backend=None):
    Z = _monte_carlo(h)
    z = np.quantile(Z, np.linspace(0.01, 0.99, 15))
    return np.max(np.abs(h.cdf(z, backend=backend) - [(Z <= v).mean() for v in z]))


def test_gamma():
    # Kuonen (2001), Section 6.4.3: gamma = 0.71 for k = 1.345
    h = StudentizedHuberSaddlePointApprox(EMT6, count="fixed")
    assert h.gamma == pytest.approx(0.7101, abs=1e-4)


def test_proposal2_estimates():
    h = StudentizedHuberSaddlePointApprox(COPPER, count="fixed")
    e = (COPPER - h.theta) / h.sigma
    assert np.sum(np.clip(e, -K, K)) == pytest.approx(0, abs=1e-9)
    assert np.mean(np.clip(e, -K, K) ** 2) == pytest.approx(h.gamma, rel=1e-9)


@pytest.mark.parametrize("scale", [1.0, "mad"])
def test_fixed_scale_estimates(scale):
    h = StudentizedHuberSaddlePointApprox(EMT6, scale=scale, count="fixed")
    if scale == "mad":
        mad = np.median(np.abs(EMT6 - np.median(EMT6))) / sps.norm.ppf(0.75)
        assert h.sigma == pytest.approx(mad)
    assert np.sum(np.clip((EMT6 - h.theta) / h.sigma, -K, K)) == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("scale", [1.0, "mad", "proposal2"])
def test_standard_error(scale):
    # The delta method standard error, Kuonen (2001), (6.4.1)
    h = StudentizedHuberSaddlePointApprox(COPPER, scale=scale, count="fixed")
    e = (COPPER - h.theta) / h.sigma
    se = h.sigma * np.sqrt(np.sum(np.clip(e, -K, K) ** 2)) / np.sum(np.abs(e) < K)
    assert h.se == pytest.approx(se, rel=1e-9)


@pytest.mark.parametrize("scale", [1.0, "proposal2"])
def test_dpsi(scale):
    h = StudentizedHuberSaddlePointApprox(EMT6, scale=scale, count="fixed")
    tau = h.approx.tau_hat + np.array([0.3, 0.01])
    num = np.empty((h.n, 2, 2))
    for j in range(2):
        e = np.zeros(2)
        e[j] = 1e-6
        num[:, :, j] = (h._psi(EMT6, tau + e) - h._psi(EMT6, tau - e)) / 2e-6
    np.testing.assert_allclose(h._dpsi(EMT6, tau), num, atol=1e-7)


def test_observed_estimate_is_mode():
    h = StudentizedHuberSaddlePointApprox(EMT6, scale="mad", count="fixed")
    np.testing.assert_allclose(h.approx.tau_hat, [0.0, h.A], atol=1e-10)


@pytest.mark.parametrize("x", [EMT6, COPPER], ids=["emt6", "copper"])
def test_temme_fixed_scale_against_monte_carlo(x):
    h = StudentizedHuberSaddlePointApprox(x, scale="mad", count="fixed")
    assert _max_cdf_error(h, backend="temme") < 0.005


@pytest.mark.parametrize("scale", ["mad", "proposal2"])
def test_equivariance(scale):
    # Both scales are location and scale equivariant, so Z* does not change
    h = StudentizedHuberSaddlePointApprox(EMT6, scale=scale, count="fixed")
    g = StudentizedHuberSaddlePointApprox(10 * EMT6 - 3, scale=scale, count="fixed")
    assert g.theta == pytest.approx(10 * h.theta - 3)
    assert g.se == pytest.approx(10 * h.se)
    z = np.array([-1.5, 0.7])
    np.testing.assert_allclose(g.cdf(z, backend="temme"), h.cdf(z, backend="temme"), rtol=1e-5)


def test_interval():
    h = StudentizedHuberSaddlePointApprox(EMT6, scale="mad", count="fixed")
    lo, hi = h.interval(0.9, backend="temme")
    z = h.ppf([0.05, 0.95], backend="temme")
    assert lo == pytest.approx(h.theta - h.se * z[1])
    assert hi == pytest.approx(h.theta - h.se * z[0])


def test_too_few_inside():
    # With scale 1, the Michelson data, which spread over hundreds, have almost no
    # observations within k of the estimate
    with pytest.raises(ValueError, match="Fewer than two"):
        StudentizedHuberSaddlePointApprox(MICHELSON, scale=1.0)


@pytest.mark.parametrize(
    "kwargs",
    [dict(x=[1.0, 2.0]), dict(x=EMT6, k=0), dict(x=EMT6, scale="nope"), dict(x=EMT6, scale=-1)],
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        StudentizedHuberSaddlePointApprox(**kwargs)


@pytest.mark.slow
@pytest.mark.parametrize("x", [EMT6, COPPER, MICHELSON], ids=["emt6", "copper", "michelson"])
@pytest.mark.parametrize("scale", ["mad", "proposal2"])
def test_default_backend_against_monte_carlo(x, scale):
    h = StudentizedHuberSaddlePointApprox(x, scale=scale, count="fixed")
    assert _max_cdf_error(h) < 0.015


def test_integrate_fast_path_matches_density():
    # The batch solver against the solver for one tau, on both sides of the kinks in sigma
    h = StudentizedHuberSaddlePointApprox(EMT6, count="fixed")
    m = h.approx
    taus = np.array([[z, s] for z in [-1.5, 0.0, 0.8] for s in h.sigma * np.linspace(0.6, 1.6, 9)])
    start = np.tile(m._start(3), (len(taus), 1))
    f, exponent, _ = m._pdf_batch(taus, start)
    ref = np.array([m._pdf_at(tau) for tau in taus])
    assert np.isfinite(ref).any()
    np.testing.assert_allclose(f, np.nan_to_num(ref), rtol=1e-8)
    for e, tau in zip(exponent[f > 0], taus[f > 0]):
        assert e == pytest.approx(m._terms(tau)[0], abs=1e-8)


@pytest.mark.parametrize("scale", ["mad", "proposal2"])
def test_integrated_row_against_fine_grid(scale):
    # The adaptive integral over the nuisance component against a brute force trapezoidal rule.
    # The density jumps at the kinks, so one row errs by the step times the jump, up to 1%; the
    # sign varies from row to row, and the error averages out in the cdf
    h = StudentizedHuberSaddlePointApprox(EMT6, scale=scale, count="fixed")
    m = h.approx
    for z in [-1.5, 0.8]:
        value = m._integrated_at(0, z)
        hi = 4 * h.sigma if h.proposal2 else h.k**2
        b = np.linspace(0, hi, 8002)[1:-1]
        taus = np.stack([np.full_like(b, z), b], axis=1)
        f = m._pdf_batch(taus, np.tile(m._start(3), (len(b), 1)))[0]
        assert value == pytest.approx(f.sum() * (b[1] - b[0]), rel=1.5e-2)


def test_integrate_far_tails():
    h = StudentizedHuberSaddlePointApprox(EMT6, scale="mad", count="fixed")
    np.testing.assert_allclose(h.cdf([-1e3, 1e3]), [0, 1], atol=1e-9)
    assert np.all(h.pdf([-1e3, 1e3]) < 1e-12)


def test_count_option():
    with pytest.raises(ValueError, match="count"):
        StudentizedHuberSaddlePointApprox(EMT6, count="free")
    h = StudentizedHuberSaddlePointApprox(EMT6, count="random")
    with pytest.raises(ValueError, match='count="fixed"'):
        h.cdf(0.0, backend="temme")
    assert StudentizedHuberSaddlePointApprox(EMT6).count == "random"
    with pytest.raises(ValueError, match="random"):
        _ = StudentizedHuberSaddlePointApprox(EMT6, count="fixed").count_probabilities


@pytest.mark.parametrize(
    "x, scale",
    [
        pytest.param(COPPER, 1.0, id="copper-1"),
        pytest.param(MICHELSON, "mad", id="michelson-mad", marks=pytest.mark.slow),
        pytest.param(MICHELSON, "proposal2", id="michelson-proposal2", marks=pytest.mark.slow),
        pytest.param(EMT6, "proposal2", id="emt6-proposal2", marks=pytest.mark.slow),
    ],
)
def test_random_count_against_monte_carlo(x, scale):
    # docs/huber_random_count_plan.md: the count of the resample as a lattice equation
    h = StudentizedHuberSaddlePointApprox(x, scale=scale, count="random")
    Z, counts = _monte_carlo(h, full=True)
    z = np.quantile(Z, np.linspace(0.01, 0.99, 15))
    F = np.array([(Z <= v).mean() for v in z])
    assert np.max(np.abs(h.cdf(z) - F)) < 0.008
    # Better than the fixed count, which misses the full statistic by 0.013-0.04 here
    fixed = StudentizedHuberSaddlePointApprox(x, scale=scale, count="fixed")
    assert np.max(np.abs(h.cdf(z) - F)) < np.max(np.abs(fixed.cdf(z) - F)) / 2
    probs = h.count_probabilities
    assert sum(probs.values()) == pytest.approx(1.0)
    mc = np.bincount(counts, minlength=h.n + 1) / len(counts)
    assert max(abs(v - mc[m]) for m, v in probs.items()) < 0.015
    q = h.ppf([0.025, 0.975])
    np.testing.assert_allclose(h.cdf(q), [0.025, 0.975], atol=1e-8)
    lo, hi = h.interval(0.95)
    assert lo == pytest.approx(h.theta - h.se * q[1])
    assert hi == pytest.approx(h.theta - h.se * q[0])
    # The density integrates to the cdf
    t = np.linspace(q[0], q[1], 401)
    assert np.trapezoid(h.pdf(t), t) == pytest.approx(0.95, abs=2e-3)
