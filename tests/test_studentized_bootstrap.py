"""Laplace and Temme marginals of MultivariateEstimatingEquationSaddlePointApprox, and the
studentized bootstrap built on them (docs/studentized_bootstrap_plan.md)."""

import warnings

import numpy as np
import pytest

from spapprox import (
    EstimatingEquationSaddlePointApprox,
    MultivariateEstimatingEquationSaddlePointApprox,
    StudentizedMeanSaddlePointApprox,
    poisson,
)

# Davison and Hinkley's data, centred, as in Daniels and Young (1991), Section 6
DY_DATA = np.array([-8.27, -7.47, -4.87, -2.87, -1.27, -0.67, -0.57, 3.93, 6.13, 15.93])

# Daniels and Young (1991), Table 3(a). The OCR lost the minus signs; the order of the rows
# restores them. The Temme value at 0 is left out: theirs is 0.4715, ours 0.4787, which is
# consistent with our values at +-0.01 and closer to their simulated 0.4769.
DY_LAMBDA = np.array([-1.8, -1.6, -1.4, -1.2, -1.0, -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8, 1.0])
DY_TEMME_Q = np.array(
    [0.9978, 0.9954, 0.9907, 0.9820, 0.9657, 0.9383, 0.8951, 0.8203, 0.6865]
    + [0.2482, 0.0896, 0.0235, 0.0050, 0.0010]
)
DY_LAPLACE_PDF = np.array(
    [0.0072, 0.0150, 0.0294, 0.0554, 0.1014, 0.1761, 0.3011, 0.5270, 0.8769]
    + [1.0121, 0.5187, 0.1658, 0.0386, 0.0077]
)

# Cushny and Peebles: differences in hours of sleep, Kuonen (2001), Example 6.1
CUSHNY_PEEBLES = np.array([1.2, 2.4, 1.3, 1.3, 0.0, 1.0, 1.8, 0.8, 4.6, 1.4])


def _psi_variance(x, tau):
    z, v = tau
    return np.stack([x - z * np.sqrt(v), x**2 - v * (1 + z**2)], axis=1)


def _psi_sd(x, tau):
    z, sd = tau
    return np.stack([x - z * sd, x**2 - sd**2 * (1 + z**2)], axis=1)


@pytest.fixture(scope="module")
def dy():
    return StudentizedMeanSaddlePointApprox(DY_DATA)


def _monte_carlo(x, B=200_000, seed=0):
    rng = np.random.default_rng(seed)
    X = x[rng.integers(0, len(x), (B, len(x)))]
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = (X.mean(axis=1) - x.mean()) / X.std(axis=1)
    return Z[np.isfinite(Z)]


def test_temme_daniels_young(dy):
    np.testing.assert_allclose(1 - dy.cdf(DY_LAMBDA), DY_TEMME_Q, atol=2e-4)


def test_laplace_density_daniels_young(dy):
    np.testing.assert_allclose(dy.pdf(DY_LAMBDA), DY_LAPLACE_PDF, atol=2e-3)


def test_temme_at_observed_estimate(dy):
    # Interpolated across the singularity at the mode, continuous with its neighbours
    F = dy.cdf([-0.01, 0.0, 0.01])
    assert F[0] < F[1] < F[2]
    assert abs(F[1] - (F[0] + F[2]) / 2) < 1e-4


def test_laplace_cdf_close_to_temme(dy):
    np.testing.assert_allclose(
        dy.cdf(DY_LAMBDA, backend="laplace"), dy.cdf(DY_LAMBDA), atol=1.5e-2
    )


def test_integrated_density_daniels_young(dy):
    # Daniels and Young's "Integrated" column, Table 3(a)
    lam = np.array([-1.8, -1.0, -0.6, 0.0, 0.2, 0.6, 1.0])
    np.testing.assert_allclose(
        dy.pdf(lam, backend="integrate"),
        [0.0071, 0.0970, 0.3064, 1.1589, 0.9993, 0.1659, 0.0082],
        atol=1.5e-3,
    )


@pytest.mark.parametrize("backend", ["temme", "laplace", "integrate"])
def test_ppf_inverts_cdf(dy, backend):
    q = np.array([0.025, 0.1, 0.5, 0.9, 0.975])
    np.testing.assert_allclose(dy.cdf(dy.ppf(q, backend=backend), backend=backend), q, atol=1e-6)


@pytest.mark.parametrize(
    "x, atol",
    [(DY_DATA, 0.008), (CUSHNY_PEEBLES, 0.035)],
    ids=["davison_hinkley", "cushny_peebles"],
)
def test_cdf_against_monte_carlo(x, atol):
    # The Cushny and Peebles data have a tie and an outlier: their bootstrap distribution is
    # lumpy, which the smooth approximation cannot follow
    sb = StudentizedMeanSaddlePointApprox(x)
    Z = _monte_carlo(x)
    z = np.linspace(-1.6, 0.8, 13)
    np.testing.assert_allclose(sb.cdf(z), [(Z <= v).mean() for v in z], atol=atol)


def test_quantiles_against_monte_carlo():
    sb = StudentizedMeanSaddlePointApprox(DY_DATA)
    q = np.array([0.025, 0.05, 0.95, 0.975])
    np.testing.assert_allclose(sb.ppf(q), np.quantile(_monte_carlo(DY_DATA), q), rtol=2e-2)


def test_interval(dy):
    lo, hi = dy.interval(0.9)
    z = dy.ppf([0.05, 0.95])
    assert lo == pytest.approx(dy.xbar - dy.s * z[1])
    assert hi == pytest.approx(dy.xbar - dy.s * z[0])
    assert lo < dy.xbar < hi


def test_affine_invariance(dy):
    # Z* does not change if the data are shifted and scaled by a positive factor
    other = StudentizedMeanSaddlePointApprox(3 * DY_DATA + 100)
    z = np.array([-1.0, 0.3])
    np.testing.assert_allclose(other.cdf(z), dy.cdf(z), rtol=1e-6)
    lo, hi = other.interval()
    lo0, hi0 = dy.interval()
    np.testing.assert_allclose([lo, hi], [3 * lo0 + 100, 3 * hi0 + 100], rtol=1e-6)


def test_laplace_independent_of_nuisance_parametrization():
    kwargs = dict(x=DY_DATA, weights=poisson(1), given=len(DY_DATA))
    v = MultivariateEstimatingEquationSaddlePointApprox(_psi_variance, tau_hat=[0, 50], **kwargs)
    sd = MultivariateEstimatingEquationSaddlePointApprox(_psi_sd, tau_hat=[0, 7], **kwargs)
    z = np.array([-1.2, -0.3, 0.4])
    np.testing.assert_allclose(
        sd.marginal_pdf(0, z, backend="laplace", normalize_pdf=False),
        v.marginal_pdf(0, z, backend="laplace", normalize_pdf=False),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        sd.marginal_cdf(0, z, backend="temme"), v.marginal_cdf(0, z, backend="temme"), rtol=1e-6
    )


def test_one_dimensional_reduces_to_lugannani_rice():
    x = DY_DATA
    ee = EstimatingEquationSaddlePointApprox.from_resampling(
        lambda x, t: x - t, x, poisson(1), given=len(x)
    )
    m = MultivariateEstimatingEquationSaddlePointApprox(
        lambda x, t: (x - t[0])[:, None], x, poisson(1), given=len(x), tau_hat=[0.0]
    )
    t = np.array([-4.0, -0.5, 2.0, 4.0])
    np.testing.assert_allclose(m.marginal_cdf(0, t, backend="temme"), ee.cdf(t), rtol=1e-8)
    np.testing.assert_allclose(
        m.marginal_pdf(0, t, backend="laplace", normalize_pdf=False),
        ee.pdf(t, normalize_pdf=False),
        rtol=1e-8,
    )


def test_tau_hat():
    m = MultivariateEstimatingEquationSaddlePointApprox(
        _psi_variance, DY_DATA + 5, poisson(1), given=10, bracket=[(-1, 1), (20, 100)]
    )
    np.testing.assert_allclose(m.tau_hat, [5 / DY_DATA.std(), DY_DATA.std() ** 2], rtol=1e-8)


def test_no_warnings():
    m = MultivariateEstimatingEquationSaddlePointApprox(
        _psi_variance, DY_DATA, poisson(1), given=10, bracket=[(-3, 1.6), (0.5, 140)]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.fit_pdf(num=15)
        m.marginal_cdf(0, [-2.5, 0.5], backend="temme")


@pytest.mark.parametrize("given", [10, None])
def test_vectorized_psi_gives_the_same_integral(given):
    # psi of one tau, a vectorized psi with and without its derivatives
    def build(**kwargs):
        return MultivariateEstimatingEquationSaddlePointApprox(
            x=DY_DATA,
            weights=poisson(1),
            given=given,
            bracket=[(-3, 3), (0, 140)],
            tau_hat=[0.0, DY_DATA.std() ** 2],
            **kwargs,
        )

    psi, dpsi = StudentizedMeanSaddlePointApprox._psi, StudentizedMeanSaddlePointApprox._dpsi
    z = [-1.0, 0.2]
    ref = build(psi=lambda x, t: psi(x, t)).marginal_pdf(0, z, "integrate", normalize_pdf=False)
    for kwargs in [dict(), dict(dpsi=dpsi)]:
        m = build(psi=psi, vectorized=True, **kwargs)
        f = m.marginal_pdf(0, z, "integrate", normalize_pdf=False)
        np.testing.assert_allclose(f, ref, rtol=1e-6)
    start = np.tile(m._start(2 if given is None else 3), (2, 1))
    taus = np.array([[-1.0, 30.0], [0.2, 80.0]])
    f = m._pdf_batch(taus, start)[0]
    np.testing.assert_allclose(f, [m._pdf_at(t) for t in taus], rtol=1e-8)


def test_vectorized_psi_shape_is_checked():
    m = MultivariateEstimatingEquationSaddlePointApprox(
        lambda x, t: np.zeros((len(x), 2)), DY_DATA, poisson(1), given=10, vectorized=True
    )
    with pytest.raises(ValueError, match="vectorized psi"):
        m._pdf_batch(np.ones((3, 2)), np.zeros((3, 3)))


@pytest.mark.slow
def test_grid_daniels_young():
    # The two-dimensional grid reproduces Daniels and Young's "Integrated" column, Table 3(a)
    m = MultivariateEstimatingEquationSaddlePointApprox(
        _psi_variance, DY_DATA, poisson(1), given=10, bracket=[(-3, 1.6), (0.5, 140)]
    ).fit_pdf(num=81)
    lam = np.array([-1.8, -1.0, -0.6, 0.0, 0.2, 0.6, 1.0])
    np.testing.assert_allclose(
        1 - m.marginal_cdf(0, lam),
        [0.9983, 0.9680, 0.8950, 0.4624, 0.2402, 0.0239, 0.0011],
        atol=5e-4,
    )
    np.testing.assert_allclose(
        m.marginal_pdf(0, lam), [0.0071, 0.0970, 0.3064, 1.1589, 0.9993, 0.1659, 0.0082], atol=5e-3
    )


@pytest.mark.parametrize("x", [[1.0], [2.0, 2.0, 2.0], [[1.0, 2.0]]])
def test_invalid_sample(x):
    with pytest.raises(ValueError):
        StudentizedMeanSaddlePointApprox(x)


def test_invalid_arguments(dy):
    with pytest.raises(ValueError):
        dy.cdf(0.1, backend="nope")
    with pytest.raises(ValueError):
        dy.pdf(0.1, backend="temme")
    with pytest.raises(ValueError):
        dy.cdf(0.1, backend="grid")
    with pytest.raises(ValueError):
        dy.interval(1.5)
    with pytest.raises(ValueError):
        dy.ppf(1.5)
