"""Quantiles of variables so skewed that the Lugannani-Rice cdf is not a distribution function."""

import warnings

import numpy as np
import pytest
import scipy.stats as sps
from scipy.integrate import trapezoid

import spapprox as spa

ROUGH = "only a rough approximation"
QS = np.array([0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999])
SKEWED = [
    pytest.param(lambda: spa.inverse_gaussian(4), id="inverse_gaussian(4)"),
    pytest.param(lambda: spa.inverse_gaussian(10), id="inverse_gaussian(10)"),
    pytest.param(lambda: spa.inverse_gaussian(100), id="inverse_gaussian(100)"),
    pytest.param(lambda: spa.gamma(0.05), id="gamma(0.05)"),
    pytest.param(lambda: 3 - 2 * spa.gamma(0.05), id="3 - 2 gamma(0.05)"),
]


@pytest.mark.parametrize("cgf", SKEWED)
@pytest.mark.parametrize("order", [1, 2])
def test_ppf_inverts_nonnormal_base(cgf, order):
    approx = spa.UnivariateSaddlePointApprox(cgf())
    if approx._ppf_backend(order) != "auto":
        pytest.skip("the second-order formula is increasing here")
    with pytest.warns(RuntimeWarning, match=ROUGH):
        x = approx.ppf(QS, order=order)
    assert np.all(np.diff(x) >= 0)
    # Within rounding of the finite end of the support, x does not determine t
    end = next(e for e in approx.support() if np.isfinite(e))
    inside = np.abs(x - end) > 1e-6
    assert np.sum(inside) >= 2
    np.testing.assert_allclose(approx.cdf(x=x[inside], backend="auto"), QS[inside], atol=1e-6)
    with pytest.warns(RuntimeWarning, match=ROUGH):
        upper = approx.ppf(1 - QS, tail="upper", order=order)
    np.testing.assert_allclose(upper, x, rtol=1e-6)
    with pytest.warns(RuntimeWarning, match=ROUGH):
        assert approx.ppf(0.9, order=order) == pytest.approx(x[4])


def test_ppf_inverse_gaussian():
    """Lugannani-Rice gave 4.97, below the mean of 10, and Barndorff-Nielsen 33.9."""
    approx = spa.UnivariateSaddlePointApprox(spa.inverse_gaussian(10))
    with pytest.warns(RuntimeWarning, match=ROUGH):
        x = approx.ppf(0.99)
    assert x == pytest.approx(sps.invgauss(10).ppf(0.99), rel=1e-6)
    approx.fit_ppf()
    with pytest.warns(RuntimeWarning, match=ROUGH):
        assert approx.ppf(0.99) == pytest.approx(x, rel=0.01)


@pytest.mark.parametrize("cgf", SKEWED[:4])
def test_expected_shortfall_averages_quantiles(cgf):
    """With the partial expectation it was -494 at 0.99 for inverse_gaussian(10), exact 249."""
    approx = spa.UnivariateSaddlePointApprox(cgf())
    ub = approx._t_domain_bounds()[1]
    grid = np.geomspace(1e-9, 0.9, 20001)
    t = np.concatenate([-np.geomspace(1e60, 1e-9, 60001), grid * ub, ub * (1 - grid)])
    t = np.unique(t)
    x = np.asarray(approx.cgf.dK(t))
    sf = np.asarray(approx.cdf(t=t, backend="auto", tail="upper"))
    qs = np.array([0.05, 0.9, 0.99])
    with pytest.warns(RuntimeWarning, match=ROUGH):
        var = np.asarray(approx.ppf(qs))
        upper = np.asarray(approx.expected_shortfall(qs))
        lower = np.asarray(approx.expected_shortfall(qs, tail="lower"))
    expected = [v + trapezoid(sf[x >= v], x[x >= v]) / (1 - q) for v, q in zip(var, qs)]
    np.testing.assert_allclose(upper, expected, rtol=1e-3)
    assert np.all(lower <= var)
    # Together the two tails give the mean of the same distribution at every level
    mean = qs * lower + (1 - qs) * upper
    np.testing.assert_allclose(mean, mean[0], rtol=1e-3)


def test_expected_shortfall_gordy_above_quantile():
    """It was 2.68 with a quantile of 3.03."""
    approx = spa.UnivariateSaddlePointApprox(spa.gamma(0.05))
    with pytest.warns(RuntimeWarning, match=ROUGH):
        es = approx.expected_shortfall(0.999, backend="Gordy")
        assert es >= approx.ppf(0.999)


def test_expected_shortfall_shapes():
    approx = spa.UnivariateSaddlePointApprox(spa.inverse_gaussian(10))
    with pytest.warns(RuntimeWarning, match=ROUGH):
        es = approx.expected_shortfall([0.9, 0.99])
        assert es.shape == (2,)
        assert float(approx.expected_shortfall(0.99)) == pytest.approx(es[1])


def test_lattice_ppf_very_skewed():
    p = 0.02
    approx = spa.UnivariateSaddlePointApprox(spa.negative_binomial(0.03, p))
    exact = sps.nbinom(0.03, p)
    for tail in ("lower", "upper"):
        with pytest.warns(RuntimeWarning, match=ROUGH):
            x = approx.ppf(0.99 if tail == "lower" else 0.01, delta=1, tail=tail)
        assert x == pytest.approx(exact.ppf(0.99), rel=0.5)


@pytest.mark.parametrize(
    "cgf, kwargs",
    [
        (lambda: spa.norm(), {}),
        (lambda: spa.gamma(0.5), {}),
        (lambda: spa.inverse_gaussian(2), {}),
        (lambda: spa.binomial(20, 0.3), {}),
        (lambda: spa.binomial(20, 0.3), {"delta": 1}),
        (lambda: spa.poisson(1), {"delta": 1}),
        (lambda: spa.poisson(1), {"delta": 1, "correction": 1}),
        (lambda: spa.negative_binomial(0.5, 0.1), {"delta": 1, "correction": 1}),
        (lambda: spa.univariate_empirical([0.1, 0.5, 0.7, 1.2, 4.0]), {}),
        (lambda: spa.univariate_sample_mean(spa.univariate_empirical([1, 2, 4, 9]), 4), {}),
    ],
)
@pytest.mark.parametrize("order", [1, 2])
def test_nonnormal_base_not_used(cgf, kwargs, order):
    """
    Lugannani-Rice does not need one here, and there is no warning. Also near an atom at an end of
    the support, where both formulas turn around.
    """
    approx = spa.UnivariateSaddlePointApprox(cgf())
    assert approx._ppf_backend(order, base="LR", **kwargs) not in ("BN", "auto")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=f".*{ROUGH}")
        warnings.filterwarnings("ignore", message=".*more than once")
        approx.ppf(0.6, order=order, **kwargs)
        approx.ppf(0.4, order=order, tail="upper", **kwargs)
