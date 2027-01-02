"""Quantiles and expected shortfall of variables with an atom at an end of their support."""

import warnings

import numpy as np
import pytest
import scipy.stats as sps

import spapprox as spa

SAMPLE = [1, 2, 4, 7.5, 8]
QS = np.array([0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999])
CGFS = {
    "sample": lambda: spa.univariate_empirical(SAMPLE),
    "sample mean": lambda: spa.univariate_sample_mean(spa.univariate_empirical(SAMPLE), 3),
    "outlier": lambda: spa.univariate_empirical([*np.linspace(0, 3, 40), 1000]),
    "bernoulli": lambda: spa.bernoulli(0.1),
    "poisson": lambda: spa.poisson(0.01),
    "binomial": lambda: spa.binomial(20, 0.3),
    "compound": lambda: spa.compound_poisson(0.5, spa.exponential()),
    "compound, small atom": lambda: spa.compound_poisson(5, spa.exponential()),
    "minus compound": lambda: 3 - 2 * spa.compound_poisson(0.5, spa.exponential()),
}


def make(name):
    return spa.UnivariateSaddlePointApprox(CGFS[name]())


@pytest.mark.filterwarnings("ignore:The saddle point cdf passes the level")
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("name", CGFS)
def test_ppf_increases_within_support(name, order):
    approx = make(name)
    assert approx._ppf_backend(order) == "bounded"
    x = np.asarray(approx.ppf(QS, order=order))
    lo, hi = approx.support()
    # Levels within a jump of the cdf have the same quantile, up to rounding
    assert np.all(np.diff(x) >= -1e-12), x
    assert np.all((x >= lo) & (x <= hi)), x
    upper = np.asarray(approx.ppf(1 - QS, order=order, tail="upper"))
    np.testing.assert_allclose(upper, x, rtol=1e-6, atol=1e-8)
    assert approx.ppf(0.3, order=order) == pytest.approx(approx.ppf([0.3], order=order)[0])


def test_ppf_of_small_sample():
    """0.99 gave 1.0, the smallest value, 0.01 gave 8.0 and 0.1 raised an AssertionError."""
    x = np.asarray(make("sample").ppf([0.01, 0.1, 0.19, 0.81, 0.9, 0.99]))
    np.testing.assert_allclose(x, [1, 1, 1, 8, 8, 8], rtol=1e-12)


@pytest.mark.parametrize("p", [0.5, 0.1, 0.01, 0.001])
def test_bernoulli_exact(p):
    approx = spa.UnivariateSaddlePointApprox(spa.bernoulli(p))
    q = np.array([0.0005, 0.05, 0.3, 0.6, 0.95, 0.9995])
    np.testing.assert_array_equal(approx.ppf(q), sps.bernoulli(p).ppf(q))
    for backend in ("Martin", "BW", "Gordy"):
        es = approx.expected_shortfall(q, backend=backend)
        np.testing.assert_allclose(es, np.minimum(p / (1 - q), 1), rtol=1e-9)
    lower = approx.expected_shortfall(q, tail="lower")
    np.testing.assert_allclose(lower, np.maximum(0, (p - (1 - q)) / q), atol=1e-9)


@pytest.fixture(scope="module")
def compound_sample():
    rng = np.random.default_rng(0)
    n = rng.poisson(0.5, 10**6)
    return np.sort(np.where(n > 0, rng.gamma(np.maximum(n, 1)), 0))


def test_compound_poisson(compound_sample):
    """The atom exp(-0.5) at 0 was not found, and ppf(0.5) did not return."""
    approx = make("compound")
    atom = np.exp(-0.5)
    assert approx.cdf(x=0.0) == pytest.approx(atom, rel=1e-6)
    np.testing.assert_array_equal(approx.ppf([0.1, 0.5, 0.6]), 0)
    q = np.array([0.9, 0.99, 0.999])
    np.testing.assert_allclose(approx.ppf(q), np.quantile(compound_sample, q), rtol=0.06)
    q = np.array([0.5, 0.9, 0.99])
    exact = [np.mean(compound_sample[int(v * 10**6) :]) for v in q]
    np.testing.assert_allclose(
        approx.expected_shortfall(q, backend="Martin"), exact, rtol=0.1
    )
    np.testing.assert_allclose(approx.expected_shortfall(q, backend="BW"), exact, rtol=0.02)
    np.testing.assert_allclose(approx.expected_shortfall(q), exact, rtol=0.025)


@pytest.mark.parametrize("a", [2, 0.5, 0.05])
def test_no_atom_for_continuous_variables(a):
    assert spa.UnivariateSaddlePointApprox(spa.gamma(a))._end_atoms()[2:] == (0, 0)


def test_small_atom_is_not_skewness():
    """It was taken for a very skewed variable: a warning, and NaN below the atom."""
    approx = make("compound, small atom")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert approx.ppf(0.001) == 0
        assert approx.ppf(0.5) == pytest.approx(4.49, abs=0.02)


def test_ambiguous_level_warns():
    approx = make("outlier")
    with pytest.warns(RuntimeWarning, match="more than once"):
        approx.ppf(0.95)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert approx.ppf(0.99) == pytest.approx(1000)
        assert approx.ppf(0.25) == pytest.approx(0.77, abs=0.05)
    # The cdf jumps within the bulk, so this warns too; the median of the sample is 1.54
    with pytest.warns(RuntimeWarning, match="more than once"):
        assert approx.ppf(0.5) == pytest.approx(1.54, abs=0.06)


@pytest.mark.filterwarnings("ignore:The saddle point cdf passes the level")
@pytest.mark.parametrize("kwargs", [{}, {"order": 2}, {"backend": "BW"}, {"backend": "Gordy"}])
@pytest.mark.parametrize("name", [n for n in CGFS if n != "minus compound"])
def test_expected_shortfall_is_possible(name, kwargs):
    """Not below the quantile, nor above the support or what the mean allows."""
    approx = make(name)
    lo, hi = approx.support()
    es = np.asarray(approx.expected_shortfall(QS, **kwargs))
    var = np.asarray(approx.ppf(QS, order=kwargs.get("order", 1)))
    assert np.all(es >= var - 1e-9), es - var
    assert np.all(es <= np.minimum(hi, (approx.cgf.dK0 - QS * lo) / (1 - QS)) + 1e-9), es


def test_expected_shortfall_of_sample_with_outlier():
    x = np.array([*np.linspace(0, 3, 40), 1000])
    approx = make("outlier")
    with pytest.warns(RuntimeWarning, match="more than once"):
        es = approx.expected_shortfall(0.9)
    # The average of the largest tenth of the sample
    k = np.arange(1, 42) / 41
    exact = np.sum(x * np.clip(k - 0.9, 0, 1 / 41)) / 0.1
    assert es == pytest.approx(exact, rel=0.1)


@pytest.mark.filterwarnings("ignore:Could not expand t range")
@pytest.mark.parametrize("name", ["sample", "sample mean", "poisson", "compound"])
def test_fit_ppf_agrees(name):
    approx = make(name)
    x = np.asarray(approx.ppf(QS))
    approx.fit_ppf()
    np.testing.assert_allclose(approx.ppf(QS), x, atol=0.01)
