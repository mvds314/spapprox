"""Quantiles, cdf and pdf do not depend on the unit of measurement (docs/TODO.md, item 101)."""

import numpy as np
import pytest
import spapprox as spa
from spapprox import Domain

SCALES = [1e-9, 1e-5, 1e5, 1e6, 1e7, 1e8, 1e9]
QS = np.array([1e-6, 0.001, 0.3, 0.9, 0.999])
CGFS = {
    "gamma": lambda s: spa.gamma(3, scale=s),
    "minus gamma": lambda s: -s * spa.gamma(3),
    "norm": lambda s: spa.norm(5 * s, s),
    "sum": lambda s: spa.gamma(3, scale=s) + spa.exponential(scale=2 * s),
    "skewed": lambda s: spa.inverse_gaussian(10, scale=s),  # inverts Barndorff-Nielsen
    "atom": lambda s: spa.compound_poisson(0.5, spa.exponential(scale=s)),  # bounded
}
pytestmark = [
    pytest.mark.filterwarnings("ignore:The variable is so skewed"),
    pytest.mark.filterwarnings("ignore:The saddle point cdf passes the level"),
    pytest.mark.filterwarnings("ignore:Could not expand t range"),
]


def make(name, s):
    return spa.UnivariateSaddlePointApprox(CGFS[name](s))


@pytest.fixture(scope="module", params=CGFS)
def reference(request):
    approx = make(request.param, 1)
    x = np.asarray(approx.ppf(QS))
    return request.param, x, np.asarray(approx.ppf(1 - QS, tail="upper"))


@pytest.mark.parametrize("s", SCALES)
def test_ppf(reference, s):
    name, x, upper = reference
    approx = make(name, s)
    np.testing.assert_allclose(np.asarray(approx.ppf(QS)) / s, x, rtol=1e-6)
    np.testing.assert_allclose([approx.ppf(q) / s for q in QS], x, rtol=1e-6)
    np.testing.assert_allclose(
        np.asarray(approx.ppf(1 - QS, tail="upper")) / s, upper, rtol=1e-6
    )


@pytest.mark.parametrize("name", ["gamma", "norm", "sum"])
@pytest.mark.parametrize("s", SCALES)
def test_pdf_cdf_and_fits(name, s):
    x = np.array([1.5, 3.0, 7.0])
    one, approx = make(name, 1), make(name, s)
    np.testing.assert_allclose(approx.cdf(x * s), one.cdf(x), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(approx.pdf(x * s)) * s, one.pdf(x), rtol=3e-6)
    q = [0.01, 0.5, 0.99]
    expected = one.ppf(q)
    approx.fit_ppf()
    np.testing.assert_allclose(np.asarray(approx.ppf(q)) / s, expected, rtol=1e-3)
    approx = make(name, s)
    approx.fit_saddle_point_eqn()
    np.testing.assert_allclose(approx.cdf(x * s), one.cdf(x), rtol=1e-6)


def test_ppf_tolerance_is_relative_to_the_tail():
    """0.999 at a scale of 1e6 gave an upper tail of 0.98842e-3."""
    approx = make("gamma", 1e6)
    for q in (0.999, 1 - 1e-6):
        assert approx.cdf(approx.ppf(q), tail="upper") == pytest.approx(1 - q, rel=2e-4)
    assert approx.cdf(approx.ppf(1e-12)) == pytest.approx(1e-12, rel=2e-4)


@pytest.mark.parametrize("s", [1, 1e6])
def test_solver_options_are_in_terms_of_t(s):
    approx = make("gamma", s)
    x = approx.ppf(0.99)
    assert approx.ppf(0.99, method="brentq", bracket=[0.1 / s, 0.9 / s]) == pytest.approx(x)
    assert approx.ppf(0.99, t0=0.5 / s) == pytest.approx(x)
    np.testing.assert_allclose(approx.ppf(np.array([0.9, 0.99]), t0=0.5 / s)[1], x, rtol=1e-6)


def test_level_below_an_atom_terminates():
    """The bracket search went to t = -inf and never stopped."""
    approx = spa.UnivariateSaddlePointApprox(spa.compound_poisson(20, spa.exponential()))
    with pytest.raises(Exception, match="Failed to solve"):
        approx.ppf(1e-20)


def test_domain_mul_small_factor():
    assert Domain(l=1).mul(1e-12).l == 1e-12
    dom = Domain(l=3, g=-1, dim=2).mul(np.array([1e-9, -1e-9]))
    np.testing.assert_allclose(dom.l, [3e-9, 1e-9])
    np.testing.assert_allclose(dom.g, [-1e-9, -3e-9])
    with pytest.raises(AssertionError):
        Domain(l=1).mul(0.0)
    with pytest.raises(AssertionError):
        Domain(l=1, dim=2).mul(np.array([1.0, 0.0]))
