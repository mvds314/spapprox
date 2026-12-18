"""
The upper tail of the univariate approximation, ``cdf(..., tail="upper")`` and
``ppf(..., tail="upper")``: computed directly, it keeps its relative accuracy where one minus
the cdf is lost to rounding.
"""

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps

import spapprox as spa

CASES = [
    (spa.gamma(a=3.0), sps.gamma(3.0)),
    (spa.noncentral_chi2(df=5, nc=10), sps.ncx2(5, 10)),
    (spa.norm(loc=1.0, scale=2.0), sps.norm(1.0, 2.0)),
]
P = np.array([0.3, 1e-2, 1e-8, 1e-20, 1e-40, 1e-100])


@pytest.mark.parametrize("cgf, dist", CASES)
@pytest.mark.parametrize(
    "backend, order, rtol", [("LR", 1, 3e-2), ("LR", 2, 1e-3), ("BN", 1, 3e-2)]
)
def test_upper_cdf_far_tail(cgf, dist, backend, order, rtol):
    approx = spa.UnivariateSaddlePointApprox(cgf)
    x = dist.isf(P)
    S = np.asarray(approx.cdf(x=x, tail="upper", backend=backend, order=order))
    np.testing.assert_allclose(S, P, rtol=rtol)
    # one minus the cdf has nothing left below 1e-16
    assert np.all(1 - np.asarray(approx.cdf(x=x[3:], backend=backend, order=order)) == 0)


@pytest.mark.parametrize("cgf, dist", CASES[:2])
@pytest.mark.parametrize("backend, order", [("LR", 1), ("LR", 2), ("BN", 1)])
@pytest.mark.parametrize("lattice", [False, True])
def test_upper_cdf_complements_lower(cgf, dist, backend, order, lattice):
    """Both tails add up to one, also in the interpolated window around t = 0."""
    approx = spa.UnivariateSaddlePointApprox(cgf)
    mu, sd = float(cgf.dK0), float(np.sqrt(cgf.d2K0))
    x = mu + sd * np.array([-1.5, -0.3, -1e-3, 0.0, 1e-3, 0.3, 2.0])
    x = x[x > 0]
    kw = {"backend": backend, "order": order}
    if lattice:
        cgf = spa.poisson(6.0)
        approx, x = spa.UnivariateSaddlePointApprox(cgf), np.arange(1.0, 15.0)
        for correction in (1, 2):
            if correction == 1 and backend == "BN":
                continue
            kw.update(delta=1, correction=correction)
            total = approx.cdf(x=x, **kw) + approx.cdf(x=x, tail="upper", **kw)
            np.testing.assert_allclose(total, 1, rtol=0, atol=1e-12)
        return
    total = approx.cdf(x=x, **kw) + approx.cdf(x=x, tail="upper", **kw)
    np.testing.assert_allclose(total, 1, rtol=0, atol=1e-12)
    # given t instead of x
    t = np.asarray(cgf.dK_inv(x))
    np.testing.assert_allclose(
        approx.cdf(t=t, tail="upper", **kw), approx.cdf(x=x, tail="upper", **kw), rtol=1e-12
    )


@pytest.mark.parametrize("correction", [1, 2])
def test_upper_cdf_lattice_far_tail(correction):
    """P(N > k) of a Poisson count, far beyond where one minus the cdf is representable."""
    approx = spa.UnivariateSaddlePointApprox(spa.poisson(4.0))
    k = np.array([6.0, 15.0, 30.0, 45.0])
    exact = sps.poisson(4.0).sf(k)
    assert exact[-1] < 1e-25
    for order, rtol in ((1, 2e-2), (2, 1e-3)):
        S = approx.cdf(x=k, delta=1, correction=correction, order=order, tail="upper")
        np.testing.assert_allclose(S, exact, rtol=rtol)


@pytest.mark.parametrize("cgf, dist", CASES)
def test_upper_ppf(cgf, dist):
    approx = spa.UnivariateSaddlePointApprox(cgf)
    q = np.array([0.9, 0.5, 1e-2, 1e-8, 1e-20, 1e-40])
    for order in (1, 2):
        x = np.asarray(approx.ppf(q, tail="upper", order=order))
        # it inverts the upper tail, in relative terms
        S = np.asarray(approx.cdf(x=x, tail="upper", order=order))
        np.testing.assert_allclose(S, q, rtol=1e-9)
    np.testing.assert_allclose(x, dist.isf(q), rtol=1e-3)
    # the same as the lower quantile at 1 - q where that is representable
    assert approx.ppf(0.1, tail="upper") == pytest.approx(approx.ppf(0.9), abs=1e-8)
    assert approx.ppf(1e-30, tail="upper") == pytest.approx(dist.isf(1e-30), rel=1e-3)


def test_upper_ppf_lattice():
    """The smallest lattice point with P(N > k) <= q."""
    approx = spa.UnivariateSaddlePointApprox(spa.poisson(4.0))
    q = np.array([0.5, 0.1, 1e-3, 1e-10, 1e-25])
    for correction in (1, 2):
        kw = {"delta": 1, "correction": correction, "order": 2}
        k = np.asarray(approx.ppf(q, tail="upper", **kw))
        S = np.asarray(approx.cdf(x=k, tail="upper", **kw))
        below = np.asarray(approx.cdf(x=k - 1, tail="upper", **kw))
        assert np.all(S <= q) and np.all(below > q)
        np.testing.assert_array_equal(k[:4], sps.poisson(4.0).isf(q[:4]))


def test_upper_tail_edges_and_errors():
    approx = spa.UnivariateSaddlePointApprox(spa.gamma(a=2.0))
    assert approx.ppf(0.0, tail="upper") == np.inf
    assert approx.ppf(1.0, tail="upper") == 0.0
    y = approx.ppf(np.array([0.0, 0.5, 1.0]), tail="upper")
    assert y[0] == np.inf and y[2] == 0 and y[1] == pytest.approx(sps.gamma(2).isf(0.5), rel=1e-3)
    s = pd.Series([1.0, 5.0], index=["a", "b"])
    out = approx.cdf(x=s, tail="upper")
    assert isinstance(out, pd.Series) and list(out.index) == ["a", "b"]
    with pytest.raises(ValueError, match="tail"):
        approx.cdf(x=1.0, tail="both")
    with pytest.raises(ValueError, match="tail"):
        approx.ppf(0.5, tail="both")
