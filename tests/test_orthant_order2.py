"""
The second-order orthant probability of Broda and Kan, ``cdf(..., backend="Kolassa",
order=2)``, see ``docs/second_order_orthant_plan.md``.

The reference values come from saddlepoint-expansions 0.3.0 (Broda and Kan, MIT license),
``tailprob(K, x, order=2)``, which differentiates ``K`` by Taylor-mode automatic
differentiation; we difference ``d4K`` for the fifth derivatives.
"""

import numpy as np
import pytest
import scipy.stats as sps
from scipy.integrate import quad

from spapprox import (
    BivariateSaddlePointApprox,
    MultivariateCumulantGeneratingFunction,
    MultivariateSaddlePointApprox,
    chi2,
    multivariate_norm,
    noncentral_chi2,
)
from spapprox.mvn import _kolassa_orthant, _orthant_expansion


def common_component(df, nc=None):
    """Q_j = X_j + X_0, X_i ~ chi2(df_i, nc_i), df = [df_1, ..., df_d, df_0]."""
    nc = [0] * len(df) if nc is None else nc
    d = len(df) - 1
    cgfs = [
        chi2(df=m) if lam == 0 else noncentral_chi2(df=m, nc=lam) for m, lam in zip(df, nc)
    ]
    cgf = MultivariateCumulantGeneratingFunction.from_univariate(*cgfs)
    return cgf.ldot(np.hstack([np.eye(d), np.ones((d, 1))]))


def approx_of(cgf):
    cls = BivariateSaddlePointApprox if cgf.dim == 2 else MultivariateSaddlePointApprox
    return cls(cgf)


@pytest.mark.parametrize(
    "df, nc, x, tail, expected",
    [
        pytest.param([4, 4, 1], None, [8.0, 8.0], "upper", 0.04193540696879423, id="weak"),
        pytest.param(
            [4, 4, 1], None, [3.5, 9.0], "upper", 0.0806764468539112, id="weak_negative"
        ),
        pytest.param([4, 4, 16], None, [40.0, 40.0], "upper", 0.002120170229777226, id="strong"),
        pytest.param(
            [4, 4, 16], None, [14.0, 36.0], "upper", 0.015372460210969597, id="strong_negative"
        ),
        pytest.param(
            [4, 4, 16], None, [16.0, 18.0], "lower", 0.24047450345201327, id="strong_lower"
        ),
        pytest.param(
            [15, 20, 10], [5, 10, 8], [55.0, 70.0], "upper", 0.011186555036543998, id="bqf"
        ),
        pytest.param(
            [15, 20, 25, 10],
            [5, 10, 0, 8],
            [80.0, 95.0, 100.0],
            "upper",
            1.228378254531499e-06,
            id="trivariate",
            marks=pytest.mark.slow,
        ),
    ],
)
def test_order2_against_saddlepoint_expansions(df, nc, x, tail, expected):
    approx = approx_of(common_component(df, nc))
    got = approx.cdf(x=np.array(x), backend="Kolassa", tail=tail, order=2)
    assert float(np.squeeze(got)) == pytest.approx(expected, rel=1e-8)


def test_order1_of_the_expansion_is_kolassa():
    cgf = common_component([3, 5, 7])
    x = np.array([12.0, 15.0])
    tau = np.asarray(cgf.dK_inv(x))
    k2, k3 = np.asarray(cgf.d2K(tau)), np.asarray(cgf.d3K(tau))
    K, tx = float(cgf.K(tau)), float(tau @ x)
    assert _orthant_expansion(K, [k2, k3], tau, tx, order=1) == pytest.approx(
        _kolassa_orthant(K, k2, k3, tau, tx), rel=1e-12
    )


def test_order2_exact_for_the_normal():
    cov = np.array([[1.0, 0.6], [0.6, 2.0]])
    approx = BivariateSaddlePointApprox(multivariate_norm(cov=cov))
    for x in ([0.5, 1.0], [-1.0, 2.0], [2.0, 3.0]):
        x = np.array(x)
        exact = sps.multivariate_normal(cov=cov).cdf(-x)  # P(X >= x) = P(X <= -x)
        got = approx.cdf(x=x, backend="Kolassa", tail="upper", order=2)
        assert got == pytest.approx(exact, rel=1e-5)


def exact_orthant(m, x):
    """P(Q_1 >= x_1, Q_2 >= x_2) of the central common component model, integrating X_0."""
    f0, S1, S2 = sps.chi2(m[2]).pdf, sps.chi2(m[0]).sf, sps.chi2(m[1]).sf
    opts = {"limit": 200, "epsabs": 0, "epsrel": 1e-12}

    def g(z):
        return f0(z) * S1(x[0] - z) * S2(x[1] - z)

    lo = min(x)
    return quad(g, 0, lo, **opts)[0] + quad(g, lo, max(x), **opts)[0] + sps.chi2(m[2]).sf(max(x))


def test_order2_far_more_accurate_at_strong_dependence():
    """Correlation 0.8: order 1 errs by 2.6-4.8%, order 2 by 0.05-0.08%."""
    m = (4.0, 4.0, 16.0)
    approx = BivariateSaddlePointApprox(common_component(list(m)))
    for x in ([23.0, 23.0], [40.0, 40.0]):
        exact = exact_orthant(m, x)
        e1 = abs(approx.cdf(x=np.array(x), backend="Kolassa", tail="upper") / exact - 1)
        e2 = abs(approx.cdf(x=np.array(x), backend="Kolassa", tail="upper", order=2) / exact - 1)
        assert e2 < e1 / 20 and e2 < 1e-3


def test_order2_errors():
    approx = BivariateSaddlePointApprox(common_component([4, 4, 16]))
    x = np.array([30.0, 30.0])
    with pytest.raises(ValueError, match="Kolassa"):
        approx.cdf(x=x, backend="KL", order=2)
    with pytest.raises(ValueError, match="order"):
        approx.cdf(x=x, backend="Kolassa", order=3)
    with pytest.raises(NotImplementedError):
        approx.cdf(x=x, backend="Kolassa", order=2, delta=[1.0, 1.0])
    with pytest.raises(NotImplementedError):
        _orthant_expansion(0.0, [np.eye(4), np.zeros((4,) * 3)], np.zeros(4), 0.0, order=1)
