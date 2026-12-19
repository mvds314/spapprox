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
    bivariate_poisson,
    gamma,
    poisson,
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
        _orthant_expansion(0.0, [np.eye(4), np.zeros((4,) * 3)], np.zeros(4), 0.0, order=1)


# lattice spans


@pytest.mark.parametrize("delta", [[1.0, 1.0], [1.0, 0.0], [0.5, 2.0]])
def test_order1_of_the_lattice_expansion_is_kolassa(delta):
    """At order 1 the lattice series is Kolassa (2003) eq. (13)."""
    cgf = bivariate_poisson([2.0, 3.0, 4.0])
    x = np.array([9.5, 11.5])
    tau = np.asarray(cgf.dK_inv(x))
    k2, k3 = np.asarray(cgf.d2K(tau)), np.asarray(cgf.d3K(tau))
    K, tx, delta = float(cgf.K(tau)), float(tau @ x), np.array(delta)
    assert _orthant_expansion(K, [k2, k3], tau, tx, order=1, delta=delta) == pytest.approx(
        _kolassa_orthant(K, k2, k3, tau, tx, delta=delta), rel=1e-12
    )


def poisson_orthant(mu, x, tail):
    """Exact P(X >= x) or P(X <= x) of the bivariate Poisson, summing over Y_0."""
    k = np.arange(200)
    p0 = sps.poisson.pmf(k, mu[0])
    if tail == "upper":
        return np.sum(p0 * sps.poisson.sf(x[0] - k - 1, mu[1]) * sps.poisson.sf(x[1] - k - 1, mu[2]))
    return np.sum(p0 * sps.poisson.cdf(x[0] - k, mu[1]) * sps.poisson.cdf(x[1] - k, mu[2]))


@pytest.mark.parametrize(
    "mu, x, tail",
    [
        ([2.0, 3.0, 4.0], [14.0, 16.0], "upper"),
        ([2.0, 3.0, 4.0], [12.0, 4.0], "upper"),  # a negative saddle point component
        ([10.0, 5.0, 5.0], [31.0, 31.0], "upper"),
        ([10.0, 5.0, 5.0], [27.0, 12.0], "upper"),
        ([10.0, 5.0, 5.0], [11.0, 11.0], "lower"),
        ([20.0, 10.0, 10.0], [52.0, 52.0], "upper"),
        ([20.0, 10.0, 10.0], [23.0, 23.0], "lower"),
    ],
)
def test_order2_lattice_bivariate_poisson(mu, x, tail):
    """Order 2 with lattice spans: 10 to 300 times more accurate than order 1."""
    approx = BivariateSaddlePointApprox(bivariate_poisson(mu))
    exact = poisson_orthant(mu, np.array(x), tail)
    kw = {"x": np.array(x), "backend": "Kolassa", "tail": tail, "delta": 1}
    e1 = abs(approx.cdf(**kw) / exact - 1)
    e2 = abs(approx.cdf(order=2, **kw) / exact - 1)
    assert e2 < e1 / 10 and e2 < 2e-3


def test_order2_lattice_and_continuous_components():
    """(N_1 + N_0, G + N_0): a lattice and a continuous component."""
    cgf = MultivariateCumulantGeneratingFunction.from_univariate(
        poisson(6.0), gamma(a=8.0), poisson(4.0)
    ).ldot(np.array([[1.0, 0, 1], [0, 1, 1]]))
    approx = BivariateSaddlePointApprox(cgf)
    k = np.arange(150)
    for x in ([15.0, 17.0], [20.0, 22.0], [13.0, 9.0]):
        g = sps.gamma.sf(x[1] - k, 8.0)
        exact = np.sum(sps.poisson.pmf(k, 4.0) * sps.poisson.sf(x[0] - k - 1, 6.0) * g)
        kw = {"x": np.array(x), "backend": "Kolassa", "tail": "upper", "delta": [1, 0]}
        e1 = abs(approx.cdf(**kw) / exact - 1)
        e2 = abs(approx.cdf(order=2, **kw) / exact - 1)
        assert e2 < e1 / 20 and e2 < 1e-3


def test_lattice_ratios_series_matches_closed_form():
    """The series for small tau delta / 2 joins the closed forms continuously."""
    from spapprox.mvn import _lattice_ratios

    delta = np.full(2, 2.0)
    lo = _lattice_ratios(np.full(2, 1e-1 * (1 - 1e-12)), delta)
    hi = _lattice_ratios(np.full(2, 1e-1 * (1 + 1e-12)), delta)
    np.testing.assert_allclose(lo[0], hi[0], rtol=1e-10)
    np.testing.assert_allclose(lo[1], hi[1], rtol=1e-10)
    # far in the tail nothing overflows
    log_f, b = _lattice_ratios(np.array([800.0, 0.0]), delta)
    assert np.all(np.isfinite(log_f)) and np.all(np.isfinite(b))
    assert log_f[1] == 0 and np.all(b[1] == [0, -1 / 3 / 2, 0])
