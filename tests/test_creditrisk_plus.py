"""
Tests for ``spa.discrete``, ``spa.creditrisk_plus``, ``spa.size_biased`` and the Gordy expected
shortfall, ``UnivariateSaddlePointApprox.expected_shortfall(backend="Gordy")``.
"""

import numpy as np
import pytest
import scipy.optimize as spo
import scipy.stats as sps

import spapprox as spa


def creditrisk_plus_pmf(exposures, pd, loadings, sector_var, size):
    """
    Exact probability function of the CreditRisk+ loss on ``0, ..., size - 1``: the pgf (5.8) of
    Kwok and Zheng (2018) on the unit circle and an inverse FFT. Exact up to the alias error,
    the probability beyond ``size``.
    """
    v = np.asarray(exposures, dtype=int)
    p = np.asarray(pd, dtype=float)
    W = np.asarray(loadings, dtype=float).reshape(len(v), -1)
    z = np.exp(-2j * np.pi * np.arange(size) / size)
    zv = z[:, None] ** v[None, :]
    w0 = 1 - W.sum(1)
    logF = zv @ (w0 * p) - w0 @ p
    for m, s2 in enumerate(np.atleast_1d(sector_var)):
        mu = W[:, m] @ p
        Q = s2 * mu / (1 + s2 * mu)
        logF = logF + (np.log1p(-Q) - np.log(1 - Q * (zv @ (W[:, m] * p)) / mu)) / s2
    return np.fft.ifft(np.exp(logF)).real


def portfolio():
    """100 obligors, exposures 1, ..., 10, two sectors and an idiosyncratic part."""
    i = np.arange(100)
    exposures = i % 10 + 1
    pd = 0.005 + 0.025 * (i % 7) / 6
    loadings = np.column_stack([0.5 * (i % 3) / 2, 0.4 * (i % 4) / 3])
    return exposures, pd, loadings, np.array([1.5, 0.8])


def exact_var_es(pmf, q):
    """Exact lattice VaR and the coherent expected shortfall of Acerbi and Tasche (2002)."""
    loss, cdf = np.arange(pmf.size), np.cumsum(pmf)
    v = np.searchsorted(cdf, q)
    below = cdf[v - 1] if v > 0 else 0.0
    return v, ((loss * pmf)[v:].sum() - v * (q - below)) / (1 - q)


# discrete


def test_discrete_moments():
    values, probs = np.array([0, 1, 5, 2.5]), np.array([0.4, 0.3, 0.2, 0.1])
    cgf = spa.discrete(values, probs)
    ref = sps.rv_discrete(values=(values, probs))  # rv_discrete wants integers for the pmf
    m, v, s, k = ref.stats(moments="mvsk")
    actual = [cgf.dK0, cgf.d2K0, cgf.d3K0 / cgf.d2K0**1.5, cgf.d4K0 / cgf.d2K0**2]
    np.testing.assert_allclose(actual, [m, v, s, k], rtol=1e-10)
    t = np.array([-2.0, 0.3, 1.0])
    np.testing.assert_allclose(cgf.K(t), np.log(np.exp(np.outer(t, values)) @ probs), rtol=1e-12)


def test_discrete_equal_weights_is_empirical():
    x = np.array([1.0, 2.0, 6.0, -3.0])
    t = np.linspace(-1, 1, 7)
    a, b = spa.discrete(x, np.full(4, 0.25)), spa.univariate_empirical(x)
    for f in ("K", "dK", "d2K", "d3K", "d4K"):
        np.testing.assert_allclose(getattr(a, f)(t), getattr(b, f)(t), rtol=1e-12, atol=1e-14)


def test_discrete_drops_zero_probabilities():
    a, b = spa.discrete([1, 2, 3], [0.5, 0, 0.5]), spa.discrete([1, 3], [0.5, 0.5])
    np.testing.assert_allclose(a.K([-1.0, 2.0]), b.K([-1.0, 2.0]), rtol=1e-12)


@pytest.mark.parametrize(
    "values, probs",
    [([1, 2], [0.5, 0.6]), ([1, 2], [-0.1, 1.1]), ([1, np.inf], [0.5, 0.5]), ([1, 2], [1.0])],
)
def test_discrete_invalid(values, probs):
    with pytest.raises(ValueError):
        spa.discrete(values, probs)


# creditrisk_plus


def test_creditrisk_plus_cumulants():
    """Mean sum_i v_i p_i, variance sum_i v_i^2 p_i + sum_m s_m^2 (sum_i w_im v_i p_i)^2."""
    v, p, W, var = portfolio()
    nu = np.array([2.0, 0.5])
    cgf = spa.creditrisk_plus(v, p, W, var, sector_mean=nu)
    variance = v**2 @ p + (var / nu**2) @ ((W * (v * p)[:, None]).sum(0) ** 2)
    np.testing.assert_allclose([cgf.dK0, cgf.d2K0], [v @ p, variance], rtol=1e-10)
    pmf = creditrisk_plus_pmf(v, p, W, var / nu**2, 2**11)
    loss = np.arange(pmf.size)
    np.testing.assert_allclose(cgf.d3K0, ((loss - v @ p) ** 3) @ pmf, rtol=1e-6)


def test_creditrisk_plus_negative_binomial():
    """One sector, no idiosyncratic part, unit exposures: a negative binomial count."""
    p, s2 = np.full(20, 0.02), 0.7
    cgf = spa.creditrisk_plus(np.ones(20), p, np.ones((20, 1)), [s2])
    mu = p.sum()
    nb = spa.negative_binomial(r=1 / s2, p=1 / (1 + s2 * mu))
    t = np.array([-3.0, -0.5, 0.2, 1.0])
    for f in ("K", "dK", "d2K", "d3K", "d4K"):
        np.testing.assert_allclose(getattr(cgf, f)(t), getattr(nb, f)(t), rtol=1e-9)
    np.testing.assert_allclose(cgf.domain.l, nb.domain.l, rtol=1e-8)


def test_creditrisk_plus_without_sectors_is_compound_poisson():
    v, p = np.array([1, 2, 2, 5]), np.array([0.1, 0.05, 0.02, 0.01])
    cgf = spa.creditrisk_plus(v, p)
    ref = spa.poisson(p[0])
    for vi, pi in zip(v[1:], p[1:]):
        ref = ref + vi * spa.poisson(pi)
    t = np.array([-1.0, 0.5, 2.0])
    np.testing.assert_allclose(cgf.K(t), ref.K(t), rtol=1e-12)
    assert cgf.domain.l is None or np.isinf(cgf.domain.l)


def test_creditrisk_plus_domain():
    """The bound of each sector is the root of Q_m P_m(e^t) = 1; the smallest one counts."""
    v, p, W, var = portfolio()
    cgf = spa.creditrisk_plus(v, p, W, var)
    roots = []
    for m in range(2):
        mu = W[:, m] @ p
        Q = var[m] * mu / (1 + var[m] * mu)
        f = lambda t: Q * (np.exp(t * v) @ (W[:, m] * p)) / mu - 1  # noqa: E731
        roots.append(spo.brentq(f, 0, 5, xtol=1e-14))
    np.testing.assert_allclose(cgf.domain.l, min(roots), rtol=1e-8)


def test_creditrisk_plus_lattice_cdf():
    """The lattice cdf and pmf against the exact FFT reference."""
    v, p, W, var = portfolio()
    pmf = creditrisk_plus_pmf(v, p, W, var, 2**12)
    sf = 1 - np.cumsum(pmf)
    approx = spa.UnivariateSaddlePointApprox(spa.creditrisk_plus(v, p, W, var))
    x = np.array([5, 10, 20, 40, 60, 80])
    np.testing.assert_allclose(1 - approx.cdf(x=x, delta=1), sf[x], rtol=8e-2)
    np.testing.assert_allclose(1 - approx.cdf(x=x, delta=1, order=2), sf[x], rtol=5e-2)
    # Below about 20 the exact pmf ripples with the exposures 1, ..., 10, the saddle point not
    np.testing.assert_allclose(approx.pdf(x=x[2:], delta=1), pmf[x[2:]], rtol=6e-2)
    var = [exact_var_es(pmf, q)[0] for q in (0.9, 0.99)]
    np.testing.assert_array_equal(approx.ppf(np.array([0.9, 0.99]), delta=1), var)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pd": [0.1, 1.2]},
        {"exposures": [0, 1]},
        {"loadings": [[0.7, 0.5], [0.5, 0.0]], "sector_var": [1.0, 1.0]},
        {"loadings": [[0.5], [0.5]]},
        {"loadings": [[0.5], [0.5]], "sector_var": [-1.0]},
        {"sector_var": [1.0]},
        {"pd": [0.0, 0.0]},
    ],
)
def test_creditrisk_plus_invalid(kwargs):
    args = {"exposures": [1, 2], "pd": [0.1, 0.2], **kwargs}
    with pytest.raises(ValueError):
        spa.creditrisk_plus(**args)


# size_biased


def test_size_biased_gamma():
    """The size-biased Gamma(a, s) is Gamma(a + 1, s)."""
    cgf, ref = spa.size_biased(spa.gamma(a=2.0, scale=3.0)), spa.gamma(a=3.0, scale=3.0)
    t = np.array([-1.0, 0.0, 0.1, 0.3])
    for f in ("K", "dK", "d2K", "d3K"):
        np.testing.assert_allclose(getattr(cgf, f)(t), getattr(ref, f)(t), rtol=1e-10)
    np.testing.assert_allclose(cgf.d4K(t), ref.d4K(t), rtol=1e-5)
    assert np.isclose(cgf.domain.l, ref.domain.l / ref.scale)


def test_size_biased_poisson():
    """The size-biased Poisson is one plus the same Poisson."""
    cgf, ref = spa.size_biased(spa.poisson(2.5)), spa.poisson(2.5) + 1
    t = np.array([-2.0, 0.0, 0.7])
    for f in ("K", "dK", "d2K", "d3K"):
        np.testing.assert_allclose(getattr(cgf, f)(t), getattr(ref, f)(t), rtol=1e-10)


def test_size_biased_needs_positive_mean():
    with pytest.raises(ValueError):
        spa.size_biased(spa.norm())
    with pytest.raises(TypeError):
        spa.size_biased(spa.multivariate_norm(dim=2))


# Gordy's expected shortfall


@pytest.mark.parametrize("order, rtol", [(1, 1.5e-3), (2, 4e-4)])
def test_gordy_es_gamma(order, rtol):
    """ES of a gamma loss: a s P(Gamma(a + 1, s) > VaR) / (1 - q)."""
    a, s, q = 3.0, 2.0, np.array([0.9, 0.95, 0.99])
    var = sps.gamma(a, scale=s).ppf(q)
    exact = a * s * sps.gamma(a + 1, scale=s).sf(var) / (1 - q)
    approx = spa.UnivariateSaddlePointApprox(spa.gamma(a=a, scale=s))
    es = approx.expected_shortfall(q, backend="Gordy", order=order)
    np.testing.assert_allclose(es, exact, rtol=rtol)


@pytest.mark.parametrize("order, rtol", [(1, 5e-4), (2, 5e-5)])
def test_gordy_es_poisson_lattice(order, rtol):
    """The coherent lattice ES of a Poisson loss, including a level inside the atom at 0."""
    lam, q = 4.0, np.array([0.01, 0.5, 0.9, 0.95, 0.99])
    pmf = sps.poisson.pmf(np.arange(200), lam)
    exact = [exact_var_es(pmf, qi)[1] for qi in q]
    approx = spa.UnivariateSaddlePointApprox(spa.poisson(lam))
    es = approx.expected_shortfall(q, backend="Gordy", delta=1, order=order)
    np.testing.assert_allclose(es, exact, rtol=rtol)
    assert np.isclose(approx.expected_shortfall(0.9, backend="Gordy", delta=1), es[2], rtol=1e-3)


def test_gordy_es_lattice_limits():
    """At q = P(L < v) the coherent ES is E[L | L >= v], at q = P(L <= v) it is E[L | L > v]."""
    lam, v = 4.0, 6
    P = sps.poisson(lam)
    approx = spa.UnivariateSaddlePointApprox(spa.poisson(lam))
    ends = [(v - 1, 1 + 1e-9, P.sf(v - 2) / P.sf(v - 1)), (v, 1 - 1e-9, P.sf(v - 1) / P.sf(v))]
    for x, nudge, ratio in ends:
        q = approx.cdf(x=x, delta=1) * nudge  # just inside, so the VaR is v
        exact = lam * ratio
        assert approx.ppf(q, delta=1) == v
        es = approx.expected_shortfall(q, backend="Gordy", delta=1)
        np.testing.assert_allclose(es, exact, rtol=5e-4)


def test_gordy_es_creditrisk_plus():
    """The lattice ES of the CreditRisk+ portfolio against the FFT."""
    v, p, W, var = portfolio()
    pmf = creditrisk_plus_pmf(v, p, W, var, 2**12)
    approx = spa.UnivariateSaddlePointApprox(spa.creditrisk_plus(v, p, W, var))
    es = approx.expected_shortfall(0.99, backend="Gordy", delta=1)
    np.testing.assert_allclose(es, exact_var_es(pmf, 0.99)[1], rtol=3e-2)


def test_gordy_es_cache_and_errors():
    approx = spa.UnivariateSaddlePointApprox(spa.gamma(a=2.0))
    approx.expected_shortfall(0.9, backend="Gordy")
    assert hasattr(approx, "_size_biased_approx_cache")
    approx.clear_cache()
    assert not hasattr(approx, "_size_biased_approx_cache")
    with pytest.raises(ValueError):
        approx.expected_shortfall(0.1, tail="lower", backend="Gordy")
    with pytest.raises(ValueError):
        approx.expected_shortfall(0.9, delta=1)
    with pytest.raises(ValueError):
        approx.expected_shortfall(0.9, backend="Gordy", correction=1)
    with pytest.raises(ValueError):
        spa.UnivariateSaddlePointApprox(spa.norm()).expected_shortfall(0.9, backend="Gordy")


def _bernoulli_sum(v, p):
    """The cgf of sum_i v_i B_i, with independent B_i ~ Bernoulli(p), with four derivatives."""
    logit = np.log(p) - np.log1p(-p)

    def cumulant(t, k):
        w = 1 / (1 + np.exp(-(np.multiply.outer(np.asarray(t, dtype=float), v) + logit)))
        kappa = [w, w * (1 - w), w * (1 - w) * (1 - 2 * w), w * (1 - w) * (1 - 6 * w * (1 - w))]
        return (kappa[k - 1] * v**k).sum(-1)

    return spa.UnivariateCumulantGeneratingFunction(
        lambda t: np.logaddexp(np.log1p(-p), np.log(p) + np.multiply.outer(t, v)).sum(-1),
        dK=lambda t: cumulant(t, 1),
        d2K=lambda t: cumulant(t, 2),
        d3K=lambda t: cumulant(t, 3),
        d4K=lambda t: cumulant(t, 4),
    )


@pytest.mark.slow
def test_kwok_zheng_table_5_2():
    """
    Kwok and Zheng (2018), Table 5.2, the Vasicek model: VaR (5.32) and Gordy's ES (5.33),
    conditional on the factor and averaged over it, against the exact values and the table.
    The table, its Monte Carlo column included, is up to 0.2% below the exact values.
    """
    v, p, rho, levels = np.arange(1, 101.0), 0.1, 0.2, np.array([0.99, 0.95, 0.9])
    z, wz = np.polynomial.hermite_e.hermegauss(64)
    wz = wz / wz.sum()
    pz = sps.norm.cdf((sps.norm.ppf(p) - np.sqrt(rho) * z) / np.sqrt(1 - rho))
    grid = np.linspace(0, v.sum(), 20001)
    sf, tail, pmf = np.zeros_like(grid), np.zeros_like(grid), np.zeros(int(v.sum()) + 1)
    t = np.concatenate([-np.geomspace(2, 1e-5, 200), np.geomspace(1e-5, 1, 400)])
    for pj, wj in zip(pz, wz):
        cgf = _bernoulli_sum(v, pj)
        for out, c, factor in ((sf, cgf, 1.0), (tail, spa.size_biased(cgf), cgf.dK0)):
            x = np.asarray(c.dK(t))
            with np.errstate(all="ignore"):
                s = 1 - np.asarray(spa.UnivariateSaddlePointApprox(c).cdf(t=t))
            ok = np.isfinite(x) & np.isfinite(s)
            out += wj * factor * np.interp(grid, x[ok], s[ok], left=1, right=0)
        f = np.zeros_like(pmf)  # exact: add one obligor at a time
        f[0] = 1
        for e in v.astype(int):
            f[e:], f[:e] = (1 - pj) * f[e:] + pj * f[:-e], (1 - pj) * f[:e]
        pmf += wj * f
    var = np.array([np.interp(-(1 - q), -sf, grid) for q in levels])
    es = np.interp(var, grid, tail) / (1 - levels)
    exact = np.array([exact_var_es(pmf, q) for q in levels])
    np.testing.assert_allclose(var, exact[:, 0], rtol=2e-4)
    np.testing.assert_allclose(es, exact[:, 1], rtol=2e-4)
    np.testing.assert_allclose(var, [2080.75, 1428.64, 1126.03], rtol=1e-3)
    np.testing.assert_allclose(es, [2427.47, 1826.93, 1543.95], rtol=3e-3)
