"""The saddle point equation and the cdf at, near and beyond the ends of a bounded support."""

import itertools
import subprocess
import sys

import numpy as np
import pytest
import scipy.stats as sps

from spapprox import (
    Domain,
    MixtureSaddlePointApprox,
    MultivariateCumulantGeneratingFunction,
    UnivariateCumulantGeneratingFunction,
    UnivariateSaddlePointApprox,
    UnivariateSaddlePointApproxMean,
    binomial,
    exponential,
    gamma,
    inverse_gaussian,
    poisson,
    size_biased,
    univariate_empirical,
    univariate_sample_mean,
)

BACKENDS = [{}, {"backend": "BN"}, {"order": 2}]

_OUTSIDE_SUPPORT_SCRIPT = """
import numpy as np
import spapprox as spa

x = np.array([1.2, 2.4, 1.3, 1.3, 0.0, 1.0, 1.8, 0.8, 4.6, 1.4])
approx = spa.UnivariateSaddlePointApproxMean(spa.univariate_empirical(x), 10)
for v in (-1.0, 5.0, 1e6):
    assert np.isnan(approx.cgf.dK_inv(v)), v
    assert np.isnan(approx.pdf(x=v, normalize_pdf=False)), v
    assert approx.pdf(x=v, normalize_pdf=False, fillna=0) == 0, v
# A point without a saddle point does not spoil the others
pdf = approx.pdf(x=np.array([-1.0, 2.0, 5.0]), normalize_pdf=False)
assert np.isnan(pdf[[0, 2]]).all() and np.isclose(pdf[1], 0.5078, atol=1e-4), pdf
cdf = approx.cdf(x=np.array([-1.0, 2.0, 5.0]))
assert cdf[0] == 0 and 0 < cdf[1] < 1 and cdf[2] == 1, cdf
"""


def test_outside_support_terminates():
    # Run in a subprocess so a regression to an endless recursion fails instead of hanging
    try:
        res = subprocess.run(
            [sys.executable, "-c", _OUTSIDE_SUPPORT_SCRIPT],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("dK_inv did not terminate outside the support")
    assert res.returncode == 0, res.stderr


@pytest.fixture(scope="module")
def sign_flip():
    """The sign-flip statistic of Robinson (1982), and its exact support points."""
    a = np.array([1.2, 2.4, 1.3, 1.3, 1.0, 1.8, 0.8, 4.6, 1.4])
    signs = [2 * binomial(1, 0.5) - 1] * a.size
    cgf = MultivariateCumulantGeneratingFunction.from_univariate(*signs).ldot(a)
    return UnivariateSaddlePointApprox(cgf), a.sum()


@pytest.mark.parametrize("kwargs", BACKENDS)
def test_cdf_at_and_beyond_support_ends(sign_flip, kwargs):
    approx, m = sign_flip
    for x in (m, m + 0.1):
        assert approx.cdf(x=x, tail="upper", **kwargs) == 0
        assert approx.cdf(x=x, **kwargs) == 1
    assert approx.cdf(x=-m - 0.1, **kwargs) == 0
    assert approx.cdf(x=-m - 0.1, tail="upper", **kwargs) == 1
    # The smallest value has the probability of nine minus signs
    assert np.isclose(approx.cdf(x=-m, **kwargs), 0.5**9)
    assert np.isclose(approx.cdf(x=-m, tail="upper", **kwargs), 1 - 0.5**9)


@pytest.mark.parametrize("kwargs", BACKENDS)
def test_cdf_near_support_ends(sign_flip, kwargs):
    """
    The formulas diverge towards an atom at the end; the Chernoff bound stops them. The exact
    probability is 1/512 from the second largest value, m - 1.6, up to the largest, m.
    """
    approx, m = sign_flip
    d = np.array([1e-1, 1e-2, 1e-3, 1e-6, 1e-9, 1e-12])
    upper = approx.cdf(x=m - d, tail="upper", **kwargs)
    assert np.all((upper > 0) & (upper < 1.01 * 0.5**9)), upper
    np.testing.assert_allclose(upper[3:], 0.5**9, rtol=1e-3)
    np.testing.assert_allclose(approx.cdf(x=m - d, **kwargs), 1 - upper, atol=1e-12)
    np.testing.assert_allclose(approx.cdf(x=d - m, **kwargs), upper, rtol=1e-3)


@pytest.mark.parametrize("correction", [1, 2])
@pytest.mark.parametrize("order", [1, 2])
def test_lattice_cdf_at_support_ends(correction, order):
    dist = sps.binom(5, 0.3)
    approx = UnivariateSaddlePointApprox(binomial(5, 0.3))
    x = np.arange(-1, 7)
    kwargs = {"delta": 1, "correction": correction, "order": order}
    lower, upper = approx.cdf(x=x, **kwargs), approx.cdf(x=x, tail="upper", **kwargs)
    np.testing.assert_allclose(lower, dist.cdf(x), atol=0.02)
    np.testing.assert_allclose(upper, dist.sf(x), atol=0.02)
    assert lower[0] == 0 and np.all(lower[-2:] == 1)
    assert upper[0] == 1 and np.all(upper[-2:] == 0)
    if correction == 1:  # P(X > 4) = P(X = 5) exactly
        assert np.isclose(upper[5], 0.3**5)


@pytest.mark.parametrize("kwargs", BACKENDS)
def test_cdf_at_lower_end(kwargs):
    # An atom, as for the Poisson distribution at 0, or none, as for a continuous variable
    assert np.isclose(UnivariateSaddlePointApprox(poisson(2)).cdf(x=0, **kwargs), np.exp(-2))
    for cgf, lo in ((gamma(3), 0), (gamma(0.1) + 2, 2), (exponential(2) + gamma(3), 2)):
        approx = UnivariateSaddlePointApprox(cgf)
        assert approx.cdf(x=lo, **kwargs) == 0
        assert approx.cdf(x=lo, tail="upper", **kwargs) == 1
    # Just above the lower end the cdf keeps its relative accuracy
    cdf = UnivariateSaddlePointApprox(gamma(3)).cdf(x=1e-10, **kwargs)
    assert np.isclose(cdf, sps.gamma(3).cdf(1e-10), rtol=0.05, atol=0)


def test_cdf_atom_of_sample_mean():
    x = np.array([1.2, 2.4, 1.3, 1.3, 0.0, 1.0, 1.8, 0.8, 4.6, 1.4])
    approx = UnivariateSaddlePointApproxMean(univariate_empirical(x), 10)
    assert np.isclose(approx.cdf(x=0.0), 1e-10, rtol=1e-6, atol=0)
    assert approx.cdf(x=4.6, tail="upper") == 0


@pytest.mark.parametrize(
    "kwargs", [{}, {"normalize_pdf": False}, {"normalize_pdf": False, "order": 2}]
)
def test_pdf_at_support_ends(kwargs):
    """
    There is no saddle point at an end. With an atom there the density grows without bound
    towards it, and the solver used to stop at an arbitrary point with an arbitrary value.
    """
    rng = np.random.default_rng(3)
    for sample in (np.array([1.0, 2.0, 4.0, 7.5]), rng.exponential(size=50), rng.normal(size=20)):
        lo, hi = sample.min(), sample.max()
        mid = np.median(sample)
        for approx in (
            UnivariateSaddlePointApprox(univariate_empirical(sample)),
            UnivariateSaddlePointApproxMean(univariate_empirical(sample), 5),
        ):
            assert np.isnan(approx.pdf(x=lo, **kwargs))
            assert np.isnan(approx.pdf(x=hi, **kwargs))
            assert approx.pdf(x=hi, fillna=0, **kwargs) == 0
            pdf = approx.pdf(x=np.array([lo, mid, hi]), **kwargs)
            assert np.isnan(pdf[[0, 2]]).all()
            assert np.isclose(pdf[1], approx.pdf(x=mid, **kwargs))
    # Without an atom nothing changes: just above the end the density is as before
    approx = UnivariateSaddlePointApprox(gamma(3))
    assert np.isnan(approx.pdf(x=0, **kwargs))
    if "normalize_pdf" not in kwargs:
        assert np.isclose(approx.pdf(x=1e-10, **kwargs), sps.gamma(3).pdf(1e-10), rtol=1e-3)


def test_finite_limit_at_finite_domain_bound_is_no_support_end():
    """
    K' of a cgf that is not steep has a finite limit at a finite bound of the domain. Beyond it
    there is no saddle point, but the variable is unbounded, so the cdf is not 1 there.
    """
    cgf = UnivariateCumulantGeneratingFunction(
        lambda t: t**2 / 2, dK=lambda t: t, d2K=lambda t: 1 + 0 * t, domain=Domain(l=2)
    )
    approx = UnivariateSaddlePointApprox(cgf)
    assert np.isclose(approx.support()[1], 2)
    assert np.isnan(approx.cgf.dK_inv(2.5))
    assert np.isnan(approx.cdf(x=2.5))


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("tail", ["lower", "upper"])
def test_batched_mixture_cdf_is_a_probability(order, tail):
    """The mixture evaluates its components at once, with the same cap: one point, close to an
    end for some components, gave 8.1 at order 1 and -2947 at order 2."""
    mix = MixtureSaddlePointApprox.from_vasicek(
        np.arange(1.0, 9.0), np.full(8, 0.04), 0.3, nodes=24
    )
    means = [float(c.cgf.dK0) for c in mix.components]
    y = mix.cdf(np.quantile(means, [0.2, 0.5, 0.8]), order=order, tail=tail)
    assert np.all((y >= 0) & (y <= 1)), y


def test_support_with_numerical_derivatives():
    """At a huge t the numerical derivative of K rounds to 0, which is no end of the support."""
    approx = UnivariateSaddlePointApprox(UnivariateCumulantGeneratingFunction(lambda t: t**2 / 2))
    assert approx.support() == (-np.inf, np.inf)
    x = np.array([-1.0, 0.0, 2.0])
    np.testing.assert_allclose(approx.cdf(x=x), sps.norm.cdf(x), atol=1e-6)


PE_KWARGS = [{}, {"backend": "BW"}, {"order": 2}]


@pytest.fixture(scope="module")
def sign_flip_values(sign_flip):
    """The 512 equally likely values of the sign-flip statistic."""
    a = np.array([1.2, 2.4, 1.3, 1.3, 1.0, 1.8, 0.8, 4.6, 1.4])
    return np.array(list(itertools.product([-1, 1], repeat=a.size))) @ a


@pytest.mark.parametrize("shift", [0, 20, -20])
@pytest.mark.parametrize("kwargs", PE_KWARGS)
def test_partial_expectation_at_and_beyond_support_ends(sign_flip, kwargs, shift):
    approx, m = sign_flip
    approx = UnivariateSaddlePointApprox(approx.cgf + shift)
    lo, hi, atom = shift - m, shift + m, 0.5**9
    x = np.array([lo - 0.1, lo, hi, hi + 0.1])
    lower = np.array([0, lo * atom, shift, shift])
    np.testing.assert_allclose(approx.partial_expectation(x=x, **kwargs), lower, atol=1e-9)
    upper = approx.partial_expectation(x=x, tail="upper", **kwargs)
    np.testing.assert_allclose(upper, shift - lower, atol=1e-9)
    assert approx.partial_expectation(x=hi, tail="upper", **kwargs) == 0


@pytest.mark.parametrize("shift", [0, 20, -20])
@pytest.mark.parametrize("kwargs", PE_KWARGS)
def test_partial_expectation_near_support_ends(sign_flip, kwargs, shift):
    """172.7 at the maximum and 1.08 at 1e-6 below it, before the bounds; exact 0.0309."""
    approx, m = sign_flip
    approx = UnivariateSaddlePointApprox(approx.cgf + shift)
    lo, hi, atom = shift - m, shift + m, 0.5**9
    d = np.array([1e-6, 1e-9, 1e-12])
    upper = approx.partial_expectation(x=hi - d, tail="upper", **kwargs)
    np.testing.assert_allclose(upper, hi * atom, rtol=1e-3)
    lower = approx.partial_expectation(x=lo + d, **kwargs)
    np.testing.assert_allclose(lower, lo * atom, rtol=1e-3)
    for x, tail, y in ((hi - d, "lower", upper), (lo + d, "upper", lower)):
        other = approx.partial_expectation(x=x, tail=tail, **kwargs)
        np.testing.assert_allclose(other, shift - y, atol=1e-10)


@pytest.mark.parametrize("kwargs", PE_KWARGS)
def test_partial_expectation_is_possible(sign_flip, sign_flip_values, kwargs):
    """Between x P(X > x) and m P(X > x), with the cdf of the same order, up to the maximum."""
    approx, m = sign_flip
    x = np.concatenate([np.linspace(1, m - 0.01, 60), m - np.logspace(-3, -12, 10)])
    order = {"order": kwargs.get("order", 1)}
    sf = approx.cdf(x=x, tail="upper", **order)
    pe = approx.partial_expectation(x=x, tail="upper", **kwargs)
    assert np.all(pe >= x * sf - 1e-12)
    exact = np.array([np.mean(sign_flip_values * (sign_flip_values > v)) for v in x])
    assert np.all(np.abs(pe - exact) < 0.25), np.abs(pe - exact).max()


@pytest.mark.parametrize("kwargs", PE_KWARGS)
def test_partial_expectation_without_atom(kwargs):
    """The ends of a continuous variable carry no atom, and the bounds leave its values."""
    approx = UnivariateSaddlePointApprox(gamma(3) + 2)
    assert approx.partial_expectation(x=2.0, **kwargs) == 0
    assert np.isclose(approx.partial_expectation(x=2.0, tail="upper", **kwargs), 5)
    x = np.array([2.01, 2.5, 4.0, 5.0, 10.0, 30.0])
    exact = 3 * sps.gamma(4).sf(x - 2) + 2 * sps.gamma(3).sf(x - 2)
    np.testing.assert_allclose(
        approx.partial_expectation(x=x, tail="upper", **kwargs), exact, rtol=0.03
    )


@pytest.mark.parametrize("kwargs", PE_KWARGS)
def test_expected_shortfall_is_beyond_the_quantile(sign_flip, kwargs):
    approx, m = sign_flip
    order = {"order": kwargs.get("order", 1)}
    for q in (0.9, 0.99, 0.995, 0.998, 0.9985):
        var = approx.ppf(q, **order)
        es = approx.expected_shortfall(q, **kwargs)
        # Both NaN is allowed: the formula need not reach this level
        assert (np.isnan(var) and np.isnan(es)) or var * (1 - 1e-3) <= es <= m * (1 + 1e-3)


@pytest.mark.parametrize("mu", [1e-4, 0.5, 1, 100])
def test_inverse_gaussian_below_support(mu):
    """dK_inv is even in x by its formula, so the cdf at -x equalled that at x."""
    cgf = inverse_gaussian(mu)
    approx = UnivariateSaddlePointApprox(cgf)
    x = np.array([-2.0, -1.0, 0.0]) * mu
    assert approx.support() == (0, np.inf)
    assert np.all(np.isnan(cgf.dK_inv(x)))
    assert np.isnan(cgf.dK_inv(-mu)) and np.isclose(cgf.dK_inv(mu), 0)
    assert np.all(approx.cdf(x=x) == 0)
    assert np.all(approx.cdf(x=x, tail="upper") == 1)
    assert np.all(approx.pdf(x=x, normalize_pdf=False, fillna=0) == 0)


def _independent(*cgfs):
    return MultivariateCumulantGeneratingFunction.from_univariate(*cgfs)


@pytest.mark.parametrize(
    "make_cgf,support",
    [
        pytest.param(lambda ig: ig + 2, (2, np.inf), id="shift"),
        pytest.param(lambda ig: -1 * ig, (-np.inf, 0), id="negative"),
        pytest.param(lambda ig: ig + inverse_gaussian(2), (0, np.inf), id="sum"),
        pytest.param(lambda ig: univariate_sample_mean(ig, 5), (0, np.inf), id="mean"),
        pytest.param(lambda ig: size_biased(ig), (0, np.inf), id="size biased"),
        pytest.param(lambda ig: _independent(ig, gamma(2))[0], (0, np.inf), id="marginal"),
        pytest.param(
            lambda ig: _independent(ig, gamma(2)).ldot(np.array([1, 1])), (0, np.inf), id="ldot"
        ),
    ],
)
def test_support_of_transformed_inverse_gaussian(make_cgf, support):
    """
    K' tends to the end of the support like |t|^(-1/2), slowly. When the limit was not found,
    the support was infinite, and without an analytic dK_inv a point outside it raised.
    """
    approx = UnivariateSaddlePointApprox(make_cgf(inverse_gaussian(1)))
    np.testing.assert_allclose(approx.support(), support, atol=1e-8)
    lo, hi = support
    x, value = (lo - 1.0, 0) if np.isfinite(lo) else (hi + 1.0, 1)
    assert np.isnan(approx.cgf.dK_inv(x))
    assert approx.cdf(x=x) == value


# The Lugannani-Rice cdf at the mean, 1/2 + rho3 / (6 sqrt(2 pi)), exceeds 1 for all of these
VERY_SKEWED = [
    pytest.param(lambda: inverse_gaussian(10), sps.invgauss(10), id="inverse_gaussian(10)"),
    pytest.param(lambda: inverse_gaussian(100), sps.invgauss(100), id="inverse_gaussian(100)"),
    pytest.param(lambda: gamma(0.05), sps.gamma(0.05), id="gamma(0.05)"),
    pytest.param(lambda: gamma(0.01), sps.gamma(0.01), id="gamma(0.01)"),
]
AROUND_MEAN = np.array([0.1, 0.5, 0.9, 1 - 1e-6, 1, 1 + 1e-6, 1.1, 2, 5, 10, 30, 100])


@pytest.mark.parametrize("kwargs", BACKENDS)
@pytest.mark.parametrize("make_cgf,dist", VERY_SKEWED)
def test_cdf_of_very_skewed_variable(make_cgf, dist, kwargs):
    """The cdf of inverse_gaussian(100) at its mean was 2.495, and -47.4 with order=2."""
    approx = UnivariateSaddlePointApprox(make_cgf())
    x = dist.mean() * AROUND_MEAN
    lower, upper = approx.cdf(x=x, **kwargs), approx.cdf(x=x, tail="upper", **kwargs)
    for y in (lower, upper):
        assert np.all((y >= 0) & (y <= 1)), y
    np.testing.assert_allclose(lower + upper, 1, atol=1e-10)
    # Around the mean it has a nonnormal base, exact for these, without a jump at the mean
    near = np.abs(AROUND_MEAN - 1) < 0.01
    exact = kwargs.get("backend") != "BN"
    np.testing.assert_allclose(lower[near], dist.cdf(x[near]), atol=1e-6 if exact else 0.13)
    backend = "auto" if exact else "BN"
    np.testing.assert_allclose(lower[near], approx.cdf(x=x[near], backend=backend), atol=1e-10)
    assert approx.cdf(x=float(dist.mean()), **kwargs) == lower[4]


def test_second_order_falls_back_where_its_term_is_large():
    """
    A possible but wrong probability: 0.558 for the cdf at 50, exact 0.956, against Markov's
    inequality P(X >= x) <= mu / x. The partial expectation was 22.1, above the mean of 10.
    """
    approx, dist = UnivariateSaddlePointApprox(inverse_gaussian(10)), sps.invgauss(10)
    assert approx.cdf(x=50.0, order=2) == pytest.approx(dist.cdf(50), abs=0.05)
    assert approx.partial_expectation(x=50.0, tail="upper", order=2) <= 10
    for make_cgf, dist in [p.values for p in VERY_SKEWED] + [
        (lambda: inverse_gaussian(4), sps.invgauss(4)),
        (lambda: gamma(0.1), sps.gamma(0.1)),
    ]:
        approx, mu = UnivariateSaddlePointApprox(make_cgf()), dist.mean()
        x = np.concatenate([mu * np.geomspace(0.05, 200, 60), dist.ppf([0.3, 0.6, 0.9, 0.99])])
        first, second = approx.cdf(x=x, backend="LR"), approx.cdf(x=x, order=2)
        assert np.all(1 - second <= mu / x + 1e-12)
        exact = dist.cdf(x)
        assert np.max(np.abs(second - exact)) <= np.max(np.abs(first - exact)) + 0.02
        np.testing.assert_allclose(second + approx.cdf(x=x, order=2, tail="upper"), 1, atol=1e-9)
        assert np.all(approx.partial_expectation(x=x, tail="upper", order=2) <= mu * (1 + 1e-9))


def test_second_order_is_kept_where_it_is_better():
    """The fallback leaves moderately skewed variables alone, in the far tails as well."""
    for cgf, dist in [
        (inverse_gaussian(1), sps.invgauss(1)),
        (gamma(0.5), sps.gamma(0.5)),
        (gamma(3), sps.gamma(3)),
    ]:
        approx = UnivariateSaddlePointApprox(cgf)
        q = np.array([1e-8, 1e-3, 0.1, 0.4, 0.9, 0.99, 1 - 1e-5])
        t = approx.cgf.dK_inv(dist.ppf(q))
        np.testing.assert_allclose(approx.cdf(t=t, order=2), approx._smooth_cdf(t, order=2))


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("correction", [1, 2])
def test_lattice_cdf_of_very_skewed_variable(order, correction):
    approx = UnivariateSaddlePointApprox(poisson(0.01))
    x = np.arange(4)
    for tail in ("lower", "upper"):
        y = approx.cdf(x=x, delta=1, correction=correction, order=order, tail=tail)
        assert np.all((y >= 0) & (y <= 1)), y


@pytest.mark.parametrize("kwargs", PE_KWARGS)
@pytest.mark.parametrize("make_cgf,dist", VERY_SKEWED)
def test_partial_expectation_of_very_skewed_variable(make_cgf, dist, kwargs):
    """
    E[X 1{X > x}] is at least x P(X > x), and at most the mean. For inverse_gaussian(100) it was
    -149.5 at the mean.
    """
    approx = UnivariateSaddlePointApprox(make_cgf())
    mu = dist.mean()
    x = mu * AROUND_MEAN[AROUND_MEAN < 3]
    upper = approx.partial_expectation(x=x, tail="upper", **kwargs)
    order = {"order": kwargs.get("order", 1)}
    assert np.all(upper >= x * approx.cdf(x=x, tail="upper", **order) - 1e-9 * mu), upper
    assert np.all(upper <= mu * (1 + 1e-9)), upper
    lower = approx.partial_expectation(x=x, **kwargs)
    np.testing.assert_allclose(lower + upper, mu, rtol=1e-9)
    # No jump at the mean
    near = np.abs(x / mu - 1) < 0.01
    np.testing.assert_allclose(upper[near], upper[near][0], rtol=1e-3)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("tail", ["lower", "upper"])
def test_batched_mixture_cdf_of_very_skewed_components(order, tail):
    """The batched path gives what the components give one by one, at their means too."""
    exposures = np.array([1.0, 1.0, 1.0, 1.0, 200.0])
    mix = MixtureSaddlePointApprox.from_vasicek(exposures, np.full(5, 0.002), 0.2, nodes=8)
    x = np.concatenate([[float(c.cgf.dK0) for c in mix.components], [0.05, 0.7, 3.0, 50.0]])
    y = mix.cdf(x, order=order, tail=tail)
    assert np.all((y >= 0) & (y <= 1)), y
    single = sum(
        p * c.cdf(x=x, order=order, tail=tail) for p, c in zip(mix.weights, mix.components)
    )
    np.testing.assert_allclose(y, single, atol=1e-7)
