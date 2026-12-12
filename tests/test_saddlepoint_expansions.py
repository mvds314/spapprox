"""Cross-check against saddlepoint-expansions (Broda and Kan), a Python port of the Julia package
SaddlepointExpansions.jl, without depending on it.

The reference values are copied from its test suite, ``tests/reference_values.csv`` of
saddlepoint-expansions 0.3.0 (MIT license), computed with the Julia package. The order is the
number of terms in their expansions. Where both packages use the same formula, they agree to
rounding:

- the density, orders 1 and 2, univariate, multivariate and lattice;
- the unnormalized double saddle point (conditional) density, order 1;
- the orthant probability of Kolassa (2003), order 1, our ``backend="Kolassa"``.

Their tail probabilities of order 1 and 2 are other formulas than our Lugannani-Rice and
Daniels (1987) cdfs, and are not compared here; see ``docs/TODO.md``.
"""

import numpy as np
import pytest

from spapprox import (
    BivariateSaddlePointApprox,
    MultivariateCumulantGeneratingFunction,
    MultivariateSaddlePointApprox,
    UnivariateSaddlePointApprox,
    exponential,
    gamma,
    multivariate_sample_mean,
    noncentral_chi2,
    poisson,
)

RTOL = 1e-10


def _exponential_sums(n, shift=None):
    # Their exponential_sums_cgf(A, n, shift): the mean of n copies of A^T U + shift, U three
    # independent unit exponentials, A = [[1, 0], [1, 1], [0, 1]]
    cgf = MultivariateCumulantGeneratingFunction.from_univariate(
        *[exponential() for _ in range(3)]
    ).ldot([[1.0, 1, 0], [0, 1, 1]])
    cgf = multivariate_sample_mean(cgf, n)
    return cgf if shift is None else cgf + np.asarray(shift)


def _common_component(df, nc):
    # Their common_component_cgf(m, lam): Q_j = X_j + X_0, X_i noncentral chi-squared
    d = len(df) - 1
    cgf = MultivariateCumulantGeneratingFunction.from_univariate(
        *[noncentral_chi2(df=m, nc=lam) for m, lam in zip(df, nc)]
    )
    return cgf.ldot(np.hstack([np.eye(d), np.ones((d, 1))]))


def _gamma_sums(a, L):
    return MultivariateCumulantGeneratingFunction.from_univariate(
        *[gamma(a=ai) for ai in a]
    ).ldot(L)


@pytest.mark.parametrize(
    "cgf,x,expected",
    [
        pytest.param(gamma(a=5), 8.0, [0.058213210094077754, 0.057242989925843119], id="gamma"),
        pytest.param(gamma(a=3), 6.0, [0.045869708907803682, 0.044595550327031358], id="gamma3"),
        pytest.param(
            noncentral_chi2(df=10, nc=5), 25.0, [0.01604353279892224, 0.015774209810221648],
            id="ncx2",
        ),
        pytest.param(
            noncentral_chi2(df=5, nc=10), 30.0, [0.007190543693714615, 0.007064062798810597],
            id="ncx2b",
        ),
    ],
)
def test_univariate_density(cgf, x, expected):
    spa = UnivariateSaddlePointApprox(cgf)
    got = [spa.pdf(x=x, normalize_pdf=False, order=k) for k in (1, 2)]
    assert np.allclose(got, expected, rtol=RTOL, atol=0)


def test_lattice_density():
    spa = UnivariateSaddlePointApprox(poisson(5.0))
    got = spa.pdf(x=11, delta=1.0, normalize_pdf=False)
    assert got == pytest.approx(0.0083048372427465787, rel=RTOL)


@pytest.mark.parametrize(
    "cgf,x,expected",
    [
        pytest.param(
            _exponential_sums(5), [3.0, 3.0], [0.067230555034033634, 0.068781311371643214],
            id="expsum2",
        ),
        pytest.param(
            _common_component([15, 20, 10], [5, 10, 8]), [55.0, 70.0],
            [0.00014821789628864147, 0.00014832612550146499], id="bqf",
        ),
    ],
)
def test_multivariate_density(cgf, x, expected):
    spa = MultivariateSaddlePointApprox(cgf)
    got = [spa.pdf(x=x, normalize_pdf=False, order=k) for k in (1, 2)]
    assert np.allclose(got, expected, rtol=RTOL, atol=0)


@pytest.mark.parametrize(
    "cgf,x,expected",
    [
        pytest.param(
            _gamma_sums([16, 16], [[1.0, 0], [1, 1]]), [19.0, 32.0], 0.082455549744409662,
            id="cond_beta2_pos",
        ),
        pytest.param(
            _gamma_sums([16, 16], [[1.0, 0], [1, 1]]), [12.0, 32.0], 0.053571550765793709,
            id="cond_beta2_neg",
        ),
        pytest.param(
            _gamma_sums([16, 32, 8], [[1.0, 0, 0], [1, 1, 1], [0, 1, 0]]), [18.0, 56.0, 32.0],
            0.13493586030342236, id="cond_beta3",
        ),
        pytest.param(
            _common_component([15, 20, 10], [5, 10, 8]), [55.0, 50.0], 0.0087546466861203182,
            id="cond_bqf",
        ),
    ],
)
def test_conditional_density(cgf, x, expected):
    spa = MultivariateSaddlePointApprox(cgf)
    got = spa.conditional_pdf(x[0], x[1:], i=0, normalize_pdf=False)
    assert got == pytest.approx(expected, rel=RTOL)


@pytest.mark.parametrize(
    "cgf,x,expected",
    [
        pytest.param(
            _exponential_sums(10, [-2.0, -2.0]), [-0.5, -0.5], 0.041979374950676336,
            id="wang_Flow",
        ),
        pytest.param(
            _exponential_sums(10, [-2.0, -2.0]), [-1.0, 2.0], 0.0034474985359088939,
            id="wang_Flow2",
        ),
    ],
)
def test_orthant_lower(cgf, x, expected):
    got = BivariateSaddlePointApprox(cgf).cdf(x=x, backend="Kolassa")
    assert got == pytest.approx(expected, rel=RTOL)


@pytest.mark.parametrize(
    "cgf,x,expected",
    [
        pytest.param(_exponential_sums(5), [3.0, 3.0], 0.021423431437366757, id="kl_F33"),
        pytest.param(_exponential_sums(5), [2.5, 3.0], 0.040447143653014522, id="kl_Fbdry"),
        pytest.param(_exponential_sums(5), [6.0, 7.0], 2.3566180451538023e-08, id="kl_Ffar"),
        pytest.param(
            _common_component([15, 20, 10], [5, 10, 8]), [55.0, 70.0], 0.011042821475933433,
            id="bqf_F",
        ),
        pytest.param(
            _common_component([15, 20, 25, 10], [5, 10, 0, 8]), [80.0, 95.0, 100.0],
            1.2113425210804266e-06, id="tri_F",
        ),
        pytest.param(
            _common_component([15, 20, 25, 10], [5, 10, 0, 8]), [55.0, 70.0, 75.0],
            0.0012017653934372991, id="tri_Fie",
        ),
    ],
)
def test_orthant_upper(cgf, x, expected):
    # P(X >= x) = P(-X <= -x); inclusion-exclusion over lower orthants would cancel badly
    d = len(x)
    cgf = cgf.ldot(-np.eye(d))
    spa = BivariateSaddlePointApprox(cgf) if d == 2 else MultivariateSaddlePointApprox(cgf)
    got = spa.cdf(x=-np.asarray(x), backend="Kolassa")
    assert float(np.squeeze(got)) == pytest.approx(expected, rel=RTOL)
