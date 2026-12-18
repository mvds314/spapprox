# Plan: CreditRisk+, Gordy's expected shortfall, and the rest of Kwok's chapter 5

Status: done (steps 1-5, branch `feature/creditrisk-plus`), with corrections, see "Outcome" at
the end; "Later" is open. Builds on `docs/mixture_compound_plan.md` (`compound`) and
`docs/expected_shortfall_plan.md`, whose "Open" list this plan picks up.

Goal: the loss distribution of a CreditRisk+ portfolio from its cgf, with VaR and expected
shortfall, including Gordy (2004)'s expected shortfall and the coherent ES of a lattice loss,
plus Kwok and Zheng's Table 5.2.

## Sources

- Kwok and Zheng (2018), Saddlepoint Approximation Methods in Financial Engineering, sections
  5.1.1 (CreditRisk+, (5.4)-(5.8)), 5.2.1 ((5.23), discrete ES), 5.2.3 ((5.32)-(5.34), Gordy).
  Skill `kwok-saddlepoint-finance`; the PDF is in the books folder.
- Gordy (2002), Saddlepoint approximation of CreditRisk+, J. Banking & Finance 26.
- Acerbi and Tasche (2002), On the coherence of expected shortfall.
- Huang, Oosterlee and van der Weide (2007), Example 2 (Table 5.2's portfolio).

## A correction to `docs/TODO.md`

The TODO files Table 5.2 under CreditRisk+. It is not: Table 5.2 is the Vasicek (Gaussian
copula) model again, Huang et al.'s Example 2, with `n = 100` obligors, exposures
`1, 2, ..., 100`, default probability 0.1 and asset correlation 0.2. Kwok and Zheng give no
CreditRisk+ numbers, so CreditRisk+ needs its own exact reference (below). Their Table 5.2:

| alpha | VaR (5.32) | VaR MC | ES (5.33) | ES (5.22a) | ES (5.22c) | ES MC |
|---|---|---|---|---|---|---|
| 99% | 2080.75 | 2079.96 | 2427.47 | 2427.15 | 2427.46 | 2427.55 |
| 95% | 1428.64 | 1428.51 | 1826.93 | 1826.70 | 1826.92 | 1827.26 |
| 90% | 1126.03 | 1125.88 | 1543.95 | 1543.76 | 1543.94 | 1544.08 |

## CreditRisk+ is a sum of compound sums

With sector factors `X_m ~ Gamma(alpha_m, beta_m)` (mean `nu_m`, variance `sigma_m^2`), loadings
`w_im` (`sum_m w_im = 1`, `w_i0` idiosyncratic), default probabilities `p_i` and integer
exposures `v_i`, the pgf is (5.8)

    F(z) = exp(mu_0 (P_0(z) - 1)) prod_m ((1 - Q_m) / (1 - Q_m P_m(z)))^alpha_m,

`mu_m = sum_i w_im p_i`, `P_m(z) = sum_i w_im p_i z^v_i / mu_m`,
`Q_m = sigma_m^2 / (sigma_m^2 + nu_m)`. Read as cgfs with `z = e^t`:

- sector `m`: a negative binomial count (`r = alpha_m`, `p = 1 - Q_m`: a gamma-mixed Poisson)
  of losses drawn from the discrete severity `P_m`, i.e. `compound(negative_binomial(alpha_m,
  1 - Q_m), discrete(v, w_m p / mu_m))`;
- idiosyncratic: `compound_poisson(mu_0, discrete(v, w_0 p / mu_0))`;
- the portfolio: their sum. The sector factors are independent, and so is the idiosyncratic
  part, so the cgfs add.

So the factory is a few lines on top of `compound`. The domain comes out of
`_compound_domain` (bisection on `K_{P_m}(t) < -log Q_m`), and the loss is a lattice variable
with span `gcd(v_i)`.

## Step 1: `discrete(values, probs)` factory

The cgf of a finite discrete distribution, `K(t) = log sum_j p_j exp(t v_j)`, with analytic
derivatives as tilted moments (the same code shape as `univariate_empirical`, with weights).
Also useful outside credit. Validation: probabilities positive and summing to one; values
finite. Domain: all of R. Lattice: the user passes `delta = gcd`.

Tests: moments against scipy's `rv_discrete`; equals `univariate_empirical` for equal weights.

## Step 2: `creditrisk_plus(...)` factory

```python
spa.creditrisk_plus(exposures, pd, loadings, sector_var, sector_mean=1)
```

- `exposures` `(n,)` integers, `pd` `(n,)`, `loadings` `(n, M)` (the idiosyncratic weight is
  `1 - loadings.sum(1)`, must be `>= 0`), `sector_var` `(M,)`. Returns the cgf of the loss in
  exposure units.
- Built as the sum of compound sums above. Sectors with no loading are skipped.

Exact reference: the pgf (5.8) on the unit circle and an inverse FFT, `A_l = ifft(F(omega^k))`,
on a grid of length `N = 2^k` beyond the 1e-12 quantile (alias error below that). This is
cleaner than Panjer's recursion, which Kwok and Zheng note is unstable in the far tail. The
reference lives in the tests (and the example), not the package.

Tests (`tests/test_creditrisk_plus.py`):

- One sector, no idiosyncratic part, all exposures 1: a negative binomial. Exact.
- Two sectors and an idiosyncratic part on a 100-obligor portfolio with exposures 1..10:
  lattice cdf (`delta=1`) and pmf against the FFT, rtol about 2e-2 in the body and 1e-2 in the
  upper tail (to be set after a first run, as for the compound tests).
- Domain bound against the root of `Q_m P_m(e^t) = 1`.

## Step 3: Gordy's expected shortfall

`ES_q = mu / (1 - q) P(L~ > VaR_q)`, where `L~` has the size-biased density `l f(l) / mu` and
cgf `K~(t) = K(t) + log K'(t) - log K'(0)` (Kwok and Zheng (5.33)-(5.34)). It needs only a tail
probability, so it works with the lattice continuity corrections as they are.

- `cgf_base._size_biased(cgf)`, public as `spa.size_biased(cgf)`: `K~' = K' + K''/K'`,
  `K~'' = K'' + K'''/K' - (K''/K')^2`,
  `K~''' = K''' + K''''/K' - 3 K'' K'''/K'^2 + 2 (K''/K')^3`; `K~''''` by the class's
  fallback (difference of `d3K`). Domain: that of `K`, intersected with `K' > 0`. Requires a
  positive mean; for a variable with mass below 0 the size-biased "density" is not a density:
  raise if `K'(0) <= 0`, and document that the variable should be nonnegative.
- `UnivariateSaddlePointApprox.expected_shortfall(q, backend="Gordy", delta=None)`: upper tail
  only (`tail="lower"` raises). The `L~` approximation object is built once and cached
  (`_size_biased_approx_cache`, so `clear_cache` finds it).

Tests: the size-biased `gamma(a, s)` is `gamma(a + 1, s)`, so `size_biased` can be checked
exactly, and Gordy's ES of a gamma loss is off only by the Lugannani-Rice error of a gamma
cdf. Then compare with the existing Martin, BW and order-2 ES on the quadratic form of
`examples/example_expected_shortfall.py` (exact ES known), and on the CreditRisk+ portfolio
against the FFT.

## Step 4: the coherent ES of a lattice loss (5.23)

`ES_q = (E[L 1{L >= VaR}] + VaR (q - P(L < VaR))) / (1 - q)` for an integer loss with VaR the
lattice quantile. With Gordy's form, `E[L 1{L >= v}] = mu P(L~ >= v)`, the lattice tail of
`L~` at `v`, so the lattice ES needs no lattice partial expectation:

- `expected_shortfall(q, backend="Gordy", delta=1)`: lattice `ppf` for `v`, `P(L < v)` from
  the lattice cdf at `v - delta`, `P(L~ >= v)` likewise. First pin down the package's lattice
  cdf convention (`cdf(x, delta)` is `P(X <= x)`? check `_lattice_u`) and test it on a
  Poisson, where everything is exact.
- `MixtureSaddlePointApprox.expected_shortfall` already applies Acerbi-Tasche for its atoms;
  no change there.

## Step 5: Table 5.2 and the example

- `examples/example_credit_portfolio_es.py`: add Table 5.2's portfolio (a function parameter;
  the script prints both tables). Mark the second run as the slower one.
- `tests/test_examples.py` runs the script; add one `slow` test comparing VaR and ES at 99%,
  95%, 90% with Table 5.2's (5.32) and (5.33) columns, rtol 1e-3.
- `examples/example_creditrisk_plus.py`: a two-sector portfolio: exact (FFT) vs saddle point
  loss distribution, VaR, ES by Martin, BW, order 2 and Gordy, the lattice ES (5.23), and the
  Panjer failure mode Kwok and Zheng mention (optional: show negative probabilities from a
  naive Panjer recursion in the far tail).

## Later

- Risk contributions in CreditRisk+ (Kwok and Zheng 5.2.2; Gordy 2002): `E[D_i | L = VaR]` from
  the derivative of `K` in the exposure of obligor `i`. Done: `creditrisk_plus_tilted_mean` with
  the univariate `var_contributions` and `es_contributions`, see
  `docs/es_contributions_plan.md`.
- Compound gamma sector factors (Ebmeyer, 2005), sector correlation (Giese, 2003). Done:
  `creditrisk_plus(..., background_var=s0)` and the same argument of
  `creditrisk_plus_tilted_mean`. Model: a common gamma factor `Y` with mean 1 and variance
  `s0`; given `Y` the relative sector factors are independent gamma with mean `Y` and variance
  `s_m^2 Y` (a zero-variance sector is `Y` itself); the idiosyncratic part stays independent.
  So `Var S_m = s_m^2 + s0` and `Cov(S_k, S_m) = s0` for every pair. The cgf is
  `mu_0 (P_0 - 1) - log(1 - s0 Lambda) / s0`, `Lambda` the sector part of the independent
  model; derivatives and tilted means by the chain rule. Neither Giese (2003) nor Ebmeyer
  (2005) was at hand: the secondary literature describes Giese's compound gamma model as giving
  a uniform covariance across sectors, which this model does, but its definition was not checked
  against the original. Checks: an FFT of the pgf (`background_pmf_and_numerators` in
  `tests/test_creditrisk_plus.py`) against the cumulants, a Monte Carlo simulation of the model
  as stated (mean, variance, tails and the sector covariances 0.5 within simulation error), and
  the lattice VaR and contributions against the FFT: order 2 ES contributions 1.5-1.9%, VaR
  contributions 3-7%, as without background factor. Pair-specific correlations: load obligors
  on a shared sector next to their own (the "hidden gamma" structure is linear like this).

## Outcome

Built as planned: `spa.discrete` (shares its code with `univariate_empirical`),
`spa.creditrisk_plus`, `spa.size_biased`, and `expected_shortfall(backend="Gordy", delta=None,
correction=None)` with the coherent lattice ES; tests in `tests/test_creditrisk_plus.py`, the new
`examples/example_creditrisk_plus.py`, and Table 5.2 in `examples/example_credit_portfolio_es.py`.
Corrections to the plan above:

- **The sign in (5.23).** The coherent ES of Acerbi and Tasche is
  `(E[L 1{L >= v}] - v (q - P(L < v))) / (1 - q)`, with a minus: it must run from
  `E[L | L >= v]` at `q = P(L < v)` to `E[L | L > v]` at `q = P(L <= v)`. The plan had a plus,
  and so had the exact column of `example_credit_portfolio_es.py` (Table 5.1), which made its ES
  fall as `q` rose for a Poisson. With the sign fixed the saddle point ES of Table 5.1 is within
  0.2% of the exact coherent ES at all three levels (before: "between two exact columns 0.5-4%
  apart"). `MixtureSaddlePointApprox.expected_shortfall` had it right.
- **`Q_m`.** With the intensity `p_i (w_i0 + sum_m w_im X_m / nu_m)`, the gamma mixing gives
  `Q_m = s_m^2 mu_m / (1 + s_m^2 mu_m)`, `s_m^2 = sigma_m^2 / nu_m^2`, and `alpha_m = 1 / s_m^2`,
  not `sigma_m^2 / (sigma_m^2 + nu_m)`; the FFT reference and the cumulants confirm it. Only the
  relative variance matters, so `sector_mean` only rescales `sector_var`. `pd` must lie in
  [0, 1].
- **Table 5.2 is not reproduced to 1e-3, and should not be.** The exact values (one obligor at a
  time per Gauss-Hermite node) are VaR 2082, 1429, 1126 and coherent ES 2432.87, 1828.42,
  1544.79. The saddle point gives 2082.00, 1428.92, 1126.16 and 2432.73, 1828.41, 1544.84: within
  0.01%. Kwok and Zheng's (5.32)/(5.33), and their Monte Carlo column, are up to 0.2% lower
  (ES 2427.47 at 99%). The slow test checks the exact values to 2e-4 and the table to 3e-3.
- **Accuracy on CreditRisk+ portfolios.** With exposures 1 to 20 the exact pmf ripples, and the
  lattice tail probability is 2-5% off in the body, 2-3% in the tail (order 2: up to 1.5%). On
  the example's portfolio the first-order lattice VaR is one unit low at 95% and 99%, where the
  exact tail sits only 1.2-1.4% above `1 - q`; order 2 gets it right. Gordy's lattice ES is
  0.9-1.4% high (order 2: 0.1-0.8%), while the continuous BW and order-2 Martin ES are within
  0.3% there. On a Poisson, Gordy's lattice ES is within 5e-4 (order 2: 5e-5).
- Not done: the Panjer failure mode in the example (optional in step 5).
- Later: `creditrisk_plus` no longer builds `compound` layers. It evaluates `log F(e^t)` and its
  first four derivatives in closed form, from the sums `sum_i w_im p_i v_i^j e^{t v_i}`, for all
  sectors in one matrix product, and caches the last `t`. It equals the compound sum to 1e-12
  (`test_creditrisk_plus_is_sum_of_compounds`). `es_contributions(backend="Gordy")` on the
  100 obligor test portfolio fell from 25 s to 3.5 s per point, and
  `examples/example_creditrisk_plus.py` from 31 s to 9 s, with the same output.
