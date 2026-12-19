# Speed and robustness against saddlepoint-expansions

Follow-up of the `docs/TODO.md` item "compare speed and robustness, e.g. close to the domain
boundary and for dependent components, where our numerical derivatives are weakest", under
"Compare with saddlepoint-expansions". The accuracy cross-check against their reference values
is `tests/test_saddlepoint_expansions.py`; this one runs both packages side by side.

Script: `benchmarks/compare_saddlepoint_expansions.py` (needs `pip install
saddlepoint-expansions==0.3.0`, which is not a dependency; about 25 minutes). Run on
2026-12-18, spapprox 26.12.37, saddlepoint-expansions 0.3.0, Python 3.14, one core.

spapprox runs twice: with the exact derivatives of its factories ("exact"), and with `K` alone,
so its derivatives are numerical (numdifftools, the default; "num"). saddlepoint-expansions
always differentiates `K` by Taylor-mode automatic differentiation. All errors are relative,
against scipy or one-dimensional integrals. "fail" means NaN.

## Summary

1. **Speed, univariate:** with exact derivatives we are about 200 times faster over a curve
   (100 points: 2 ms against 360-430 ms), as everything is vectorized; one point per call,
   0.7 ms against 4 ms. With numerical derivatives we are two to three times slower than they
   are (0.8-0.9 s).
2. **Far upper tail:** they compute `P(X >= x)` directly and keep their accuracy to 1e-40 and
   beyond. Our univariate cdf had no upper tail form, so `1 - cdf` was lost to rounding below
   about 1e-16 (it returns 0). The one real gap in the univariate case; since closed by
   `cdf(x, tail="upper")` (order 2: 6e-4 at 1e-20 and 1e-40 for the gamma, theirs 5e-4; 3e-5
   and 2e-5 for the noncentral chi-square, theirs 7e-5 and 4e-5). The script now uses it; the tables below are from the first
   run, with `1 - cdf`.
3. **Univariate accuracy:** our Lugannani-Rice order 1 and theirs are alike (both 2-3% far in the
   lower tail); our order 2 is the more accurate in 11 of 14 cells, by a factor 1.3 to 75.
4. **Numerical derivatives, univariate:** order 1 is as accurate as with exact derivatives
   everywhere. Order 2 breaks down far in the lower tail, where it needs `d4K` at a saddle point
   that runs off to minus infinity: at 1e-12 the error is 22% (gamma) and 1% (noncentral
   chi-square), against 2.5e-4 and 5e-4 with exact derivatives. Automatic differentiation has no
   such problem.
5. **Dependent components, orthant probabilities:** our `Kolassa` backend is their order 1, to
   all digits shown (as `tests/test_saddlepoint_expansions.py` pins). Their order 2 is 10-500
   times more accurate than both our backends at correlation 0.8 and 0.95; at 0.2 it is mixed.
   Our `KL` backend takes 1.2 s at most tail points, against 0.03 s for `Kolassa`, without being
   more accurate in this model.
6. **Numerical derivatives, multivariate:** the weakest spot, as expected. The orthant
   probability with numerical derivatives takes 13 s per point near the center and 185-195 s
   in the tails (exact derivatives: 0.05-1.2 s; theirs 0.03 s), and fails (NaN) at 2 of 9
   points. The conditional tail takes 1-2 s, or 18-34 s when the conditioning value is in the
   tail, and fails at 4 of 18 points. Where it does not fail it equals the exact-derivative
   result.
7. **Conditional tails:** our Skovgaard approximation is usually more accurate than their order
   1, and less accurate than their order 2 (by a factor 2-7).

So: with exact derivatives spapprox is faster and, at the same order, about as accurate or more
so. Their strengths are what automatic differentiation and higher orders buy: no cost and no
breakdown for cgfs without exact derivatives, and order 2 for multivariate tails.

## Results

### 1. Univariate tail probabilities

Ours: Lugannani-Rice cdf of order 1 and 2 (Daniels 1987), lower tail `cdf`, upper `1 - cdf`.
Theirs: `tailprob(..., order=2)`, orders 1 and 2.

| | tail | P | ours o1 | ours o2 | num o1 | num o2 | theirs o1 | theirs o2 |
|---|---|---|---|---|---|---|---|---|
| gamma(3) | lower | 1e-2 | 4.7e-3 | 8.2e-4 | 4.7e-3 | 8.2e-4 | 2.0e-2 | 1.1e-3 |
| | lower | 1e-4 | 1.1e-2 | 7.7e-4 | 1.1e-2 | 7.7e-4 | 2.0e-2 | 1.5e-3 |
| | lower | 1e-8 | 2.0e-2 | 8.7e-5 | 2.0e-2 | 1.0e-4 | 2.0e-2 | 1.5e-3 |
| | lower | 1e-12 | 2.4e-2 | 2.5e-4 | 2.4e-2 | **2.2e-1** | 2.0e-2 | 1.5e-3 |
| | upper | 1e-2 | 2.2e-3 | 5.1e-4 | 2.2e-3 | 5.1e-4 | 2.7e-4 | 1.9e-3 |
| | upper | 1e-4 | 4.0e-3 | 5.8e-4 | 4.0e-3 | 5.8e-4 | 1.6e-2 | 7.7e-4 |
| | upper | 1e-8 | 6.6e-3 | 6.2e-4 | 6.6e-3 | 6.2e-4 | 2.4e-2 | 4.7e-4 |
| | upper | 1e-20 | **0** | **0** | | | | 4.7e-4 |
| | upper | 1e-40 | **0** | **0** | | | | 4.9e-4 |
| ncx2(5, 10) | lower | 1e-2 | 5.9e-3 | 2.4e-5 | 5.9e-3 | 2.4e-5 | 1.4e-2 | 1.8e-3 |
| | lower | 1e-4 | 5.1e-6 | 2.8e-3 | 5.1e-6 | 2.8e-3 | 2.2e-2 | 2.4e-3 |
| | lower | 1e-8 | 2.5e-2 | 2.6e-4 | 2.5e-2 | 2.6e-4 | 2.5e-2 | 1.8e-3 |
| | lower | 1e-12 | 3.0e-2 | 5.0e-4 | 3.0e-2 | **1.0e-2** | 2.5e-2 | 1.8e-3 |
| | upper | 1e-2 | 1.9e-3 | 5.1e-5 | 1.9e-3 | 5.1e-5 | 4.4e-3 | 4.1e-5 |
| | upper | 1e-4 | 2.1e-3 | 4.8e-5 | 2.1e-3 | 4.8e-5 | 8.9e-3 | 1.7e-4 |
| | upper | 1e-8 | 2.3e-3 | 4.1e-5 | 2.3e-3 | 4.1e-5 | 9.8e-3 | 1.4e-4 |
| | upper | 1e-20 | **0** | **0** | | | | 7.1e-5 |
| | upper | 1e-40 | **0** | **0** | | | | 4.0e-5 |

The rows "0" are the values of `1 - cdf`, not errors: the whole probability is lost.

### 1b. Univariate speed

The cdf at 100 points between the 0.1% and 99.9% quantiles, seconds. "x" solves the saddle
point equations jointly, "x 1x1" one point per call, "t" passes the saddle points, "fit" calls
`fit_saddle_point_eqn` first; theirs is one call per point.

| | ours x | ours x 1x1 | ours t | ours fit | num x | theirs |
|---|---|---|---|---|---|---|
| gamma(3) | 0.002 | 0.069 | 0.001 | 0.009 | 0.93 | 0.36 |
| ncx2(5, 10) | 0.002 | 0.074 | 0.002 | 0.009 | 0.82 | 0.43 |

The largest relative error over the curve: ours 8.2e-3 and 5.8e-3, the same with numerical
derivatives; theirs (order 1) 2.0e-2 and 1.9e-2.

### 2. Upper orthant probabilities, dependent components

`Q_j = X_j + X_0`, `X_i ~ chi2(m_i)`, `m = (4, 4, 1)`, `(4, 4, 16)`, `(2, 2, 38)`: correlations
0.2, 0.8 and 0.95. `P(Q_1 >= x, Q_2 >= x)` at `x` with marginal tail 1e-1, 1e-3, 1e-6.
Ours: `BivariateSaddlePointApprox.cdf(x, tail="upper")`; theirs: `tailprob`. Relative error
(seconds per point).

| rho | P | KL | Kolassa | KL num | theirs o1 | theirs o2 |
|---|---|---|---|---|---|---|
| 0.20 | 2.1e-2 | 5.6e-2 (0.07) | 1.8e-1 (0.03) | 5.6e-2 (13) | 1.8e-1 (0.04) | 2.6e-3 (0.03) |
| 0.20 | 4.2e-5 | 9.0e-2 (1.1) | 9.4e-3 (0.03) | fail (189) | 9.4e-3 (0.02) | 4.2e-2 (0.04) |
| 0.20 | 1.4e-8 | 1.0e-1 (1.2) | 5.3e-2 (0.03) | fail (192) | 5.3e-2 (0.02) | 1.8e-2 (0.04) |
| 0.80 | 6.0e-2 | 3.0e-2 (0.05) | 3.9e-2 (0.01) | 3.0e-2 (13) | 3.9e-2 (0.02) | 7.5e-4 (0.03) |
| 0.80 | 3.7e-4 | 4.8e-2 (1.2) | 5.0e-2 (0.02) | 4.8e-2 (188) | 5.0e-2 (0.02) | 3.8e-4 (0.03) |
| 0.80 | 2.2e-7 | 6.1e-2 (1.2) | 5.7e-2 (0.03) | 6.1e-2 (195) | 5.7e-2 (0.02) | 1.2e-4 (0.03) |
| 0.95 | 8.1e-2 | 3.3e-2 (0.05) | 3.1e-2 (0.01) | 3.3e-2 (14) | 3.1e-2 (0.02) | 2.6e-3 (0.03) |
| 0.95 | 6.7e-4 | 5.8e-2 (0.07) | 5.0e-2 (0.02) | 5.8e-2 (14) | 5.0e-2 (0.02) | 4.2e-3 (0.03) |
| 0.95 | 5.5e-7 | 7.7e-2 (1.2) | 6.5e-2 (0.02) | 7.7e-2 (184) | 6.5e-2 (0.02) | 5.1e-3 (0.03) |

### 3. Conditional tail probabilities

The same models, `P(Q_1 >= x_1 | Q_2 = x_2)` with `x_2` the median or the 1e-4 upper quantile
of `Q_2`, and conditional tails 1e-1, 1e-3, 1e-6. Ours: `1 - conditional_cdf` (Skovgaard);
theirs: `conditional_tailprob`. The largest relative error over the three tail levels (seconds
per point):

| rho | x_2 | ours | ours num | theirs o1 | theirs o2 |
|---|---|---|---|---|---|
| 0.20 | median | 2.5e-2 (0.03) | 2.5e-2 (1-2) | 3.6e-2 | 1.1e-2 |
| 0.20 | tail | 9.2e-2 (0.3) | fail 3/3 (18-34) | 1.4e-1 | 4.8e-2 |
| 0.80 | median | 1.8e-2 (0.03) | 1.8e-2 (1-2) | 3.4e-2 | 3.1e-3 |
| 0.80 | tail | 2.5e-2 (0.3) | 2.5e-2 (20-34) | 4.3e-2 | 3.8e-3 |
| 0.95 | median | 3.5e-2 (0.03) | fail 1/3 (1-2) | 7.2e-2 | 1.9e-2 |
| 0.95 | tail | 8.2e-2 (0.3) | 8.2e-2 (19-32) | 7.1e-2 | 1.4e-2 |

Theirs take 0.02-0.05 s per point throughout. The full tables are printed by the script.

## Follow-ups (in `docs/TODO.md`)

- Done: an upper tail for the univariate cdf, `cdf(x, tail="upper")`, computed as
  `Phi(-w) - phi(w) (1/w - 1/u)` (and the lattice and order 2 analogues) instead of `1 - cdf`,
  and `ppf(q, tail="upper")` for small upper probabilities.
- Done: the `KL` backend took 1.2 s per point in the tails of this model, where `Kolassa`
  takes 0.03 s. The time went into the marginal saddle points, where `dK_inv` started plain
  Newton outside the domain; with the safeguarded Newton of `_dK_inv_newton` it takes
  0.1-0.2 s. It is still less accurate at low correlation (5-10% against 1-5%): that is the
  approximation, not the solver.
- Numerical multivariate derivatives: 13-195 s per orthant point, and NaN at 6 of the 27
  orthant and conditional points. Supports the automatic differentiation item.
- Done: a second-order orthant probability (their order 2), 10-500 times more accurate at
  strong dependence: `cdf(backend="Kolassa", order=2)`, see
  `docs/second_order_orthant_plan.md`.
