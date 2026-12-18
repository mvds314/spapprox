# Expected-shortfall contributions

Status: done (see Outcome). Picks up two items of `docs/TODO.md`: the ES contributions
`E[X_i | L >= x]` of Kim and Kim (2015), (17), at first and second order, and the risk
contributions in CreditRisk+ listed under "Later" in `docs/creditrisk_plus_plan.md`.

Source: Kim and Kim (2015), "Saddlepoint methods for conditional expectations with
applications to risk management", arXiv:1510.01858, Theorem 3.7, (17), and Remark 3.10, (21).
Only the continuous case; the paper does not treat lattice variables.

## The one idea both items share

Everything below rests on the tilted mean of component `i`,

```
g_i(s) = E[X_i e^{sL}] / E[e^{sL}],        L = w^T X,
```

which `var_contributions` already uses: for a random vector it is `dK(s w)_i`, and
`sum_i w_i g_i = K_L'`. The VaR contribution is `g_i` plus a second-order correction in
`g_i'` and `g_i''`. The ES contribution is the same kind of expression, with `g_i` replaced by

```
G_i(s) = (g_i(s) - g_i(0)) / s,        g_i(0) = E[X_i].
```

So once the tilted mean and its first two derivatives in `s` are available, both kinds of
contribution follow, for any model. For a random vector they come from `d2K` and `d3K`; for
CreditRisk+ they have a closed form (PR 2). The CreditRisk+ loss is a univariate cgf and has
no joint cgf of the obligors that we could afford (the `d^4` tensor alone rules it out), so
the tilted mean is the right interface.

## The formula, and the code we already have

Kim and Kim (21) give the numerator

```
E[X_i 1{L >= x}] = mu_i P(L >= x) + phi(w) R_i,
```

with `w`, `u = s sqrt(K_L''(s))` as in Lugannani-Rice and, at first order,
`R_i = G_i(s) / sqrt(K_L''(s))`. At second order `P` gets its second-order term and

```
R_i = [ G_i (1 + kappa) + rho3 G_i' / (2 sqrt(K_L'')) - G_i'' / (2 K_L'') ] / sqrt(K_L''),
```

with `rho3`, `kappa = rho4/8 - 5 rho3^2/24` the standardized cumulants of `L` at `s`.

This is exactly what `UnivariateSaddlePointApprox._partial_expectation(order=2)` computes
in `ratio2`, with `G(t) = (K'(t) - mu)/t`, i.e. with `X_i = L`. I checked by hand that
Kim and Kim's (17) bracket, written out in `G_i`, `G_i'`, `G_i''`, is the same expression term
by term. So PR 1 generalizes `_partial_expectation` to take a tilted mean instead of
writing a new formula.

Checked numerically before writing this plan: `X_1 ~ gamma(3)`, `X_2 ~ N(0, 1)`,
`L = X_1 + X_2`, against quadrature:

| x | exact `E[X_1 \| L >= x]` | order 1 rel. error | order 2 rel. error |
|---|---|---|---|
| 1 | 3.282833 | +5.0e-3 | -2.0e-4 |
| 5 | 5.814815 | +1.6e-2 | +1.6e-4 |
| 8 | 8.515152 | +1.7e-2 | +2.5e-5 |
| 12 | 12.342466 | +1.8e-2 | +4.9e-5 |

Two properties come for free, as for `var_contributions`:

- **Euler allocation.** `sum_i w_i E[X_i | L >= x] = E[L | L >= x]` exactly, at both orders,
  because the formula is linear in `g_i` and `sum_i w_i (g_i - g_i(0)) = K_L' - mu`. At
  `x = VaR_q` it equals `expected_shortfall(q, order=...)`, provided we use the same `P` and
  the same near-zero handling.
- **Exact for the normal.** `E[X_i | L >= x] = mu_i + Cov(X_i, L)/sd(L) phi(w)/(1 - Phi(w))`
  (Kim and Kim, Section 5.1.1).

## PR 1: ES contributions of a random vector

```
MultivariateSaddlePointApprox.es_contributions(
    x=None, t=None, weights=None, tail="upper", order=1, fillna=np.nan, **solver_kwargs)
```

Same arguments and return shape as `var_contributions`: `(dim,)` for a scalar, `(n, dim)`
for `n` points, a DataFrame for a Series. `tail="upper"` gives `E[X_i | L >= x]` (losses),
`"lower"` gives `E[X_i | L <= x]` (returns), matching `expected_shortfall`.

Steps:

1. Split the tilted-mean part out of `UnivariateSaddlePointApprox._partial_expectation`:
   a private `_tilted_partial_expectation(x, t, G, dG, d2G, mu, limits, tail, order)` that
   works on an `(n, m)` block of tilted means. `_partial_expectation` calls it with `m = 1`
   and `g = K'`. No change in results; the existing partial expectation and ES tests pin it.
2. Near `s = 0`: `G_i` is smooth there (`G_i(0) = g_i'(0) = Cov(X_i, L)`), but the code
   reaches it as `0/0`, so it interpolates as `_partial_expectation` does. At first order the
   limit of `R_i` is `Cov(X_i, L)/sd(L)`, which keeps `_interpolate_cdf_near_zero`. At second
   order, derive the limit of `R_i`, generalizing `sigma - _bw_limit()`; it involves
   `g_i''(0)` and `g_i'''(0)`, so `d4K` at zero. If that turns out awkward, use the cubic
   through the four nodes without the limit, which `_interpolate_near_zero_poly` supports.
3. `es_contributions` builds `L = cgf.ldot(w)` and its approximation, and the tilted means
   from `dK`, `d2K`, `d3K` at `s w`, as `var_contributions` does. Order 2 needs no `d4K`
   tensor here: `rho4` is that of `L`.

Tests (`tests/test_spa.py`, next to the `var_contributions` tests):

- normal vector: exact at both orders, both tails;
- Euler identity at both orders, and equality with `expected_shortfall` at `x = VaR_q`;
- gamma plus normal against quadrature (the table above), tolerances from that table;
- independent components: `E[X_i | L >= x] = mu_i` for a component outside `L` (weight 0);
- continuity across the interpolation window around `s = 0`.

Example: extend `examples/example_var_contributions.py` with ES contributions, or reproduce
Kim and Kim's Section 5.1.2 (three NIG losses, `u = (0.2, 0.4, 0.4)`) against Monte Carlo.
The NIG example needs an `nig` factory we do not have; decide when we get there.

## PR 2: contributions from a tilted mean, and CreditRisk+

Make the tilted mean a public input, so models without a joint cgf get contributions too:

```
UnivariateSaddlePointApprox.var_contributions(x=None, t=None, tilted_mean=..., order=1, ...)
UnivariateSaddlePointApprox.es_contributions(x=None, t=None, tilted_mean=..., tail="upper",
                                             order=1, ...)
```

`tilted_mean(s, k)` returns the `k`-th derivative in `s`, `k = 0, 1, 2`, shape `(n, m)`.
The multivariate methods then become thin wrappers that build it from `dK`, `d2K`, `d3K`.

For CreditRisk+, the tilted mean of obligor `i`'s loss `v_i D_i` has a closed form. With
`z = e^s` and the notation of `creditrisk_plus`,

```
g_i(s) = v_i p_i z^{v_i} [ w_i0 + sum_m w_im alpha_m Q_m / (mu_m (1 - Q_m P_m(z))) ],
```

and `g_i(0) = v_i p_i`, since `alpha_m Q_m / (mu_m (1 - Q_m)) = 1`. Its derivatives in `s`
are as explicit. A new factory `spa.creditrisk_plus_tilted_mean(exposures, pd, loadings,
sector_var, sector_mean)`, with the signature of `creditrisk_plus`, returns it.

The loss is a lattice variable, and (17) is continuous. Two routes:

- **Continuity correction.** On the lattice, `1/s` in `G_i` becomes `delta/(1 - e^{-s delta})`,
  as in the lattice cdf. At first order this is direct. Second order needs a derivation, like
  the one for `cdf(order=2, delta=...)` in `docs/second_order_followups_plan.md`.
- **Gordy's size-biased route.** `E[X_i 1{L >= x}] = mu_i P_i(L >= x)`, where `P_i` tilts by
  `X_i / mu_i`. Under `P_i`, `L` has cgf `K_L(s) + log g_i(s) - log g_i(0)`, the
  `size_biased` construction with `g_i` in place of `K_L'`. The lattice cdf we have, at both
  orders and both corrections, then gives the contribution. It needs `X_i >= 0` and one
  saddle point per obligor and point, and gives up the exact Euler identity. This mirrors
  `expected_shortfall(backend="Gordy")`.

Plan: offer both as `backend="Martin"` (default) and `backend="Gordy"`, as
`expected_shortfall` does; check which is accurate where.

Tests (`tests/test_creditrisk_plus.py`): the exact contributions come from the same FFT as
the exact loss distribution, since `E[v_i D_i z^L] = g_i`-numerator times the pgf, i.e.
`v_i p_i z^{v_i} [ ... ] F(z)`. Compare VaR and ES contributions at both orders and both
backends; Euler identity for `"Martin"`; the tilted mean of a one-obligor portfolio against
`K'`. Add the contributions to `examples/example_creditrisk_plus.py`.

## Out of scope

- VaR and ES contributions in the conditionally independent (Vasicek) model, averaged over
  the factor: stays in `docs/TODO.md`.
- Kim and Kim's Section 4 (conditioning on a vector `Y`) and their sensitivities (5.2, 5.3).

## Versions

Two PRs, each in its own worktree, each bumping `pyproject.toml` and `CITATION.cff`
(26.12.29, 26.12.30; rebump if they merge out of order). This plan goes in with PR 1.

## Outcome

### PR 1

- `MultivariateSaddlePointApprox.es_contributions`, as planned. The engine is
  `UnivariateSaddlePointApprox._tilted_tail_expectation`, which takes a list of tilted-mean
  callables and already accepts the lattice amplitudes of `_tail_amplitude`, ready for PR 2.
  `_partial_expectation` now runs on it; against `main`, 528 partial expectations and
  expected shortfalls (three distributions, both tails, Martin, BW and order 2, points inside
  the window at `t = 0`) agree to 2e-13.
- The order-2 limit at `s = 0` is derived in `_tilted_ratio_limit`; it needs `g'''(0)`,
  which the multivariate case takes as a central difference of `g''`. So the Euler identity
  holds to rounding outside the window and to about 1e-7 inside it at order 2.
- Normal vector exact at both orders and both tails. Gamma plus normal, upper tail: 1.8% ->
  3e-4; lower tail, down to `x = -1` deep in the left tail of the gamma: 10% -> 1%.
- `examples/example_es_contributions.py`: gamma plus normal, and three losses (gamma, normal,
  exponential) at the 99% VaR against a Gauss-Laguerre reference. The exponential drives the
  tail: order 1 overstates its contribution by 9% (Martin's first-order ES overstates the
  total by 4%); order 2 is within 2% per loss and 1e-4 for the total. The NIG example of
  Kim and Kim, Section 5.1.2, is not reproduced: it needs an `nig` factory.

### PR 2

- `spa.creditrisk_plus_tilted_mean`, returning `g`, `g'`, `g''` and `g'''` (the last also
  analytic, so the order-2 limit at `s = 0` and Gordy's third derivative need no differences).
  Their sums equal `K'` to `K''''` of `creditrisk_plus` to 1e-10. The input checks of
  `creditrisk_plus` moved to `_creditrisk_plus_inputs`, shared by both.
- `UnivariateSaddlePointApprox.var_contributions` and `es_contributions` with a `tilted_mean`
  argument; `MultivariateSaddlePointApprox.es_contributions` now calls the latter, and gained
  `backend`, `delta` and `correction`.
- Both lattice routes were built. On the 100-obligor portfolio of
  `tests/test_creditrisk_plus.py`, at the 90%, 99% and 99.9% VaR, the largest relative error
  over the obligors against the FFT:

  | | order 1 | order 2 |
  |---|---|---|
  | VaR contributions | 21-33% | 4% (21% at 90%) |
  | ES, continuous formulas | 15-17% | 2-7% |
  | ES, lattice amplitude (`delta`) | 12-15% | 2-5% |
  | ES, Gordy with `delta` | 4-5% | 2-3% |

  The sums: Martin's add up exactly to its own `E[L | L >= x]`, which is within 1% of the
  exact one at order 2. So Gordy wins at order 1, the lattice amplitude at order 2, and Gordy
  costs about 0.2 s per obligor and point (nearly all in root searches on the compound cgf of
  `L`) against about 1 s in total. For twenty unit Bernoulli names: Martin 4.5% -> 0.45%,
  Gordy 1.5% -> 1.8%.
- Under Gordy's tilt by obligor `j`, `L >= v_j`: its support starts above that of `L`, and
  below it the tail probability is 1. Missing that made the root search fail.
- With few expected defaults and unequal exposures (twelve obligors, mean loss 0.8) all
  methods are off by 50-90%, as for the VaR contributions.
- `examples/example_creditrisk_plus.py`: VaR and ES contributions of its 200 obligors at the 99%
  VaR: order 1 16% / 12%, order 2 1.8% / 1.2%.
- Not done, in `docs/TODO.md`: a faster Gordy route.
- Later: the coherent lattice ES contribution, `es_contributions(q=...)`: at the lattice VaR
  `v = ppf(q)` it subtracts `E[Y_j | L = v] (q - P(L < v))` (from `var_contributions` at the same
  order) from the numerator and divides by `1 - q`. CreditRisk+ portfolio, 95% and 99%, against
  the FFT: order 1 9.5-13%, order 2 2-3.6%, Gordy 1.6-2.1%; twenty Bernoulli names 8% and 1.1%.
  With Martin the contributions add up exactly to the coherent ES with the Martin tail
  expectation; with Gordy to within 0.5% of `expected_shortfall(backend="Gordy", delta=...)`.
