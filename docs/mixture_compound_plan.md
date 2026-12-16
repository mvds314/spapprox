# Plan: mixtures and compound (random) sums

Status: done. `spa.mixture`, `spa.compound`, `spa.compound_poisson`,
`MixtureSaddlePointApprox`; `tests/test_mixture.py`, `tests/test_compound.py`;
`examples/example_compound_poisson.py`, `examples/example_mixture.py`.
Branch `feature/mixture-compound`.

Findings while implementing:

- A single draw from a mixture is poorly approximated through its cgf even when the modes
  overlap: about 20% low at the peak of `0.8 N(0.05, 1) + 0.2 N(-0.5, 9)`. The mean of 20
  draws is within 1% (cdf). So the mixing class is the tool for a mixture itself.
- Splitting off the atom of a compound Poisson-gamma sum (mean count 1) cuts the cdf error near
  zero from about 20% to 0.02%. With mean count 50 the split makes no difference.
- The zero-truncated count first used `expm1(K_N - log p0)`, which overflows near the edge of
  the domain and made `K'` garbage there; now `log(-expm1(-d))`.
- Expected shortfall from the first-order partial expectation is 1-2% high in the tail; with
  `order=2` about 0.2%.

Goal: two new cgf combinators next to `+` and `ldot` in `cgf_base.py`,

- the finite mixture `K(t) = log sum_i p_i exp(K_i(t))`, and
- the compound (random) sum `S = Y_1 + ... + Y_N`, `K_S(t) = K_N(K_Y(t))`, e.g. compound
  Poisson `K_S(t) = mu (M_Y(t) - 1)`,

plus what it takes to get correct pdf/cdf/ppf out of them: the atom at zero of a compound sum,
and the multimodal density of a mixture. Use cases: aggregate losses in insurance and
operational risk (compound Poisson / negative binomial with gamma, lognormal-free light-tailed
severities), regime and scale-mixture models, and later the outlier bootstrap of Kuonen
(section 5.2, `docs/TODO.md`).

## Two things the combinators alone do not solve

1. **A mixture's cgf is exact, but its saddle point approximation can be poor.** With well
   separated components the density is multimodal; the saddle point density of
   `log sum p_i exp(K_i)` is a smooth tilt of the whole mixture and misses the trough between
   the modes. For the mixture itself the exact route is cheaper and better:
   `F(x) = sum_i p_i F_i(x)`, each `F_i` its own saddle point approximation. The mixture cgf
   earns its keep when the mixture is fed into more algebra: the sum or mean of `n` i.i.d.
   mixture variables (would be `k^n` terms), a regime model aggregated over periods, a compound
   sum with mixture severities. So the plan has both: the cgf combinator, and a small class that
   mixes approximations (step 3).

2. **A compound sum with `P(N = 0) = p0 > 0` has an atom at 0.** With continuous `Y`, the
   distribution of `S` is `p0` at zero plus a continuous part. The saddle point approximation of
   `K_N(K_Y(t))` smears the atom out, which matters for the left tail and for small `mu`.
   The standard fix (Gatto 2020, The stability of the probability of ruin, eq. 7, the compound geometric
   `Z0 = Z | N > 0`) is to approximate `S | N > 0`, whose cgf is the compound sum with the
   zero-truncated count,
   `K_{N|N>0}(u) = log((exp(K_N(u)) - p0) / (1 - p0))`, and then
   `F_S(x) = p0 + (1 - p0) F_{S|N>0}(x)` for `x >= 0`. Same mixing class as point 1, with a
   point mass as one component.

The outlier bootstrap needs point 1, not the cgf combinator: it mixes saddle point cdfs
conditional on the resample count `r` of the outlier, `sum_r Binom(r; n, 1/n) F_s(x | r)`.
So the mixing class is what this PR adds for it.

## Step 1: mixture cgf

API (names open for discussion):

```python
UnivariateCumulantGeneratingFunction.mixture(cgfs, weights)   # classmethod
spa.mixture(cgfs, weights)                                     # thin factory in cgfs.py
```

Math. Write `w_i(t) = p_i exp(K_i(t) - K(t))`, the mixing weights tilted at `t` (they sum to
one, `w_i(0) = p_i`), and `d_i = K_i'(t) - K'(t)`. Then (law of total cumulance)

```
K     = logsumexp(log p_i + K_i)
K'    = sum w_i K_i'
K''   = sum w_i (K_i'' + d_i^2)
K'''  = sum w_i (K_i''' + 3 K_i'' d_i + d_i^3)
K'''' = sum w_i (K_i'''' + 3 K_i''^2 + 4 K_i''' d_i + 6 K_i'' d_i^2 + d_i^4) - 3 K''^2
```

All analytic given the components' derivatives, so no numerical differentiation of the
mixture. The centred form avoids the cancellation of the raw-moment form. Cumulants at zero
(`dK0`..`d4K0`) follow from the same formulas at `w_i = p_i`, passed only when the components
have them cheaply (the `hasattr(..., "_dK0_cache")` guard that `add` uses).

Details:

- Components are evaluated through their public `K`, `dK`, ... with `loc`/`scale` captured as
  default arguments, as `add` does; the mixture itself has `loc=0, scale=1`.
- Domain: intersection of `c.domain.mul(1 / c.scale)`, as in `add`.
- `K` via `scipy.special.logsumexp` so that far tails do not overflow; `w_i` via softmax.
- No `dK_inv`: the default root finder. A mixture of lattice components with a common span is
  lattice with that span; nothing to do, the user passes `delta`.
- Validation: weights positive, summing to one (normalize with a tolerance check), at least
  one component, all univariate.

Tests (`tests/test_mixture.py`):

- `K`, derivatives against numdifftools on a normal/gamma mixture, and cumulants against the
  moments of the mixture computed directly.
- Mixture of one component equals the component.
- Mean of `n = 20` i.i.d. normal scale-mixture variables: cdf against simulation with a fixed
  seed (or exact, as a finite normal mixture: `sum_k Binom(k; n, p) N(0, ...)`, which is exact
  for normals), at several quantiles.
- Separated two-normal mixture: document how far off the direct approximation is in the trough
  (a test asserting the mixing class is accurate there, not a `tofix` on the cgf).

## Step 2: compound cgf

API:

```python
counting_cgf.compound(severity_cgf)        # method on the cgf of N
spa.compound(counting_cgf, severity_cgf)   # factory
spa.compound_poisson(mu, severity_cgf)     # convenience, the main use case
```

Math, with `u = K_Y(t)` and Faa di Bruno:

```
K     = K_N(u)
K'    = K_N'(u) K_Y'
K''   = K_N'' K_Y'^2 + K_N' K_Y''
K'''  = K_N''' K_Y'^3 + 3 K_N'' K_Y' K_Y'' + K_N' K_Y'''
K'''' = K_N'''' K_Y'^4 + 6 K_N''' K_Y'^2 K_Y'' + K_N'' (3 K_Y''^2 + 4 K_Y' K_Y''') + K_N' K_Y''''
```

Cumulants at zero from the same with `u = 0`.

Domain: `t` in the domain of `Y` and `K_Y(t)` in the domain of `N`. Counting distributions have
domain `(-inf, c)` (`c = inf` for Poisson and binomial, `-log q` for the negative binomial).
`K_Y` is convex with `K_Y(0) = 0 < c`, so `{t : K_Y(t) < c}` is an interval around 0. I find
its finite end points once, with `brentq` on `K_Y(t) - c` inside the domain of `Y`, and declare
them as scalar bounds (`Domain(l=..., g=...)`): an exact domain, unlike the outer bound of
`jensen_multivariate_gamma`. If the counting domain has linear constraints only on the scale
of `N`, the transform goes through `N`'s `loc`/`scale` (`K_N(u) = K_Z(s u) + l u`); `N`'s
`loc`/`scale` other than `0`/`1` is odd for a count, so I may simply require it.

Atom: `compound(..., given_positive=True)` builds the cgf of `S | N > 0` from the zero-truncated
count, with `p0` taken as `exp(K_N(-inf))` (`exp(-mu)` for Poisson; an explicit `p0=` argument
for user-built counts, since the limit is not always cheap). The cgf object does not carry
`p0`; step 3 does the mixing.

Lattice: with integer severities `S` is lattice with the severity's span; again the user passes
`delta`.

Tests (`tests/test_compound.py`):

- Derivatives and cumulants against numdifftools and the known compound moments
  (`E S = E N E Y`, `Var S = E N Var Y + Var N (E Y)^2`).
- Compound Poisson-gamma (Tweedie): exact cdf as the series
  `exp(-mu) + sum_n Pois(n; mu) Gamma(n a, scale).cdf(x)`, against the saddle point cdf of
  `S | N > 0` mixed with the atom, and the pdf. Same for the negative binomial count.
- Lattice: compound Poisson with integer severities against Panjer's recursion, with `delta=1`.
- Domain: negative binomial-exponential, whose domain end point has a closed form.

## Step 3: mixing approximations

A small class in `spa.py`, say `MixtureSaddlePointApprox(components, weights)`, where a
component is a `UnivariateSaddlePointApprox` or a point mass (`("atom", x0)` or a tiny
`PointMass` class). It offers

- `pdf(x)` = `sum p_i pdf_i(x)` (continuous part only; atoms reported separately),
- `cdf(x)` = `sum p_i cdf_i(x)`, atoms as steps,
- `ppf(q)` by bracketing root finding on the monotone `cdf` (as `RatioSaddlePointApprox` does),
- `mean`, and for risk use `expected_shortfall` from the components' `partial_expectation`.

Only `x`, not `t`, makes sense here: each component has its own saddle point. Constructors for
the two cases above: `from_mixture(cgfs, weights)` and `from_compound(count, severity, p0=None)`.

Not a `SaddlePointApprox` subclass, as with `RatioSaddlePointApprox`: there is no single cgf.

## Step 4: examples and docs

- `examples/example_compound_poisson.py`: aggregate loss of a compound Poisson-gamma portfolio,
  cdf, VaR and expected shortfall against the series.
- `examples/example_mixture.py`: a two-regime normal mixture, the direct approximation vs the
  mixed approximations, and the mean of 20 i.i.d. regime draws.
- `README.md`, `__init__.py` exports, the `spapprox` skill (`SKILL.md` algebra table,
  `references/cgf-api.md`), `docs/TODO.md` ticks.
- Version bump in `pyproject.toml` and `CITATION.cff`.

## Out of scope (follow-ups)

- Multivariate: the mixture and the compound sum with a vector severity (`K_N(K_Y(t))`,
  `t` a vector) carry over with tensor algebra; a separate PR.
- The outlier bootstrap of Kuonen (section 5.2) on top of step 3.
- Heavy-tailed severities (lognormal, Pareto) have no cgf for `t > 0`; out of reach of the
  plain saddle point method.

## Decisions

1. One PR for steps 1 to 4.
2. Factories only: `spa.mixture`, `spa.compound`, `spa.compound_poisson`. The math lives in
   `cgf_base.py` as module-level functions beside the algebra; the factories in `cgfs.py`
   call them. No classmethod or method on the cgf classes.
3. No restriction on the count's `loc`/`scale`: `K_N(K_Y(t))` is exact for any count with
   values in `{0, 1, 2, ...}` (e.g. `N + 1`, `2N`). The count's domain goes through its scale,
   as in `add`, and `p0 = lim_{u -> -inf} exp(K_N(u))` is right for shifted counts too. A
   non-integer count gives a meaningless result; the docstring says so, nothing checks it.
