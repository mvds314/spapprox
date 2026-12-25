# Plan: sensitivity of the ruin probability to the claim distribution

Status: done (steps 1-4); "Later" is open. Branch `feature/ruin-sensitivity`. Builds on `RuinProbability` and `equilibrium`
(`docs/ruin_probability_plan.md`, "Later").

Goal: how much the ruin probability `psi(u)` changes when the claim distribution `H` gets a
little extra mass at a claim size `x`. Gatto (2020) calls this the probability of ruin
stability: the Gâteaux derivative

    psi'_x(u) = d/d eps psi_eps(u) at eps = 0,   H_eps = (1 - eps) H + eps G,

with `G = delta_x`, the point mass at `x`. A large value flags claim sizes the ruin
probability is fragile to. We allow any direction `G` with a cgf, not only a point mass: that
costs nothing and gives exact test references.

## Sources

- Gatto (2020), The stability of the probability of ruin, Stochastic Models 36(1), 112-133.
  Theorem 3.6 and Lemma 3.2. The literature skill `gatto-stability-ruin` has the setting
  right, but its formula for `K_dot` and its Python code do not follow from the definitions:
  do not copy them. The derivation below is our own and checked numerically.
- Lemma 3.2 in our notation: the equilibrium distribution of `delta_x` is `Uniform(0, x)`.
  It drops out of the derivation below, which works with `G` directly.

## Derivation

With `A(t) = lambda (M_Y(t) - 1) / (c t) = rho M_e(t)` (`M_e` the equilibrium mgf), the
compound geometric sum given `N > 0` has

    M_Z0(t) = (1 - rho) / rho * A / (1 - A),
    K_Z0(t) = log(1 - rho) - log(rho) + log(A) - log(1 - A).

Under `H_eps`, `A` is linear in `eps`: `A_eps = (1 - eps) A_H + eps A_G`, and so is
`rho_eps`. Hence, with `D = A_G - A_H` and `rho_dot = lambda (mu_G - mu_H) / c`,

    K_dot(t) = d/d eps K_Z0 = -rho_dot / (rho (1 - rho)) + D (1/A + 1/(1 - A)),

and `K_dot(0) = 0`, as it must be. `K_dot'` and `K_dot''` follow by the chain rule from
`A, A', A''` and `D, D', D''`, which come from `equilibrium(H)` and `equilibrium(G)`:
`A = rho exp(K_e)`, `A' = A K_e'`, `A'' = A (K_e'' + K_e'^2)`. For a point mass,
`A_G(t) = lambda x g(x t) / c` with `g(z) = (e^z - 1) / z`, in closed form, vectorized over
`x` (series for `|z| < 0.5`).

`psi = rho Q` with `Q` the Lugannani-Rice tail of `Z0`, so `psi_dot = rho_dot Q + rho Q_dot`.
At fixed `u`, with the saddle point `t` (`K'(t) = u`), `w = sign(t) sqrt(2 (t u - K))` and
`s = t sqrt(K'')`:

    w_dot = -K_dot(t) / w                      (envelope theorem)
    t_dot = -K_dot'(t) / K''(t)
    s_dot = t_dot sqrt(K'') + t (K''' t_dot + K_dot'') / (2 sqrt(K''))
    Q_dot = phi(w) (w_dot (1/w^2 - w/s) - s_dot / s^2).

This is the exact derivative of the approximation, not an approximation of the derivative.
It is not Gatto's (2020) Theorem 3.6, and the two do not agree, for two reasons:

- `sensitivity` keeps the premium `c` fixed, so `rho` moves with the mean claim (`rho_dot`
  above). Gatto's theorem leaves `rho_dot` out, although his definition (2) has `c` and
  `lambda` fixed; it holds if the premium follows the mean claim, with the loading fixed.
- His theorem keeps only the leading term of the derivative; we keep all terms.

In his example (Weibull claims with shape 3/2, loading 0.5, `u = 7.98`, a point mass at
`x = 5`) the exact derivative is 1.4528 with the premium fixed and 1.0057 with the loading
fixed. His theorem gives 1.1094; the 0.2003 he prints lacks the factor `x / mu_H`.

Prototype (exponential claims, mean 2, `rho = 0.8`): the formula matches finite differences in
`eps` of `RuinProbability.psi` to 1e-7, for an exponential and for a point-mass direction. For
the direction `G = Exp(mean 5)`, `H_eps` is hyperexponential, the exact `psi_eps` is the
phase-type formula, and the formula is within 2% of its exact derivative for `u = 1, 5, 20`.

Close to `t = 0` (`u` near `E Z0`) `w` and `s` vanish and the formula cancels: at
`u = E Z0 +- 0.001` it is off by a factor 10. Fix as in the cdf: for
`|t| sqrt(K''(0)) < h`, interpolate by the cubic through `t = +-h, +-2h`, `h = 0.02`.

At `u = 0`, `psi_dot = rho_dot` exactly; for `u < 0`, 0. If `t` lies outside the domain of
`G`'s cgf, `G` adds mass so far out that `R` itself moves: return `inf`.

## Step 1: `equilibrium` of a degenerate variable

`equilibrium` sets its switch point `h = 0.05 / sd`, infinite for a point mass. Use the mean
when `sd = 0`. (Not needed for the closed-form point mass, but it makes `equilibrium` total.)

## Step 2: `RuinProbability.sensitivity(u, x)`

```python
ruin.sensitivity(u, x)          # x: claim size(s), point mass direction; broadcasts u and x
ruin.sensitivity(u, cgf=G)      # any direction G, a nonnegative claim distribution
```

Returns `psi_dot`. `type_wrapper` on `u`. Internal helpers: `_A_terms(cgf)` and
`_A_terms_point_mass(x)` returning `A, A', A''`, and `_K_dot_terms` for `K_dot, K_dot', K_dot''`.

## Step 3: tests (`tests/test_ruin.py`)

- Against finite differences in `eps` of `RuinProbability(mixture([H, G], [1 - eps, eps]))`,
  for an exponential and a gamma `H`, an exponential and a point-mass direction: rtol 1e-5.
- Exact: exponential `H` and `G` (hyperexponential `H_eps`), phase-type `psi_eps`, central
  differences in `eps` (the formula is analytic in `eps`): rtol 3e-2.
- Continuity across the interpolation gap at `u = E Z0`; `u = 0` gives `rho_dot`;
  broadcasting over `x`; the point mass in closed form equals `cgf=` with a point-mass cgf.

## Step 4: example

Add to `examples/example_ruin_probability.py` (or a second script): `psi_dot` against the claim
size `x` for a few `u`, Gatto's figure in spirit. Claims that are large relative to `u` raise
`psi` most; which `x` is most dangerous depends on `u`.

## Later

- Done: `sensitivity(..., order=2)`, the derivative of `psi(u, order=2)`. Not analytic (the
  second-order term would need `K^(5)`), but a second-order forward difference in `eps`
  (step 1e-4) of `RuinProbability` with the claims `mixture([H, G], [1 - eps, eps])`. Against
  the exact derivative (hyperexponential): at most 1.05% off for `u` from 0.5 to 50, against
  2.1% at order 1, whose error grows with `u`.
- The sensitivity to `lambda` and `c` is plain calculus on `rho` and `R` and not worth an API.
