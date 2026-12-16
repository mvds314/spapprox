# Plan: ruin probabilities in the Cramér-Lundberg model

Status: done (steps 1-4), branch `feature/ruin-probability`; "Later" is open. Builds on `docs/mixture_compound_plan.md` (`compound`,
`MixtureSaddlePointApprox.from_compound`).

Goal: the infinite-horizon ruin probability `psi(u)` of an insurer with initial capital `u`,
premium rate `c` and compound Poisson claims (rate `lambda`, claim sizes `Y ~ H`), by the saddle
point approximation of its compound geometric representation. Optionally, as a later step, the
sensitivity of `psi(u)` to the claim distribution (Gatto, 2020).

## Sources

- Gatto (2020), The stability of the probability of ruin, Stochastic Models 36(1), 112-133.
  Skill `gatto-stability-ruin` in the literature repo. Its Python example has `P(N = 0)` the
  wrong way round (`p0 = theta`): with `rho = lambda mu_H / c`, Pollaczek-Khinchine gives
  `P(N = 0) = 1 - rho`, and `psi(0) = rho`. Use the standard form below, not the skill's code.
- Gatto and Baumgartner (2016), ruin with a diffusion term and finite horizon. Skill
  `gatto-baum-ruin`. Out of scope here (needs a conditional saddle point for the time of
  ruin), see "Later".
- Asmussen and Albrecher (2010), Ruin Probabilities, chapters IV and IX: Pollaczek-Khinchine,
  Cramér-Lundberg asymptotics, exact `psi` for phase-type claims.

## The method in short

With `mu = E Y` and `rho = lambda mu / c < 1` (net profit condition), Pollaczek-Khinchine:

    psi(u) = P(Z > u),   Z = X_1 + ... + X_N,

`N` geometric with `P(N = n) = (1 - rho) rho^n`, and `X_k` i.i.d. from the *equilibrium*
(integrated tail) distribution of the claims, density `(1 - H(x)) / mu` on `x > 0`, with mgf

    M_e(t) = (M_Y(t) - 1) / (t mu).

So `psi(u) = rho P(Z > u | N > 0)`: exactly `MixtureSaddlePointApprox.from_compound(count,
equilibrium(claims))` with `count = negative_binomial(r=1, p=1 - rho)` (scipy's `nbinom(1, p)`
has `P(N = 0) = p`). The atom of `Z` at 0 is `1 - rho`.

The domain of `K_Z` ends at the adjustment coefficient `R`, the positive root of
`lambda (M_Y(R) - 1) = c R`, because `rho M_e(R) = 1` there. `_compound_domain` finds it by
bisection already. So the saddle point approximation inherits the right exponential decay
`psi(u) ~ C exp(-R u)`.

Prototype (exponential claims, `rho = 0.7`, `mu = 2`, the existing code with
`equilibrium(exponential(mu)) = exponential(mu)`): relative error of `psi(u)` below 0.4% for
`u <= 10`, 1.3% at `u = 40`; the computed domain bound equals `R = (1 - rho) / mu` to 1e-16.

## Step 1: `equilibrium(cgf)` factory

`cgfs.equilibrium(cgf)`: the cgf of the integrated-tail distribution of a nonnegative variable,
`K_e(t) = log(M(t) - 1) - log(t mu)`. The difficulty is the removable singularity at `t = 0`.

- Away from 0, `g(t) = (M(t) - 1) / t` satisfies `t g = M - 1`, hence
  `t g^(k) = M^(k) - k g^(k-1)`: a recursion for `g', g'', g'''` from `M^(k) = M m_k(t)`, where
  `m_k` are the tilted raw moments from `K', ..., K''''` (as in `_zero_truncated`). Then
  `K_e^(k)` from `g^(k) / g` by the moment-to-cumulant formulas (`_cumulants_from_moments`).
- Near 0 (`|t| < h`, `h = 0.05 / sd`) the recursion cancels. Use
  `g^(k)(t) = int_0^1 s^k M^(k+1)(s t) ds`, Gauss-Legendre with 20 nodes; `M` is analytic
  there. That gives `K_e`, `K_e'`, `K_e''` and `K_e'''` (needs `M''''`, i.e. `d3K` of the
  claims). `K_e''''` falls back to the class's difference of `d3K` (`_d4K_from_d3K`).
  Correction while implementing: `K_e'''` needs `M''''`, i.e. `d4K` of the claims, not `d3K`.
  The closed-form cumulants at zero are unnecessary: the quadrature is exact at `t = 0`.
- Cumulants at zero in closed form from the raw moments of `Y`:
  `E X_e^k = E Y^(k+1) / ((k + 1) mu)`.
- Domain: that of the claims, in `t` units. Requires `E Y > 0`; the nonnegativity of `Y` is
  the caller's responsibility (docstring).
- Checks: `equilibrium(exponential(mu)) == exponential(mu)`; `equilibrium(gamma(2, s))` is the
  mixture `0.5 gamma(1, s) + 0.5 gamma(2, s)` (compare with `spa.mixture`); derivatives
  against numdifftools; continuity across `|t| = h`.

## Step 2: the ruin probability

A small class or function, not a new approximation engine:

```python
ruin = spa.RuinProbability(claims, intensity=lam, premium=c)   # name open
ruin.psi(u)           # 1 - MixtureSaddlePointApprox.cdf(u)
ruin.adjustment_coefficient   # R, from the compound domain
ruin.lundberg(u)      # C exp(-R u), the Cramér-Lundberg approximation, for comparison
```

- Validates `rho < 1`; for `rho >= 1` ruin is certain, raise.
- `psi(u)` for `u = 0` returns `rho` exactly (the atom), not the approximation.
- The Cramér-Lundberg constant `C = (c - lambda mu) / (lambda M_Y'(R) - c)` (Asmussen and
  Albrecher, chapter IV), with `M_Y'(R) = exp(K_Y(R)) K_Y'(R)`. Check against the
  exponential case, `C = rho`.
- Alternative design: only a function `ruin_probability(u, claims, lam, c)` plus an example.
  Prefer the class: `R`, `C` and the fitted mixture are reused across `u`.

## Step 3: tests (`tests/test_ruin.py`)

- Exponential claims: `psi(u) = rho exp(-(1 - rho) u / mu)`, rtol 2e-2 up to `u = 40`.
- Mixture of two exponentials (hyperexponential claims): `psi` is a sum of two exponentials;
  the rates are the roots of a quadratic (the Laplace transform of `psi` is rational). Gives
  an exact reference with a non-exponential `Z`.
- Gamma(2) claims (Erlang-2, phase-type): exact `psi` again a sum of two exponentials.
- `adjustment_coefficient` against `brentq` on `lambda (M(R) - 1) - c R`.
- `rho >= 1` raises; `psi(0) == rho`.

## Step 4: example

`examples/example_ruin_probability.py`: hyperexponential claims (a light and a heavier claim
type), `psi(u)` exact, saddle point, Cramér-Lundberg and the de Vylder approximation (match
three moments with exponential claims: a one-liner), on a log scale over `u`. Also show that
for steep cgfs the relative error stays bounded as `u` grows, while de Vylder's does not.

## Later (not this PR)

- Done, see `docs/ruin_sensitivity_plan.md`: sensitivity of `psi(u)` to a perturbation of `H` at a claim size `x` (Gatto 2020, Theorem
  3.6): the Gâteaux derivative becomes the derivative of the Lugannani-Rice formula along a
  uniform perturbation of the equilibrium distribution (Lemma 3.2). Needs `d/d eps` of `K`,
  `K'` at the saddle point; a dedicated method on the ruin class.
- Done, see `docs/ruin_finite_horizon_plan.md`: finite-horizon ruin and ruin with diffusion (Gatto and Baumgartner, 2016): conditional
  saddle point approximation for the time of ruin.
- Claims without a closed-form cgf (Weibull with shape > 1, as in Gatto's examples) need a cgf
  by quadrature, like `generalized_normal`. A `weibull` factory would be its own small PR.
- Not possible: heavy-tailed claims (Pareto, lognormal) have no cgf for `t > 0`.
