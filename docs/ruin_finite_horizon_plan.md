# Plan: finite-horizon ruin, and ruin with a diffusion term

Status: done, shipped with its accuracy documented (see "Findings"). Superseded as the
default by `docs/ruin_seal_plan.md`, which also explains why this method is poor for small
capital (the "Open" item below); it remains as `backend="Skovgaard"`. Branch
`feature/ruin-finite-horizon`. Builds on `RuinProbability`
(`docs/ruin_probability_plan.md`, "Later").

Goal: `psi(u, t) = P(T <= t)`, the probability of ruin before time `t` with initial capital `u`,
for the Cramér-Lundberg model, optionally perturbed by a Brownian motion,

    Y_s = u + c s - (Y_1 + ... + Y_{N_s}) + sigma W_s.

## Sources

- Gatto and Baumgartner (2016), Saddlepoint approximations to the probability of ruin in
  finite time for the compound Poisson risk process perturbed by diffusion, Methodol. Comput.
  Appl. Probab. 18(1), 217-235. Literature skill `gatto-baum-ruin`. The idea we take: treat
  the initial capital `x` as a variable, so that `(T, X)` has a joint (defective) distribution
  `nu(dt, dx) = P_x(T in dt) dx`, and `psi(x, t) / psi(x) = P(T <= t | X = x)` is a conditional
  cdf: Skovgaard's approximation, `BivariateSaddlePointApprox.conditional_cdf`. The skill's
  formulas (its K, its roots) are garbled; the transform below is our own derivation.
- Kyprianou (2014), Fluctuations of Lévy Processes, Theorem 8.1: for a spectrally negative
  Lévy process `Y` with Laplace exponent `psi_Y`, scale functions `W^(q)`, `Z^(q)` and
  `Phi(q)` the largest root of `psi_Y = q`,
  `E_x[e^{-q T}; T < inf] = Z^(q)(x) - q W^(q)(x) / Phi(q)`, with Laplace transforms
  `1 / (psi_Y(s) - q)` and `psi_Y(s) / (s (psi_Y(s) - q))`.
- Asmussen and Albrecher (2010), chapter V: exact `psi(u, t)` for exponential claims as an
  integral over `[0, pi]` (Asmussen 1984). Checked against Monte Carlo (four cases, within
  the simulation's standard error). The test reference.

## The joint cgf

Write `kappa(v) = lambda (M_Y(v) - 1) - c v + sigma^2 v^2 / 2`, the exponent of the claim
surplus (`psi_Y(s) = kappa(-s)`), and `h(v) = kappa(v) / v = lambda mu M_e(v) - c +
sigma^2 v / 2`, smooth at 0 through `equilibrium`. With `a` the argument for `T` (`q = -a`)
and `b` for `X` (`s = -b`), and `r(a)` the smaller root of `kappa(r) = -a`, the transform
above becomes

    M(a, b) = int int e^{a t + b x} nu(dt, dx) = h[b, r] / (-kappa[b, r]),

with `f[b, r] = (f(b) - f(r)) / (b - r)` the divided difference. Checked: for exponential
claims `M(0, b) = rho / (R - b)`, the transform of `psi(x) = rho e^{-R x}`. Normalized,
`K(a, b) = log M(a, b) - log M(0, 0)`, with
`M(0, 0) = int psi = (lambda E Y^2 + sigma^2) / (2 (c - lambda mu))`.

- Domain: `a < a_max = -min kappa` (at `r* = argmin kappa`), and `b < r_bar(a)`, the larger
  root of `kappa = -a`, where `kappa[b, r]` changes sign. Not linear: declared as the outer
  bound `a < a_max`, `b <` the claims' bound, with `K` NaN beyond (as
  `jensen_multivariate_gamma`). `a_max` can be small (0.027 for exponential claims with
  `rho = 0.7`), so numerical derivatives step outside the domain: the prototype with
  numdifftools returned NaN. Hence analytic derivatives.
- Gradient and Hessian: `K = F(b, r(a))`, `F = log h[b, r] - log(-kappa[b, r])`,
  `r' = -1 / kappa'(r)`, `r'' = kappa''(r) r'^3`; `K_a = F_r r'`, `K_b = F_b`,
  `K_aa = F_rr r'^2 + F_r r''`, `K_ab = F_br r'`, `K_bb = F_bb`. The partial derivatives of a
  divided difference: `D_b = (f'(b) - D) / (b - r)`, `D_r = (D - f'(r)) / (b - r)`,
  `D_bb = (f''(b) - 2 D_b) / (b - r)`, `D_rr = (2 D_r - f''(r)) / (b - r)`,
  `D_br = (D_b - D_r) / (b - r)`; for `|b - r|` small, by Gauss-Legendre from
  `D = int_0^1 f'(r + s (b - r)) ds` (and `s`, `1 - s` weights for the derivatives).
  Needs `kappa'''` and `h'''`: the claims' `d3K` and the equilibrium's `d3K` (claims' `d4K`).
- `r(a)`: Newton from the left, monotone for a convex decreasing function, started where
  `kappa(r0) + a > 0` (`r0 = -(|a| + 1) / |kappa'(0)|`, by the tangent at 0).
- `dK_inv`: the saddle point minimizes the convex `K(a, b) - a t - b x`. Damped Newton from
  `(0, 0)`, halving the step until the objective is finite and lower. This keeps it inside the
  curved domain, which the generic root finder does not.

## Diffusion in the infinite horizon

`psi(u) = P(M > u)`, `M` the maximum of the claim surplus, with `E e^{b M} = h(0) / h(b)`
(Pollaczek-Khinchine; for `sigma = 0` it is the compound geometric form). For `sigma > 0`
there is no atom at 0 (`psi(0) = 1`: the Brownian motion crosses at once), so `psi` is the
plain Lugannani-Rice tail of `K_M(b) = log(-h(0)) - log(-h(b))`, domain `b < R`, `R` the
positive root of `kappa`. The Cramér-Lundberg constant becomes `C = (c - lambda mu) /
kappa'(R)`, the same formula for `sigma = 0`. `sensitivity` raises for `sigma > 0`.

## Steps

1. `RuinProbability(claims, intensity, premium, diffusion=0)`: `psi`, `adjustment_coefficient`
   and `lundberg` for `sigma > 0`.
2. The joint cgf of `(T, X)`, `_ruin_time_cgf` in `cgf_base.py`, with its `dK_inv`.
3. `RuinProbability.psi(u, t=None)`: with `t`, `psi(u) * P(T <= t | X = u)` by the conditional
   cdf; broadcast `u` and `t`.
4. Tests: exponential claims against Asmussen's formula; `t -> inf` gives `psi(u)`; the
   gradient and Hessian against numdifftools inside the domain; `M(0, b)` against the known
   transform; `sigma > 0`: `psi(u)` against the exact value for exponential claims with
   diffusion (a sum of two exponentials, Dufresne and Gerber 1991), `psi(u, t)` against a
   Monte Carlo reference computed once and stored.
5. Example: `psi(u, t)` against `t` for a few `u`, with and without diffusion.

## Findings (prototype, exponential claims, `lambda = 0.7`, `c = 1`, `sigma = 0`)

`_ruin_time_cgf` in `cgf_base.py` works: `K(0, b)` equals the exact transform to rounding,
`E X = 1 / R`, the gradient matches numdifftools and the Hessian matches differences of the
gradient to 1e-8. The damped Newton `dK_inv` converges (tolerance 1e-10, relative).

Relative error of `psi(x) * P(T <= t | X = x)` against Asmussen's exact `psi(x, t)`:

| x \ t | 1 | 3 | 10 | 30 | 100 |
|---|---|---|---|---|---|
| 0.5, Skovgaard | nan | +18.6% | +12.0% | +3.3% | -0.1% |
| 0.5, Kolassa (2nd order) | nan | -34.9% | -20.8% | -3.9% | -0.4% |
| 1, Skovgaard | nan | +14.9% | +10.6% | +3.1% | nan |
| 3, Skovgaard | +5.8% | +8.1% | +7.4% | +2.9% | -0.1% |
| 3, Kolassa | -3.6% | -6.3% | -7.0% | -2.6% | -0.3% |
| 10, Skovgaard | +2.1% | +3.3% | +4.0% | +2.9% | +0.8% |
| 10, Kolassa | +0.1% | -0.2% | -0.7% | -0.4% | +0.4% |

Kolassa used third and fourth derivatives by central differences of the analytic Hessian.
About 10 s per point; some points fail (nan).

- Not the jump of the `x`-"density" `psi(x) / int psi` at 0: weighting by `x` instead
  (`K + log K_b`) gives the same errors to three digits.
- The marginal of `T` alone (Lugannani-Rice on `K(a, 0)`) is already 7-9% off for small `t`,
  2-2.5% at second order: the difficulty is in `T`, whose density under `nu` is positive at 0
  and has a long tail (`a_max = 0.027` against `E T = 11`).
- So: accurate for capital of several mean claims and more, poor for small capital. Gatto and
  Baumgartner report errors below 0.5% for `sigma = 0.5`, `x = 1`; not reproduced (the
  diffusion case is not built yet).

### After fixing the saddle point solver

The NaNs above were the damped Newton stopping test (1e-10 relative, below the rounding of
`K`); with 1e-8 every point works, at about 1.5 s per point. Final errors (`sigma = 0`), largest
over `t = 1..100`: `u = 0.5`: +19% / -35% (order 1 / 2); `u = 1`: +15% / -22%; `u = 3`: +8% /
-7%; `u = 10`: +4% / -1.8%; `u = 20`: +3.2% / -1.0%.

With diffusion (`lambda = 1`, `c = 1.1`, `sigma = 0.5`): the infinite-horizon `psi(u)` is within
0.9% of the exact Dufresne-Gerber value, but the finite horizon is 24-34% too high for
`u <= 3` and 11% at `u = 10` (order 1; order 2 worse), against Monte Carlo that is exact in
time (Brownian bridge crossings between claims) and checked against the exact `psi(3)` at a
long horizon. The time cgf is finite only for `a < 0.0021` against `E T = 121`. The literature
skill's numbers for this case are wrong: it quotes `psi(1) = 0.37`, the exact value is 0.852.

Open: a formulation that handles the skewness of `T` (Gatto and Baumgartner report errors
below 0.5% for this case, which we do not reproduce without the paper itself).
