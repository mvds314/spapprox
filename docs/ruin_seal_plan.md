# Plan: finite-horizon ruin by a generalized Seal formula

Status: done, branch `feature/ruin-seal`. Follows `docs/ruin_finite_horizon_plan.md`,
whose method (Skovgaard's conditional cdf of the time of ruin) is poor for small capital and
with diffusion.

## Why the old method cannot be fixed

1. Gatto and Baumgartner (2016) use the same method. Their R package `finiteruinprob`
   (CRAN, version 0.6, `ruinprob.finite.sdp`) builds the same double transform
   (`K.tilde`, our `h[b, r] / (-kappa[b, r])`) and applies the same conditional
   Lugannani-Rice formula; it only parametrizes the time argument by the root `r`, which
   leaves the saddle point unchanged. Their small errors are for large capital, the
   large-deviation regime, where ours are small as well.
2. The error is in the time of ruin itself, not in conditioning on the capital. Lugannani-Rice
   applied to the *exact* transform of `T` for fixed `u` (exponential claims,
   `E_u[e^{-qT}; T < inf] = (1 + q / (c r(q))) e^{-rbar(q) u}`) gives the same errors as the
   bivariate method, to a tenth of a percent: +19% / -35% (order 1 / 2) at `u = 0.5`. Under
   `P_u` the time of ruin has a positive density at 0 (a first claim larger than `u`) and a
   long tail (`a_max = 0.027` against `E T = 1.2`): no saddle point in the time variable fits
   it.

So we need a representation in which time is fixed and the saddle point acts on the capital.

## The formula

Let `Y_s = c s - S_s + sigma W_s` be the change of the capital by time `s`, a spectrally
negative Lévy process with `log E e^{-theta Y_s} = s kappa(theta)`, and `f_s` the density of
`Y_s`. Then

    psi(u, t) = P(Y_t < -u) + int_0^t f_{t-s}(-u) E[Y_s^+] / s ds.

Proof. Reverse time, `Yhat_r = Y_t - Y_{(t-r)-}`, which has the law of `Y`. Then
`inf_{s<=t} Y_s = Y_t - M_t` with `M_t = sup_{r<=t} Yhat_r`, so
`psi(u, t) = P(M_t - Y_t > u)` (written with `Yhat` as `Y`). Split on `Y_t < -u`. Otherwise
`M_t > Y_t + u` means the first passage `tau_x` above `x = Y_t + u > 0` happens before `t`.
`Y` creeps upward, so by the strong Markov property at `tau_x` and Kendall's identity
`P(tau_x in ds) = (x / s) f_s(x) ds` (Borovkov and Burq 2001, Electron. Commun. Probab.
6; Kyprianou 2014, chapter 6):

    P(Y_t >= -u, M_t > Y_t + u) = int_{y >= -u} int_0^t ((y + u) / s) f_s(y + u) f_{t-s}(-u) ds dy,

as `Y_t - Y_{tau_x} = y - x = -u`. Integrating `z = y + u` over `(0, inf)` gives
`E[Y_s^+] / s`. For `sigma = 0`, with `E[Y_s^+] / (c s) = 1 - psi(0, s)` (the ballot
theorem), this is Seal's formula (Asmussen and Albrecher 2010, chapter V):
`1 - psi(u, t) = F(u + ct, t) - c int_0^t (1 - psi(0, t - s)) f(u + cs, s) ds`.

Checked: with exact densities for exponential claims (`sigma = 0`) it equals Asmussen's
`psi(u, t)` to 12 digits.

## The saddle point

Each piece is a distribution at a fixed time: `X_s = -Y_s`, a compound Poisson sum with drift
and a Brownian part. Its saddle point approximation is poor for small `lambda s`, where
`X_s` is nearly the atom `-cs` (or a narrow normal) plus at most one claim: the plain density
is 2.4 times too high at `lambda s = 0.07`, and the Lugannani-Rice tail goes negative. So
split on the number of claims `N_s`:

- `N_s = 0`, probability `e^{-lambda s}`: `X_s = -c s + sigma W_s`, exact (a point mass for
  `sigma = 0`).
- `N_s >= 1`: the saddle point approximation of `compound(poisson(lambda s), claims,
  given_positive=True)` plus `norm(0, sigma sqrt(s))`, shifted by `-c s`. Where
  `e^{-lambda s}` underflows, the plain compound.

Then `f_t(-u)`, `P(Y_t < -u)` and `E[Y_s^+] = -E[X_s; X_s <= 0]` (`partial_expectation`) mix
the two parts. The integral: Gauss-Legendre on each half of `[0, t]`. On `s <= t/2`,
`s = (t/2) w^2` removes the `s^{-1/2}` singularity of `E[Y_s^+] / s` at 0 for `sigma > 0`. On
`tau = t - s <= t/2`, `tau = e^z` over 14 units of `z`: `f_tau(-u)` lives on `tau` of a few
times `u / (c - lambda mu)` however long the horizon, and vanishes as `tau -> 0`. A single
rule in `s = t w^2` (the prototype) is 6% off at `t = 3000`; the split rule is within 0.07%
of the exact value, and 15 or 30 nodes per half agree to 0.002%. Default 20 per half. One
saddle point approximation per node, shared by all `u` with the same `t`.

## Prototype results (single rule, 30 nodes; the library gives the same to 0.01%)

Exponential claims (mean 1), `lambda = 0.7`, `c = 1`, against Asmussen's exact value, relative
error in %, `t = 1, 3, 10, 30, 100`:

| u    | order 1                       | order 2                           |
| ---- | ----------------------------- | --------------------------------- |
| 0.5  | +3.7 +6.2 +4.8 +3.7 +3.3      | -0.56 +0.13 +0.11 +0.08 +0.11     |
| 1    | +3.9 +6.1 +4.6 +3.4 +3.0      | -0.49 +0.19 +0.13 +0.09 +0.11     |
| 3    | +4.6 +5.2 +3.7 +2.5 +2.0      | -0.11 +0.28 +0.13 +0.08 +0.07     |
| 10   | +4.4 +3.2 +2.3 +1.4 +0.8      | +0.39 +0.13 +0.04 +0.02 +0.01     |

With diffusion (`lambda = 1`, `c = 1.1`, `sigma = 0.5`) against Monte Carlo (standard error
0.1-0.4%): order 2 is -0.04%, -0.03%, +0.16% at `(u, t) = (3, 10), (10, 30), (10, 100)`
(order 1: +2.0%, +0.9%, +0.6%). The old method: 24-34% and 11%.

`u = 0` now works for `sigma = 0` (-0.6% at `t = 1`, +0.08% at `t = 10`).

## Steps

1. `RuinProbability.psi(u, t, backend="Seal")`, the new default; the old method stays as
   `backend="Skovgaard"`. `nodes` (default 30) sets the quadrature.
2. Tests: exponential claims against Asmussen on a grid (order 2 within 1%); diffusion against
   the Monte Carlo values; gamma claims against the same formula with exact densities;
   `t -> inf` against `psi(u)`; `u = 0`; broadcasting.
3. Docstring, example, skill reference, TODO.
