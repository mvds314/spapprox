# Plan: studentized bootstrap distributions and bootstrap-t intervals

Status: plan. Builds on `MultivariateEstimatingEquationSaddlePointApprox`
(`docs/vector_estimating_equations_plan.md`), whose "Not done" list this plan picks up: tail
probabilities for one component of `tau_hat` without integrating the density over a grid.

Goal: the bootstrap distribution of a studentized statistic `Z* = (T* - t) / V*^(1/2)` without
resampling, and from it bootstrap-t confidence intervals: first for the mean, then for Huber's
M-estimates of location. This is the main open item of Kuonen's thesis (`docs/TODO.md`).

## Sources

- Kuonen (2001), PhD thesis, chapter 6 (distributions) and chapter 7 (intervals, coverage
  study). Section 6.2 is the method, 6.3 the studentized mean, 6.4 Huber's M-estimates, 6.5.2
  numerical integration. PDF in the books folder (`Mean, sum, ratio, and estimating equations`).
- Daniels and Young (1991), Saddlepoint approximation for the studentized mean, with an
  application to the bootstrap, Biometrika 78. Table 3 is the benchmark below.
- Kuonen (2005), Studentized bootstrap confidence intervals based on M-estimates.
- Davison and Hinkley (1997), section 9.5.3. Skill `davison-hinkley-resampling`.

## The method in short

`Z*` and nuisance statistics `S*` solve `d` estimating equations
`sum_i psi(x_i; z, s) f_i* = 0` with multinomial frequencies `f*` (Poisson weights given `n`).
For the studentized mean (Kuonen (6.3), data centred so `t = 0`):

    psi(x; z, s) = (x - z sqrt(s), x^2 - s (1 + z^2)),

with `s` the bootstrap variance `n^-1 sum (X_i* - Xbar*)^2`. The joint saddle point density
`f(z, s)` is what `MultivariateEstimatingEquationSaddlePointApprox` already computes. The
marginal of `z` follows by integrating out `s`: numerically, or by Laplace's method (Kuonen
(6.2.8)), and the tail probability by a Lugannani-Rice type formula with an adjusted `v`
(Kuonen (6.2.12)-(6.2.13); DiCiccio, Field and Fraser 1990; the "Temme" column of Daniels and
Young).

## What already works (prototype)

Davison and Hinkley's data, centred (Daniels and Young, section 6):
`-8.27, -7.47, -4.87, -2.87, -1.27, -0.67, -0.57, 3.93, 6.13, 15.93`. With the class as it is,
`psi` above, `weights=poisson(1)`, `given=10`, `bracket=[(-3, 1.6), (0.5, 140)]`,
`fit_pdf(num=81)`, the grid marginal reproduces Daniels and Young's "Integrated" column:

| lambda | Q(lambda) here | DY integrated | DY simulated | f here | DY integrated |
|---|---|---|---|---|---|
| -1.8 | 0.9981 | 0.9983 | 0.9978 | 0.0072 | 0.0071 |
| -1.0 | 0.9680 | 0.9680 | 0.9661 | 0.0971 | 0.0970 |
| -0.6 | 0.8951 | 0.8950 | 0.8901 | 0.3068 | 0.3064 |
| 0.0 | 0.4626 | 0.4624 | 0.4769 | 1.1547 | 1.1589 |
| 0.2 | 0.2398 | 0.2402 | 0.2490 | 0.9947 | 0.9993 |
| 0.6 | 0.0237 | 0.0239 | 0.0245 | 0.1680 | 0.1659 |
| 1.0 | 0.0011 | 0.0011 | 0.0011 | 0.0084 | 0.0082 |

(`Q = P(Lambda > lambda)`; the OCR of the paper lost the minus signs, the order of the rows
restores them.) The method is right. What is missing:

- **Speed**: 23 s for one marginal, because the grid has `81^2` joint saddle points.
- **Noise**: thousands of `RuntimeWarning`s (overflow in `poisson`'s `K`, and in the damped
  Newton step `decrement = g @ step`) while solving off the support.
- **No tail formula** without the grid, and no interface for intervals.

## Step 1: quiet and robust solver

- Silence the overflow in the vectorized `K_W` evaluation and in `_solve` (`np.errstate`
  around the Newton loop; points that do not converge already become NaN). Test: no
  warnings escape `fit_pdf` on the example above (`pytest.warns` inverse, `-W error`).

## Step 2: Laplace marginal density

`marginal_pdf(j, tau_j, backend="laplace")` on the existing class, generic in `p`:

- For each `tau_j`, maximize `log f(tau_j, s)` over the nuisance components `s` (`p - 1` of
  them) by Newton with numerical derivatives (or BFGS); start at the previous point's optimum
  when sweeping, at the observed estimate otherwise (Kuonen's starting values).
- `f_j(tau_j) ~ f(tau_j, s~) (2 pi)^((p-1)/2) det(H)^(-1/2)`, `H` the negative Hessian of
  `log f` in `s` at `s~`. This is Tierney-Kadane with the full prefactor; Kuonen's (6.2.8) is
  the same with analytic pieces.
- Normalize on a 1-d grid (cheap), as `normalize_pdf` does elsewhere.
- Cost: about 20 joint densities per point instead of `num^(p-1)`, so 50-100x faster at
  `p = 2`.
- Danger (Daniels and Young, section 5): `log f` in `s` can be bimodal, e.g. with an outlier,
  and Laplace then picks one mode. Detect it: compare `H` and the optimum from two starts; on
  disagreement, or by request (`backend="grid"`), fall back to the 1-d numerical integral over
  `s` for that `tau_j`. Keep the 2-d grid as the reference in tests.

Test: Daniels and Young's "Laplace" density column (their Table 3(a), renormalized) and the
grid marginal, rtol about 2%.

## Step 3: marginal tail probability

`marginal_cdf(j, tau_j, backend="laplace")`:

- Default: integrate the Laplace marginal density on a 1-d grid (robust, reuses step 2).
- `backend="temme"`: Kuonen (6.2.12)-(6.2.13), `w = sign(t - t0) sqrt(2 K~)` and
  `v = -dK/dt |K''|^(1/2) |d^2K/ds ds'|^(1/2) / J`, plugged into Lugannani-Rice. Needs the
  derivatives of `psi` in `s` and `t` (`dpsi`, and `d^2 psi / ds ds'`, numerical by default)
  and the multinomial cgf `n log sum_i p_i exp(zeta' psi_i)` rather than the conditional
  ratio form. Implement it for multinomial weights only (the bootstrap); other weights raise
  `NotImplementedError`.
- Test against Daniels and Young's "Temme" column (2-3 decimals) and the grid.

## Step 4: the studentized mean and bootstrap-t intervals

- `MultivariateEstimatingEquationSaddlePointApprox.studentized_mean(x)` (classmethod) or a
  thin class `StudentizedBootstrap(x)`: centres the data, sets `psi`, the analytic `dpsi`
  (Kuonen's 2x2 matrices) and a bracket from the data (`z` in `+-` a few, `s` in
  `(min, max)` of the possible bootstrap variances).
- `ppf(q)` of `Z*` and `interval(level)`: the bootstrap-t limits
  `(t - v^(1/2) z_(1 - alpha), t - v^(1/2) z_alpha)` with `t`, `v` from the data. State the
  scaling convention: with `S` the plug-in variance, `V = S / n` for the mean; `Z*` as in
  Kuonen (6.3.1) uses `S`, so the factor `sqrt(n)` must be consistent between `Z*` and `v`.
- Tests: Daniels and Young Table 3 (tail probabilities); Monte Carlo bootstrap with a fixed
  seed and `B = 200000` for the interval end points (rtol 1e-2); the Cushny and Peebles data
  (Kuonen Example 6.1, `n = 10`) against Monte Carlo.

## Step 5: Huber M-estimates (second PR)

- Huber's location estimate with fixed scale (Kuonen 6.4.1): `d = 2`, `psi` (6.4.4) with
  derivatives (6.4.5)-(6.4.7). Note `sum psi_k'` is the number of observations inside
  `(theta - k sigma, theta + k sigma)`, so the derivatives in `s` are piecewise and the
  density has kinks; numerical derivatives must not straddle the kinks.
- With initial MAD scaling (6.4.2): the MAD is held at its observed value `sigma_0`, so it is
  the fixed-scale case with `x / sigma_0` ((6.4.9)).
- Huber's proposal 2 (6.4.3): location and scale estimated jointly, `d = 3`, two nuisance
  statistics. A real test of the `p - 1 = 2` Laplace.
- Tests against Monte Carlo bootstraps, and Kuonen's Newcomb, Short and copper data where his
  figures give numbers.

## Step 6: coverage example (third PR, optional)

`examples/example_studentized_bootstrap_coverage.py`: a reduced version of Kuonen's chapter 7
simulation (Table 7.4): coverage of the saddle point bootstrap-t, the Monte Carlo
bootstrap-t, normal and Student t intervals for the mean of skewed samples. Slow; mark it so.

## Order and size

Steps 1-4 are one PR (method, mean, intervals); step 5 the second; step 6 optional. Write the
Huber derivatives into this plan before starting step 5.
