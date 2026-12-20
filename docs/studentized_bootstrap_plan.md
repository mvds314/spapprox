# Plan: studentized bootstrap distributions and bootstrap-t intervals

Status: done (26.12.26-26.12.28, see Outcome). Builds on `MultivariateEstimatingEquationSaddlePointApprox`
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

## Outcome

### Steps 1-4 (26.12.26)

Built as planned, with these changes:

- **One exponent for Laplace and Temme.** `_terms(tau)` splits the density into
  `|det J| exp(logP - E)`. The nuisance components minimize the exponent `E`, not `log f`, as in
  Daniels and Young (4.4). Then the Laplace marginal does not depend on how the nuisance is
  parametrized (tested: variance against standard deviation, rtol 1e-6), and Temme's `u`
  follows from the same pieces: `u = dE/dtau_j / (|det J| exp(logP) (2 pi)^(p/2)
  det(H)^(-1/2))`. The gradient of `E` is analytic, `-J^T s_S`, so only its Jacobian in the
  nuisance is numerical. For `p = 1` both reduce to the scalar class exactly (tested, rtol
  1e-8). This works for any weights, not only multinomial ones: no need for Kuonen's
  (6.2.12)-(6.2.13) with the multinomial cgf.
- **Continuation.** A start at `(tau_j, tau_hat_-j)` often lies outside the support (for
  `z = -1.8` the mean `z sqrt(v)` falls below the smallest observation), so the minimization
  continues from the nearest minimum found before, in steps of at most 0.5 sd. The two-start
  check of the plan remains, but it cannot see minima in disconnected pieces of the support
  (two clusters: `z` near `+-c` for small `v`); the docstring says so.
- **A fourth backend, `"integrate"`** (`p = 2`): sweep the joint density along the nuisance
  from the minimum and integrate a spline, the plan's 1-d fallback. For the Cushny and
  Peebles data (an outlier, a tie) the exponent is far from quadratic in `v` (curvature from
  546 down to 41 and back up within 0.3 in `z`), and the Laplace density wobbles. The
  integrated density is smooth and reproduces Daniels and Young's "Integrated" column within
  1e-3, better than the 81 x 81 grid.
- **Marginal grid by sweeping.** `_marginal_grid` steps out from `tau_hat` until the density
  drops below 1e-10 of its center value, with steps that grow in the tails, and integrates a
  cubic spline. No bracket needed. The saddle point approximation puts mass beyond
  `|z| = sqrt(n - 1)`, where no resample reaches: with continuous weights `z` is unbounded.
  The mass is negligible (normalizing within the bound changed nothing at 1e-4), but the
  studentized class sets that bound as the bracket, which saves three quarters of the time.
- **Speed.** The cgf wrappers' conversions dominated (51,000 calls to `K`, `dK`, `d2K`);
  `_weight_fns` evaluates the raw functions with a direct check of scalar domain bounds. The
  81 x 81 grid went from 23 s to 10 s, a Laplace marginal grid takes about a second, a Temme
  point 20-60 ms.
- **Warnings.** `_terms` runs under `np.errstate(all="ignore")`: no warnings escape (tested).
- **Class name.** `StudentizedMeanSaddlePointApprox(x)`, by composition (`.approx`), with
  `pdf`, `cdf`, `ppf`, `interval`. Backends `"temme"` (default for cdf/ppf), `"laplace"`
  (default for the pdf), `"integrate"`; not `"grid"`, which needs a fine grid to be accurate.

Results on Davison and Hinkley's data (`tests/test_studentized_bootstrap.py`):

- Temme tail probabilities equal Daniels and Young's Temme column to 4 decimals at all 14
  points but `lambda = 0`, where theirs is 0.4715 and ours 0.4787. Ours is consistent with the
  values at `+-0.01` (Temme is singular at the mode; we interpolate across it) and closer to
  their simulated 0.4769.
- Laplace densities equal their Laplace column within 0.0015.
- Against a Monte Carlo bootstrap (10^6 resamples), the Temme cdf errs by at most 0.007 on
  `[-1.6, 0.8]`, the Laplace one by 0.011, the integrated one by 0.015: normalizing hurts near
  the centre, as in Daniels and Young's Table 3. For the Cushny and Peebles data all three err
  by about 0.03; their bootstrap distribution is lumpy.
- 95% bootstrap-t interval: (13.84, 25.37) by saddle point, (13.78, 25.45) by Monte Carlo;
  Student t gives (12.73, 23.01). `examples/example_studentized_bootstrap.py`.

Not done then: step 5 (Huber) and step 6.

### Step 5 (26.12.27): Huber M-estimates

**Formulation.** `sum_i psi_k'(e_i)`, the number of observations within `k sigma` of the
estimate, is a lattice variable. Davison and Hinkley (Example 9.20) and Kuonen (6.4.3) fix it
at its observed value `n c` for proposal 2; we do so for all three scales, so each is a `p = 2`
problem (not `p = 3`, as this plan assumed). With `A = n^-1 sum psi_k^2(e_i)` and `Z* = z`,
`theta* = theta_hat + z sigma* sqrt(A*) / (c sqrt n)`, so

    e_i = (x_i - theta_hat) / sigma - z sqrt(A) / (c sqrt n),
    psi(x_i; z, .) = (psi_k(e_i), psi_k(e_i)^2 - A),

with nuisance `sigma` and `A = gamma` for proposal 2, and nuisance `A` and `sigma` fixed (1 or
the MAD) otherwise. Kuonen's (6.4.4) for the fixed scale differs: it sums `psi_k^2` over the
original data at `s` and keeps the count random. Ours treats the three scales alike.

**Derivatives** (`psi' = 1{|e| < k}`, `p = psi_k(e)`):

- `de/dz = -sqrt(A) / (c sqrt n)`; `de/dsigma = -(x - theta_hat) / sigma^2` (proposal 2);
  `de/dA = -z / (2 c sqrt(n A))` (fixed scale).
- `d psi_1 = psi' de`, `d psi_2 = 2 p psi' de`, and `-1` added to `d psi_2 / dA`.

Tested against central differences (1e-10).

**Kinks.** `psi_k` is piecewise linear, so the tilted Jacobian, and with it `|det J|` and the
gradient of the exponent, jump where an observation crosses `|e_i| = k`. For proposal 2 the
minimum over `sigma` often sits on such a kink (the gradient jumps from -0.16 to +0.15 for
the EMT6 data at `z = -0.5`, `|det J|` from 57 to 72), where Newton fails. `_minimize_exponent`
now falls back to Brent's method for one nuisance component, with the curvature as a secant
over 0.02 sd, and `_integrated_at` steps at least 0.01 sd. Laplace and Temme stay unreliable
at kinks: for the Michelson data Temme's cdf was 0.014 where it should be 0.29. Hence the
default backend of `StudentizedHuberSaddlePointApprox` is `"integrate"`. The several-minima
warning is off inside `"integrate"`, which only uses the minimum as the start of its sweep.

**Results.** Maximum cdf error over 15 quantiles against 200,000 Monte Carlo resamples of the
statistic with the count fixed:

| data | scale | temme | laplace | integrate |
|---|---|---|---|---|
| EMT6 | 1 | 0.0012 | 0.0033 | 0.0019 |
| EMT6 | MAD | 0.0010 | 0.0014 | 0.0018 |
| EMT6 | proposal 2 | 0.0136 | 0.0092 | 0.0035 |
| Michelson | MAD | 0.0012 | 0.0030 | 0.0031 |
| Michelson | proposal 2 | 0.2760 | 0.0272 | 0.0039 |
| copper | 1 | 0.0017 | 0.0038 | 0.0033 |
| copper | MAD | 0.0017 | 0.0046 | 0.0012 |
| copper | proposal 2 | 0.0305 | 0.0318 | 0.0111 |

Michelson with scale 1 has fewer than two observations within `k` of the estimate (the data
spread over hundreds) and raises a `ValueError`.

**The fixed count matters.** The full bootstrap statistic, with the count random, differs: its
2.5% and 97.5% quantiles differ from those with the count fixed by up to 20% (Michelson, MAD:
-1.69 against -2.07). The saddle point follows the fixed-count statistic, as its construction
says. For the copper data the 95% intervals are (2.833, 3.456) by saddle point, (2.836, 3.456)
by Monte Carlo with the count fixed, and (2.866, 3.490) with the count random. Which of the two
covers better is a question for step 6.

**Speed.** 6-15 s per approximation for the `"integrate"` grid (1-2 s since step 7), about 1 s
with `"temme"`.

`StudentizedHuberSaddlePointApprox(x, k=1.345, scale="proposal2")`, sharing `pdf`, `cdf`,
`ppf` and `interval` with `StudentizedMeanSaddlePointApprox` through
`_StudentizedSaddlePointApprox`; `tests/test_studentized_huber.py`,
`examples/example_studentized_huber.py`.

### Step 6 (26.12.28): coverage

`examples/example_studentized_bootstrap_coverage.py`: n = 20, four distributions (normal,
t3, 0.8 N(0, 1) + 0.2 N(10, 1), chi2_5), nominal 90% and 95%, coverage from p-values as in
Kuonen (7.2.3)-(7.2.7), one Temme cdf value per sample. The true value for proposal 2 is its
functional, by numerical integration (4.6617 for chi2_5; Kuonen's Table 7.3, from 10^6 draws:
4.6651). The script takes the number of samples as an argument (default 200, 3.5 minutes).

Results with 1000 samples per distribution (standard errors 0.9 / 0.7):

| method | normal | t3 | mixture | chi2_5 |
|---|---|---|---|---|
| mean, saddle point | 89.4 / 95.2 | 87.1 / 92.5 | 95.2 / 97.8 | 90.5 / 94.9 |
| mean, Monte Carlo | 89.7 / 95.2 | 87.3 / 92.5 | 94.8 / 97.6 | 90.3 / 95.1 |
| mean, Student t | 89.8 / 95.2 | 90.3 / 95.7 | 87.6 / 92.2 | 89.9 / 93.6 |
| mean, normal | 88.1 / 93.3 | 88.4 / 94.2 | 86.5 / 91.1 | 88.4 / 92.4 |
| proposal 2, saddle point | 88.4 / 94.3 | 88.3 / 93.1 | 71.1 / 75.4 | 89.9 / 94.9 |
| proposal 2, MC, count fixed | 90.3 / 95.4 | 90.3 / 94.2 | 71.5 / 75.3 | 90.1 / 95.4 |
| proposal 2, MC, full | 90.5 / 95.8 | 91.7 / 95.1 | 73.1 / 79.8 | 91.0 / 95.5 |
| proposal 2, normal | 85.7 / 91.0 | 88.1 / 93.3 | 66.2 / 74.5 | 83.8 / 89.6 |

Findings:

- The saddle point bootstrap-t of the mean reproduces the Monte Carlo bootstrap-t within 0.5.
- For proposal 2, Temme undercovers its target by 1-2 points (normal, t3). This is the kink
  error of step 5, and it does not cancel: recomputing the p-values near the 90% limits with
  `"integrate"` gave 90.0 (normal) and 89.4 (t3) instead of 88.2 and 88.4, against 90.8 and
  90.0 by Monte Carlo with the count fixed (500 samples each). Use `"integrate"`, the class
  default, where accuracy matters.
- **The fixed count, the open question of step 5:** it costs 0.2-1.4 points of coverage
  against the full statistic, most for t3. Small, so the Davison-Hinkley simplification is
  acceptable; a random-count version stays in `docs/TODO.md` as a refinement.
- The mixture defeats proposal 2 at n = 20 (71-80%): its sampling distribution is far from the
  limit 0.586 (mean 1.05, 95% quantile 3.6 in 20000 samples), as a few observations near 10
  inflate the scale. Kuonen reports about 90%, but treats this mixture as symmetric, so his
  `theta_0` likely differs; we could not reconstruct it.
- Not done: Kuonen's Huber with fixed scale and MAD scale, the Cauchy, slash and folded
  distributions, other `n`, and interval lengths (his 7.2.4).


### Step 7 (26.12.55): the kinks, Temme against a faster `"integrate"`

The aim was the speed of Temme (0.05 s per cdf value) for proposal 2 without its error at the
kinks, by smoothing its derivatives. We compared the cdf at 12 quantiles with 40,000 Monte Carlo
resamples of the fixed-count statistic, for 15 samples: EMT6, Michelson, copper, and 12
simulated ones with n = 20 (5 normal, 5 t3, 2 chi2_5).

| method | rms error | max error |
|---|---|---|
| Temme | 0.0075 | 0.042 |
| Temme, slope of the minimized exponent as a secant over +-0.02 sd | 0.0126 | 0.136 |
| the same over +-0.1 sd | 0.0130 | 0.120 |
| the same over +-0.25 sd | 0.0201 | 0.161 |
| the same over +-0.5 sd | 0.0492 | 0.290 |
| Temme, `psi_k` rounded over `k +- 0.1` | 0.0086 | 0.049 |
| Temme, `psi_k` rounded over `k +- 0.2` | 0.0060 | 0.028 |
| Temme, `psi_k` rounded over `k +- 0.4` | 0.0064 | 0.021 |
| Temme, `psi_k` rounded over `k +- 0.8` | 0.0084 | 0.025 |
| `"integrate"`, one saddle point at a time | 0.0026 | 0.012 |
| `"integrate"`, in batches (prototype) | 0.0022 | 0.010 |

- Smoothing does not repair Temme. The secants make it worse, also with the integrated density
  in place of Laplace's (rms 0.029 and up). Temme's formula integrates by parts and drops a
  remainder that is small only if the ratio of the density to the normal one varies slowly; at
  a kink it jumps. Rounding `psi_k` helps little, and changes the statistic.
- The time of `"integrate"` went into about 10,000 saddle points, solved one by one in Python.
  `_solve_batch` solves all points of one `z` together, and each `z` starts from the solutions
  of the previous one. It no longer minimizes the exponent first. The whole distribution takes
  0.6 s (MAD) to 1.7 s (proposal 2) on Kuonen's data instead of 6-15 s; a 95% interval for EMT6
  takes 1.7 s, against 0.9 s with Temme.
- One integral over the nuisance component errs by up to 1% where the density jumps; the sign
  varies with `z`, so the cdf does not suffer.
- `psi` and `dpsi` may be vectorized over `tau` (`vectorized=True`); other functions are looped.

Coverage in % at nominal 90 / 95 for 500 new samples of n = 20 per distribution (standard errors
1.3 / 1.0; smaller for the differences, as the samples are the same), and the rms difference of
the p-values with a Monte Carlo bootstrap of the fixed-count statistic. That bootstrap has 2000
resamples, so its own noise is up to 0.011:

| method | normal | rms | t3 | rms | time per sample |
|---|---|---|---|---|---|
| Temme | 89.8 / 94.2 | 0.018 | 90.2 / 94.2 | 0.038 | 0.06 s |
| `"integrate"` | 90.2 / 94.4 | 0.010 | 92.0 / 95.2 | 0.009 | 1.7 s |
| Monte Carlo, count fixed | 90.2 / 94.6 | | 91.4 / 95.0 | | |

`"integrate"` agrees with Monte Carlo up to the noise. A single p-value needs the whole grid, so
there Temme remains much faster; for an interval the two are within a factor of two.
