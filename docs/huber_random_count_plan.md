# Studentized Huber with a random count

Follow-up of step 5 of `docs/studentized_bootstrap_plan.md`. `StudentizedHuberSaddlePointApprox`
fixes the count of observations within `k sigma` of the estimate at its observed value `n c`
(Davison and Hinkley, Example 9.20). The bootstrap statistic itself has a random count, and its
quantiles differ from those of the fixed-count statistic by up to 20%. This plan adds the
random count.

## Formulation

With `C* = sum_i f_i* 1{|e_i| < k}` the count of the resample (the multinomial frequencies
`f_i*`, residuals at the resample's own estimate), `Z* = z` and `C* = m` mean

    e_i = (x_i - theta_hat) / sigma - z sqrt(A) / ((m / n) sqrt n),

the residuals of the fixed-count statistic with `c = m / n`. So for each `m` there are three
estimating equations,

    psi(x_i; z, nuisance) = (psi_k(e_i), psi_k(e_i)^2 - A, 1{|e_i| < k} - m / n),

and the third sum, `C* - m`, is an integer: a lattice variable with span 1, as `T = sum_i W_i`
already is. Its derivative in `(z, nuisance)` is zero almost everywhere, so the joint density of
`(Z*, nuisance)` and probability of `C* = m` is

    f_m(z, v) = |det J| f_{(S_1, S_2, S_3) | T}(0 | n),

with `J` the 2 x 2 tilted Jacobian of the first two equations, and the four-dimensional saddle
point density of `(T, S)` (the mass function in `T` and `S_3`) divided by that of `T`. The
distribution of `Z*` is `sum_m int f_m(z, v) dv`, normalized.

**The edge `m = n`.** `C* = n` means that every draw lies inside, which is at the boundary of the
support of `S_3`: the saddle point does not exist. Exactly, the outside observations then have
weight zero, with probability `P(W = 0)^(n - n_in)` (`e^-(n - n_in)` for Poisson weights), and
`(T, S_1, S_2)` is a sum over the inside observations only: the three-dimensional density over
those, times that factor. For `m < n` the target is interior if `0 < n_in < n`; with `n_in = n`
only `m = n` is possible.

## Prototype

Brute force on a 321 x 600 grid of `(z, nuisance)` for every `m`, against 200,000 Monte Carlo
resamples of the full statistic (maximum cdf error over 15 quantiles):

| data | scale | random count | fixed count | mass |
|---|---|---|---|---|
| EMT6 | MAD | 0.0048 | 0.0090 | 1.081 |
| EMT6 | proposal 2 | 0.0022 | 0.0097 | 1.094 |
| Michelson | MAD | 0.0033 | 0.0301 | 1.054 |
| Michelson | proposal 2 | 0.0019 | 0.0404 | 1.096 |
| copper | MAD | 0.0020 | 0.0355 | 1.046 |
| copper | proposal 2 | 0.0013 | 0.0227 | 1.081 |

The masses of the counts match the Monte Carlo distribution of `C*` to about 0.01 (Michelson,
MAD: 0.132, 0.168, 0.180, 0.160 against 0.126, 0.160, 0.171, 0.150 for `m = 15, ..., 18`).
The 2.5% and 97.5% quantiles match within 0.025; the fixed count missed them by up to 0.46.

## Implementation

- `StudentizedHuberSaddlePointApprox(x, k, scale, count="fixed")`, `count="random"` for the
  new statistic. Backend `"integrate"` only: the kinks already rule out Laplace and Temme for
  proposal 2.
- A private subclass `_HuberCountPart` of `MultivariateEstimatingEquationSaddlePointApprox` per
  count `m`, overriding `_pdf_batch` with `f_m`, interior and edge, and reusing
  `_integrated_at` and `_marginal_grid` for its marginal in `z`. It takes the observed estimate
  and the scales from the fixed-count approximation.
- The counts: from `n c` outwards, until a part's mass drops below `1e-6` of the largest.
- cdf `sum_m M_m F_m(z) / sum_m M_m` with each part's mass `M_m` and normalized cdf `F_m`;
  pdf likewise; ppf by root finding on the cdf.
- Tests against Monte Carlo of the full statistic; the example and the coverage study gain the
  random count.

Not planned: Laplace and Temme for the parts, other weights than Poisson.

## Outcome (26.12.63)

Implemented as planned. Two changes along the way:

- **The start of each part.** With few observations inside, the nuisance `A` of a fixed scale
  must be large (each draw outside adds `k^2`), so the density of the part is zero at the
  observed `A`, where the sweep of `_integrate_row` started, and every count below 13 failed
  for the Michelson data. `_HuberCountPart._mode` starts at the mode in the nuisance at `z = 0`,
  found on 201 points.
- **The pdf from the grid.** Computing the pdf at the requested points, as the fixed count does,
  made it integrate to 0.954 where the cdf gave 0.950 (copper, scale 1). The pdf now evaluates
  the splines that the cdf integrates.

Against 200,000 Monte Carlo resamples of the full statistic (maximum cdf error over 15
quantiles; the error of the fixed count against the full statistic in brackets):

| data | scale | random count | fixed count | counts | time |
|---|---|---|---|---|---|
| EMT6 | MAD | 0.0072 | (0.0090) | 18 | 5.8 s |
| EMT6 | proposal 2 | 0.0020 | (0.0097) | 8 | 7.9 s |
| EMT6 | 1 | 0.0023 | | 17 | 7.1 s |
| Michelson | MAD | 0.0030 | (0.0301) | 21 | 10.7 s |
| Michelson | proposal 2 | 0.0022 | (0.0404) | 9 | 9.5 s |
| copper | MAD | 0.0036 | (0.0355) | 22 | 9.6 s |
| copper | proposal 2 | 0.0068 | (0.0227) | 10 | 11.0 s |
| copper | 1 | 0.0046 | (0.0134) | 11 | 5.3 s |

(with the cutoff `1e-8` for negligible counts; the shipped `1e-6` keeps fewer.) The count
probabilities are within 0.013 of the Monte Carlo ones. For the copper data the 95% interval
is (2.866, 3.491), against (2.866, 3.490) by Monte Carlo of the full statistic and (2.833,
3.456) with the count fixed (`examples/example_studentized_huber.py`).

Not done: the coverage study of step 6 with the random count; at about 10 s per sample, 1000
samples per distribution take hours. It passes `count="fixed"`, as it needs `"temme"`.

**The default is `count="random"`.** It is the bootstrap statistic, and the Monte Carlo
coverage of step 6 already favours it: the full statistic covered better than the fixed-count
one in all four distributions (e.g. 91.7 against 90.3 at 90% for t3). `count="fixed"` stays
for speed (five to ten times faster), for Temme and Laplace, and to reproduce Davison and
Hinkley and Kuonen. This changes the results of the default since 26.12.27, and
`backend="temme"` or `"laplace"` without `count="fixed"` now raises.
