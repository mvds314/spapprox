# Plan: the studentized bootstrap given the outlier counts

Status: done. Branch `feature/outlier-m-estimates`. Follow-up of `docs/outlier_bootstrap_plan.md`
and `docs/several_outliers_plan.md`, which split the bootstrap distribution of the *mean* by the
number of times each outlier is resampled. This plan does it for other statistics.

## Which statistics need it

Errors are the largest absolute error of the cdf, against the exact enumeration (n = 10) or 10^6
resamples. DY is the Daniels and Young sample (n = 10, outlier 2.0723), N9 a normal sample of 19
and the value 9.

| statistic, not studentized      | plain  | split  |
|---------------------------------|--------|--------|
| mean, DY                        | 0.0246 | 0.0007 |
| mean, N9                        | 0.0143 | 0.0005 |
| Huber, fixed MAD, k = 3, DY     | 0.0007 | 0.0006 |
| Huber, fixed MAD, k = 3, N9     | 0.0008 | 0.0008 |
| Huber, fixed MAD, k = 1.345, DY | 0.0030 | 0.0031 |

Huber's M-estimate with a fixed scale does not need the split: `psi_k` bounds the influence of the
outlier, which is the point of the estimate. So `EstimatingEquationSaddlePointApprox` stays as it
is. The studentized statistics do need it, as the outlier also moves the standard error.

## Math

Let `J` hold the outliers, `r` their resample counts with sum `s`, and
`sum_i f_i* psi(x_i; tau) = 0` the estimating equation with multinomial frequencies `f*`. Given
`r`, the other frequencies are multinomial and add up to `n - s`, so that

```
sum_{i not in J} f_i* psi(x_i; tau) + sum_{j in J} r_j psi(x_j; tau)
    = sum_{i not in J} f_i* { psi(x_i; tau) + sum_j r_j psi(x_j; tau) / (n - s) }.
```

That is again a weighted estimating equation, for the other points, with `given = n - s`: the
existing `MultivariateEstimatingEquationSaddlePointApprox` handles it with a shifted `psi` and
`dpsi`. The components are mixed with the multinomial probabilities of `_outlier_counts`, each
normalized. Its starting point is the estimate of the sample with weights `r` for the outliers
and `(n - s) / (n - |J|)` for the others. Resamples of outliers only (`s = n`) are left out.

For Huber with a random count (`docs/huber_random_count_plan.md`) each component splits again by
the count `m` within `k`. The same shift applies to the third equation, and of the count,
`m - sum_j r_j 1{|e_j| < k}` falls to the other points, which decides whether the target is at the
edge of the support.

## API

`StudentizedMeanSaddlePointApprox(x, outlier=None, tail_tol=1e-4)`, and the same two arguments for
`StudentizedHuberSaddlePointApprox`. `pdf`, `cdf`, `ppf` and `interval` work as before, with
`"integrate"` as the only backend. The default is no split: unlike `from_bootstrap_outlier`,
these classes are not only for outliers. `tail_tol` is larger than there, as a component takes
about a second.

## Numerical changes to the engine

- **Follow the ridge.** Given `r`, `z` and the variance have a correlation of about -0.99. The
  sweep in `z` started each row at the maximum of the row before, stepped off this narrow ridge,
  and took that for the end of the support; components lost up to half of their mass.
  `_integrated_at` now moves the center along with `z`, by the slope of the last two rows, and
  `_integrate_row` starts again from the largest value if its center has density zero.
- **Parts of the random count that start at an edge.** The sweep of a part failed if the density
  was zero at its starting `z` or ended within one step, and the part was dropped.
  `_HuberCountPart._search` now starts it at the median of a coarse table. The search over the
  counts also passes gaps, as a count jumps by `r_j` when an outlier crosses `k`. This also helps
  without `outlier`: DY with the MAD scale goes from 0.073 to 0.018, with `k = 2.5` from 0.051 to
  0.004.

## Accuracy

Largest error of the cdf over 60 quantiles from 0.5% to 99.5%, against Monte Carlo (400,000
resamples for the mean, 200,000 for Huber). "Plain" is `"integrate"`, with the changes above for
the random count.

| studentized mean             | Temme | plain  | split  |
|------------------------------|-------|--------|--------|
| DY, n = 10                   | 0.098 | 0.087  | 0.009  |
| N9, n = 20                   | 0.084 | 0.070  | 0.0009 |
| EMT6, n = 20                 | 0.139 | 0.085  | 0.0017 |
| copper, n = 24, 28.95 split  | 1.134 | 0.185  | 0.020  |
| copper, 5.28 and 28.95 split |       |        | 0.0016 |
| Michelson, n = 23            | 0.001 | 0.005  | 0.004  |

| studentized Huber | random count, plain | split  | fixed count, plain | split  |
|-------------------|---------------------|--------|--------------------|--------|
| DY, proposal 2, k = 1.345     | 0.064  | 0.016  | 0.006  | 0.006  |
| DY, MAD, k = 1.345            | 0.018  | 0.064  | 0.008  | 0.012  |
| DY, proposal 2, k = 2.5       | 0.244  | 0.012  | 0.046  | 0.009  |
| DY, MAD, k = 2.5              | 0.004  | 0.012  | 0.009  | 0.013  |
| N9, proposal 2, k = 1.345     | 0.002  | 0.007  | 0.003  | 0.002  |
| N9, MAD, k = 1.345            | 0.004  | 0.004  | 0.003  | 0.002  |
| N9, proposal 2, k = 2.5       | 0.067  | 0.002  | 0.007  | 0.004  |
| N9, MAD, k = 2.5              | 0.005  | 0.006  | 0.005  | 0.004  |
| EMT6, proposal 2, k = 1.345   | 0.002  | 0.004  | 0.002  | 0.003  |
| EMT6, MAD, k = 1.345          | 0.008  | 0.006  | 0.002  | 0.003  |
| EMT6, proposal 2, k = 2.5     | 0.068  | 0.002  | 0.010  | 0.002  |
| EMT6, MAD, k = 2.5            | 0.005  | 0.002  | 0.004  | 0.002  |
| copper, proposal 2, k = 1.345 | 0.006  | 0.005  | 0.005  | 0.004  |
| copper, MAD, k = 1.345        | 0.003  | 0.003  | 0.002  | 0.002  |
| copper, proposal 2, k = 2.5   | 0.017  | 0.030  | 0.009  | 0.006  |
| copper, MAD, k = 2.5          | 0.002  | 0.004  | 0.003  | 0.006  |

- The studentized mean gains a factor of 10 to 80 where there is an outlier.
- Huber gains with proposal 2 if `k` is large or the sample small: then the outlier can come
  within `k sigma` as it raises `sigma`.
- Huber with `k = 1.345` and n >= 20, or with a fixed scale, gains nothing, and can lose: for DY
  each component has at most ten draws from nine points.
- Copper with proposal 2, `k = 2.5` and a random count gets worse. For the count n, given that
  28.95 is not drawn, the density has two separate pieces in the nuisance, of which
  `_integrate_row` finds one (mass 0.35 of 0.50). Naming 5.28 as well gives 0.022.

One outlier takes 7 components: 4-9 s for the mean, and two to six times the time of the plain
approximation for Huber. Two take about 34 components, about a minute for the mean. In a small
sample the largest counts leave too few other draws for a density (DY: probability 0.0016); they
are left out, with a warning above 0.001.

## Open

- Densities in separate pieces in the nuisance (copper above).
- Laplace and Temme per component, which would be faster for the mean.
- A resampled MAD, instead of the MAD of the sample.
