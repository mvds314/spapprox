# Plan: the bootstrap of the mean with several outliers

Status: done. Branch `feature/several-outliers`. Follow-up of `docs/outlier_bootstrap_plan.md`.

## Problem

`MixtureSaddlePointApprox.from_bootstrap_outlier` splits the bootstrap distribution of the mean by
the number of times *one* outlier is resampled. With a second outlier the bumps of that one stay
in the components, and the approximation is hardly better than the plain one.

## Math

Let `J` hold the indices of the outliers and `r = (r_j)` their resample counts, `s = sum r_j`. The
counts and the number `n - s` of other draws are multinomial, with probability `1/n` per outlier
and `1 - |J|/n` for the rest. Given `r`, the other draws are i.i.d. from the other points:

```
K_r(t) = (t / n) sum_j r_j x_j + (n - s) K_{-J}(t / n),
```

one component per `r`, and an atom at `sum_j r_j x_j / n` for each `r` with `s = n`. Outliers with
the same value have the same effect, so they are counted together.

## API

`from_bootstrap_outlier(x, outlier=[i, j, ...])`: the same method, and one index still works as
before. The default remains the single point farthest from the median; naming several is up to
the user. `tail_tol` now bounds the total probability of the least likely counts that are left
out, which for one outlier is the same rule as before.

## Speed

Number of components at `tail_tol=1e-10` (`1e-6`), for `n = 100`: 130 (72) for two outliers, 1,152
(505) for three, 9,512 (3,399) for four. The generic root finder, one component at a time, is
too slow for that. But all components share `K_{-J}`, so:

- `_bootstrap_outlier_saddle_points` solves all saddle points in one vectorized Newton iteration,
  started from a table of `K_{-J}'`, through the `_batch_saddle_points` hook that the Gaussian
  copula mixture already uses. The cdfs go through `_batch_derivatives`.
- Components with the same `s` differ by a shift only, so they share their pdf normalization.

60 points of the cdf take 0.03 s for two outliers (`n = 11`), 0.3 s for three (`n = 30`), and 33 s
for four (`n = 200`; pass a larger `tail_tol`). One outlier is faster too.

## Accuracy

Largest absolute error of the cdf over a grid. The exact distribution is an n-fold convolution on
the lattice of the rounded data (it equals the enumeration of all resamples where that is
feasible). DY is the Daniels and Young sample with its outlier 2.0723.

| sample                          | plain  | one split off | all split off |
|---------------------------------|--------|---------------|---------------|
| DY and 3.1, n = 11              | 0.0197 | 0.0091        | 0.0002        |
| DY and -2.5, n = 11             | 0.0143 | 0.0145        | 0.0002        |
| DY and 2.0723 again, n = 11     | 0.0150 | 0.0148        | 0.0005        |
| normal, 9 and -7, n = 30        | 0.0027 | 0.0010        | 0.0001        |
| normal, 9, -7 and 14, n = 30    | 0.0022 | 0.0009        | 0.00002       |

For Darwin's maize data (n = 15, low values -67 and -48, not far out) splitting does not help: the
error is 0.003 either way, the size of the jumps of that integer lattice.

## Tests and example

`tests/test_outlier_bootstrap.py`: two and three outliers against the exact cdf, equal outliers,
all counts and atoms, the batched path against the components' own, input checks.
`examples/example_bootstrap_outlier.py` has a second row with two outliers.

## Out of scope

- Finding the outliers automatically.
- Statistics other than the mean, e.g., Huber M-estimates given the outlier counts. Done, see
  `docs/outlier_studentized_plan.md`.
