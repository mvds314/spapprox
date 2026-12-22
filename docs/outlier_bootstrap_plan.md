# Plan: the bootstrap of the mean with an outlier (Kuonen, section 5.2)

Status: done. Branch `feature/outlier-bootstrap`. Builds on `MixtureSaddlePointApprox`
(`docs/mixture_compound_plan.md`).

## Problem

The bootstrap distribution of the mean of `x_1, ..., x_n` is approximated without resampling by
the saddle point approximation of `n K_emp(t / n)` (`univariate_sample_mean` of
`univariate_empirical`). When one observation `x_j` is far from the rest, the bootstrap mean
clusters by `r`, the number of times `x_j` is drawn: each extra copy shifts the mean by about
`(x_j - mean of the rest) / n`. The distribution then has one bump per `r`, and the plain
approximation draws one smooth curve through all of them.

## Math

Write `f_j*` for the resample count of `x_j`; `f_j* ~ Binom(n, 1/n)`. Given `f_j* = r`, the other
`n - r` draws are i.i.d. from the empirical distribution of the remaining `n - 1` points, so

```
mean* | r  =  r x_j / n  +  ((n - r) / n) * (mean of n - r draws from x_{-j}),
K_r(t)     =  r x_j t / n  +  (n - r) K_{-j}(t / n),
P(mean* <= x) = sum_{r=0}^{n} Binom(r; n, 1/n) F_r(x),
```

with `F_r` the saddle point cdf of `K_r`. For `r = n` every draw is `x_j`: an atom at `x_j` with
mass `n^-n`. In code a component is

```python
univariate_sample_mean(univariate_empirical(x_minus_j), n - r) * ((n - r) / n) + r * x_j / n
```

and `MixtureSaddlePointApprox(components, weights, atoms={x_j: n**-n})` does the mixing.

## Prototype (Daniels and Young 1991 data, n = 10)

Data `-0.4621, -0.4608, -0.4492, -0.3830, -0.3109, -0.2282, -0.0896, 0.0927, 0.2183, 2.0723`;
the outlier lies 4.2 IQR above the upper quartile. The exact bootstrap cdf comes from
enumerating all 92,378 distinct resamples with their multinomial probabilities.

| x     | exact   | plain   | mixture, r <= 4 renormalized | mixture, all r |
|-------|---------|---------|------------------------------|----------------|
| -0.35 | 0.01726 | 0.01820 | 0.01697                      | 0.01695        |
| -0.20 | 0.23209 | 0.20750 | 0.23236                      | 0.23198        |
| 0.00  | 0.54850 | 0.54678 | 0.54889                      | 0.54799        |
| 0.30  | 0.90014 | 0.89186 | 0.90145                      | 0.89997        |
| 0.50  | 0.97222 | 0.97110 | 0.97380                      | 0.97221        |
| 0.80  | 0.99793 | 0.99760 | 0.99957                      | 0.99794        |

Findings:

- The mixture is better than the plain approximation at every point, by a factor 10-100 in
  absolute error.
- Kuonen truncates at `r ~ 4`. Renormalizing the truncated weights lifts the whole cdf, by
  0.16% at x = 0.8 above an exact tail of 0.2%. Keeping every `r` is cheap (`n + 1` components
  at most) and removes the error. So: keep the `r` up to the first whose upper tail
  `P(f_j* > r)` drops below `tail_tol` (default `1e-10`), renormalize the rest. For n = 10 that
  is every `r`; for any larger `n` about 12 components.
- I could not fetch the thesis (the EPFL search page returned nothing), so its own table is
  not reproduced. The exact enumeration is the stronger benchmark anyway.

## API

```python
MixtureSaddlePointApprox.from_bootstrap_outlier(x, outlier=None, tail_tol=1e-10)
```

- `x`: the sample, 1-d, at least 3 points.
- `outlier`: the index `j` of the outlier. Default: the point farthest from the median.
- `tail_tol`: the truncation above; `0` keeps every `r` (and the atom).
- Returns the mixture for the bootstrap distribution of the **mean**, like
  `univariate_sample_mean`. The sum is the mean times `n`.
- Docstring: Kuonen's rule of thumb that the plain approximation fails beyond the boxplot
  fence at about 3 IQR. No warning or check in code; picking the outlier is the user's call.

A classmethod beside `from_compound`, not a new class: the result is a mixture with an atom,
nothing more.

## Tests (`tests/test_outlier_bootstrap.py`)

- Daniels and Young data: the mixture cdf against the exact enumeration at a grid of points,
  absolute error below `1e-3`; the plain approximation's error is larger at `x = -0.2` (kept as
  a check that the benchmark separates the two).
- `mean` and `variance` of the mixture equal the bootstrap moments `mean(x)` and
  `var(x, ddof=0) / n` (exact, by the law of total variance).
- `tail_tol=0` gives `n` components and the atom `n^-n` at `x_j`; the default with large `n`
  gives few components; the weights and atom sum to one.
- `outlier=None` picks the farthest point; an explicit index works; invalid input raises.
- `ppf` inverts `cdf`.

The enumeration helper lives in the test file (n = 10 takes well under a second).

## Example and docs

- `examples/example_bootstrap_outlier.py`: exact cdf (step function), plain and mixture
  approximation, and the pdf with its bumps.
- `README.md`, the `spapprox` skill (`references/spa-api.md`), `docs/TODO.md` ticks (the
  section 5.2 item and the mixture follow-up), version bump in `pyproject.toml` and
  `CITATION.cff`.

## Out of scope (follow-ups for `docs/TODO.md`)

- Several outliers: the joint counts are multinomial, one component per count vector. Done, see
  `docs/several_outliers_plan.md`.
- Statistics other than the mean (Huber M-estimates through
  `EstimatingEquationSaddlePointApprox`, conditioned on the outlier count). Done for the
  studentized mean and Huber, which need it, see `docs/outlier_studentized_plan.md`.
