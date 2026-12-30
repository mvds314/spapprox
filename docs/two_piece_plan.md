# Plan: skewed versions of any symmetric distribution

Status: done.

Goal: the `kappa` skewing of `asymmetric_laplace` (Fernandez, Steel 1998) for every distribution
that is symmetric around zero: density `f(x / kappa)` left and `f(kappa x)` right of zero.

## Approach

- The skewed variable is a mixture: `-kappa Y` with probability `kappa^2 / (1 + kappa^2)`, else
  `Y / kappa`, with `Y = |X|`. So `mixture` does the algebra, given the cgf of `Y`.
- The cgf of `X` does not suffice: it holds the sum of the integrals over the two sides, and
  separating them takes a contour integral over complex `t`, which numerical cgfs do not support.
- `folded(dist)` gives the cgf of `Y` from the density by a vectorized double exponential
  quadrature around the mode of the tilted density, with step halving as error control.
- `half_normal` is exact. `two_piece(dist, kappa)` accepts a scipy distribution, a log density or
  the cgf of `Y`.

## Limits

- The tail must be exponential or lighter. The decay rate bounds the domain and is read from the
  log density far in the tail. scipy computes some log densities as `log(pdf)`, which underflow;
  if the rate is not clear before that, `rate` must be given (e.g., normal inverse Gaussian).
- With `rate` given and an underflowing density, the tail is continued linearly in the log. This
  is exact for Laplace, and approximate with polynomial factors: error 2e-4 in `K` for the normal
  inverse Gaussian at 99.5% of the domain bound, below 1e-11 at 95%.
- Densities with a singularity at the end of a bounded support, such as the arcsine
  distribution, are refused by the check that the density integrates to one.
- For the generalized normal, `asymmetric_generalized_normal` avoids cancellation in the
  exponent and is more accurate for shapes near one and large `t`.
