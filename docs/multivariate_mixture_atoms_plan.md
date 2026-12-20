# Plan: atoms of multivariate compound sums

Status: done. Follow-up of `docs/multivariate_mixture_compound_plan.md`.
`spa.MultivariateMixtureSaddlePointApprox` in `spa.py`, `_count_cells` in `cgf_base.py`;
`tests/test_mvar_mixture_atoms.py`; `examples/example_lines_of_business_atoms.py`. Branch
`feature/mvar-compound-atoms`.

## Problem

For a vector count, `S_j = sum_{k<=N_j} Y_jk` is exactly zero with probability `P(N_j = 0)`.
The joint approximation of `spa.compound` assumes a density and smears these lumps out. With
few expected claims its joint cdf is wrong by tens of percent near zero, and can exceed one.

## Split

Split by the set `A` of lines with claims. Each of the `2^d` events has

- `S_j = 0` for `j` not in `A`: fixed coordinates,
- `S_A` a compound sum with the count `N_A | N_A > 0, N_{A^c} = 0`, with a joint density.

The moment generating function of that count follows by inclusion-exclusion over limits
`u_j -> -inf` (evaluated at -700, as `_count_p0` does), which leave only `N_j = 0`:

    E[exp(<u, N_A>) 1{N_A > 0, N_{A^c} = 0}] = sum_{B in A} (-1)^|A \ B| exp(K_N(u_B, -inf))

Its raw moment tensors satisfy the same formula, and give the derivatives up to the fourth. So
this works for any vector count with a cgf. With one line in `A` it is the univariate
`_zero_truncated`.

## Rounding

A small loss needs a saddle point `t -> -inf`, so `u -> -inf`, where the terms cancel. But there
`N_j` is its smallest positive value (one claim) and the cgf is linear. Below a floor the cgf is
extended linearly. The floor is where `P(N_j > 0)`, tilted by `u_j`, is `z = 10^(-16 / (|A| + 1))`:
the extension costs `O(z)` and rounding at most `1e-16 / z^|A|`. For two lines both are about
1e-5, for three 1e-4, well below the error of the saddle point approximation.

`_zero_truncated` had the same problem: it was 0/0 far in the left tail, so for some counts
`MixtureSaddlePointApprox` estimated the lower end of the support as `-inf` and then searched a
saddle point for a loss of 0, which does not exist. It now has a floor too.

## Class

A component is a joint approximation plus a dict of fixed coordinates; an atom is a point with
all coordinates fixed. `cdf` (lower and upper orthant, lattice spans), `pdf` (of the part without
fixed coordinates), `mean`, `cov`, marginals by indexing, and `ldot(w)` for a portfolio. One
coordinate and `ldot` give a univariate `MixtureSaddlePointApprox`, with its quantiles and
expected shortfall. Where a point lies above the support of a component in some coordinate, the
marginal of the others is used, so infinite coordinates work.

## Accuracy

Bivariate Poisson with means 0.5 (common), 1 and 0.7, gamma(2) and gamma(1.5) claims: the joint
cdf is within 1% of the exact sum over the counts with `KL`, and within 0.3% with
`backend="Kolassa", order=2`. The plain approximation is 30% off at (0.1, 0.1).

The split does not cure a lumpy distribution within a component: with claims of size 1 or 2
only and a lattice span, the second-order cdf is up to 4% off and the upper tail up to 7%.

## Later

- VaR and ES contributions per line: average numerator and density over the components, as
  `MixtureSaddlePointApprox.var_contributions` does.
- Conditional distributions.
- The number of components doubles with every line. For many lines, group the lines or build the
  components directly.
