# Plan: conditional distributions in a multivariate mixture

Status: done (see Outcome). Follow-up of `docs/multivariate_mixture_contributions_plan.md` ("Later").
Branch `feature/mvar-mixture-conditional`.

## Goal

For a `MultivariateMixtureSaddlePointApprox`, the distribution of `X_I` given `X_J = x_J`:
`conditional_cdf`, `conditional_pdf` and `conditional_ppf`, as
`MultivariateSaddlePointApprox` has them. E.g., the loss of one line of business given the
loss of another, or given that the other had no claims.

## Idea

Bayes over the parts of the mixture: the components (with their fixed coordinates) and the
atoms. Given `X_J = x_J`:

1. **Which parts fit.** A part fits if its fixed coordinates in `J` equal `x_J` there, exactly
   (as `ppf` returns an atom exactly), and the free coordinates in `J` lie inside the
   component's support.
2. **Which parts win.** Let `m` be the number of continuous free coordinates of a part in `J`.
   A part with a smaller `m` has a point mass where the others have a density, so only the
   fitting parts with the smallest `m` keep weight. An atom has `m = 0`.
3. **Their weights.** `p_k f_k(x_{J ∩ C_k})`, with `f_k` the saddle point density of the
   marginal of the free coordinates in `J` (normalized by default), times `delta_j` for each
   such coordinate on a lattice (`given_delta`, see below); `p_k` alone if none are free.
   Scaled to sum to one.
4. **Each part's conditional of `X_I`.** Fixed coordinates in `I` are known values. For the
   free ones: the component's `conditional_cdf` given its free coordinates in `J`, or, if
   none are free, the component's marginal cdf. Coordinates in neither `I` nor `J` are
   integrated out, by taking marginals. Outside a component's support the cdf is 0 or 1, as in
   `cdf`.

The result mixes the parts' conditionals with these weights. If the components'
approximations were exact, so would this be: the only new step is Bayes' rule.

## API

    MultivariateMixtureSaddlePointApprox.conditional_cdf(
        x, given, i=None, order=1, delta=None, given_delta=None, normalize_pdf=True,
        fillna=nan, **solver_kwargs)
    MultivariateMixtureSaddlePointApprox.conditional_pdf(
        x, given, i=None, order=1, given_delta=None, normalize_pdf=True, fillna=nan,
        **solver_kwargs)
    MultivariateMixtureSaddlePointApprox.conditional_ppf(
        q, given, i=None, order=1, given_delta=None, normalize_pdf=True, xtol=1e-10,
        fillna=nan, **solver_kwargs)

- `given` is a dict `{j: value}` only: the positional form of `MultivariateSaddlePointApprox`
  needs all other coordinates, which is rarely what one wants here. A value is a scalar or a
  vector with one entry per `x`; the weights are computed once per distinct row.
- `i`: an index, or a list for `conditional_cdf` (lower orthant). Default: all coordinates not
  given.
- `order=2`: `backend="Kolassa"` for the components' conditional cdfs, and second-order
  marginal cdfs and densities. Only for one variable of interest; the vector conditional cdf
  has no second order.
- `delta`: lattice spans of the variables of interest, passed on to the components.
- `given_delta`: lattice spans of the given coordinates, a dict `{j: span}`. Such a coordinate
  has a probability, not a density, so it does not count in `m`, and its weight gets the
  factor `delta_j` (the saddle point density approximates `P(X_j = x_j) / delta_j`).
- `conditional_pdf` is the density of the continuous part, as `pdf` of the mixture: parts in
  which `X_i` is fixed are left out, but they keep their weight.
- `conditional_ppf`: Brent's method on `conditional_cdf`, bracketed by the smallest and the
  largest quantile of the parts at the same `q`; inside the jump of an atom, the atom itself.
  Continuous only.

## Steps

1. `_conditional_parts(given_row, I, ...)`: the winning parts, their weights, and for each a
   callable for its conditional cdf, pdf and ppf.
2. `conditional_cdf`, with vectors `i`, `delta` and `order`.
3. `conditional_pdf` and `conditional_ppf`.
4. A conditional in `examples/example_lines_of_business_atoms.py`; the `spapprox` skill; TODO.

## Tests

- A mixture of normal vectors, no fixed coordinates: exact. Three dimensions, a vector `i`, a
  coordinate integrated out, `ppf` back to `cdf`.
- Compound sums with bivariate Poisson counts and gamma severities, against exact sums over the
  counts: given a positive loss of the second line, and given that it has no claims (the
  atom and the component of the first line alone).
- Atoms win over densities; a value that no part fits gives NaN.
- `given_delta`: an atom and a lattice component on equal footing.
- A pandas Series in gives a Series out; bad input raises.

## Prototype

Built from the existing methods, on bivariate Poisson counts with means 0.5 (common), 1 and
0.7, gamma(2) and gamma(1.5) claims, for `P(S_1 <= x | S_2 = s)` against the exact sums,
`s` in 0, 0.5, 2, 6 and `x` in 0.5, 2, 5, 10. Largest relative error:

| | order 1 | order 2 |
|---|---|---|
| cdf | 1.5% | 0.4% |
| one minus the cdf | 1.8% | 0.5% |

Order 2 was checked at six of the points. About 6.5 s per point at order 1 and twice that at
order 2, most of it in normalizing the densities, once per given value.

## Outcome

- As planned, in `spapprox/spa/mixture.py`: `_conditional_setup`, `_conditional_parts` (Bayes'
  rule), `_part_cdf`, `_part_pdf`, `_part_ppf` and the three methods. Tests in
  `tests/test_mvar_mixture_conditional.py`; `P(S_1 <= x | S_2 = s)` against exact values in
  `examples/example_lines_of_business_atoms.py`.
- **Accuracy** against exact sums, two lines with gamma(2) and gamma(1.5) claims: the cdf
  within 1.5% at order 1 and 0.4% at order 2, as the prototype. The atom is exact:
  `P(S_1 = 0 | S_2 = 0) = e^{-1}`. A normal mixture is exact to 1e-6 without normalizing.
- **The density is not normalized by default**, unlike the plan. Normalizing a component's
  conditional density integrates over a profile of its cgf, and for a compound sum that took
  over three minutes for one given value. Unnormalized it is 3-8% off at order 1, but within
  1% at order 2, which the docstring recommends.
- **The weights use first-order densities when normalized**, whatever `order`. Normalizing a
  second-order marginal density needs `d4K` of the compound cgf at every step of the integral,
  which took over a minute; normalizing removes most of the second-order correction anyway.
  The second-order cdf still meets the 0.6% tolerance of the tests.
- **A single given coordinate on a lattice** takes its probability from the lattice cdf,
  `F(x) - F(x - delta)`, not `delta` times the density: the density has no saddle point at a
  bound of the support, e.g., a count of 0. The component's conditional cdf has none there
  either, so the result is NaN at the bound. Before, such a part was dropped without a word, which gave a
  wrong value. A part that fits but has a NaN density now raises a warning.
- **Speed**, two lines: about 20 s for the first point at a new given value (supports and
  normalizing constants, cached), then 0.2-0.4 s per point.

## Later

- A faster normalization of the conditional densities of compound sums.
- The conditional cdf given a lattice value at a bound of its support, now NaN.

## Follow-up: weights and lattice quantiles

Branch `feature/mixture-conditional-lattice`.

- **`conditional_weights(given, order, given_delta, normalize_pdf)`** returns `(weights, atoms)`,
  the counterparts of the attributes of the same names given `X_J = x_J`. The probability that a
  line had no claims is the sum over the parts where its loss is fixed at zero. Two lines with
  gamma claims, given `S_2` from 0.5 to 20, against exact sums: within 0.5% with
  `order=2, normalize_pdf=False` (3 s), within 2% with the default normalized first-order
  densities (50 s, nearly all of it in the normalizing constants).
- **`conditional_ppf(..., delta=)`** gives the smallest lattice point `v` with `F(v) >= q`, by
  doubling steps and bisection over the lattice, as `MultivariateSaddlePointApprox` does. The
  lattice runs through a fixed value, else a bound of the support, else 0. Where a part's lattice
  cdf is NaN, outside its conditional support, it counts as 0 or 1 by the side of the
  conditional mean. Two lines with integer claims: equal to the exact quantiles at all levels
  tested, given losses 0, 3 and 6.
- **Fix**: given a lattice value at a bound of the support, e.g., the smallest possible positive
  loss, `conditional_cdf` promised NaN but could return numbers like -0.2 for a compound
  sum with integer claims, as the solver found a finite `t` there. Now the result is
  NaN.
