# Plan: VaR and ES contributions in a multivariate mixture

Status: done (see Outcome). Follow-up of `docs/multivariate_mixture_atoms_plan.md` and
`docs/mixture_contributions_plan.md`. Branch `feature/mvar-mixture-contributions`.

## Goal

For a portfolio `L = w'X` of a `MultivariateMixtureSaddlePointApprox`, e.g., the total loss of
a few lines of business, the contributions `E[X_i | L = x]` (VaR) and `E[X_i | L >= x]` (ES).

## Idea

`ldot(w)` already gives `L` as a `MixtureSaddlePointApprox`, whose contribution methods average
numerators and denominators over the components. Two pieces are missing:

- **Tilted means** per component: `g(s) = K'(s w_C)` for the free coordinates `C`, with
  derivatives `K'' w`, `K'''[w, w]`, as `MultivariateSaddlePointApprox._tilted_mean`. A
  fixed coordinate has the constant `g_i = v_i`, with derivatives zero.
- **Atoms.** `MixtureSaddlePointApprox` refuses them: it needs `E[X | atom]`. Here that is
  known: the point itself, or for a component whose free coordinates all have weight zero, its
  fixed values and the means of its free coordinates.

## API

    MixtureSaddlePointApprox.{var,es}_contributions(..., atom_means=None)

    MultivariateMixtureSaddlePointApprox.var_contributions(
        x, weights=None, order=1, normalize_pdf=False, delta=None, fillna=nan, **solver_kwargs)
    MultivariateMixtureSaddlePointApprox.es_contributions(
        x=None, weights=None, tail="upper", order=1, backend="Martin", delta=None,
        correction=None, q=None, fillna=nan, **solver_kwargs)

`atom_means` is a dict `{a: E[Y | atom at a]}`; a mixture with atoms and without `atom_means`
still raises. Output shapes as in the other classes: `(dim,)` or `(n, dim)`, a DataFrame for a
Series.

## How atoms count

- VaR, continuous loss: exactly at an atom, the atom's mean (a point mass outweighs a
  density). Elsewhere atoms play no part.
- VaR, lattice loss (`delta`): atom masses and component probabilities add.
- ES at `x`: atoms in the closed tail add their mass, and mass times mean.
- ES at level `q`: if the VaR `v` falls on an atom, only the part beyond `q` counts, as in
  `expected_shortfall`. Upper tail:
  `(E[X_i 1{L >= v}] - E[X_i | L = v] (q - P(L < v))) / (1 - q)`.
- Atoms at the same portfolio value merge; their means average with their masses.
- A coordinate with weight zero still gets a contribution, so the tilted means come from the
  full cgf of a component, not from the marginal that `ldot` uses.

## Steps

1. `atom_means` in `MixtureSaddlePointApprox`, with the rules above.
2. A helper shared with `ldot` that also returns the tilted means and atom means.
3. The two methods on `MultivariateMixtureSaddlePointApprox`.
4. `backend="Gordy"`: a coordinate with mean zero in a component gets contribution 0. Now
   `_tilted_size_biased` raises for it ("The tilt needs a positive mean"), and `from_compound`
   always has such coordinates: the lines without claims.
5. Contributions in `examples/example_lines_of_business_atoms.py`; the `spapprox` skill; TODO.

## Tests

- Compound sums with bivariate Poisson counts and gamma severities of equal scale: exact, as
  a sum over the counts, since given the counts `E[X_i | L]` is a fixed share of `L`.
- A mixture of normal vectors, where every step is exact.
- VaR contributions add up to `x`; ES contributions with Martin add up to the expected
  shortfall of `ldot(w)`, also when the VaR falls on an atom.
- Nonzero fixed values, merged atoms, zero and negative weights, a lattice, both tails, three
  lines, Gordy.

## Prototype

Built from the existing methods, on bivariate Poisson counts with means 0.5 (common), 1 and
0.7, and gamma(2) and gamma(1.5) claims, against the exact sums. Largest relative error at the
50%, 90%, 99% and 99.9% VaR:

| | order 1 | order 2 |
|---|---|---|
| VaR contributions | 2.0% | 0.3% |
| ES contributions (Martin) | 1.2% | 0.12% |

The VaR errors are largest at the 50% level; from the 90% level on VaR is within 0.6% at order 1.
The prototype did not test the atom rules, since all its points lie above the atom at zero.

## Outcome

- As planned, in `spapprox/spa/mixture.py`: `_portfolio` (shared with `ldot`),
  `_component_tilted_mean`, the two methods, and `atom_means` on the univariate mixture.
  Tests in `tests/test_mvar_mixture_contributions.py`; contributions at the 99% VaR in
  `examples/example_lines_of_business_atoms.py`.
- **`ppf` returns the atom exactly** inside its jump. Before, Brent's method stopped within
  `xtol` of it, so a test `x == a` missed the atom and the coherent split went wrong.
- **Accuracy**, largest relative error against exact sums. Two lines with gamma(2) and
  gamma(1.5) claims, at totals 4 to 30 (the 50% to beyond the 99.9% VaR): ES contributions
  1.2% (order 1) and 0.12% (order 2), VaR contributions 2.0% and 0.27%. In the example's
  portfolio (gamma(2) and gamma(5) claims, scale 0.5), at the 99% VaR: ES 0.8% and 0.06%, VaR
  0.01% and 0.2%; there order 1 is the better VaR. Three lines (multinomial count), order 2:
  0.26% (VaR) and 0.1% (ES). Claims of 1 + Poisson, a lattice, VaR at order 2: 0.9% at totals
  5 and 12.
- The sums: VaR contributions add up to `x` to 1e-10; ES contributions to the expected
  shortfall of `ldot(w)` to 1e-10, also when the VaR is the atom at zero.
- **Speed.** A contributions call at given `x` takes 0.25-0.8 s for two lines. With `q` most
  time goes to the mixture's `ppf` (3.5 s at 99%), which this PR leaves as it is.

## Later

- Conditional distributions for the same class, in a PR of their own.
