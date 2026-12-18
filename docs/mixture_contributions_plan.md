# VaR and ES contributions in a mixture (conditionally independent models)

Follow-up of `docs/es_contributions_plan.md` and `docs/TODO.md`: "VaR contributions in a
conditionally independent model (Vasicek, as in `examples/example_credit_portfolio_es.py`):
average numerator and density over the factor, as the tail probabilities there".

## Idea

In the Vasicek model the obligors default independently given the factor `Z = z`. The
conditional loss then has an affordable cgf (a sum of scaled Bernoullis) and tilted means
`g_i(s | z) = v_i P_s(B_i = 1 | z)`. With Gauss-Hermite nodes `z_k` and weights `p_k` the loss
is a mixture, which `MixtureSaddlePointApprox` already handles for the tail probability. The
contributions follow by averaging numerators and denominators over the components (Huang,
Oosterlee and van der Weide, 2007):

    E[X_i | L = x]  = sum_k p_k f_k(x) c_ik(x) / sum_k p_k f_k(x)
    E[X_i | L >= x] = sum_k p_k E_k[X_i 1{L >= x}] / sum_k p_k P_k(L >= x)

with `f_k`, `c_ik` the component density and VaR contribution
(`UnivariateSaddlePointApprox.pdf`, `_var_contributions`), and the component tail probability
and tail expectation from the univariate `es_contributions` machinery (both backends, lattice
or continuous). Nothing here is specific to Vasicek: any mixture whose components come with
tilted means works.

## API

    MixtureSaddlePointApprox.var_contributions(x, tilted_mean, order=1, normalize_pdf=False,
                                               delta=None, fillna=nan, **solver_kwargs)
    MixtureSaddlePointApprox.es_contributions(x=None, tilted_mean=None, tail="upper", order=1,
                                              backend="Martin", delta=None, correction=None,
                                              q=None, fillna=nan, **solver_kwargs)

`tilted_mean` holds one sequence `[g, g', g'', g''']` per component. No atoms (a contribution
needs `E[X_i | atom]`). `q` only for a continuous loss; for a lattice, pass the lattice VaR as
`x`.

## Steps

1. Factor the per-point tail sums out of `UnivariateSaddlePointApprox.es_contributions` into
   `_tail_parts(x, t, ...)`, returning the tail probability and the numerators.
2. The two mixture methods; outside a component's support its upper tail is all (probability
   1, numerator `g(0)`) or nothing.
3. Tests: a mixture of normal portfolios (every step exact), and the Table 5.1 portfolio
   against an exact recursion on the same nodes. Contributions in the example.

## Outcome

- As planned, in `tests/test_mixture_contributions.py` and
  `examples/example_credit_portfolio_es.py`.
- **Speed: warm starts.** The first version took about 50 s per call on 40 nodes. The outer
  nodes (default probability near 1 or near 1e-29) took 2.6 s each in `dK_inv` from `t = 0`,
  falling through to the slow fallback solvers. `_component_saddle_points` solves the
  components in the order of their means, from the one nearest the points outwards, each
  search starting at its neighbour's saddle point: 0.17 s per call. Gordy gets these saddle
  points as starting values too (`_es_contributions_gordy(..., t=...)`).
- **Massless components.** At the outer nodes Gordy's tilted root searches fail (NaN) where
  the tail probability underflows to 0. Their parts are dropped where the component's tail
  mass is below 1e-14 of the total.
- **`normalize_pdf=False`** by default: normalizing integrates each component's density, is
  slow, and fails for lattice components (no valid `t` range).
- **Accuracy**, Table 5.1 portfolio, 64 nodes, one obligor per exposure class, against the
  exact recursion: ES contributions at the 99% VaR within 0.2% (continuous) and 0.01%
  (lattice, both backends); at the 95% VaR 0.3% and 0.8%. VaR contributions at the 99% VaR
  1.8% (order 1) and 1% (order 2), and they add up to the VaR. At the 95% VaR (60) the VaR
  contributions are 30-50% off: there only a few obligors default, and the exact
  contributions jump by a factor two from one loss value to the next (e.g. exposure 16:
  0.57 at 59 and 60, 1.14 at 61); the saddle point gives the smooth trend.
- The normal mixture matches the exact contributions to 1e-8 (VaR) and 1e-6 (ES).
- Not done: a `vasicek` factory (the components and tilted means are a few lines in the test
  and example); `q` with a lattice mixture (needs a lattice `ppf` for mixtures).
