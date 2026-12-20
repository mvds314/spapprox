# Plan: multivariate mixtures and compound sums

Status: done. Follow-up of `docs/mixture_compound_plan.md`, which did the univariate case.
`spa.mixture`, `spa.compound` and `spa.compound_poisson` with multivariate arguments;
`tests/test_mvar_mixture_compound.py`; `examples/example_lines_of_business.py`. Branch
`feature/mvar-mixture-compound`.

Findings while implementing:

- `given_positive` also works for a vector severity (case 2): it only changes the count.
- `_sym_outer` takes `(tensor, rank)` pairs, so that the leading axes can be batch dimensions,
  and is built on `_sym(T, ranks)`, which case 3 uses directly for its diagonal terms.
- The domain of case 2 with a bounded count matters for the bivariate `KL` cdf: the order
  `F_21` needs `K(0, t_2)`, which can be infinite at a saddle point where `K` is finite, and the
  average over the two orders was then NaN. Now the order that exists is used alone, as the
  engine for any dimension (`kl.py`) already did. For a negative binomial count with bivariate
  gamma claims it is within 3% of simulation (mostly within 0.5%). The `Wang` backend still
  gives NaN there.
- The example needs no Monte Carlo reference: with gamma severities of equal scale, the joint
  cdf, the total and the VaR and ES contributions are exact sums over the counts. At second
  order the saddle point values agree to 5 digits for about 16 and 12 claims per line.

Goal: `spa.mixture` and `spa.compound` for random vectors, so that, e.g., several lines of
business with dependent claim counts give a joint loss distribution with marginals, joint
cdf, and VaR contributions per line from the existing multivariate machinery.

## Cases

1. **Mixture of random vectors**: `K(t) = log sum_i p_i exp(K_i(t))`, components
   `MultivariateCumulantGeneratingFunction` of the same dimension. Regime models for a vector
   of returns.
2. **One count, vector severity**: `S = sum_{k<=N} Y_k` with `Y_k` in `R^d`,
   `K_S(t) = K_N(K_Y(t))`, `N` univariate. Each claim hits several lines at once.
3. **Vector count, one severity per component**: `S_j = sum_{k<=N_j} Y_jk`,
   `K_S(t) = K_N(K_{Y_1}(t_1), ..., K_{Y_d}(t_d))`, `N` a multivariate count (e.g.
   `bivariate_poisson`, `multinomial`) and independent severities per line. The common shock
   model of insurance. Case 3 contains the univariate compound as `d = 1`.

## Derivatives (tensor form)

Write `sym` for the sum over the distinct index permutations that make a tensor symmetric
(e.g. `sym(a (x) B)_jkl = a_j B_kl + a_k B_jl + a_l B_jk`). Implement one helper
`_sym_outer(*tensors)` with `einsum` and test it against brute force permutations.

**Mixture**, with `w_i = p_i exp(K_i - K)` (logsumexp) and `d_i = K_i' - K'` (vectors):

    K'    = sum w_i K_i'
    K''   = sum w_i (K_i'' + d_i d_i')
    K'''  = sum w_i (K_i''' + sym(K_i'' (x) d_i) + d_i (x) d_i (x) d_i)
    K'''' = sum w_i (K_i'''' + sym(K_i''' (x) d_i) + sym(K_i'' (x) K_i'')
                     + sym(K_i'' (x) d_i (x) d_i) + d_i^(x)4) - sym(K'' (x) K'')

(the last `sym` has the 3 pairings, the `K_i'' (x) d (x) d` term 6, `K_i''' (x) d` 4).

**Case 2**, `u = K_Y(t)` scalar, `g = K_Y'`, `G = K_Y''`, `T = K_Y'''`, `Q = K_Y''''`,
`n_k = K_N^(k)(u)`:

    K'    = n1 g
    K''   = n2 g g' + n1 G
    K'''  = n3 g^(x)3 + n2 sym(g (x) G) + n1 T
    K'''' = n4 g^(x)4 + n3 sym(g (x) g (x) G) + n2 (sym(G (x) G) + sym(g (x) T)) + n1 Q

**Case 3**, `u_j = K_{Y_j}(t_j)` (vector), `N_{jk...}` the derivative tensors of `K_N` at
`u`, `a_j = K_{Y_j}'(t_j)`, `b_j = K_{Y_j}''(t_j)`, ...: the severities act per coordinate,
so every term is a derivative tensor of `K_N` contracted with `a` on each index, plus diagonal
corrections: `K'_j = N_j a_j`, `K''_jk = N_jk a_j a_k + delta_jk N_j b_j`, and so on (Faa di
Bruno per index; write the third and fourth out in the docstring and test them numerically).

## Domains

- Mixture: intersection of the components' domains (`_domain_in_t_units`), linear: fine.
- Case 2: `{t : K_Y(t) < c}` is convex but not linear, which `Domain` cannot express.
  Follow `multivariate_quadratic_form`: declare the severity's domain, and let `K` be NaN
  where `K_Y(t)` leaves the count's domain (the count's `K` already returns NaN there). The
  multivariate root finders already treat NaN as outside. For Poisson counts there is no
  bound at all.
- Case 3: the product of the severities' domains intersected with `{t : u(t) in dom(K_N)}`;
  for `bivariate_poisson` and `multinomial` the count domain is all of `R^d`.

## API

- `spa.mixture(cgfs, weights)`: dispatch on the component type; all univariate or all
  multivariate with equal `dim`, else `TypeError`.
- `spa.compound(count, severity)`: univariate count with a univariate severity (done) or a
  multivariate one (case 2); multivariate count with a list of `d` univariate severities
  (case 3). `given_positive` stays univariate-count only for now.

## Tests (`tests/test_mvar_mixture_compound.py`)

The strongest checks reduce to the univariate code, which is tested against exact answers:

- `mixture(cgfs, p).ldot(a) == mixture([c.ldot(a) for c in cgfs], p)` for vectors `a`: `K`,
  `dK`, `d2K`, `d3K`, `d4K` at several `t`.
- `compound(N, Y).ldot(a) == compound(N, Y.ldot(a))` (case 2).
- `compound(bivariate_poisson(mu), [Y1, Y2])[0] == compound(poisson(mu_1 + mu_12), Y1)`
  (case 3 marginals), and `.ldot([1, 1])` against a direct construction where one exists
  (common shock: `compound_poisson(mu_1, Y1) + compound_poisson(mu_2, Y2) +
  compound_poisson(mu_12, Y1 + Y2)`).
- Derivative tensors against numdifftools (`slow` where nested).
- `_sym_outer` against brute-force permutation sums.

## Example

`examples/example_lines_of_business.py`: two lines with common-shock Poisson counts and gamma
severities. Joint cdf of the two line losses (`backend="KL"`), the total loss VaR and ES
(`.ldot([1, 1])` with `MixtureSaddlePointApprox.from_compound` when the atom matters), and the
VaR contributions per line (`var_contributions`), against a Monte Carlo reference.

## Open questions

- Case 3's atom: the total is zero when all counts are zero, `P(N = 0)`; the marginals each
  have their own atom. Splitting atoms in several dimensions does not fit
  `MixtureSaddlePointApprox` (univariate). Leave it to examples with enough claims that the
  atoms are negligible, and say so in the docstring.
- A multivariate `MixtureSaddlePointApprox` (mixing joint approximations) is a separate
  item. Both are done now, see `docs/multivariate_mixture_atoms_plan.md`.
