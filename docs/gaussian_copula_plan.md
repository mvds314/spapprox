# Gaussian copula credit portfolios: factories, lattice quantiles, contributions

Follow-up of `docs/mixture_contributions_plan.md` and two `docs/TODO.md` items: "a `vasicek`
factory for the mixture over the factor and its tilted means, and `q` for a lattice mixture",
and "copulas (Kwok and Zheng, chapter 5)". In Kwok and Zheng (2018) the copula is the Gaussian
copula default model of Section 5.1.2, of which Vasicek is the one-factor case.

## The model

Kwok and Zheng (2018), (5.12)-(5.14) and (5.35): obligor `i` with exposure `v_i` and default
probability `p_i` defaults when its credit variable `Y_i = gamma_i Z_i + sum_m w_im X_m` crosses
a threshold, with standard normal `Z_i` and systematic factors `X ~ N(0, Omega)`. Given
`X = x` the defaults are independent, with

    p_i(x) = Phi((Phi^{-1}(p_i) + w_i . x) / gamma_i),    gamma_i^2 = 1 - w_i Omega w_i^T,

so that `Y_i` is standard normal. The loss `L = sum_i v_i D_i` given `x` is a sum of scaled
Bernoullis, with cgf `sum_i log(1 - p_i(x) + p_i(x) e^{t v_i})`, (5.36a). Integrating over `X`
(5.37) makes `L` a mixture over quadrature nodes of the factors, which
`MixtureSaddlePointApprox` already handles, including the VaR and ES contributions (5.40) and
(5.42) of Huang et al. (2007) through the tilted means
`g_i(s | x) = v_i p_i(x) e^{s v_i} / (1 - p_i(x) + p_i(x) e^{s v_i})`.

## API

1. `cgfs.bernoulli_portfolio(exposures, pd)`: the cgf of `sum_i v_i D_i` with independent
   `D_i ~ Bernoulli(p_i)`, with exact derivatives up to `d4K`, and
   `cgfs.bernoulli_portfolio_tilted_mean(exposures, pd)`: `(g, g', g'', g''')`, as
   `creditrisk_plus_tilted_mean`.
2. `MixtureSaddlePointApprox.from_gaussian_copula(exposures, pd, loadings, factor_corr=None,
   nodes=None, prune=1e-14)`: `loadings` of shape `(n, M)`; `factor_corr` the correlation
   matrix `Omega` of the factors (default identity), handled by a Cholesky factor; `nodes`
   either the number of Gauss-Hermite nodes per factor (tensor grid; default 64, 24, 12 for
   M = 1, 2, 3) or a pair `(points, weights)` of standard normal points of shape `(K, M)` and
   weights, e.g. quasi Monte Carlo for many factors. Nodes with weight below `prune` are
   dropped and the weights renormalized. The tilted means are stored on the mixture, so
   `var_contributions(x)` and `es_contributions(x)` need no `tilted_mean`.
3. `MixtureSaddlePointApprox.from_vasicek(exposures, pd, rho, nodes=64)`: one factor with
   loadings `sqrt(rho)`.
4. `MixtureSaddlePointApprox.ppf(q, delta=None, correction=None, ...)`: with `delta`, the
   smallest lattice point `v` with `F(v) >= q`, the lattice anchored at the smallest finite
   lower bound of the component supports; start from the continuous quantile and step.
5. `MixtureSaddlePointApprox.es_contributions(q=..., delta=...)`: the coherent contributions of
   `docs/es_contributions_plan.md` (PR 90) for a mixture: `(N_j - E[Y_j | L = v](q - P(L < v)))
   / (1 - q)`, with the mixture VaR contributions at `v`.

## Tests

- `bernoulli_portfolio` against `binomial` for equal exposures and probabilities, derivatives
  against finite differences, tilted means sum to `K'`.
- `from_vasicek` equals the hand-built mixture of `tests/test_mixture_contributions.py`.
- Two correlated factors: the exact loss distribution on the same nodes (one obligor at a
  time per node), against `cdf`, `ppf(delta=1)` and the contributions; `factor_corr` against
  an equivalent model with independent factors (`W Omega^{1/2}`).
- Lattice `ppf` and `es_contributions(q, delta)` against the exact coherent quantities.

## Example

`examples/example_gaussian_copula.py`: a two-factor portfolio, VaR, ES and contributions per
obligor class against the exact values on the same nodes; `example_credit_portfolio_es.py`
uses `from_vasicek`.

## Outcome

- As planned. `bernoulli_portfolio` writes `K` as `log1p(p expm1(tv))` for `tv <= 1`, so
  `K(0) = 0` exactly, and `logaddexp` above, which does not overflow.
- **Warm starts everywhere.** The mixture `pdf`, `cdf` and `partial_expectation` now take the
  components' saddle points from `_component_saddle_points` (warm started, see
  `docs/mixture_contributions_plan.md`) and pass `t`; the lattice cdf solves at the continuity
  corrected point (`x + delta` or `x + delta / 2`). Before, one mixture `cdf` on the 64 node
  Vasicek mixture took minutes, as the outer nodes fell through to the fallback solvers. A
  mixture `cdf` still costs about 3 ms per component and point in the generic root solver:
  1 s on a 316 node two-factor grid.
- **Lattice `ppf`**: the continuous quantile to a quarter span, then lattice steps; two to four
  `cdf` calls beyond the continuous search.
- **Accuracy.** `examples/example_gaussian_copula.py`, two correlated factors, 100 obligors, 236
  nodes, against the exact recursion on the same nodes: the lattice VaR exact at 95%, 99% and
  99.9%, the coherent ES (the sum of the contributions) to three decimals, the contributions to
  it within 0.03%. On the 40 obligor test portfolio the VaR contributions are 9-13% off, as the
  exact ones jitter between lattice points at small losses.
- `examples/example_credit_portfolio_es.py` uses `from_vasicek`.
- Later (PR after 96): a batched saddle point solver over the components,
  `cgfs._bernoulli_portfolio_saddle_points`. All components share their exposures, so one
  vectorized, bracketed Newton iteration solves all components at all points; the mixture
  stores it as `_batch_saddle_points` and `_component_saddle_points` uses it, falling back to
  a component's own solver where it fails. On 100 obligors and 392 two-factor nodes it solves
  7840 saddle points from 0.001 to 299.99 in 0.7 s, against 206 s, with residuals of 3e-10
  against 6e-7. A mixture `cdf` costs half as much (1.8 s to 0.95 s for 12 points), a lattice
  `ppf` 38 s to 22 s, `es_contributions(q=...)` 22 s to 13 s: what is left is the
  components' own `cdf` and `partial_expectation`, one component at a time. The supports of
  the components are now exact (`_bernoulli_portfolio_support`), not estimated.
- Later: `MixtureSaddlePointApprox.expected_shortfall(backend="Gordy", delta=...)`, the
  coherent ES as `(mu P(L~ >= v) - v (q - P(L < v))) / (1 - q)`, with `L~` the size-biased
  loss: the mixture of the size-biased components with weights `p_k mu_k / mu`
  (`_size_biased_mixture`), solved by the same batched solver with `K~' = K' + K'' / K'`.
  Without `delta` it is the continuous Gordy ES. On the 40 obligor test portfolio it is
  within 0.03% of the exact coherent ES at order 2 (0.1% at order 1), and in the example it
  equals the exact ES to three decimals. The size-biased support had to be exact: the
  estimate from `K'` far to the left gives 0 / 0 for `K'' / K'`, so it put the lower bound at
  minus infinity, and the components' own solvers then failed below the true bound.
- Later: the components' cdfs in one go. The Lugannani-Rice and second-order formulas are now
  module functions of the derivative values (`spa._lugannani_rice`, `spa._cdf_order2_term`),
  which `UnivariateSaddlePointApprox` calls with its own derivatives and
  `MixtureSaddlePointApprox._batched_cdf` with those of all components at all points at once,
  in closed form (`cgfs._bernoulli_portfolio_derivatives`), the interpolation around `t = 0`
  included (the quadratic of order 1, and the cubic through `t = +-h, +-2h` of the
  second-order term, one `polyfit` for all components). Bitwise the same values as the
  components' own `cdf`. The batched saddle point solver now iterates only on the entries
  that have not converged. On 100 obligors and 392 two-factor nodes: a `cdf` at 12 points
  0.74 s to 0.24 s, the lattice cdf of order 2 1.0 s to 0.32 s, a lattice `ppf` at two levels
  19 s to 3.2 s, the lattice Gordy ES 14 s to 4.8 s (its size-biased mixture has no batched
  cdf yet).
- Bug found on the way: since the supports became exact, the continuous mixture cdf exactly
  at a support bound fell to the component's own solver, which found no root there and
  returned garbage (737 for `cdf(0.0)` of a Vasicek mixture). Points at a bound now take the
  limit there (0 at the lower bound, 1 at the upper) without calling the component.
