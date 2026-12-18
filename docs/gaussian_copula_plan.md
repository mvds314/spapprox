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
- Not done: a batched saddle point solver over the components (all components of a Gaussian
  copula mixture share their exposures, so one vectorized Newton iteration could serve all of
  them); `expected_shortfall(delta=...)` of a mixture (the sum of the coherent contributions
  gives it, with the Martin backend).
