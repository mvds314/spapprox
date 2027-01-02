# `spa/` -- saddle point approximation API reference

```
SaddlePointApprox (ABC)
+-- UnivariateSaddlePointApprox
|   `-- UnivariateSaddlePointApproxMean
`-- MultivariateSaddlePointApprox
    `-- BivariateSaddlePointApprox

EstimatingEquationSaddlePointApprox   (standalone, wraps the above per tau)
MultivariateEstimatingEquationSaddlePointApprox   (standalone, vector tau)
_StudentizedSaddlePointApprox   (pdf/cdf/ppf/interval on .approx, estimate, se)
+-- StudentizedMeanSaddlePointApprox
`-- StudentizedHuberSaddlePointApprox
```

## Contents

- [The base class](#the-base-class)
- [Univariate pdf](#univariate-pdf)
- [Univariate cdf: LR and BN backends](#univariate-cdf-lr-and-bn-backends)
- [ppf](#ppf)
- [Partial expectation and expected shortfall](#partial-expectation-and-expected-shortfall)
- [Normalization](#normalization)
- [Speeding things up: infer_t_range, fit_*, clear_cache](#speeding-things-up-infer_t_range-fit_-clear_cache)
- [Sample mean](#sample-mean)
- [Multivariate and bivariate](#multivariate-and-bivariate)
- [Estimating equations](#estimating-equations)
- [Ratios](#ratios)

## The base class

```python
SaddlePointApprox(cgf, pdf_normalization=None)
```

Stores `self.cgf` and seeds `_pdf_normalization_cache`. Defines the shared
`pdf`, leaves `cdf`/`ppf` raising `NotImplementedError` for subclasses to
provide, and requires subclasses to implement `_spapprox_pdf`,
`_pdf_normalization` and `dim`.

`clear_cache()` is reflective: it walks `inspect.getmembers` and deletes every
non-routine attribute whose name ends in `_cache`. Any new cached value should
therefore use that suffix -- otherwise it silently survives a cache clear.

## Univariate pdf

```python
approx.pdf(x=None, t=None, normalize_pdf=True, fillna=np.nan, **solver_kwargs)
```

The `x`/`t` resolution step at the top of `pdf` (and `cdf`) is shared:

```python
if x is None and t is None:
    raise ValueError("either x or t should be specified")
if x is None:
    x = self.cgf.dK(t)                     # cheap
elif t is None:
    t = self._dK_inv(x, **solver_kwargs)   # expensive: root finding per point
```

so `**solver_kwargs` are forwarded to the root finder and only matter when you
pass `x`. The core formula lives in `_spapprox_pdf`:

$$f(x) \approx \frac{1}{\sqrt{2\pi K''(t)}}\exp\big(K(t)-tx\big)$$

guarded by `~np.isclose(d2Kt, 0) & ~np.isnan(d2Kt)` -- where $K''(t)$ vanishes or
is undefined the result becomes `fillna` rather than infinity.

`logpdf` (univariate with `delta` and `order`, multivariate with `order`) takes the same arguments and
computes the logarithm directly in `_spapprox_logpdf`, plus `log(_second_order_factor)` at order 2. It
does not underflow. A subclass that overrides `_spapprox_pdf` must override `_spapprox_logpdf` too.
`examples/example_likelihood.py` maximizes it over cgf parameters.

## Univariate cdf: LR and BN backends

```python
approx.cdf(x=None, t=None, fillna=np.nan, backend=None, **solver_kwargs)
```

`backend=None` is `_default_backend(order)`: `"auto"` at order 1 for an absolute skewness above `_skewed_from = 1.5` (if
`cgf._has_analytic_d4K()`), else `"LR"`. `ppf`, `expected_shortfall` and `partial_expectation` follow it (the last two by
integrating the cdf, `_integrated_tail`); internal methods take it as `base`. The formulas `"Martin"` and `"BW"` contain the LR cdf, so
whoever combines them with a quantile or a cdf must ask for `backend="LR"`. `_batched_cdf` of the mixtures repeats the rule.

Both backends share the auxiliary quantities

$$w = \operatorname{sign}(t)\sqrt{2(tx - K(t))}, \qquad u = t\sqrt{K''(t)}.$$

**`"LR"` -- Lugannani-Rice (1980), the default unless skewed:**

$$F(x) \approx \Phi(w) + \phi(w)\left(\frac{1}{w} - \frac{1}{u}\right)$$

**`"BN"` -- Barndorff-Nielsen (1986/1990):**

$$F(x) \approx \Phi\!\left(w + \frac{\log(u/w)}{w}\right)$$

**`"chi2"`, `"IG"`, `"auto"` -- nonnormal base, Wood, Booth and Butler (1993)** (`_nonnormal_base` in `spa/base.py`,
`_spapprox_cdf_base`): the normal is replaced by a chi-square or inverse Gaussian variable with the same exponent and tilted
skewness. Exact for a gamma and an inverse Gaussian variable. `"auto"` weighs them by $6\rho_4/\rho_3^2-9$, clipped to
[0, 1]; a normal base (`_normal_base`: LR, or BN where LR fails) where neither exists, and for $\rho_4/\rho_3^2<1.35$, blended in up to 1.45, where neither fits (a sample with an outlier has 1). `docs/nonnormal_base_plan.md`, `tests/test_nonnormal_base.py`.

The first two expressions are singular at $t = 0$ (where $w = u = 0$) but the singularity
is removable, and both are patched with the same limit:

$$F(x) \approx \frac{1}{2} + \frac{K'''(0)}{6\sqrt{2\pi}\,K''(0)^{3/2}}$$

Near $t=0$ the formulas cancel catastrophically, so `_interpolate_cdf_near_zero` replaces
$|t|<h$ by the quadratic through the values at $\pm h$ and this limit. The half-width
`_singular_width(_cdf_singular_width)` is $0.01/\sqrt{K''(0)}$, divided by
$\max(1,|\rho_3|)$: the expansions are in $\rho_3 t\sqrt{K''(0)}$, and without the division a
very skewed variable (a rare default with a large exposure, $\rho_3\sim 10^4$) had a window
reaching deep into its tail, with NaN at the nodes. This is why `d3K0` must be available for
any CGF you intend to take a cdf of, and why the whole raw/transformed cumulant caching
machinery in `cgf_base.py` exists.

Note the implementations compute the singular expression anyway (inside
`np.errstate(divide="ignore", invalid="ignore")`) and discard it -- vectorized
masking rather than branching.

**Support ends (`_bound_cdf`):** near an end with an atom $K''(t)\to 0$ and the formulas
diverge, so the tail in the direction of $t$ is capped at the Chernoff bound $e^{K(t)-tx}$
(order 2 first falls back to order 1 where it is outside [0, 1] or above the bound, and where
its extra term is not small: `_order2_unreliable`, also in `partial_expectation` and the
mixtures' `_batched_cdf`). LR values
that give the tail in the direction of $t$ less than 0.7 times the BN one, for $|w|>1$, are first replaced by `"auto"` (`_lr_too_small`,
`_replace_too_small`). So are values outside [0, 1], which LR gives around and above the
mean of a very skewed variable ($|\rho_3|>7.52$ at the mean itself), and the far tail of e.g. an
inverse Gaussian, where LR has relative error $-u/w^3\to-1/(2\varphi)$, $\varphi$ = shape/mean. The cdf
jumps down there by up to ~0.1. `ppf` re-solves the affected levels with `"auto"`
(`_correct_quantile_t`, order 1 only), and `expected_shortfall` uses `_mean_beyond` for them. At and beyond a
finite end the value is exact: 0, 1, or the atom (`_end_atom`); for a lattice also `P(X > x)` one point
below the upper end. In between, the atoms are a floor and a cap (`_bound_by_atoms`, also applied by
`partial_expectation` and by the mixtures after `_batched_cdf`); the hump that remains next to an atom is flattened by `_flatten_hump`
(`delta=None`, and only where a density reaches the atom, `_density_at_atom`: not for discrete variables, whose batched and single cdfs must agree), with the increasing table of `_increasing_cdf` that `_bounded_quantile` inverts; `partial_expectation` still has it. Only where the domain of $t$ is
unbounded on that side: a finite limit of $K'$ at a finite bound (a cgf that is not steep) is no
support end. Searches over $t$ (`ppf`, `infer_t_range`) must use `_smooth_cdf`, without these
bounds, not `cdf(t=...)`, which jumps at the ends. The exceptions are
`_tail_t_of_backend` and `_bounded_quantile`, for very skewed variables and atoms, see `ppf`.

**Lattice (`delta=span`):** `cdf(x, delta=...)` and `pdf(x, delta=...)` handle a discrete
variable; `x` must lie on the lattice. The cdf is the second continuity correction of Daniels
(1987) / Butler 1.2.3: $P(X\leq x)$ is evaluated at $x+\delta/2$ (so the saddlepoint solves
$K'(t)=x+\delta/2$; with `t=` given, it must solve there), with
$u = 2\sinh(t\delta/2)\sqrt{K''(t)}/\delta$; $w$ is unchanged. The $t=0$ limit is the same
as the continuous one, so the near-zero interpolation is reused. The pmf is
$P(X=x)\approx\delta f(x)$, not normalized by default (`normalize_pdf=None` means `True`
only for a continuous variable; integrating the density is a poor lattice normalization). `poisson(3)` at $x=3$: 0.646 vs exact 0.647.
`correction=1` selects the first continuity correction `Pr1` (Butler (1.27)-(1.29)): the
saddlepoint solves $K'(t)=x+\delta$, $u_1=(1-e^{-t\delta})\sqrt{K''(t)}/\delta$, and the $t=0$
limit gains $-\delta/(2\sqrt{K''(0)})$ inside the bracket (`_cdf_limit_term`). Reproduces Butler
Tables 1.7 and 1.12. `correction` without `delta` raises `ValueError` (`_check_correction`).

## `ppf`

```python
approx.ppf(q, fillna=np.nan, t0=None, ttol=1e-4, **kwargs)
```

Asserts `0 <= q <= 1`. If `fit_ppf()` has been called (`_cdf_cache` and
`_t_cache` both present) it is a plain `np.interp`. Otherwise it inverts the cdf
numerically with the same method cascade used by `cgf.dK_inv` -- `newton`,
`secant`, then bracketing methods -- locating a bracket by walking `+/-0.9**i` and
widening with Fibonacci scalings `1 - 1/fib(i)`; `_tail_t` (log scale) is the last resort.
The search (`_solve_quantile_t`) runs over `s = t * sqrt(K''(0))`, so that the unit of the
variable drops out, and `ttol` is relative to `min(q, 1 - q)`. Do the same in any new solver
over `t`: scipy's tolerances are absolute, and a loss in euros has `t` around 1e-8.

`q == 0` and `q == 1` short-circuit to `support()`: the limits of $K'(t)$ at the
bounds of the domain of $K$, found by stepping $t$ geometrically towards each bound
and Aitken-extrapolating; divergence gives `-inf`/`inf`. Cached in `_support_cache`. Up to 120
doublings of $t$: an inverse Gaussian's $K'$ tends to 0 only like $|t|^{-1/2}$.

With `delta` (and `correction`), `ppf` returns the smallest lattice point with lattice
`cdf >= q` (`_lattice_ppf`): it solves for the continuous root through `_ppf_t(...,
cdf_kwargs={"delta": ..., "correction": ...})`, which evaluates the cdf given `t` only, rounds
up to the lattice and checks the neighbours. Quantiles at a finite support bound are settled
first. The lattice origin is the lower support bound, else the upper, else 0.

## Partial expectation and expected shortfall

```python
approx.partial_expectation(x=None, t=None, tail="lower", backend="Martin", fillna=np.nan)
approx.expected_excess(x=None, t=None, tail="upper", order=2, delta=None, fillna=np.nan)
approx.expected_shortfall(q, tail="upper", backend=None, fillna=np.nan, t0=None, ttol=1e-4,
                          order=1, delta=None, correction=None)
```

`expected_excess` (univariate and mixture) is $E[(X-x)^+]$, or $E[(x-X)^+]$ for the lower tail, Huang and
Oosterlee (2011): `_excess_ahead` computes the side that `t` points to, parity gives the other. Default order 2,
unlike the rest; `x` is not shifted for a lattice.

`expected_shortfall` (univariate and mixture) defaults to `"BW"` at order 1 and `"Martin"` at order 2
(`_default_es_backend`); `partial_expectation` and the contributions default to `"Martin"`. So at order
1 the contributions add up to `expected_shortfall(backend="Martin")`, not to the default.

$G(x)=E[X1_{X\leq x}]$ (`tail="lower"`) or $H(x)=E[X1_{X>x}]$ (`"upper"`, computed directly
with the LR survival function, no cancellation in $\mu-G$). `"Martin"` is Martin (2006),
Broda-Paolella (32.19), written as $\hat G=\mu\hat F_{LR}(x)-\phi(w)(x-\mu)/u$: its only
singularity at $t=0$ is the cdf's, and $(x-\mu)/u\to\sqrt{K''(0)}$, both via
`_interpolate_cdf_near_zero`. `"BW"` adds Butler-Wood (2004)'s $\phi(w)((x-\mu)/w^3-1/(tu))$
(B-P (32.20), Kwok (5.22c) for the upper tail). That term cancels as $1/t^2$ and its limit,
$\sqrt{K''(0)}(\rho_4-\rho_3^2)/24$, needs the fourth cumulant (`_bw_limit`, from `cgf.d4K0`); so it is
interpolated by the quartic through that limit and $t=\pm h,\pm2h$
(`_interpolate_near_zero_poly`, width `_pe_singular_width=0.05`; without a limit, the cubic
through the four points). The quartic is ~7x more accurate than the cubic for the gamma. Both are exact for the normal. BW is far more accurate: gamma(3)
max error ~0.4% vs ~2% (upper tail); B-P's $Q=S+S^2$ ES within 1% vs ~10%.

**Support ends:** `_bound_partial_expectation` splits the value into $xP(X>x)$ and the mean excess
$E[(X-x)^+]$ (mirrored for $t<0$), and replaces only impossible values: the probability is capped
as in `cdf`, the excess by $e^{K(t)-tx}/(et)$ and by keeping the means on both sides of $x$ inside
the support. `partial_expectation` is exact at and beyond a finite end
(`_partial_expectation_at_ends`). `expected_shortfall` passes `bound_prob=False`: its quantile
solves the formula for the probability, not the bound.

**Very skewed variables:** `_ppf_backend(order, delta, correction)` (cached) checks with
`_cdf_failure` whether the raw formula is increasing within [0, 1] on a grid of `t`. If LR fails and
BN does not (`inverse_gaussian(3)`, `gamma(0.08)` and beyond), `_ppf_t` and `_isf_t` solve the
bounded `"auto"` cdf by `_tail_t_of_backend` (`"BN"` if `"auto"` is not increasing), with a `RuntimeWarning` that the quantile can be rough, `fit_ppf`
tabulates it, and `expected_shortfall` (Martin and BW) is `_mean_beyond`, the average of the quantiles
beyond `q`, as the partial expectation there gives negative values. 
**Atoms at an end of the support:** there both formulas turn around, and `_ppf_backend` is
`"bounded"` (only without `delta`). `_bounded_quantile` returns `(x, t)`: the end itself, with
`t = -inf` or `inf`, for the levels its atom (`_end_atoms`) covers, else the crossing of the bounded
`cdf` nearest to the mean, from a cached table and `brentq`; a `RuntimeWarning` where the cdf passes
the level more than once. `_expected_shortfall_bounded` keeps the partial expectation unless it is
outside `_shortfall_limits`, then uses `_mean_beyond`.

`expected_shortfall(q)`: VaR from `_ppf_t` (the quantile solver, split out of `ppf`, returns the
saddle point $t$, so no second root solve), then $H(\text{VaR})/(1-q)$ (upper, losses) or
$G(\text{VaR})/q$ (lower, returns). Continuous only, no `delta`, except with `backend="Gordy"`
(upper tail only, `order` 1 or 2): $\mu P(\tilde X>\text{VaR})/(1-q)$ with the LR cdf of the
size-biased $\tilde X$ (`spa.size_biased`, cgf $K+\log K'-\log\mu$, approximation cached as
`_size_biased_approx_cache`; Gordy 2004, Kwok (5.33)). With `delta` it is the coherent lattice
ES (Acerbi-Tasche, Kwok (5.23) with the sign fixed): $v$ the lattice `ppf`,
$(\mu P(\tilde X\geq v)-v(q-P(X<v)))/(1-q)$, both tails from the lattice cdf at $v-\delta$
(skipped below the support). Poisson error 5e-4 (order 2: 5e-5). See
`docs/creditrisk_plus_plan.md` and `tests/test_creditrisk_plus.py`.

`order=2` (needs `cgf.d4K`; `_second_order_terms(t)` gives $\rho_3$ and
$\kappa=\rho_4/8-5\rho_3^2/24$ at the saddle point): `pdf` multiplies by $1+\kappa$ (own
normalization, `_pdf_normalization_order2_cache`; first order where the correction exceeds 0.5,
`_second_order_factor`); `cdf` (LR only) subtracts
`_cdf_order2_term`, $\phi(w)[\kappa/u-1/u^3-\rho_3/(2u^2)+1/w^3]$ (Daniels 1987, B-P (32.15)),
in general $\phi(w)[\kappa G/\sqrt{K''}+\rho_3G'/(2K'')-G''/(2K''^{3/2})+1/w^3]$ with the tail
amplitude $G$ of `_tail_amplitude` ($1/s$, or for `delta` the first/second continuity
correction amplitudes; derived here, not from Daniels' paper; binomial error rate $n^{-1}\to n^{-2}$),
cubic-interpolated near $t=0$ (its limit needs $K^{(5)}$); `ppf`/`_ppf_t` pass `order` to the
cdf (the `fit_ppf` table is order 1 only); `partial_expectation` (Martin only) uses $\hat F_2$
and the second-order expansion of the integral with amplitude $g(s)=(K'(s)-\mu)/s$, whose
limit at $t=0$ equals the BW value. Derived here; it equals Martin's (2006) second-order
formula as stated by Kim and Kim (2015), arXiv:1510.01858, (6) (tested). See
`docs/d4K_plan.md` (Outcome) and `tests/test_second_order.py`.

Examples: `example_expected_shortfall.py` (B-P Figs. 32.3-32.4), `example_delta_gamma_var.py`
(ES column), `example_credit_portfolio_es.py` (Kwok Table 5.1, Vasicek model, conditional on the
factor: per Gauss-Hermite node a sum of scaled `binomial`s, swept in `t` and interpolated on a
common loss grid; the unconditional cgf fails because of the atom at zero; Table 5.2 with
Gordy's ES conditional on the factor, within 0.01% of exact, Kwok's table 0.2% low),
`example_creditrisk_plus.py` (CreditRisk+ against an FFT of the pgf).

## Normalization

The saddle point density does not integrate to one, so `pdf` divides by
`_pdf_normalization` unless `normalize_pdf=False`. The constant is computed by
integrating the *unnormalized* approximation in `t`-space, substituting
$dx = K''(t)\,dt$:

The range of `t` can be 1e8 or more wide, e.g. for a density that is infinite at the end of its
support (`chi2(1)`, `gamma` with shape below 1). Beyond 32 / standard deviation `_integrate_pdf`
therefore integrates over `log|t|`, without the location, which cancels in the exponent.

```python
quad(lambda t: self.pdf(t=t, normalize_pdf=False, fillna=0) * self.cgf.d2K(t, fillna=0), a, b)
```

over `infer_t_range()`, and multivariate uses `nquad` over `infer_t_ranges()`
with `det(d2K)` as the Jacobian. Note `fillna=0` here -- outside the domain the
integrand must vanish, not be NaN.

This integration is usually the dominant cost of the first `pdf` call. Pass
`pdf_normalization=` to the constructor if you already know it, and beware that
`examples/example_nonparametric_bootstrap.py` flags normalization as "not really
implemented well" for some heavy-tailed cases.

## Speeding things up: `infer_t_range`, `fit_*`, `clear_cache`

- `infer_t_range(atol=1e-4, rtol=1e-4)` -- finds `[lb, ub]` bracketing
  essentially all probability mass, by starting from the largest `+/-0.9**i` where
  `dK` is not NaN and expanding by Fibonacci-derived scalings until the cdf is
  within tolerance of 0 and 1. Asserts `lb <= 0 <= ub`. Where the cdf leaves [0, 1] at the first
  bounds (very skewed), it uses the Chernoff bound on the tails instead.
- `fit_saddle_point_eqn(t_range=None, atol, rtol, num=1000, **solver_kwargs)` --
  fills `_x_cache = np.linspace(*cgf.dK(t_range), num)` and
  `_t_cache = cgf.dK_inv(_x_cache)`. Afterwards `_dK_inv` starts from `np.interp` on those
  arrays and polishes by up to five vectorized Newton steps instead of per-point root
  finding (near t = 0 the cdf amplifies interpolation error, TODO item 64); outside the grid
  or without convergence it falls back to the root solver.
- `fit_ppf(...)` -- fills `_cdf_cache` and `_ppf_t_cache` so `ppf` interpolates; with extra
  points in `log|t|` if the range of `t` is wide, and the BN cdf if the LR one jumps down.
- `clear_cache()` -- drops all of the above plus the normalization constant.

Reach for these when evaluating at many `x` values; skip them when you can drive
everything from `t`.

Multivariate: `fit_saddle_point_eqn(t_ranges=None, ..., num=1000)` builds a tensor grid in
`x` (per component, the marginal `cgf[j].dK` of the inferred `t` range, see `_x_axes`; the
joint `dK` at the corners of the `t` box can leave the domain). Grid points without a
solution (outside a non-rectangular support) are NaN in `_t_cache`. `_dK_inv` polishes the
linearly interpolated `t` by up to five Newton steps (the cdf backends need `x = dK(t)`
accurately; Wang raises otherwise), and solves directly, from the interpolated start, where
the residual stays large, interpolation gives NaN, or `x` lies outside the grid.
`fit_cdf(t_ranges=None, atol, rtol, num=None, backend=None, method="pchip")` tabulates the
cdf on such a grid (default `num = round(2500 ** (1 / d))`) and `cdf` then interpolates
(`RegularGridInterpolator`, `method` as given) when `backend` is `None` or the fitted one;
outside the grid, or for another backend, it evaluates directly. The default backend is
the class attribute `_cdf_default_backend` (`"Kolassa"`, `"KL"` for bivariate). The fit
solves the joint saddlepoints with warm starts (`_grid_saddles`, validated by
`dK(t) == x`), and memoizes marginal saddlepoints and cdfs through `_memoized` /
`_fit_memo` (set only during the fit). Failed or out-of-`[0, 1]` values are filled with
the max over the lower neighbours. About 35 s for a bivariate fit at the default grid.
Plan: `docs/multivariate_fit_cdf_plan.md`. `fit_cdf(delta=)` tabulates what
`cdf(x, delta=)` returns (the smooth corrected approximation, saddlepoints solved on the
shifted grid) on the usual grid, no lattice origin needed; stored in `_cdf_delta_cache`, and
`cdf` uses the table only for the same backend and `delta` (`_uses_cdf_table`). `cdf` routes
through `_lattice_spans` (parse, all-zero -> `None`, backend in `_lattice_backends`),
`_cdf_evaluator(backend, delta)` (offset, object, kwargs) and `_direct_cdf`.

## Sample mean

```python
UnivariateSaddlePointApproxMean(cgf, sample_size)
```

A thin subclass that wraps `cgf` in `univariate_sample_mean(cgf, sample_size)`
before delegating to `UnivariateSaddlePointApprox`. Combined with
`univariate_empirical(sample)`, this is the "bootstrap the transform domain"
application: the distribution of a bootstrapped sample mean without drawing a
single bootstrap sample.

## Multivariate and bivariate

`MultivariateSaddlePointApprox(cgf)` implements only the density,

$$f(\mathbf{x}) \approx (2\pi)^{-d/2}\,\lvert\det H\rvert^{-1/2}
\exp\big(K(\mathbf{t}) - \mathbf{x}\cdot\mathbf{t}\big)$$

with $H = K''(\mathbf{t})$, following Gatto (2000) Sec. 5.2. Marginals are
available as `spa[i]` / `spa[[i, j]]`; conditional distributions via `conditional_cdf` /
`conditional_pdf` (the old `condition` stub was removed).

`conditional_cdf(x, given, i=None)` and `conditional_pdf` give $X_i \mid X_J = x_J$
(equality conditioning only). `given` is preferably a dict `{j: x_j}` (scalar or one value
per `x`): `_resolve_given` turns it into the positional form, the variables of interest
default to the ones not given, and variables in neither are integrated out by delegating to
the marginal `self[sorted(I + J)]`. The positional form (an array with the values of *all*
other components, in index order; `i` defaults to 0) still works. `conditional_ppf(q, given,
i)` inverts the scalar conditional cdf with `_solve_increasing` (Brent after a doubling
bracket search from $K_i'(\tau_0)$ in conditional standard deviations, bisecting back where
the cdf is NaN, e.g. outside an empirical cgf's hull); `_conditional_cdf_at(tau0=)` reuses
the denominator saddle point. With `delta` (and `correction`) it returns the smallest
lattice point with lattice cdf >= q: `_smallest_index_reaching` (doubling steps from
$K_i'(\tau_0)$ in conditional standard deviations, then bisection over lattice indices), a
NaN cdf read as 1 above $K_i'(\tau_0)$ and 0 below, so quantiles at the bounds of the
conditional support come out too; the lattice is anchored at the marginal support of $X_i$
(lower bound, else upper, else 0). The approximation: Skovgaard's double saddlepoint,
$F \approx \Phi(w) + \phi(w)(1/w - 1/u)$ (Broda & Paolella 32.24-32.26), error
$O(n^{-1})$, exact for the normal. The numerator saddlepoint is the full one, the
denominator one is the marginal saddlepoint of $X_J$. Near $w=u=0$ the cdf is
cubic-interpolated. The pdf is normalized by default (`normalize_pdf=True`), per distinct
`given`, cached in `_conditional_pdf_normalization_cache`: the integral is done in $\tau_i$
along the `_ConditionalProfile` saddle path, with Jacobian the Schur complement, so no saddle
point equations are solved. `EstimatingEquationSaddlePointApprox` uses the unnormalized one. `backend="Kolassa"` selects the second order
Kolassa (1996) eq. (10), error about $n^{-3}$ in the gamma test (vs $n^{-1}$): the bracket
uses invariants $\rho_4,\rho_{13}^2,\rho_{23}^2$ of the joint cgf at $\hat\tau$ minus those of the
**marginal** of $X_J$ (J blocks) at $\tau_0$; $k_{ijkl}$ is `cgf.d4K` (exact for the
factories, otherwise a difference of `d3K`; it replaced the private `_d4K_central`).
`delta=span` handles a lattice $X_i$ (second continuity correction, Kolassa eq. (11) for the
second order; $\hat u$ carries $1/\delta$ for scale invariance); `x` must lie on the lattice.
`correction=1` is Butler's `P1` (4.15)-(4.16): numerator saddlepoint at $x_i+\delta$,
$\tilde u_1=(1-e^{-\hat\tau_i\delta})\sigma/\delta$; Skovgaard backend, one variable of interest.
`backend="BN"` (Barndorff-Nielsen) stays in
[0, 1]; the other backends fall back on it where they leave it, with a `RuntimeWarning`
(`_warn_impossible`), several variables of interest are clipped. Plan: `docs/conditional_cdf_plan.md`.

`ppf(q, loc=None, scale=None, backend=None)` on `MultivariateSaddlePointApprox` is the
equicoordinate quantile: the point `loc + c * scale` with joint `cdf = q` (as R's
`mvtnorm::qmvnorm`), returned as points of shape `q.shape + (d,)`; `c` by `_solve_increasing`
from the median of `(dK0 - loc) / scale`. Marginal quantiles: `approx[i].ppf(q)`.

`cdf(x, tail="upper")` gives the upper orthant $P(X\ge x)$ for every backend and lattice, as
the lower orthant of $-X$ (`_upper_orthant`, a cached approximation of `cgf.ldot(-np.eye(d))`
in `_negated_cache`, evaluated at `-x`, `-t`). `ppf` refuses `tail="upper"`.

`conditional_cdf(x, given, i=[a, b, ...])` gives the lower orthant
$P(X_I\le x_I \mid X_J=x_J)$, Kolassa & Li (2010) Sec. 4 (`x` of shape `(d0,)` or
`(n, d0)`, only `backend="KL"`, `delta` scalar or per component). `_ConditionalProfile` builds the profile pseudo-cgf
$M(\tau_I)=\min_{\tau_J}[K-\tau_J x_J]$ (inner Newton solve, continuation from $\tau_I=0$ if a
warm start is infeasible; $M''$ Schur complement, $M'''=K'''[V,V,V]$) and the weight
$r=\sqrt{\det K_{JJ}(\tau_0)/\det K_{JJ}}$. `_ConditionalBivariateApprox` runs the bivariate KL
code on $M$ through the hooks `_kl_marginal_cdf` (scalar Skovgaard conditionals) and
`_kl_weight` ($r(\tau)$, used at $(\hat\tau_1,0)$, $(0,\tilde\tau_2)$ and $\hat\tau$), plus
$\rho(\tau)=2\sinh(\tau\delta/2)/\delta$ for a lattice. For $d_0\ge3$ (F2),
`_ConditionalMultivariateApprox` runs the general-`d` KL engine (`kl.py`) on $M$ with the same
hooks; `_ConditionalBivariateApprox` derives from it and only adds the bivariate order swap.
Reproduces the paper's Table 3 to about
3 digits; with the $I^{\{1,2\}}$ term, which the paper drops, it is more accurate than the
paper. Both KL variants include $I^{\{1,2\}}$, so their relative error is $O(1/n)$ also at a
fixed large deviation point.
Plan: `docs/conditional_vector_plan.md`.

`cdf(x=None, t=None, fillna=np.nan, backend="Kolassa")` works in any dimension
(phase A of `docs/multivariate_cdf_plan.md`). `_kolassa_cdf` evaluates eq. (5) of
Kolassa (2003) for orthants in which the (reflected) saddlepoint is non-negative,
and otherwise recurses via $P_A^\sigma = P_{A\setminus j}^{\sigma_{-j}} -
P_A^{\sigma'}$, solving the marginal saddlepoint equations of the subvectors. The
1-D base case is also eq. (5) (Robinson-type), not Lugannani-Rice: that makes the
approximation exactly continuous across $\hat\tau_j = 0$; LR would jump by
$O(n^{-1})$. It has no singularities, is exact for the normal, and is permutation
invariant. Error $O(n^{-1})$, about 1.5x that of `"KL"` in 2-D. Independent components
do not give the product of the 1-D results (eq. (5) adds the cubic corrections), the
difference is $O(n^{-1})$.

`cdf(x=None, t=None, backend="KL")` (phase B, `spapprox/kl.py`): Kolassa & Li (2010) in any
dimension; `d = 2` reproduces `BivariateSaddlePointApprox` `"KL"`. `_KLSolver` caches the
profiles $\min L$ over the later components (nested minimizers), `_KLOrder` evaluates one
order of the variables (jets of the nested signed roots, the cubic term of $I^\emptyset$ via
`_kolassa_orthant`, all $2^d$ subset terms with nested divided differences), `_kl_orthant`
blends the $d!$ orders (first variable $j$ with weight $\propto\prod_{k\ne j}z_k^2$,
recursively, times `_KLOrder.reliability`, which vanishes where a nested minimizer nears the
domain boundary; the bivariate class does the same) and `_kl_cdf` reflects and does inclusion-exclusion with LR marginals. Hooks on
the approximation class: `_kl_weight`, `_rho`, `_kl_marginal_cdf` (shared by the lattice and
conditional subclasses). About 0.7 s per point for `d = 3`, 1.7-2.6x more accurate than
`"Kolassa"` (absolute error, 3-D gamma). Default stays `"Kolassa"`. Derivation and caveats:
phase B of `docs/multivariate_cdf_plan.md`.

`cdf(x, delta=...)` (`"Kolassa"`, `"KL"`; bivariate also `"Wang"`): lattice spans, scalar or per
component, `None`/0 for continuous components, so lattice and continuous components may be
mixed (`_parse_delta`). Evaluated at $\mathbf{x}+\delta/2$; `_kolassa_orthant(..., delta=)`
applies eq. (13): the factor $\prod_j\hat\tau_j/\rho_j(\hat\tau_j)$ and the linear term
$-\sum_j a_j(\partial_j+\hat\tau_j)T$, $a_j=1/\hat\tau_j-(\delta_j/2)\coth(\hat\tau_j\delta_j/2)$
(`_lattice_factors`, series for small $\tau\delta$). The recursion is unchanged in corrected
coordinates. Reproduces Boole's law 0.01709 of Kolassa (2003) section 5 (example 2 of
`examples/example_Kolassa2003.py`). `fit_cdf(delta=)` tabulates it. Plan:
`docs/multivariate_lattice_cdf_plan.md`, including when a component counts as continuous.
With `backend="KL"` (`_LatticeMultivariateApprox`, eq. (4.8) of Kolassa and Li (2010) at
$\mathbf{x}+\delta/2$, via `_cdf_evaluator`) all spans must be positive for $d>2$; mixed spans
raise `NotImplementedError` there (the bivariate class supports them).

`spapprox/mvn.py` holds the numerics: `_mvn_logtail` (normal orthant probability
in log-space with **relative** accuracy, via Genz's separation of variables and a
tensor Gauss-Legendre rule in $y$-space; near machine precision for $d \le 4$),
`_mvn_tail_derivatives` (derivatives up to order 3, Kolassa (2003) eq. (8) plus
the product rule), and `_kolassa_orthant`. Do not use
`scipy.stats.multivariate_normal.cdf` there: it controls only the absolute error
(`releps` is ignored), which the factor $\exp(\hat\tau^T\Sigma\hat\tau/2)$
blows up in the tails.

`BivariateSaddlePointApprox` adds a `cdf` for $d = 2$, following
Wang (1990) / Paolella (2007). It approximates via a bivariate normal cdf term
$\Phi_2(\tilde{\mathbf{x}}, \rho)$ plus correction terms, and optionally uses the
`fastnorm` package (probed as `_has_fastnorm`) for the bivariate normal
evaluation. The $\mathbf{t} \approx 0$ singularity is handled by averaging
evaluations at $\pm 10^{-7}$ rather than by a closed-form limit.

**Lattice:** `BivariateSaddlePointApprox.cdf(x, delta=span)` (scalar or per component,
`None`/0 entries continuous, so mixed is allowed for every backend; `x` on the lattice).
`_cdf_evaluator` picks the shift and object: `"KL"` solves the saddle point at
$\mathbf{x}+\delta/2$ and runs `_LatticeBivariateApprox` (cached per `delta` in
`_lattice_cache`), which sets `self.delta`: `_rho` replaces $\tau_j$ by
$2\sinh(\tau_j\delta_j/2)/\delta_j$ in `_kl_first_factor` / `_kl_marginal_factor` / $I^{\{1,2\}}$,
and `_kl_marginal_cdf` uses the univariate lattice cdf, Kolassa and Li (2010) Section 3;
continuous components (`delta[k] == 0`) keep $\tau$ and the plain LR marginal.
`_ConditionalBivariateApprox` shares these hooks. `"Wang"` runs the same object at
$\mathbf{x}+\delta$ with `_wang_rho` $=(1-e^{-t\delta})/\delta$ in $u,\tilde u$ of
`_bivariate_formula` (Wang 1990 Thms 2-3; like univariate `correction=1`; the axis limit gets
$-\delta/(2\sqrt{K_{ii}})$). `"Kolassa"` forwards to the multivariate path. Independent
Poissons (3, 4) at (2, 3): KL 0.181, Wang 0.1835 vs exact 0.183. Wang is less accurate under
dependence (4% on the Kolassa-Li binomial sums vs 0.1% for KL). `_inner_order` picks its order of
integration; if only one order exists (cgf infinite at a projection), it takes that one and warns. All-zero `delta` is the
continuous cdf.

### Density on the boundary of the support

`pdf(x=...)` returns `fillna` on the boundary of the convex hull of the support, where the saddle
point diverges but `dK_inv` still returns a large finite `t`. `_at_support_boundary(x, t)` moves `t`
on by a tenth in the directions whose variance has nearly vanished and checks that `dK` moves away
from `x` as `d2K` predicts. A tiny `d2K` alone proves nothing: genuine far tails have it too. A given
`t` is not checked. `tests/test_mvar_pdf_boundary.py`.

### Second-order density

`pdf(order=2)` multiplies by $1+\rho_4/8-\rho_{13}/8-\rho_{23}/12$
(`_second_order_correction(t)`, invariants of `d2K`/`d3K`/`d4K` by `einsum`, NaN where
`d2K` is not positive definite); own normalization `_pdf_normalization_order2_cache`, both
through `_integrate_pdf(order)` (`nquad`, slow). One dimension = univariate $\kappa$;
independent components add; invariant under `ldot(A)`. Bivariate gamma sums: relative error
rate $n^{-1}\to n^{-2}$. `tests/test_mvar_second_order.py`.

### VaR contributions

`var_contributions(x=None, t=None, weights=None, order=1)` gives $E[X_i \mid w^\top X = x]$,
shape `(dim,)` for a scalar, `(n, dim)` otherwise, a DataFrame for a Series. `t` is the
saddle point of $L = w^\top X$ (`x` is solved through `cgf.ldot(w).dK_inv`). Order 1 (Martin,
Thompson and Browne 2001) is $g_i = \partial_i K(sw)$; order 2 (Kim and Kim 2015, (11)) adds
$(\rho_3 g_i'/(2\sqrt{K_L''}) - g_i''/(2K_L''))/(1+\kappa)$, from `d2K`, `d3K`, `d4K` of the
multivariate cgf contracted with `w` (`d4K` is $d^4$ per point). Both satisfy
$\sum_i w_i E_i = x$ exactly. Lattice $L$: same formulas, good for many small equal
exposures (20 unit Bernoulli names: 4% -> 0.1%), unreliable with unequal exposures and few
expected defaults (both orders off by 50%+). `tests/test_var_contributions.py`,
`examples/example_var_contributions.py`.

### ES contributions

`es_contributions(x=None, t=None, weights=None, tail="upper", order=1)` gives
$E[X_i \mid L \geq x]$ (or $\leq x$ for `tail="lower"`), same shapes as `var_contributions`.
It is the partial expectation of $L$ with $K_L'$ replaced by the tilted mean $g_i$: Kim and Kim
(2015), (17)/(21). The engine is `UnivariateSaddlePointApprox._tilted_tail_expectation(x, t,
tilted, tail, order, delta, correction)` on the approximation of $L$ (`_portfolio_approx(w)`,
cached): `tilted` is a list of callables $g^{(k)}(s)$, shape `s.shape + (m,)`, `k = 0, 1, 2`
(optional `3` for the order-2 limit at $s=0$, else a central difference of `tilted[2]`); it
returns $\hat P$ and $E[Y_j 1_{tail}]$ with amplitude $H_j=(g_j-\mu_j)A(s)$, $A$ from
`_tail_amplitude` (so lattice amplitudes work too). `_partial_expectation` runs on it with
`_own_tilted_mean` ($K'$..$K''''$), unchanged to 2e-13. `_interpolate_cdf_near_zero` and
`_interpolate_near_zero_poly` accept formulas with a trailing column axis. Order 2 needs
`d3K` and the fourth cumulant of $L$, no `d4K` tensor. Euler: $\sum_i w_i E_i = E[L \mid L
\geq x]$ (to 1e-7 inside the window at order 2, from the difference quotient). Gamma plus
normal: 1.7% -> 2e-4. `tests/test_es_contributions.py`, `examples/example_es_contributions.py`.
The multivariate method calls the univariate one below with `self._tilted_mean(w)`.

The univariate `UnivariateSaddlePointApprox.var_contributions(x, t, tilted_mean, order)` and
`es_contributions(x, t, tilted_mean, tail, order, backend, delta, correction)` take the tilted
means as callables, for models with no affordable joint cgf. `spa.creditrisk_plus_tilted_mean`
(same arguments as `creditrisk_plus`) returns `(g, g', g'', g''')` per obligor, analytic,
caching the last `s`. Lattice (`delta`): `_tilted_tail_expectation` uses the lattice amplitude,
saddle point at `x` (first correction) or `x - delta/2` (second) for the upper tail. Gordy
(`backend="Gordy"`, upper tail only, `Y_j >= 0`): `mu_j P~_j(L >= x) / P(L >= x)` with the cgf
`K + log g_j - log mu_j` (`cgf_base._tilted_size_biased`; its support can start above `L`'s, at
`v_j`), each root search warm-started from `L`'s saddle point; about 0.2 s per obligor.
CreditRisk+ portfolio of `tests/test_creditrisk_plus.py`, 99% VaR, against an FFT: VaR 21% ->
3.8%, ES Martin lattice 14% -> 1.9%, Gordy 4% -> 1.7%. `examples/example_creditrisk_plus.py`.
`q=` instead of `x`/`t` (both classes): contributions at `v = ppf(q)`; for a lattice those to
the coherent ES, `(E[Y_j 1{L >= v}] - E[Y_j | L = v](q - P(L < v))) / (1 - q)`
(`_coherent_es_contributions`, VaR contribution from `_var_contributions` at the same order,
`P(L < v)` from the same backend as the numerator). Martin: sum = coherent ES with the Martin
tail expectation, exactly; Gordy: ~ `expected_shortfall(backend="Gordy", delta=...)`. CreditRisk+
95/99%: order 1 13%, order 2 2-3.6%, Gordy 1.6-2.1%. `_es_contributions_gordy` returns `(p, num)`.

## Estimating equations

`EstimatingEquationSaddlePointApprox(cgf, given=None, decreasing=True, bracket=None)`
approximates the distribution of the root $\hat\tau$ of $S(\tau)=0$. `cgf` is a
*callable* $\tau \mapsto$ cgf of $S(\tau)$ (univariate), or of $(T_1, S(\tau))$
(bivariate, $S$ last) when `given` $=t_1$ is set. For decreasing $S$,
$P(\hat\tau \le \tau) = P(S(\tau) \le 0 \mid T_1 = t_1)$, so `cdf` evaluates the
univariate LR cdf, or `conditional_cdf(0, given, i=1)`, at each $\tau$.

- `from_resampling(psi, x, weights, given)` builds `cgf` with the existing algebra:
  `from_univariate(*[weights] * n).ldot([1; psi(x, tau)])`. Poisson weights given $n$ =
  multinomial bootstrap (a cut: equals `UnivariateSaddlePointApproxMean` on
  `univariate_empirical`, tested), exponential given $n$ = Dirichlet bootstrap,
  Bernoulli(1/2) given $n-m$ = delete-$m$ jackknife.
- `pdf` = $|\mathbb{E}_{\hat s}[\partial_\tau S]| \cdot f_{S}(0)$ (Daniels 1983), with the
  tilted Jacobian computed generically as $\partial_\tau K(\hat s;\tau)/\hat s_S$ by
  central differences in $\tau$, interpolated linearly around $\hat s_S = 0$. Normalized
  by default over `bracket` (trapezoid, `_pdf_normalization_num` points): unnormalized it
  is about 10% too high for the jackknife example.
- `fit_cdf(bracket, num)` tabulates the cdf; `ppf` (interpolate + `brentq`), `mean` and
  `var` (integrals of the tabulated cdf) use it. Opt-in `interpolate=True` on `ppf` (skip
  `brentq`) and `cdf` (linear interpolation inside the table, direct evaluation outside)
  avoids further saddle point solves, at the accuracy of the table. NaNs near the support boundary are filled
  with 0/1, and the table is made monotone outward from the median, because the cdf can
  return spurious values right at the boundary.
- `delta=span` (plus `lattice_point(tau)`, a point on the lattice of $S(\tau)$; defaulted by
  `from_resampling` to `given * psi(x, tau)[0]`) evaluates the lattice corrected cdf at the
  largest lattice point $\le 0$ (decreasing) or $< 0$ (increasing). The estimator is then
  discrete, so `pdf` raises `ValueError`.
- Each $\tau$ builds a new cgf and solves a saddle point equation: about 0.07 s per
  conditional cdf point for $n=25$.

### Vector-valued estimating equations

`MultivariateEstimatingEquationSaddlePointApprox(psi, x, weights, given=None, dpsi=None,
bracket=None, tau_hat=None)` approximates the density of the root $\hat\tau\in\mathbb{R}^p$ of
$\sum_i \psi(x_i;\tau) W_i = 0$, with `psi(x, tau)` returning shape `(n, p)` and `dpsi`
shape `(n, p, p)` (central differences by default). Unlike the scalar class it needs the
weighted structure, since the scalar Jacobian trick $\partial_\tau K/\hat s_S$ has no matrix
analogue
(both classes warn if the numerical Jacobian is exactly zero, as for `sign(x - tau)`; jumps
of a score that also moves are missed):

$$f(\tau) \approx \Big|\det \textstyle\sum_i K_W'(a_i)\,\partial\psi_i/\partial\tau^\top\Big|
\, f_{T,S}(t, 0) / f_T(t), \qquad a_i = s_T + s_S^\top \psi_i .$$

- The joint saddlepoint is solved directly (damped Newton, vectorized weight cgf, warm
  start from the previous point); no cgf objects are built per point, about 3-7 ms per point.
  NaN where it fails, e.g. outside the convex hull.
- `fit_pdf(bracket, num)` tabulates on a `num**p` tensor grid; normalization, `mean`, `cov`
  and the `"grid"` backend (default) of `marginal_pdf`, `marginal_cdf`, `marginal_ppf` use the
  table.
- Checks (tested): `p=1` equals the scalar class's unnormalized pdf; the vector mean under
  Poisson weights given $n$ equals the multivariate empirical-mean density (the cut).

- `marginal_cdf(j, x, tail="upper")` (also `cdf(z, tail="upper")` of the studentized classes) is
  `P(> x)` without the cancellation of `1 - cdf`. `"laplace"` and `"integrate"` integrate a spline
  of the log density from `x` on (`_marginal_tail`), over the marginal grid continued to the right
  as far as `x` needs (`_upper_nodes`, cached). The lower tail still ends with the grid, at about
  1e-10. Tests: `tests/test_marginal_upper_tail.py`. The `ppf`s of these classes take `tail="upper"` too,
  solved on the log scale (`_upper_quantile`), and so do `EstimatingEquationSaddlePointApprox.cdf` and,
  for one variable of interest, `conditional_cdf` (there `P(X_i > x)`, not the orthant's `>=`). Tests:
  `tests/test_tail_arguments.py`.

**Marginals without the grid** (`docs/studentized_bootstrap_plan.md`). `_terms(tau)` splits the
density into `|det J| exp(logP - E)`: the exponent `E >= 0` (zero at `tau_hat`), the log
prefactor, the tilted Jacobian, and the analytic gradient `grad E = -J^T s_S` (envelope
theorem). `_profile(j, tau_j)` minimizes `E` over the other components by Newton with a
finite-difference Hessian of that gradient, continuing from the nearest minimum found before
(cached in `_profile_cache`) in steps of at most 0.5 sd: a direct start from `tau_hat` often
lies outside the support. It warns if a direct start from `tau_hat` ends elsewhere, but that
check misses minima in disconnected pieces of the support. Backends:

- `"laplace"`: `|det J| exp(logP - E) (2 pi)^((p-1)/2) det(H)^(-1/2)` at the minimum;
  invariant to reparametrizing the other components, since `E` and its minimum are.
- `"temme"` (cdf/ppf): `Phi(w) + phi(w)(1/w - 1/u)`, `w = sgn sqrt(2E)`, `u = dE/dtau_j /
  (|det J| exp(logP) (2 pi)^(p/2) det(H)^(-1/2))`; for `p = 1` exactly the scalar class's LR.
  Interpolated linearly within 0.01 sd of `tau_hat`. No normalization; the most accurate
  against Monte Carlo for the studentized mean.
- `"integrate"` (`p = 2` only): `_integrated_at` integrates the joint density along the other
  component (`_integrate_row`, cubic spline), continuing from the nearest row computed before
  (`_rows_cache`: center, step and saddle points as starting values). No `_profile`, no
  derivatives of `E`, so kinks in `psi` do no harm. The saddle points of a row are solved in one
  batch (`_pdf_batch`, `_solve_batch`, the vectorized `_solve`); with `vectorized=True`, `psi`
  and `dpsi` take `tau` of shape `(m, p)` (the studentized classes do), else they are looped. Use
  it when `E` is far from quadratic (the center of a row moves by the slope of the last two rows,
  to follow a narrow ridge; the Laplace density wobbles, e.g. data with an outlier).
- The `"laplace"`/`"integrate"` normalization and cdf come from `_marginal_grid(j, backend)`:
  a `_sweep` from `tau_hat` in 0.25 sd steps that grow 5% of the distance in the tails, until
  the density drops below 1e-10 of its center value or `bracket` ends; cubic spline integral.
- Speed: `_weight_fns` evaluates `K_W`, `K_W'`, `K_W''` without the cgf wrappers (5x faster);
  about 20-50 ms per Temme point, 0.5-2 s per `"integrate"` grid.

`StudentizedMeanSaddlePointApprox(x)`: `psi = (x - z sqrt(v), x^2 - v(1 + z^2))` on centred
data, Poisson weights given `n`, analytic `dpsi`, bracket `|z| <= sqrt(n-1)`,
`0 <= v <= ptp(x)^2/4`. `Z* = (mean* - mean) / sd*` with divisor `n` (Daniels and Young's
lambda; Student's t is `sqrt(n-1) Z*`). `pdf` (laplace), `cdf`/`ppf` (temme), `interval(conf)`
`= (xbar - s z_hi, xbar - s z_lo)`. Tests: `tests/test_studentized_bootstrap.py`.

`StudentizedHuberSaddlePointApprox(x, k=1.345, scale="proposal2" | "mad" | float)`: Huber
location `theta`, scale `sigma`, fraction `c` of observations with `|e| < k`, `A` (`gamma` for
proposal 2), `se = sigma sqrt(A) / (c sqrt n)`. The count is fixed at `n c` (Davison and Hinkley
Example 9.20), so `e = (x - theta)/sigma - z sqrt(A)/(c sqrt n)`, `psi = (psi_k(e), psi_k(e)^2 -
A)`, nuisance `sigma` (proposal 2) or `A` (fixed scale); analytic `dpsi`. Kinks at `|e| = k`:
`_minimize_exponent` falls back to Brent (`_brent_exponent`, secant curvature) when Newton
fails, and the default backend is `"integrate"` (Temme was off by 0.28 at a kink; secant
derivatives across the kinks or a rounded `psi_k` do not repair it, see the plan, step 7). Cdf error
<= 0.012 against Monte Carlo with the count fixed; the full statistic differs by up to 20% in
the tail quantiles. Raises if fewer than two observations lie within `k sigma`. Tests:
`tests/test_studentized_huber.py`; plan Outcome, step 5.

`count="random"` (`docs/huber_random_count_plan.md`; the default since 26.12.63, so code that
needs `"temme"` or `"laplace"`, e.g. the coverage study, passes `count="fixed"`): for each count `m`, `c = m/n` in the
residuals and a third equation `1{|e| < k} - m/n`, whose sum is an integer, so the 4-d saddle
point density of `(T, S)` is a mass in the count. `_HuberCountPart(huber, m)`, a subclass of the
engine, overrides `_pdf_batch` with that density (`|det J|` of the first two equations only);
at `m = n` the outside observations get weight zero, factor `P(W=0)^(n - n_in) = e^-(n - n_in)`,
3-d density over the inside ones. Each part starts its grid at its own mode in the nuisance
(`_mode`: with few inside, `A` is large and the density is zero at the observed `A`). `cdf` sums
`M_m F_m` over the counts from `_split` (from `n c` outwards until `1e-6` of the largest,
`n` always; a part whose sweep fails restarts from a coarse table, `_search`), `pdf` the splines of the same grids, `ppf` by `brentq`; `count_probabilities`.
Backend `"integrate"` only. Cdf error <= 0.007 against Monte Carlo of the full statistic, 5-11 s.
Coverage study (step 6,
`examples/example_studentized_bootstrap_coverage.py`): Temme p-values for proposal 2 lower the
coverage by 1-2 points (kinks), `"integrate"` does not; fixing the count costs 0.2-1.4 points.

`outlier=` of both classes (`docs/outlier_studentized_plan.md`): one component per vector `r` of the
outliers' resample counts, `_outlier_component(r)`, the engine on the other points with
`given = n - s` and `psi(x_i) + sum_j r_j psi(x_j) / (n - s)`. `_parts` lists `(part, probability)`
(`None` if the distribution is the plain marginal of `self.approx`), and `pdf`/`cdf`/`ppf` mix the
normalized marginal grids; Huber's random count splits each component again. Studentized mean:
0.07-0.18 plain, 0.001-0.02 split. Huber gains only with proposal 2 and a large `k` or a small
sample; with `k=1.345` and n >= 20, or the MAD scale, leave it out. Tests:
`tests/test_outlier_studentized.py`.

## Extended empirical saddle point

`ExtendedEmpiricalSaddlePointApprox(x, gamma=None)` estimates a density from a sample, following
Fasiolo et al. (2018); plan and measurements in `docs/extended_empirical_plan.md`. For a fixed
point the blended cgf is an ordinary one, but it changes with the point, so the class holds the
whitened sample (mean 0, covariance `I`, divisor `n`) instead of a CGF object.

- `_ees_log_weight`: `log g = gamma (log(1 + u + u^2/2) - u)`, `u` the squared Mahalanobis
  distance, a series for small `u`. Small `gamma` is empirical, `np.inf` is the normal.
- `_ees_saddle(y, z, gamma, start)`: damped Newton for all points at once, in chunks of 4e6
  point-observation pairs. The tolerance is relative, and the line search allows for rounding:
  with a tiny `gamma`, `t` runs into the hundreds at the edge of the data and `K - t y` cancels.
- Normalization: in 1-d `_ees_log_integral`, adaptive Gauss-Legendre panels split at the edges
  of the sample (a fixed grid steps over the cliff there). In more dimensions
  `_ees_log_importance` with `_ees_draws`: 30% `N(0, 2I)`, which bounds the weights, and 70% from
  a kernel estimate, which halves the error for skewed data. Warns above 5% standard error.
- `cdf`: Lugannani-Rice, interpolated at the mean. Not the integral of the pdf, and it can
  decrease by up to 0.006 near the edge of the data for `gamma` of about 1e-3 or less. `ppf`
  brackets from the mean, since the cdf underflows outside the data.
- `select_gamma` goes from large to small `gamma`, each starting at the previous solution.

## Ratios

`RatioSaddlePointApprox(cgf, definite_pair=None)` approximates the distribution of
`R = X / Y` from the bivariate cgf of `(X, Y)` (numerator first), following Broda and Kan
(2016); plan and checks in `docs/ratio_plan.md`. For a ratio of means pass the cgf of the
means (`multivariate_sample_mean`): the paper's `n` is then absorbed in the cgf.

- **cdf**: Lemma 2, `P(R<r) = P(W<0) + P(Y<0) - 2 P(W<0, Y<0)`, `W = X - rY`. The two
  univariate terms are `UnivariateSaddlePointApprox.cdf` (`univariate_backend`, LR or BN)
  of `cgf.ldot([1, -r])` and `cgf.ldot([0, 1])`, the joint one
  `BivariateSaddlePointApprox(cgf.ldot([[1, -r], [0, 1]])).cdf(t=(s^, t^ + r s^))`
  (`backend`, Kolassa by default, as in the paper's Theorem 5). The outer saddle point
  `(s^, t^)`, `K'(s^, t^) = 0`, does not depend on `r` and is cached (`_outer`), so no
  2-d root finding happens per `r`. `tail="upper"` gives `P(R>r)`; for a definite pair both
  tails come from `_definite_tail` without `1 - p`, so small ones keep their relative accuracy.
  Extra keywords (`order`, ...) go to the bivariate cdf; a definite pair has none and raises
  `TypeError`.
- **pdf**: Theorem 3, eq. (17): Daniels' density times a correction for `P(Y<0) > 0`, with
  the limit (18) at the removable singularity `r0 = -t^/s^` (switch at
  `|w^| < _singularity_tol`) and (19) for zero means. Not normalized by default.
- **Definite pairs**: if some `X - beta Y` has one sign almost surely, `K` has no minimum and
  `cgf.dK_inv(0)` returns NaN; without `definite_pair=(beta, delta)` this raises a
  `ValueError` that explains it. With it, Lemma 1 uses only the univariate terms and the pdf
  is `|Daniels|`. `beta = +-inf` means a denominator of one sign. Bootstrap data are a
  definite pair if the origin lies outside the interior of their convex hull.
- The inner saddle points (of `W` and of `Y` at 0) are solved by `_increasing_root`, which
  brackets the monotone `dK` by doubling and bisects to the domain boundary; it returns NaN
  quickly outside the support, where `dK_inv` would raise after 0.4 s. Outside the support
  `pdf = 0` and `P(W<0)` is 0 or 1 by the sign of the mean of `W`.
- `ppf` widens a bracket around `E X / E Y` (or 0) and uses Brent's method; pass `bracket`
  for bounded supports.
- `from_sample(x, y, sample_size=None)` (classmethod): the bootstrap ratio of means, cgf
  `multivariate_sample_mean(multivariate_empirical([x, y]), n)`, with `definite_pair` from
  `definite_pair_of_sample(x, y)` (static): sorted angles of the points around the origin; a
  largest gap `>= pi` means a definite pair, and the normal opposite the gap's middle gives
  `beta` (`inf` if vertical) and `delta`. Any valid `beta` gives the same cdf (Lemma 1).
- `from_quadratic_forms(A, B, mu, cov, b, c)` (classmethod): the ratio of two quadratic forms
  with the cgf of `multivariate_quadratic_form`. `_quadratic_form_sign` decides whether the
  denominator has one sign (positive semidefinite rotated matrix, linear term in its range,
  nonnegative minimum) and then sets `definite_pair=(np.inf, 1)` (or `(np.inf, 0)`).
- `backend="KL"` and `"Wang"` evaluate the `(W, Y)` cgf at the projections `(s^, 0)` and
  `(0, t^ + r s^)`, which can lie outside a bounded domain (quadratic forms): they return NaN
  there. `"Kolassa"` needs only the saddle point.
- Checks (tested): exact for normal pairs (pdf, cdf, also at `r0` and for zero means); equal
  to `EstimatingEquationSaddlePointApprox` with `S(r) = X - rY` for a positive denominator;
  Broda and Kan's Table 2 (sleep data, a definite pair) between the exact `P(R<r)` and
  `P(R<=r)`; Bebu et al.'s generalized confidence intervals against Monte Carlo.

## `SmoothFunctionSaddlePointApprox`

`SmoothFunctionSaddlePointApprox(cgf, g, dg=None, d2g=None, support, starts=10)`, `spa/smooth.py`: `P(g(X) <= w)`
for a vector `X` of any dimension. Plan and math: `docs/smooth_function_cdf_plan.md`.

- Works in standardized coordinates throughout: `s` with `t = _to_t @ s`, `X = E[X] + _from_y @ y` of
  covariance `I`, and `w` as `(w - center) / std`, `std` the delta-method standard deviation. So no step
  or tolerance depends on a unit.
- `_nodes[side]` is the path of constrained maxima from the centre outwards, extended by `_extend`
  when needed; `_solve(w)` starts from the last node before `w`. Nodes never depend on `w`, so the
  order of calls doesn't matter. `_move` refuses jumps, `_solution` refuses anything but a constrained
  maximum (`B_T` positive definite): `None`, hence NaN.
- Numerical derivatives of `g` are fourth-order central differences along the columns of the root
  of the tilted covariance matrix: about `2 k^2` calls of `g` per Hessian. About 20 ms per point for `k = 5`.
- `_central_correction`: within 0.05 `std` of the centre `1/r - 1/q` is a cubic through four points.
- Several constrained maxima: `_others(node)` finds them at the nodes (`_search` climbs from where the
  `_rays` cross `g = w`; `_follow` traces finds along the path), `_others_at(sol)` moves them to `w`.
  `_combined_tail` adds the tails as half-spaces, without what they share (`_joint_tail`), or takes off
  those where `lam` has the other sign; `_combined_pdf` is its derivative. `_Solution.capped` bounds
  the eigenvalues of `B_T` at 0.25, as the tail is infinite at a fold.
- Folds: `_extend` switches to another maximum where the path ends (`_switches`). `_fold(side, i)` tells
  whether a maximum is lost between two nodes (`_lost`) and holds a `_FoldIntegral`, an integral over the direction
  between the maxima; `_near_folds` and `_blend` mix it in up to 2 in `r` away. Not for `"signed_root"`.
  `_warn` / `_is_rough` warn where the integral fails.
- First use costs 3-25 s for `k = 5`, one or two minutes for `k = 14`; `starts=0` follows one maximum only.
- Lognormal samples of 50 gave errors up
  to 0.05 for a correlation; normal samples of 15 at most 0.015, of 30 at most 0.005.

## Mixtures of approximations

`MarginalSaddlePointApprox(cgf, g, g_inv, dg=None, d2g=None, support)`: Daniels and Young
(1991), Broda and Paolella (2011) (32.29)-(32.30): marginal pdf/cdf/ppf of `Y_1` where
`X = g(Y)` has a bivariate cgf. Per `y_1` solves `(t_1, t_2, y_2)` from `K'(t) = g(y)`,
`t' dg/dy_2 = 0` (`_solve`, damped Newton, fails fast) by continuation from `alpha`
(`g_inv(K'(0))_1`, `t = 0`), halving steps that fail or leave the branch where `g_inv(g(y)) == y`; solved points cached (`_solved_y`). cdf
interpolated across `alpha` (within a thousandth of the standard deviation, `_window`). `pdf(normalize_pdf=True)` divides by
the masses of doubling panels from `alpha` outwards (`_outward_masses`, halving towards a finite end where the density vanishes, split where
Laplace and the integral take turns, `regime`; power tails
extrapolated; cached per backend in `_masses_cache`). `backend="integrate"` (`pdf`, `cdf`,
`ppf`) integrates the joint density over `y_2`, batched over all points (`_integrate_joint`);
`g_inv(g(y)) == y` marks the valid `y_2`. `cdf(tail="upper")` is direct: Temme's formula with
the signs turned, or the integral from `y_1` outwards (`_integrated_upper`). The default `"laplace"` falls back on it, with a
`RuntimeWarning`, where the solution is a trough in `y_2`, or where `_second_peak` finds another
peak at least `exp(-5)` as high on a grid of plausible `y_2` (`_scan`). Student t exact after normalizing; nct 0.2% / 7e-4.
`tests/test_marginal.py`, `examples/example_noncentral_t.py`.

`spa.imhof_sf(q, weights, df=1, nc=0, tol=1e-7)` (`spapprox/imhof.py`): Imhof's exact tail of
`sum lambda_i chi2(h_i, delta_i)`; Gauss-Legendre over half periods up to the truncation point,
or, past 200000 intervals (few degrees of freedom), QAWF Fourier integrals for the tail.

`MixtureSaddlePointApprox(components, weights, atoms=None)`: `F(x) = sum p_i F_i(x) +
sum q_j 1{a_j <= x}`, each `F_i` the component's own saddle point approximation. Use it for a
mixture itself; the approximation of the mixture cgf (`spa.mixture`) is poor for a single draw
(20% low at the peak of a scale mixture of normals, misses the trough of separated modes) and
is meant for further algebra (sums, means, compound sums).

- Components are `UnivariateSaddlePointApprox` or univariate cgfs (wrapped). Weights and atom
  masses must sum to one.
- `_support(c)` estimates each component's support as `K'` at the domain ends (or at
  `t = +-1e6 / sd`), cached as `_mixture_support_cache` on the component; outside it the
  component is not evaluated (cdf 0 or 1, pdf 0). This matters: a numerical `dK_inv` takes
  ~0.4 s per point at the edge of the support. An estimate that does not contain the mean is
  discarded.
- `cdf(x, tail="upper")` mixes the components' upper tails (`1.0` below and `0.0` above a
  component's support, atoms `q_j 1{x < a_j}`), so it keeps its relative accuracy below 1e-16;
  `_batched_cdf` handles `tail` too. The Gordy ES and ES contributions take their size-biased
  tails this way, not as `1 - cdf`.
- `ppf` widens a bracket from the mean in steps of the standard deviation, then `brentq`;
  inside an atom's jump it returns the atom exactly (needed by the contributions, which test
  `x == a` up to 1e-9).
- `expected_shortfall(q, tail, backend, order, delta, correction)` uses Acerbi-Tasche,
  `(E[X 1{X>v}] + v (F(v) - q)) / (1 - q)`, correct with atoms. `backend="Gordy"` (upper tail,
  nonnegative loss) takes `E[X 1{X>v}] = mu P(X~ > v)` from `_size_biased_mixture` (the
  components' `_size_biased_approx`, weights `p_k mu_k / mu`, positive atoms kept); with
  `delta`, the coherent lattice ES `(mu P(X~ >= v) - v (q - P(X < v))) / (1 - q)`. `order=2` is far better in the tail: for
  compound Poisson-gamma with mean count 1 the ES error drops from ~2% to ~0.2%.
- `var_contributions(x, tilted_mean, order, normalize_pdf=False, delta)` and
  `es_contributions(x, tilted_mean, tail, order, backend, delta, correction, q)`: one tilted-mean
  list per component; `sum_k p_k f_k c_ik / sum_k p_k f_k` and `sum_k p_k E_k[Y 1{tail}] /
  sum_k p_k P_k(tail)`, from the univariate `_var_contributions` and `_tail_parts`. Atoms need
  `atom_means={a: E[Y | X = a]}` (else ValueError): a continuous VaR contribution at an atom is
  its mean (`_at_atom`); with `delta` atoms add to numerator and probability; ES adds atoms in
  the closed tail, and with `q` splits the atom at the VaR (coherent, also without `delta`), so
  the sum equals `expected_shortfall` with the same backend and order. Gordy skips columns with mean zero (contribution 0). `_component_saddle_points` solves the components in the order of
  their means, warm-starting each from its neighbour (outer Vasicek nodes: 2.6 s -> 3 ms);
  NaN parts of components with negligible tail mass are dropped. Vasicek Table 5.1, 99% VaR:
  VaR 1%, ES 0.01% (lattice). `docs/mixture_contributions_plan.md`,
  `tests/test_mixture_contributions.py`, `examples/example_credit_portfolio_es.py`.
- `from_gaussian_copula(exposures, pd, loadings, factor_corr=None, nodes=None, prune=1e-14, split=None)`:
  Kwok and Zheng 5.1.2. `p_i(x) = Phi((Phi^-1(p_i) + w_i x) / gamma_i)`, `gamma_i^2 = 1 - w_i
  Omega w_i`; tensor Gauss-Hermite (64/24/12 per factor for M = 1/2/3) through the Cholesky
  factor of `Omega`, or `nodes=(points, weights)`; components `bernoulli_portfolio(v, p(x_k))`.
  `split="auto"` (or indices) also mixes over the defaults of a few exposures far above the rest
  (`_dominant_exposures`, `_split_obligors`: their pd becomes 0 or 1 in each component); without it
  such a portfolio warns. Sets `tilted_mean`, `factor_nodes`, `conditional_pd`, `split_obligors`. `from_vasicek(exposures, pd, rho)`:
  loadings `sqrt(rho)`. `_mix` (pdf, cdf, partial_expectation) solves the components through
  `_component_saddle_points` and passes `t` (lattice cdf at `x + delta` or `x + delta / 2`).
  Sets `_batch_saddle_points` (`cgfs._bernoulli_portfolio_saddle_points`: one vectorized
  bracketed Newton over all nodes and points, 300x faster than per component, fallback to the
  component's solver where it fails) and seeds exact supports (`_bernoulli_portfolio_support`,
  `_seed_supports`); `_batch_size_biased(keep)` does the same for `_size_biased_mixture`.
  `es_contributions(backend="Gordy")` with the default `tilted_mean` goes through
  `_batched_gordy_parts`: each obligor's size-biased portfolio is the portfolio with
  `p_i = 1` (`_bernoulli_exposures` stored for this), batched solver and `_batched_cdf(...,
  derivatives=...)`; points it leaves unsolved go to the component's own path.
  `ppf(q, delta, correction)` / `_lattice_ppf`: continuous quantile to `delta / 4`, then lattice
  steps from the smallest finite support bound. `es_contributions(q=..., delta=...)`: coherent,
  with the mixture VaR contributions (`_var_contributions`). Two-factor example: VaR exact, ES
  to 3 decimals, contributions 0.03%. `tests/test_gaussian_copula.py`.
- `from_compound(count, severity, p0=None)`: atom `p0 = P(N = 0)` at 0 plus
  `compound(..., given_positive=True)`. Near zero this fixes a ~20% cdf error of the plain
  approximation at mean count 1.
- `MultivariateMixtureSaddlePointApprox(components, weights, atoms=None, fixed=None)`: the same
  for random vectors. `fixed[i] = {index: value}` fixes coordinates of component `i`, whose
  approximation covers the others in increasing order; `atoms = {point tuple: mass}`.
  `from_compound(count, severity, prune=1e-10)` makes one component per set of lines with claims
  (`_count_cells`), or one atom at the origin for a univariate count. `cdf` (`tail="upper"` is
  `P(X >= x)`, `delta`, `backend` for components with `dim >= 2`), `pdf` (components without fixed
  coordinates only), `mean`, `cov`; `approx[i]` and `ldot(w)` give a `MixtureSaddlePointApprox`.
  Above a component's support in some coordinate the marginal of the others is used. Within 1%
  of exact (`KL`), 0.3% with `backend="Kolassa", order=2`. Plan:
  `docs/multivariate_mixture_atoms_plan.md`.
  `var_contributions(x, weights, order, normalize_pdf, delta)` and `es_contributions(x, weights,
  tail, order, backend, delta, correction, q)`: `_portfolio(w)` (shared with `ldot`, cached per
  `w` in `_cached_portfolio`) returns the `ldot` mixture, per component the tilted means
  `_component_tilted_mean` (full cgf via `_tilted_mean`, so zero weights keep their coordinate;
  fixed coordinates constant) and the means at the atoms of `L` (atoms of `X` and components
  with all free weights zero, merged by value); then the univariate mixture methods with
  `atom_means`. Two lines, 1.5 and 1.2 expected claims: ES 1.2% (order 1), 0.12% (order 2).
  Plan `docs/multivariate_mixture_contributions_plan.md`, tests
  `tests/test_mvar_mixture_contributions.py`.
  `conditional_cdf(x, given, i, order, delta, given_delta, normalize_pdf)`, `conditional_pdf`
  (scalar `i`; components' conditional densities not normalized by default: that takes minutes
  for a compound sum) and `conditional_ppf` (scalar `i`; continuous: bracket from the parts'
  quantiles; `delta`: smallest lattice point, `_lattice_conditional_ppf`, NaN of a part counts as
  0/1 around its `_part_center`), `conditional_weights` (the parts' probabilities given `x_J` as
  `(weights, atoms)`; use `order=2, normalize_pdf=False` for compound sums): `given` a dict only. `_conditional_parts` applies Bayes' rule per distinct given
  row: a part fits if its fixed given coordinates equal `x_J` and its free ones lie in its
  support; only the parts with the fewest continuous free given coordinates keep weight (an
  atom has none; `given_delta` makes a lattice coordinate count as a probability, factor
  `delta_j`, or for a single one the lattice cdf difference; NaN at a support bound); weight `p_k` times the marginal density of its free given coordinates (first
  order when normalized). `_part_cdf` uses the component's `conditional_cdf` (`order=2`:
  `"Kolassa"`) or, without free given coordinates, `_component_cdf` of its marginal. Two lines,
  compound gamma: cdf 1.5% (order 1), 0.4% (order 2); pdf 3-8% unnormalized at order 1, 1% at
  order 2. Plan `docs/multivariate_mixture_conditional_plan.md`, tests
  `tests/test_mvar_mixture_conditional.py`.
- `from_bootstrap_outlier(x, outlier=None, tail_tol=1e-10)`: the bootstrap distribution of
  the mean with one outlier `x_j` (Kuonen 2001, section 5.2). Component `r` has cgf
  `r x_j t / n + (n - r) K_{-j}(t / n)`, weight `Binom(r; n, 1/n)`; `r = n` is an atom at
  `x_j`. Keeps `r` until `P(f_j* > r) < tail_tol` and renormalizes: Kuonen's truncation at
  `r ~ 4` with renormalized weights lifts the upper tail visibly (0.9996 vs exact 0.9979 at
  0.8 for Daniels-Young). Default `outlier` is the point farthest from the median. Against
  exact enumeration (`tests/test_outlier_bootstrap.py`) the cdf error is below 1e-3; the
  plain approximation is 0.025 off. Several outliers, `outlier=[i, j]`: one component per
  vector of multinomial counts (`_outlier_counts`, equal values counted together, the least
  likely counts dropped up to `tail_tol`), about 130 / 1,200 / 10,000 components for 2 / 3 / 4.
  All share the cgf of the other points, so the saddle points and cdfs are batched
  (`_batch_saddle_points`, `_batch_derivatives`), and components with the same number of other
  draws share their pdf normalization (`_ShiftedSaddlePointApprox`). Plan
  `docs/several_outliers_plan.md`.

## GammaShapeInference

`GammaShapeInference(x, order=2)`: `R = log(mean) - mean(log)` of a gamma sample is free of the
scale and decreases stochastically in the shape `a`, so `P_a(R <= r)` increases in `a`:
`"greater"` uses the lower tail, `"less"` the upper. `_solve` inverts a tail in `a` by `brentq` on
the log probability, bracketed by chi-square quantiles (`2 n a R` has `n - 1` degrees of freedom
for large `a`, `2 (n - 1)` for small `a`). The cgf `gamma_log_ratio(a, n)` is computed from Binet's
function (`_binet`), as the log gammas cancel for large `a`. Worst relative error with `order=2`:
6% for `n = 2`, 1.4% for 3, 0.05% for 10. References in `tests/test_gamma_shape.py`: `n = 2` is
a beta variable, `n = 3` a product of two, larger `n` by inversion of the cgf.

## RuinProbability

`RuinProbability(claims, intensity, premium)`: Pollaczek-Khinchine, `psi(u) = P(Z > u)`, `Z` a
geometric sum (`negative_binomial(1, 1 - rho)`) of `equilibrium(claims)`. Holds
`approx = UnivariateSaddlePointApprox(compound(count, eq, given_positive=True, p0=1 - rho))`;
`psi(u)` is `rho approx.cdf(u, tail="upper")`, `rho` at `u = 0`, 1 below; `**kwargs` go to `cdf`
(`order=2` helps), except `tail`, which raises `TypeError`. `adjustment_coefficient` reads the
upper bound of the compound domain and checks `lam (M(R) - 1) = c R`, else `nan`. `lundberg_constant` is
`(c - lam mu) / (lam M'(R) - c)`. Accuracy (`tests/test_ruin.py`, exact phase-type
references): ~1-2% relative error up to `psi` ~ 1e-5; the first-order error grows slowly with
`u`, the second-order one stays below 1%. `rho >= 1` raises. Plan:
`docs/ruin_probability_plan.md`.

`sensitivity(u, x=None, cgf=None)`: `d/d eps psi(u)` for claims `(1 - eps) H + eps G`, `G` the
point mass at `x` (broadcast with `u`) or a cgf. `A = lam (M - 1) / (c t) = rho M_e` is linear
in `eps`, which gives `K_dot` of `Z0` in closed form; then the exact derivative of the LR tail
(envelope theorem for `w`). Point mass via closed-form `g(z) = expm1(z) / z` (series for
`|z| < 0.5`). Cubic interpolation in `t` for `|t| sd0 < 2 * 0.02` (u near `E Z0`). `inf` when
`t` is beyond `G`'s domain. Matches finite differences of `psi` to 1e-7, the exact derivative
(hyperexponential) to 2%. `order=2`: forward difference in `eps` of `psi(order=2)` via
`mixture([H, G])` (`_point_mass(x)` in `spa/ruin.py`), within 1%. Plan: `docs/ruin_sensitivity_plan.md`.

Diffusion and finite horizon (`docs/ruin_finite_horizon_plan.md`): `kappa(v) = lam (M(v) - 1)
- c v + sigma^2 v^2 / 2`, `h = kappa / v` (`_ruin_kappa`, `_ruin_h` in `cgf_base.py`). With
`sigma > 0`, `approx` is the maximum `M` of the claim surplus, `K_M = log(-h(0)) - log(-h(b))`
(`_ruin_maximum_cgf`), no atom, `psi(0) = 1`.

`psi(u, t)`, default `backend="Seal"` (`docs/ruin_seal_plan.md`, `_psi_seal`): exactly
`P(X_t > u) + int_0^t f_{t-s}(u) E[X_s^-] / s ds`, `X_s` the claim surplus at time `s` (time
reversal plus Kendall's identity; Seal's formula for `sigma = 0`). `_SurplusAtTime(ruin, s)`
splits `X_s` on `N_s`: no claim is the exact normal (point mass for `sigma = 0`), at least one
is `compound(poisson(lam s), claims, given_positive=True)` (+ `norm(0, sigma sqrt(s))`), shifted
by `-c s`; the plain saddle point of `X_s` fails for small `lam s`. Quadrature: `nodes`
Gauss-Legendre nodes (default 20) on each half, `s = (t/2) w^2` on the first, `tau = t - s =
e^z` over 14 units on the second. One pass per distinct `t`. `order=2` within 1% (exponential
and gamma claims, with and without diffusion); `u = 0` works. Tests: Asmussen, and the same
formula with exact densities (stored values, checked against Monte Carlo).

`backend="Skovgaard"` (the method of Gatto and Baumgartner 2016, same as their R package
`finiteruinprob`): `psi(u, t)` = `psi(u)` times
`BivariateSaddlePointApprox.conditional_cdf(t, given={1: u})` on the joint cgf of `(T, X)`
under `nu(ds, dx) = P_x(T in ds) dx` (`_ruin_time_cgf`, class `_RuinTimeCGF`):
`K(a, b) = log h[b, r(a)] - log(-kappa[b, r(a)]) - log int psi`, divided differences, analytic
gradient and Hessian, `d3K`/`d4K` by differences of the Hessian (for `order=2`, Kolassa), and
a damped Newton `dK_inv` (convex objective, stays in the curved domain `a < a_max`,
`b < r_bar(a)`). Fine at large `u`, poor at small `u` and with diffusion: the time of ruin
itself defeats Lugannani-Rice (even on its exact transform). Tests: Asmussen's exact formula, Dufresne-Gerber, stored Monte Carlo.
