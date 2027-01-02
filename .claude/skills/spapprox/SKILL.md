---
name: spapprox
description: Complete map of the spapprox codebase -- a Python library for saddle point approximation of distributions from cumulant generating functions (CGFs). Use this skill whenever working in the spapprox repository or whenever the user mentions saddle point approximations, cumulant generating functions, CGFs, K(t)/dK/d2K/d3K derivatives, Lugannani-Rice or Barndorff-Nielsen cdf approximations, the SaddlePointApprox classes, transform-domain bootstrapping, or asks where something lives / how something works in this package -- even if they only name a single file like cgf_base.py, spa/univariate.py, diff.py, or domain.py.
---

# spapprox

`spapprox` approximates the pdf/cdf of a random variable (or vector) from its
**cumulant generating function** (CGF), following Butler (2007), *Saddlepoint
Approximations with Applications*. The README marks the package "UNDER
CONSTRUCTION" -- expect rough edges and `tofix`-marked tests.

## Why the design looks the way it does

The whole library rests on one fact: for a random variable $X$,

$$K(t) = \log \mathbb{E}[e^{tX}]$$

determines the distribution, is **additive over independent variables**, and has
derivatives at zero equal to the cumulants ($K'(0)=\mathbb{E}X$,
$K''(0)=\operatorname{Var}X$). So instead of convolving densities, you *add* CGFs
and then recover the density numerically. That is why the codebase is organized
as "build a CGF object -> do algebra on it -> hand it to an approximation class",
and why so much machinery exists for derivatives and domains: the saddle point
formula needs $K$, $K'$, $K''$ (and $K'''$ at zero), evaluated only where $K$ is
actually finite.

The core density formula is

$$f(x) \approx \frac{1}{\sqrt{2\pi K''(t)}}\exp\big(K(t)-tx\big),
\qquad \text{where } t \text{ solves } K'(t)=x.$$

That equation $K'(t)=x$ is *the saddle point equation*, and solving it -- or
cleverly avoiding solving it -- drives most of the API surface below.

## Layout

```
spapprox/
+-- util.py        (32 loc)   type_wrapper, Timer, fib
+-- mvn.py        (270 loc)   normal orthant probabilities, Kolassa (2003) orthant formula
+-- kl.py         (581 loc)   Kolassa & Li (2010) multivariate cdf engine, any dimension
+-- diff.py       (569 loc)   numerical differentiation via findiff
+-- domain.py     (587 loc)   Domain: where K is finite
+-- cgf_base.py  (1919 loc)   CGF base + Univariate/Multivariate classes  <- the heart
+-- cgfs.py       (830 loc)   concrete distribution factories
+-- spa/                      the saddle point approximation classes, one module per topic
|   +-- base.py          (257 loc)   SaddlePointApprox (ABC), helpers shared by the modules
|   +-- univariate.py   (2062 loc)   univariate and sample mean
|   +-- multivariate.py (3442 loc)   multivariate, bivariate, conditional, lattice
|   +-- bootstrap.py    (1878 loc)   estimating equations, studentized mean and Huber
|   +-- ratio.py         (815 loc)   ratios, marginal after a nonlinear transformation
|   +-- mixture.py      (1981 loc)   mixtures with atoms, univariate and multivariate
|   +-- smooth.py        (515 loc)   smooth scalar function of a random vector
|   +-- empirical.py     (660 loc)   extended empirical density estimate
|   +-- compound.py      (130 loc)   sensitivity of the tail of a compound sum
|   +-- ruin.py          (541 loc)   ruin probabilities
|   `-- gamma_shape.py   (200 loc)   inference on a gamma's shape
+-- bootstrap.py  (487 loc)   Monte Carlo conditional bootstrap, Booth, Hall & Wood (1992)
`-- __init__.py               public API re-exports
tests/            test_cgfs, test_mvar_cgfs, test_diff, test_domain, test_spa
examples/         standalone matplotlib demo scripts, smoke tested by test_examples
```

Dependencies run strictly one way:
`util / diff / domain -> cgf_base -> cgfs -> spa` (and `mvn -> kl -> spa`). Nothing in `diff.py` or
`domain.py` knows about CGFs; keep it that way when adding code.

Public API (`spapprox/__init__.py`): the two CGF classes, `Domain`, the
approximation classes, `Timer`, `ConditionalBootstrap`, `optimal_tilt`,
`conditional_bootstrap_bandwidth`, and the distribution factories `norm`,
`multivariate_norm`, `multivariate_quadratic_form`, `exponential`, `gamma`, `beta`, `inverse_gaussian`, `gumbel`, `loggamma`, `logbeta`, `gamma_log_ratio`, `truncated_gamma`, `bivariate_gamma`,
`jensen_multivariate_gamma`, `chi` (Rayleigh, Maxwell; quadrature around the mode in `log y`, `_chi_tilted`, own `dK_inv`), `chi2`, `noncentral_chi2`, `weighted_chi2`, `quadratic_form`, `laplace`, `asymmetric_laplace`,
`generalized_normal`, `asymmetric_generalized_normal`, `half_normal`, `half_logistic` (closed form, Gauss-Laguerre below `t = -19`, where it cancels), `hyperbolic_secant`, `folded` (`|X|` of any symmetric density, by quadrature), `two_piece` (kappa-skewed version of any symmetric distribution, `docs/two_piece_plan.md`), `poisson`, `bernoulli`, `binomial`, `negative_binomial`, `geometric`,
`multinomial`, `bivariate_poisson`, `mixture`, `compound`, `compound_poisson`, `equilibrium`, `size_biased`, `truncated_cgf`,
`discrete`, `creditrisk_plus`, `creditrisk_plus_tilted_mean`, `bernoulli_portfolio`,
`bernoulli_portfolio_tilted_mean`, `univariate_empirical`,
`univariate_sample_mean`, `finite_population_sum` (sum of `n` values drawn without replacement), `multivariate_empirical`, `multivariate_sample_mean`, and
`von_mises_cumulants` (four cumulants of a statistic from data, the input of `truncated_cgf`). The (asymmetric) generalized normal has no closed-form cgf except for
shapes 1 and 2, and otherwise evaluates it by a fixed double exponential quadrature, vectorized over `t` (`_gn_half_line`, `_gn_tilted`); `truncated_gamma` does the same in `log y` (`_truncated_gamma_tilted`), as `hyp1f1` overflows, and its run time grows with `t`, and `beta` in `logit x` (`_beta_tilted`); `jensen_multivariate_gamma` has a non-linear
domain, declared as its linear outer bound with `K` NaN beyond it. `multivariate_quadratic_form`
(the joint cgf of `Q_k = x^T A_k x + b_k^T x + c_k`, `x` normal; derivatives as traces, `O(n^3)`
per point) declares no domain at all and is NaN where `I - 2 sum_k t_k A_k` is not positive
definite. `RatioSaddlePointApprox.from_quadratic_forms(A, B, ...)` builds the ratio on it and
sets `definite_pair` when the denominator has one sign. For sums over independent observations,
use the forms of one observation with `multivariate_sample_mean`.

## The typical flow

```python
import numpy as np, spapprox as spa

cgf = spa.norm(loc=0, scale=1)          # or gamma(...), univariate_empirical(sample), ...
cgf = cgf + spa.exponential(scale=2)    # sum of independent variables == sum of CGFs
approx = spa.UnivariateSaddlePointApprox(cgf)

t = np.linspace(-3, 3)
x = cgf.dK(t)                           # cheap: x from t, no root finding
approx.pdf(t=t)                         # or approx.pdf(x=x) -> solves K'(t)=x
approx.cdf(t=t)                         # Lugannani-Rice by default
```

**The `x` vs `t` duality is the single most important performance concept.**
Every `pdf`/`cdf` accepts either. Given `t`, the code computes `x = cgf.dK(t)`
directly. Given `x`, it must invert via `cgf.dK_inv(x)` -- numerical root finding,
per point. So when sweeping a curve, generate `t` and derive `x`. When you
genuinely need specific `x` values repeatedly, call
`approx.fit_saddle_point_eqn()` first: it tabulates the mapping over an inferred
`t` range and switches `_dK_inv` to `np.interp` plus a few Newton steps. `fit_ppf()` does the same for
quantiles, and `clear_cache()` discards all of it.

Vector root finding (multivariate `dK_inv`, the vectorized univariate `dK_inv` and
`ppf`) goes through `util.root_with_fallback`: it tries the `scipy.optimize.root`
methods in turn, accepts a result only if its residual is small (`lm` reports
success at a nonzero least-squares minimum), passes `jac` only to `hybr`/`lm`, and
silences the floating-point noise of failing methods. Multivariate `dK_inv` gives up
after a converged `lm` with a nonzero residual: `K''` is positive definite, so that
means there is no root (e.g. outside the convex hull of an empirical cgf's data).

## Module reference

For depth beyond the summaries below, read the reference files -- they exist so
this file stays navigable:

- `references/cgf-api.md` -- the CGF classes: construction, algebra, derivative
  plumbing, caching, and multivariate specifics (`ldot`, `__getitem__`,
  `from_univariate`).
- `references/spa-api.md` -- the approximation classes: pdf/cdf/ppf, the LR and
  BN cdf backends, normalization, and the fitting/interpolation accelerators.
- `references/diff-and-domain.md` -- `diff.py` and `domain.py` internals.

### `cgf_base.py` -- the heart

`CumulantGeneratingFunction` (ABC) -> `UnivariateCumulantGeneratingFunction` and
`MultivariateCumulantGeneratingFunction`.

A CGF wraps a callable `K` plus *optional* analytic `dK`, `dK_inv`, `d2K`, `d3K`,
a `Domain`, and optional cumulants-at-zero `dK0`/`d2K0`/`d3K0`. Anything not
supplied is computed numerically and cached. The univariate class also has an
optional `d4K`/`d4K0` for the second-order approximations (see `references/cgf-api.md`).

Three conventions matter more than anything else here:

1. **Everything you pass in describes the *standardized* variable.** With
   `loc`/`scale`, the object represents $X = \text{scale}\cdot Z + \text{loc}$
   where your `K` is $K_Z$. The class applies the transform itself:
   $K_X(t) = K_Z(\text{scale}\cdot t) + \text{loc}\cdot t$ and
   $K_X'(t) = \text{scale}\cdot K_Z'(\text{scale}\cdot t) + \text{loc}$.
   So never bake `loc`/`scale` into a factory's `dK`/`d2K`/`d3K` -- they would be
   applied twice. Multivariate is the matrix analogue: `loc` is a vector,
   `scale` a matrix (a 1-D `scale` means a vector of standard deviations, i.e. a
   diagonal matrix), and `K(t) = K_Z(scale^T t) + <loc, t>`.

2. **Out-of-domain input is masked, not passed through.** Every evaluation does
   the same dance: compute the scaled argument, `cond = domain.is_in_domain(st)`,
   *substitute 0 for the out-of-domain entries* so the user's `K` never sees them
   (it might overflow, warn, or raise), evaluate, then
   `np.where(cond, val, fillna)`. Replicate this in any new evaluation method --
   skipping the substitution step is the usual source of spurious overflow
   warnings.

3. **`_raw` means unscaled/untranslated; the public name means transformed.**
   `_dK0_raw` is $K_Z'(0)$, `dK0` is $K_X'(0)$. Caches follow the same split
   (`_dK0_raw_cache` vs `_dK0_cache`), and the algebra methods deliberately
   forward the raw caches into the new object so hard-won numerical work
   survives.

Algebra (all return new objects unless `inplace=True`, and all propagate the
domain through the matching `Domain` operation):

| Expression | Meaning |
|---|---|
| `cgf + 3`, `cgf - 3` | shift: adjusts `loc` |
| `cgf1 + cgf2` | **sum of independent variables**; domains intersect |
| `2 * cgf`, `cgf / 2` | scaling: adjusts `loc` and `scale` |
| `cgf.tilt(s)`, `mcgf.tilt(s)` | exponential tilt (Esscher), density `e^{sx - K(s)} f(x)`, cgf `K(t + s) - K(s)`, domain shifted by `-s`; `E[e^{sX}; X <= x] = e^{K(s)} P_s(X <= x)`, so an option price is two cdfs |
| `mcgf[i]`, `mcgf[[0, 2]]`, `mcgf[1:]` | marginals (other components set to zero) |
| `mcgf.ldot(A)` | $AX$; matrix -> multivariate, **vector -> univariate** |
| `mcgf.stack(other)` / `from_cgfs(...)` | join into a bigger random vector |
| `MultivariateCumulantGeneratingFunction.from_univariate(*cgfs)` | stack *independent* univariates |
| `spa.mixture(cgfs, weights)` | finite mixture, `log sum p_i exp(K_i)`; components all univariate or all multivariate (same `dim`) |
| `spa.compound(count, severity)`, `spa.compound_poisson(mu, severity)` | random sum `K_N(K_Y(t))`; severity univariate or multivariate, or a multivariate count with a list of univariate severities |
| `spa.truncated_cgf(k1, k2, k3, k4)` | approximate cgf of any statistic from four cumulants (Easton-Ronchetti); damped (Wang 1992) with a warning if not convex |
| `spa.von_mises_cumulants(statistic, x)` | those four cumulants from a sample, for `statistic(x, w)` smooth in the weights `w`; returns a tuple, not a cgf |
| `spa.size_biased(cgf)` | density `x f(x) / mu`, cgf `K + log K' - log K'(0)`; for Gordy's ES |

The numerical differentiation backend is chosen per object via
`numdiff_backend="numdifftools"` (default) or `"findiff"`, and the derivative
object is built lazily on first use. Note that
`MultivariateCumulantGeneratingFunction.d3K` with numdifftools is the Jacobian of
`d2K`, i.e. nested numerical differentiation when `d2K` is not supplied (slow).

### `cgfs.py` -- distributions

Plain factory functions returning a configured CGF. Each supplies as many
analytic derivatives as are cheaply available, plus a `Domain` when the CGF is
not finite everywhere. Note the domain is stated for the **standardized**
variable, consistent with rule 1 above: `exponential` and `gamma` both declare
`Domain(l=1)`, i.e. $t < 1$ for $Z$, which the scale transform turns into
$t < 1/\text{scale}$ for $X$. Add new distributions here, matching this shape:

```python
def norm(loc=0, scale=1):
    return UnivariateCumulantGeneratingFunction(
        K=lambda t: t**2 / 2,
        dK=lambda t: t,
        dK_inv=lambda x: x,
        d2K=lambda t: np.ones(np.asanyarray(t).shape),
        d3K=lambda t: np.zeros(np.asanyarray(t).shape),
        loc=loc, scale=scale,
    )
```

Two factories are not distributions but transformations, and they are what make
the bootstrap use case work: `univariate_empirical(x)` is the CGF of drawing
uniformly from a sample (standardized internally: `loc`/`scale` are the sample mean and
std), and `univariate_sample_mean(cgf, n)` maps
$K \mapsto nK(t/n)$. Composed, they give the bootstrap distribution of a sample
mean *without bootstrapping* -- see `examples/example_nonparametric_bootstrap.py`.
`multivariate_empirical(x)` (rows are observations, columns standardized; analytic `dK`,
`d2K`, `d3K` as tilted moments, numerical `dK_inv`, domain all of R^d) and
`multivariate_sample_mean(cgf, n)` are the vector analogues. Fed to
`MultivariateSaddlePointApprox.conditional_cdf`, they give the conditional bootstrap
distribution of Booth, Hall and Wood (1992), Section 4 -- see
`examples/example_bootstrap_conditional.py`. This is the *nonpivotal* conditional bootstrap
(error O(n^{-1/2})). The saddle point only exists inside the convex hull of the data, and
evaluating outside it is slow (~0.35 s per point) before returning NaN.

### `bootstrap.py` -- Monte Carlo conditional bootstrap

Independent of the CGF machinery (numpy/scipy only). `ConditionalBootstrap(x, g1, g2,
grad1=None, grad2=None, kernel="gaussian", rng=None)` for smooth functions of means
`theta_k = g_k(mean)`, gradients numerical if not given. `cdf(u, given, B, h, importance,
pivotal)`, `ppf`, `ci(level, sided)`. Pivotal (default) conditions the Studentized pivot
`U* = (V* - rho* w)/sqrt(1 - rho*^2)` (fixed `w = given`, BHW (2.5); `pivot_centering="resample"` uses `W*` instead: less
smoothing bias, better importance gains) on `W*` near `w` (default 0); nonpivotal conditions
`theta_1*` on `theta_2*` near `given` (default `hat theta_2`), which is what the saddle point
`conditional_cdf` approximates in the limit `h -> 0`, `B -> inf` (the tests use this as
reference). The bandwidth `h` is on the W scale; resamples are drawn with exponential tilting
(`optimal_tilt(u)`, BHW Table 1) and reweighted. Simulating BHW Table 2 requires conditioning
on the *true* `theta_2`, see `examples/example_bootstrap_conditional_coverage.py`. The
plug-in `h` (~0.13) gives ~8% left misses there vs BHW's 5-6%; `h = 0.5` reproduces BHW via the
smoothing bias (2.14), so the paper's numbers include a favourable bias, not a bug here.

### `spa/` -- the approximations

`spapprox.spa` re-exports every public class, so import from there; private helpers must be
imported from their own module. Within the package, imports run one way: `base -> univariate ->
multivariate -> bootstrap / ratio / mixture / ruin` (`empirical` needs only `base`). The last
five do not import each other. A helper that two of them need goes in `base.py`.
`spa/bootstrap.py` is not the Monte Carlo `spapprox/bootstrap.py`.

- `UnivariateSaddlePointApprox(cgf)` -- `pdf`, `cdf`, `ppf`, and for risk measures
  `partial_expectation` (`E[X 1{X <= x}]` or the upper tail; Martin (2006) or Butler-Wood
  (2004), `backend="BW"`), `expected_excess` (`E[(X - x)^+]` or `E[(x - X)^+]`, call or stop-loss; Huang and
  Oosterlee (2011), lattice via `delta`) and `expected_shortfall(q)` (also `backend="Gordy"`: `mu P(L~ > VaR)`
  with `L~` from `size_biased`; with `delta`, the coherent ES of a lattice loss), and
  `var_contributions` / `es_contributions` from a `tilted_mean` list `[g, g', g'', g''']` of
  parts `Y_j` (e.g. `creditrisk_plus_tilted_mean`; lattice via `delta`, `backend="Gordy"`; `q=` for the
  contributions to the (coherent, for a lattice) ES at level `q`).
- `UnivariateSaddlePointApproxMean(cgf, sample_size)` -- sample mean; thin
  subclass wiring in `univariate_sample_mean`.
- `MultivariateSaddlePointApprox(cgf)` -- `pdf`, marginals (`spa[i]`,
  `spa[[i, j]]`), and `cdf(backend="Kolassa")` for any dimension (`order=2`: Broda-Kan
  second-order expansion, up to three dimensions, lattice spans too, `mvn._orthant_expansion`) (Kolassa
  (2003), built on the normal orthant helpers in `mvn.py`) or `cdf(backend="KL")` (Kolassa
  & Li (2010), any dimension, engine in `kl.py`), and `conditional_cdf` /
  `conditional_pdf` (`order=2`: `1 + O_joint - O_J`) for `X_i | X_J = x_J`, `var_contributions` for the VaR
  contributions `E[X_i | w^T X = x]` and `es_contributions` for the ES contributions
  `E[X_i | w^T X >= x]`, first or second order.
- `BivariateSaddlePointApprox(cgf)` -- adds the bivariate cdf backends `"KL"`
  (default) and `"Wang"`, and inherits `"Kolassa"`.
- `EstimatingEquationSaddlePointApprox(cgf_fn, given=None)` -- root of an estimating
  equation `S(tau) = 0`; `cgf_fn(tau)` returns the cgf of `S(tau)` (or of `(T1, S(tau))`
  when conditioning on `T1 = given`). `from_resampling(psi, x, weights, given)` builds it
  for `sum_i psi(x_i; tau) W_i`: the bootstraps, the jackknife (Booth and Butler, 1990).
  Not a `SaddlePointApprox` subclass, since it holds a family of cgfs.
- `MultivariateEstimatingEquationSaddlePointApprox(psi, x, weights, given=None)` --
  vector `tau`, weighted structure only: joint pdf, `fit_pdf` grid, marginal
  pdf/cdf/ppf, `mean`, `cov`. Marginals by `backend="grid"` (default), `"laplace"`,
  `"temme"` (cdf/ppf) or `"integrate"` (`p = 2`), the last three without a `p`-dimensional grid.
- `StudentizedMeanSaddlePointApprox(x)` -- bootstrap distribution of the studentized mean
  (Daniels and Young, 1991) and the bootstrap-t `interval`, on the class above.
  `StudentizedHuberSaddlePointApprox(x, k=1.345, scale="proposal2")` -- the same for Huber's
  M-estimate (proposal 2, `"mad"` or a fixed scale); the count within `k` is fixed at its
  observed value (`count="fixed"`) or random (`count="random"`, default since 26.12.63: one
  `_HuberCountPart` per count, the count as a lattice estimating equation, `"integrate"` only), and the default backend is
  `"integrate"`, as Huber's kinks break Laplace and Temme. Both share `pdf`/`cdf`/`ppf`/`interval` via `_StudentizedSaddlePointApprox`,
  and take `outlier=` (index or indices, with `tail_tol`): a mixture over the outliers' resample counts,
  `"integrate"` only; the studentized mean needs it whenever there is an outlier.
- `SmoothFunctionSaddlePointApprox(cgf, g, dg=None, d2g=None, support, starts=10)` (`spa/smooth.py`) -- `W = g(X)`
  for a scalar `g` and a vector `X` of any dimension (DiCiccio, Martin and Young, 1994), e.g. a
  bootstrapped correlation (five means): `cdf` (`"LR"`, `"BN"`, `"signed_root"`; both tails), `ppf`,
  unnormalized `pdf`. NaN where there is no constrained solution; several constrained maxima are searched
  for and added up, with an integral across the folds
  where one disappears (`starts=0` turns it off).
  Takes `w`, no `t`. Not a `SaddlePointApprox` subclass.
- `MarginalSaddlePointApprox(cgf, g, g_inv)` -- marginal of `Y_1` where `X = g(Y)` has a
  bivariate cgf (Daniels-Young), e.g. the noncentral t. `spa.imhof_sf` is Imhof's exact tail of
  a weighted chi-square sum.
- `MixtureSaddlePointApprox(components, weights, atoms=None)` -- mixes the approximations of
  components (approximations or cgfs) and point masses: `pdf`, `cdf`, `ppf`, `mean`,
  `variance`, `partial_expectation`, `expected_shortfall` (atoms via Acerbi-Tasche; `backend="Gordy"`
  with `delta` for the coherent lattice ES), and
  `var_contributions` / `es_contributions` with one tilted-mean list per component (e.g. the
  Vasicek model over its factor nodes; atoms need `atom_means`). `from_gaussian_copula(exposures, pd,
  loadings, factor_corr, nodes)` / `from_vasicek(exposures, pd, rho)` build credit portfolio
  losses over factor nodes and store `tilted_mean`; `ppf(q, delta=...)` is the lattice quantile.
  `from_compound(count, severity)` splits a compound sum into the atom `P(S = 0)` at 0 (also
  from terms that can be zero themselves: `_probability_zero`, `_given_positive`) and
  `S | N > 0`. `from_bootstrap_outlier(x, outlier=None, tail_tol=1e-10)` gives the bootstrap
  distribution of the mean of a sample with one outlier (or several, `outlier=[i, j]`), one
  component per resample count `r` of the outlier, or per vector of counts (Kuonen, section 5.2). Components are not evaluated outside their support, estimated as `K'` at the
  ends of the domain. Only `x`, no `t`. Not a `SaddlePointApprox` subclass.
- `MultivariateMixtureSaddlePointApprox(components, weights, atoms=None, fixed=None)` -- the
  same for random vectors, where a component can have fixed coordinates. `from_compound(count,
  severity)` splits a vector of compound sums by the set of lines with claims. `cdf`, `pdf`,
  `mean`, `cov`; `approx[i]` and `ldot(w)` give a `MixtureSaddlePointApprox`;
  `var_contributions` / `es_contributions(x or q, weights)` per coordinate, atoms included;
  `conditional_cdf` / `conditional_pdf` / `conditional_ppf(x, given={j: v}, i)` by Bayes' rule
  over the parts (atoms and fixed coordinates win over densities), and `conditional_weights(given)`
  for the probabilities of the parts, e.g. that a line had no claims.
- `ExtendedEmpiricalSaddlePointApprox(x, gamma=None, rng=None, num_draws=4000)` -- density
  estimate from a sample `(n,)` or `(n, d)`, Fasiolo et al. (2018): the empirical cgf blended
  with a normal one by a weight that depends on the point, so it exists outside the data.
  `pdf`, `logpdf`, `weight`, `select_gamma` (cross-validation, the default for `gamma`), and
  `cdf` / `ppf` in one dimension. Tails are normal. Holds no cgf, takes only `x`, no `t`; not a
  `SaddlePointApprox` subclass.
- `GammaShapeInference(x, order=2)` -- `pvalue(a0, alternative)`, `interval(confidence,
  alternative)`, `median_unbiased()`, `mle` for a gamma's shape with unknown scale, from the cgf
  `gamma_log_ratio(a, n)` of log(arithmetic / geometric mean). Not a `SaddlePointApprox` subclass.
- `compound_sensitivity(count, severity, s, x=None, cgf=None, order=1)` (`spa/compound.py`) -- derivative of
  `P(S > s)` when mass moves to a claim size `x`: exactly `E[N] (P(S~ > s - x) - P(S~ + Y > s))`, with `S~`
  the compound sum with the size-biased count minus one, so only two tail probabilities.
- `RuinProbability(claims, intensity, premium)` -- infinite-horizon ruin probability
  `psi(u)` (Cramér-Lundberg model) as `rho (1 - F(u))`, `F` the approximation of the compound
  geometric sum of `equilibrium(claims)` given `N > 0`. `adjustment_coefficient` is the upper
  bound of that cgf's domain; `lundberg(u)` is `C exp(-R u)`; `sensitivity(u, x=None, cgf=None)`
  is the Gâteaux derivative of `psi(u)` towards a point mass at `x` or a distribution `G`.
  `diffusion=sigma` adds a Brownian motion; `psi(u, t)` is ruin before `t`, by a generalized
  Seal formula over the claim surplus at fixed times (`backend="Seal"`, default; `order=2`
  within 1%), or the older conditional cdf of the time of ruin (`backend="Skovgaard"`,
  `_ruin_time_cgf`, accurate only for large capital). Not a `SaddlePointApprox` subclass.
- `RatioSaddlePointApprox(cgf, definite_pair=None)` -- ratio `X / Y` from the bivariate
  cgf of `(X, Y)`, denominator of either sign (Broda and Kan, 2016). The cdf is assembled
  from existing cdfs, `P(W<0) + P(Y<0) - 2 P(W<0, Y<0)` with `W = X - rY`; the density is
  its own formula. Needs `definite_pair=(beta, delta)` when `K` has no minimum (e.g. a
  positive denominator: `(np.inf, 1)`). Not a `SaddlePointApprox` subclass: `R` has no cgf.

`cdf(tail="upper")` and `ppf(q, tail="upper")` give the univariate upper tail directly (no `1 - cdf`
cancellation; `_isf_t` solves in log scale). `cdf` has two interchangeable backends selected by `backend=`: `"LR"`
(Lugannani-Rice, the default) and `"BN"` (Barndorff-Nielsen), and for very skewed variables `"chi2"`, `"IG"`
and `"auto"` (nonnormal base, needs `d4K`). All are singular
at $t=0$ and all special-case it with a $K'''(0)$-based expression -- which is
why `d3K0` must be obtainable for any CGF you intend to take a cdf of.

`pdf(..., normalize_pdf=True)` is the default and triggers numerical integration
(`quad`; a trapezoidal grid over decorrelated `t` in the multivariate case) of the unnormalized approximation, cached in
`_pdf_normalization_cache`. The saddle point density is not guaranteed to
integrate to one, hence the correction; it is also the expensive part, so pass a
precomputed `pdf_normalization=` to the constructor when you have one.

### `diff.py`, `domain.py`, `util.py`

`diff.py` wraps `findiff` (**version >= 0.11, using the `Diff` API -- `FinDiff` is
deprecated**). `PartialDerivative` builds a small finite-difference grid around
the requested point and applies a findiff operator; `TensorDerivative` and its
subclasses `Gradient`, `Hessian`, `Tressian`, `Quadressian` assemble full derivative
tensors of order 1/2/3/4. `transform_rank3_tensor`/`transform_rank4_tensor` and
`block_diag_3d`/`block_diag_4d` exist because a
`loc`/`scale` transform has to be pushed through a rank-3 derivative tensor,
which numpy has no one-liner for.

`domain.py` defines where a CGF is finite: scalar bounds `l`, `le`, `ge`, `g`
(`x < l`, `x <= le`, `x >= ge`, `x > g`; lower bounds may not exceed upper ones) plus
linear inequalities `A x <= a` and `B x < b`. `Domain` mirrors the CGF algebra
(`add`, `mul`, `ldot`, `ldotinv`, `intersect`, `stack`, `from_domains`) so
domains propagate automatically when CGFs are combined. `is_in_domain(t)` is the
mask used throughout `cgf_base.py`.

`util.py` is tiny but pervasive: `type_wrapper(xloc=N)` decorates nearly every
evaluation method, converting the `N`-th argument to a numpy array and wrapping
the result back into the caller's container type (pandas in -> pandas out; 0-d
array out -> plain Python scalar). If you add a public method taking array-like
`t` or `x`, decorate it too, or you will silently break the pandas round-trip
that the tests check.

## Working in this repo

```bash
pip install -e ".[findiff,numdiff,fastnorm]"   # editable install with all extras
pytest                                          # full suite (~16 min)
pytest tests/test_diff.py                       # one file
pytest tests/test_spa.py::test_name             # one test
pytest -m "not slow"                            # skip slow tests
pytest -m "not tofix"                           # skip known-broken tests
pytest -m examples                              # run the examples/ scripts
ruff check .                                    # line-length 99
```

Optional dependencies and their probe flags -- all three are genuinely optional
at runtime, and CI installs **only** `numdifftools`, so any code path reachable
by default must work without the other two:

| Package | Flag | Defined in | Purpose |
|---|---|---|---|
| `findiff>=0.11` | `_has_findiff` | `diff.py` | fast finite differences |
| `numdifftools` | `has_numdifftools` | `cgf_base.py` | default numdiff backend |
| `fastnorm` | `_has_fastnorm` | `spa/multivariate.py` | fast bivariate normal cdf |

Tests gate on these with
`pytest.mark.skipif(not has_findiff, reason="No findiff")`, frequently combined
with `pytest.mark.slow` inside `pytest.param(..., marks=[...])` lists. Follow
that pattern for new tests touching an optional backend. The markers `slow` and
`tofix` are registered in `pyproject.toml`; `tofix` documents known-failing
behavior rather than serving as a to-do note.

Numerical tests compare against `scipy.stats` reference distributions with
tolerances. When a change shifts results slightly, work out whether it is an
accuracy regression or a legitimately better approximation before touching a
tolerance.

## Things that will bite you

- **Docstrings are LaTeX-heavy reStructuredText in raw strings** (`r"""`) with a
  `References` section citing the literature. Match this when adding public API;
  the math *is* the documentation here.
- **Caching is by `_..._cache` attribute plus `hasattr` checks**, not
  `functools.cache`. Code frequently branches on
  `hasattr(self, "_dK0_cache") or self._dK0_raw_cache is not None` to decide
  whether a cumulant is cheaply available. `SaddlePointApprox.clear_cache()`
  reflectively deletes every attribute ending in `_cache`, so any new cached
  value should use that suffix to stay discoverable.
- **`fillna` is a parameter, not a policy.** Out-of-domain and degenerate results
  become `fillna` (default `np.nan`), and several internal callers deliberately
  pass `fillna=0` during integration. Preserve the parameter when wrapping or
  overriding evaluation methods.
- **`examples/` is only smoke tested** -- `tests/test_examples.py` (markers `slow`
  and `examples`, `pytest -m examples`) checks that each script runs, not its
  numbers, and the Examples workflow runs them after every merge into `main`. They
  need `matplotlib`, which is not a declared dependency.
- **Multivariate support is incomplete by design, not by accident.** Some
  methods raise `NotImplementedError` (e.g. the `"KL"` cdf with mixed lattice and continuous
  spans). The
  plan for the multivariate cdf is in `docs/multivariate_cdf_plan.md`. The README lists conditional distributions and quotients of
  random variables as future work.
