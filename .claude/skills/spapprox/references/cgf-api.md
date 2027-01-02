# `cgf_base.py` -- CGF API reference

The largest module (1919 loc) and the one you will spend most time in.
Class hierarchy:

```
CumulantGeneratingFunction (ABC)
+-- UnivariateCumulantGeneratingFunction
`-- MultivariateCumulantGeneratingFunction
```

## Contents

- [Construction](#construction)
- [The loc/scale contract](#the-locscale-contract)
- [Evaluation methods and the domain-masking pattern](#evaluation-methods-and-the-domain-masking-pattern)
- [Cumulants at zero: raw vs transformed](#cumulants-at-zero-raw-vs-transformed)
- [Numerical differentiation backends](#numerical-differentiation-backends)
- [dK_inv: solving the saddle point equation](#dk_inv-solving-the-saddle-point-equation)
- [Algebra](#algebra)
- [Multivariate-only API](#multivariate-only-api)

## Construction

```python
CumulantGeneratingFunction(
    K,                      # callable, the CGF of the *standardized* variable
    loc=0, scale=1,
    dK=None, dK_inv=None, d2K=None, d3K=None,   # optional analytic derivatives
    dK0=None, d2K0=None, d3K0=None,             # optional cumulants at zero (raw)
    domain=None,            # Domain; defaults to all of R^dim
    numdiff_backend="numdifftools",             # or "findiff"
)
```

`MultivariateCumulantGeneratingFunction` adds `dim=2` as its second positional
parameter and, when `domain is None`, infers the domain dimension from
`len(loc)` or `len(scale)` before falling back to `dim`.

The callables are stored privately as `_K`, `_dK`, `_dK_inv`, `_d2K`, `_d3K`;
the public `K`, `dK`, `dK_inv`, `d2K`, `d3K` are methods that add domain masking
and the loc/scale transform on top. Do not confuse the two -- assigning to
`self._dK` is how lazily-built numerical derivatives get memoized.

**Fourth derivative.** `UnivariateCumulantGeneratingFunction` also
takes `d4K=None, d4K0=None` (keyword arguments after `domain`) and has `d4K(t)` and
`d4K0`, with the same masking, `scale**4` transform and `_d4K0_raw_cache`/`_d4K0_cache`
pattern. Only the second-order approximations need it. Without an analytic `d4K`, an
analytic `d3K` is differenced (`_d4K_from_d3K`: five-point stencil, step
`1e-3 max(1, |t|)` capped by the curvature, `1e-3 / sqrt(K''(t))`, and by 1/200 of the
distance to a scalar domain bound, then shrinking, then one-sided); with a
numerical `d3K` (`_has_analytic_d3K()` false) `K` is differentiated four times, which
is much noisier. Sums carry `d4K` as a lambda, so each term picks its own fallback;
`ldot(vector)`/`mcgf[i]` take it from the multivariate tensor. The factories with a closed
form supply it: all univariate factories, including the (asymmetric) generalized normal
(fourth tilted cumulant from the quadrature, or the truncated normals of the split normal),
and the sample mean when its base cgf has it; `tests/test_d4K.py` checks each against the fallback and scipy.

`MultivariateCumulantGeneratingFunction` has the same: `d4K=None, d4K0=None` after `domain`,
`d4K(t)` of shape `(dim,)*4` or `(n,)+(dim,)*4` (scale through all four indices with
`transform_rank4_tensor`, masking and `fillna` as `d3K`), `d4K0`. Fallback rule: findiff
backend and `_d3K` None or a `Tressian` -> `Quadressian` of K; otherwise
`_d4K_from_d3K`, a five-point difference of `d3K` per axis with step
`1e-3 min(max(1, |t_m|), 1 / sqrt(K_mm(t)))` (follows the curvature, so it shrinks near a
domain edge, where a fixed `1e-3` was off by up to 10% for large quadratic forms; the cap
keeps it from growing where `K_mm` is tiny, e.g. an empirical cgf's tails, where the
curvature step alone was off by 2e-4), shrinking on NaN, then one-sided,
then symmetrized. Unlike the univariate class, a numerical `d3K` is differenced too (a
numdifftools fourth derivative would nest three Jacobians; ~16 s per point at dim 2 even so).
Every algebra site carries it (copies, sums with univariate/multivariate cgfs, `mcgf[list]`,
`mcgf[i]`, `from_univariate`/`from_cgfs` with a `d4K0` keyword, `multivariate_sample_mean`),
and every multivariate factory has an exact tensor; `tests/test_mvar_d4K.py` checks each
against the difference of its own `d3K`. See `docs/mvar_d4K_plan.md`.

Convenience properties: `kappa1`/`mean` (= `dK(0)`), `kappa2` (= `d2K(0)`),
`variance` (univariate: `kappa2`; multivariate: `np.diag(cov)`), `std`, and --
multivariate only -- `cov` (= `d2K0`) and `cor` (via
`util.cov2corr`).

## The loc/scale contract

The object represents $X = \text{scale}\cdot Z + \text{loc}$, where the `K` you
supplied is $K_Z$. Univariate:

$$K_X(t) = K_Z(\sigma t) + \mu t,\quad
K_X'(t) = \sigma K_Z'(\sigma t) + \mu,\quad
K_X''(t) = \sigma^2 K_Z''(\sigma t),\quad
K_X'''(t) = \sigma^3 K_Z'''(\sigma t).$$

Multivariate: `loc` is a vector, `scale` a matrix. A 1-D `scale` is interpreted
as a vector of standard deviations (equivalently a diagonal matrix); a scalar
broadcasts. `K(t) = K_Z(scale^T t) + <loc, t>`. Helper properties `loc_vect`,
`scale_mat`, `scale_inv`, `scale_mat_inv` and `scale_is_invertible` materialize
the general forms and cache them; `_scale_t` / `_inv_scale_t` apply and undo the
scaling to a `t` argument.

The `loc` and `scale` setters **invalidate the transformed cumulant caches**
(`loc` clears `_dK0_cache`; `scale` clears all three) while leaving the raw
caches intact. That asymmetry is the whole point of the raw/transformed split.

Both public `K`/`dK`/`d2K`/`d3K` accept `loc=` and `scale=` overrides. This is
used internally to evaluate the *standardized* function (`loc=0, scale=1`) when
building numerical derivatives, so the transform is applied exactly once.

## Evaluation methods and the domain-masking pattern

Every evaluation method follows this shape:

```python
@type_wrapper(xloc=1)
def K(self, t, fillna=np.nan, loc=None, scale=None):
    loc = self.loc if loc is None else loc
    scale = self.scale if scale is None else scale
    st = scale * t
    cond = self.domain.is_in_domain(st)
    st = np.where(cond, st, 0)          # never let user code see out-of-domain input
    with warnings.catch_warnings():
        warnings.filterwarnings(action="ignore", message="All-NaN slice encountered")
        val = self._K(st) + loc * t
        return np.where(cond, val, fillna)
```

Three things are load-bearing:

- `@type_wrapper(xloc=1)` -- pandas containers survive the round trip and 0-d
  results come back as Python scalars.
- The substitution `st = np.where(cond, st, 0)` -- the supplied `K` is often
  `exp`-based and would overflow or emit warnings outside its domain. Evaluating
  at a dummy 0 and discarding the result afterwards is cheaper and safer than
  trying to index around the mask.
- `fillna` -- out-of-domain entries take this value. Callers doing numerical
  integration pass `fillna=0` so the integrand vanishes outside the domain
  instead of poisoning the result with NaN.

## Cumulants at zero: raw vs transformed

| Name | Meaning |
|---|---|
| `_dK0_raw_cache` | user-supplied or computed $K_Z^{(n)}(0)$, set in `__init__` from `dK0=` |
| `_dK0_raw` | property; computes and memoizes the raw value on first access |
| `dK0` | property; applies loc/scale to the raw value, memoized in `_dK0_cache` |

Same pattern for `d2K0` and `d3K0`. In the multivariate case the transform is
the tensor one: `dK0 = scale @ _dK0_raw + loc`,
`d2K0 = scale @ _d2K0_raw @ scale.T`, and `d3K0` goes through
`transform_rank3_tensor` (or elementwise broadcasting when `scale` is 1-D).

Why this matters in practice: `d3K0` is needed by the Lugannani-Rice and
Barndorff-Nielsen cdf approximations at $t=0$. If a CGF cannot produce it --
analytically or numerically -- `cdf` fails at the origin.

The algebra methods check `hasattr(self, "_dK0_cache") or self._dK0_raw_cache is
not None` before propagating cumulants to a derived object. That guard exists so
combining two CGFs never *triggers* an expensive numerical evaluation; it only
reuses values that already happen to be known.

## Numerical differentiation backends

Chosen per object with `numdiff_backend`, validated in `__init__` to be
`"numdifftools"` (default) or `"findiff"`. Construction is lazy -- on the first
call to `dK`, if `self._dK is None`:

```python
if self._numdiff_backend == "findiff":
    self._dK = PartialDerivative(lambda tt: self.K(tt, loc=0, scale=1), 1)
elif self._numdiff_backend == "numdifftools":
    if not has_numdifftools:
        raise ImportError("Numdifftools is required if derivatives are not provided")
    self._dK = nd.Derivative(lambda tt: self.K(tt, loc=0, scale=1), n=1)
```

Multivariate uses `nd.Gradient` / `nd.Hessian` or `diff.Gradient` /
`diff.Hessian` correspondingly. `MultivariateCumulantGeneratingFunction.d3K` uses
`diff.Tressian` for findiff, and for numdifftools an `nd.Jacobian` of `d2K` (nested
numerical differentiation if `d2K` is not supplied, which is slow). Both multivariate `dK` and `d2K` also zero out any `t` row containing
NaN before calling the backend, with the comment that numdifftools breaks if any
entry evaluates to NaN.

## `dK_inv`: solving the saddle point equation

`dK_inv(x)` solves $K'(t) = x$. If an analytic `dK_inv` was supplied it is used
directly (after undoing loc/scale: `x = (x - loc) / scale`). Otherwise it falls
back to `scipy.optimize` root finding with a **cascade of methods**, trying in
order `halley`, `newton`, `secant`, then the bracketing methods `bisect`,
`brentq`, `brenth`, `ridder`, `toms748`. Derivative-based methods get
`fprime=d2K` and `fprime2=d3K` automatically.

Before the cascade, `_dK_inv_newton` runs (vectorized, scalar or array `x`): Newton kept
inside a bracket. K' increases, and a NaN K' lies outside the domain and bounds the bracket;
the iterate then halves towards the last good point. Plain Newton from 0 fails for any convex
K' that blows up at a bound (gamma, chi-square sums): its first step leaves the domain, every
later iterate is NaN, and 50 iterations per method are wasted (0.5-1.2 s per point for an
`ldot` marginal, which made the `KL` cdf slow). What it leaves NaN is first compared
with `_dK_limits` (the limits of K' at the ends of the domain, also behind `support()`): at or
beyond them there is no saddle point and the result is `fillna`. The rest goes to the cascade,
which raises on failure; `_safeguard=False`, `method` or `bracket` skip Newton and this check.

For bracketing methods a valid bracket must be found first, which is done by
walking `-0.9**i` / `0.9**i` until `dK` stops returning NaN and then widening by
Fibonacci-based scaling factors (`1 - 1/fib(i)`, hence `util.fib`). The same
trick appears in `spa.infer_t_range` and `spa.ppf`.

This cascade is why supplying an analytic `dK_inv` in a `cgfs.py` factory is
worth real effort -- it removes per-point root finding from every `pdf(x=...)`
call.

`_dK_range` (default `None`) holds the bounds of the standardized `K'` where a factory knows
them; `univariate_empirical` and `discrete` set it to the range of the data. Beyond it `dK_inv`
gives `fillna` without starting Newton. Shifts and scalings carry it over, sums do not.
`_dK_limits`, hence `support()`, returns it instead of searching for the limits.

## Algebra

| Method | Operators | Behavior |
|---|---|---|
| `add(other, inplace=False)` | `+`, `-`, `radd`, `rsub` | scalar -> shifts `loc`; CGF -> sum of independent variables, intersecting domains. The sum keeps a flat list of its terms (`_terms`, see `_sum_terms`) and `K`/`dK`/... loop over it, so long sums do not hit the recursion limit. Not flat: multivariate + univariate, and a sum scaled by a matrix |
| `mul(other, inplace=False)` | `*`, `/`, `rmul` | scalar only; scales both `loc` and `scale` |

`tilt(s)` (univariate and multivariate, a new object) tilts the standardized variable by
`h = scale * s` (`scale^T s`) and keeps `loc` and `scale`. It calls the public methods with
`loc=0, scale=1`, so points that rounding puts outside the domain are masked. Univariate: a sum
is tilted term by term (`_tilt_raw`, keeps `_terms`), `_dK_range` carries over, `_raw_points` are
reweighted, and a numerical `d3K` is not passed on, so `_has_analytic_d4K` stays right. Raises
`ValueError` if `K(s)` is not finite. `K(t + s) - K(s)` loses digits when `|K(s)|` is huge: 1e-7
in a cdf next to the mean for `norm().tilt(100)`.

`__sub__` is `add(-other)`; `__rsub__` is `mul(-1).add(other)`.

Note the asymmetry in `inplace` support: shifting/scaling by a scalar can be
done in place, but combining two CGFs cannot (there is no single `_K` to mutate),
and `UnivariateCumulantGeneratingFunction.add` asserts this. Also note
`MultivariateCumulantGeneratingFunction.add` defaults to `inplace=True` while the
univariate one defaults to `False` -- check before assuming.

The lambdas built by `add` capture `self.scale`/`other.scale`/`self.loc`/
`other.loc` as **default arguments** (`lambda t, ss=self.scale, ...`). That is
deliberate late-binding protection: the parents' `loc`/`scale` may later be
mutated in place, and the derived CGF must keep the values it was built with.

## Mixtures and compound sums

Module-level combinators in `cgf_base.py` (`_mixture`, `_compound`), public as the factories
`spa.mixture`, `spa.compound`, `spa.compound_poisson` in `cgfs.py`. Plan:
`docs/mixture_compound_plan.md`. Both evaluate the inputs through their *public* `K`/`dK`/...,
so the inputs' `loc`/`scale` are applied there; the result has `loc=0, scale=1`. All four
derivatives are analytic, so nothing is differentiated numerically.

- `mixture`: `_mixture_terms` with the tilted weights `w_i = p_i exp(K_i - K)` (logsumexp, no
  overflow) and the centred law of total cumulance. Domain: intersection of
  `_domain_in_t_units` of the components.
- `compound`: chain rule (Faa di Bruno) in `_compound_terms`. Domain: `_compound_domain`, the
  severity's domain intersected with `{t : K_Y(t) < c}` for a count domain `u < c`, found by
  bisection (`_sublevel_bound`). A count with a lower domain bound or linear constraints raises
  `NotImplementedError`. `given_positive=True` swaps in the zero-truncated count
  (`_zero_truncated`, `log M_N(u) + log(-expm1(-d))`, `d = K_N - log p0`, so neither end
  overflows); `_count_p0` evaluates `exp(K_N(-700))`, and returns 0 when `K_N` still falls
  between `-350` and `-700` (a shifted count).
- Multivariate versions (`docs/multivariate_mixture_compound_plan.md`): `_mvar_mixture_terms`,
  `_vector_severity_terms` (univariate count, vector severity) and `_vector_count_terms`
  (multivariate count, list of `dim` univariate severities), wrapped by `_mvar_from_terms`.
  Tensors are symmetrized with `_sym(T, ranks)` / `_sym_outer((A, rank_A), (B, rank_B), ...)`
  (sum over the distinct index permutations; tensors of equal rank must be equal; leading axes
  are batch dimensions). Only the severities' domain is declared: `{t : K_Y(t) < c}` is not
  linear, so for a bounded count the cgf is NaN beyond it, as `multivariate_quadratic_form`.
  `given_positive` works for a vector severity, not for a vector count.
- `_count_cells(count, prune)` splits a vector count by the set `A` of positive components:
  `P(N = 0)` and `(A, p_A, cgf of N_A | N_A > 0, N_rest = 0)`, by inclusion-exclusion over
  `u_j = -700` on the moment tensors (`_count_cell_terms`). It and `_zero_truncated` extend the
  cgf linearly in `u_j` below a floor (`_count_floor`), as the terms cancel for `u -> -inf`;
  the first derivative is a whole number there and the higher ones zero, so `support()` is exact.
  See `docs/multivariate_mixture_atoms_plan.md`.
- `truncated_cgf(k1, k2, k3=0, k4=0, damping="auto")`: `t^2/2 + (r3 t^3/6 + r4 t^4/24)
  exp(-b^2 t^2/2)`, standardized. `"auto"` takes the smallest `b` with `K'' >= 0.4`
  (`_damping_bound`) and warns if `b > 0`; `0.5 / sqrt(n)` is Wang's (1992) choice; `None`
  restricts the domain to where `K` is convex (`_convexity_interval`). Own bracketed `dK_inv`, NaN
  outside the range of `K'`, as the generic solver hangs there.
- `von_mises_cumulants(statistic, x, step=0.01)`: not a cgf but the tuple `(k1, k2, k3, k4)` for
  `truncated_cgf`, the cumulants of the *bootstrap* distribution of `statistic(x, w)` with errors
  `O(n^-2, n^-3, n^-3, n^-4)`. Numerical derivatives in the weights (kept positive, summing to
  1): the full second-derivative matrix, so about `n^2 + 7n` evaluations, and third derivatives
  only along the first one. Warns if halving `step` changes the second derivatives (a kink at the
  equal weights, e.g. a trimmed mean); a kink a little further away goes unnoticed. Tests check the orders against the exactly enumerated bootstrap of a
  sample of three distinct values.
- `size_biased(cgf)` (`_size_biased`, `_size_biased_terms`): `K + log K' - log mu`, analytic
  `dK`..`d3K` from `K`..`d4K`, `d4K` numerical; the domain of `K`; raises for `dK0 <= 0`.
- `finite_population_sum(x, n)`: sum of `n` of the `N` values, drawn without replacement (Wang 1993). `K` to `d4K` in one pass,
  the last `t` cached. `_finite_population_recursion` (`N * min(n, N - n) <= 1000`): units added one by one, positive terms only.
  `_finite_population_contour` (larger): `P(count = n)` of tilted Bernoulli indicators as a Fourier sum, `O(N)` per `t` (4 ms at
  `N = 2000`, against 360 ms). They agree to about 1e-14; only the recursion keeps the relative accuracy of `d2K` where it is
  vanishingly small, next to an end of the range. `n > N / 2` is done as `N - n` at `-t`. Sets `_dK_range`.
- `discrete(values, probs)`: tilted moments like `univariate_empirical` (both call
  `cgfs._weighted_discrete`, standardized with the weighted mean and sd), exact `d4K`.
- `creditrisk_plus(exposures, pd, loadings, sector_var, sector_mean=1)`: mathematically the sum
  of `compound_poisson(mu_0, discrete)` (idiosyncratic plus zero-variance sectors) and per
  sector `compound(negative_binomial(1/s2, 1 - Q), discrete)`, `Q = s2 mu / (1 + s2 mu)`,
  `s2 = var / mean^2`, but evaluated in closed form by `cgfs._creditrisk_plus_terms` (K..d4K
  in one pass from the matrix `sum_i C_im v_i^j e^{t v_i}`, last `t` cached; `expm1`/`log1p`
  so `K(0) = 0` exactly), about 7x faster than the compound layers. Domain `t < min_m t_m`,
  `Q_m P_m(e^{t_m}) = 1` (`cgfs._increasing_root`, brentq on a logsumexp). Lattice span
  `gcd(exposures)`. FFT reference and the compound-sum check in `tests/test_creditrisk_plus.py`.
  `background_var=s0` (also in `creditrisk_plus_tilted_mean`): sectors share a gamma factor
  `Y` (mean 1, variance `s0`), `K = idio + G(Lambda)`, `G(l) = -log1p(-s0 l) / s0`
  (`cgfs._background_derivatives`, Faa di Bruno); column 1 of `_creditrisk_plus_columns` holds
  the zero-variance sectors tied to `Y`; the extra domain bound `s0 Lambda(t) = 1` by brentq on
  the cached terms (`terms(t)[5]` is `Lambda`). See `docs/creditrisk_plus_plan.md`, Later.
- `bernoulli_portfolio(exposures, pd)`: `sum_i log(1 - p_i + p_i e^{t v_i})`, derivatives
  `sum_i v_i^k kappa_k(p~_i(t))` (`_bernoulli_tilted_cumulants`, last `t` cached);
  `bernoulli_portfolio_tilted_mean` returns the terms `v_i^{k+1} kappa_{k+1}` as `g^(k)`. The
  conditional loss of `MixtureSaddlePointApprox.from_gaussian_copula`.
- `equilibrium(cgf)` (`_equilibrium`, `_equilibrium_terms`): cgf of the integrated tail
  distribution, `log((M(t) - 1) / t) - log mu`. With `r_k = g^(k) / g`, `g = (M - 1) / t`,
  the derivatives are the cumulants of the "moments" `r_k`. For `|t| >= h` the recursion
  `t r_k = q m_k - k r_{k-1}`, `q = t M / (M - 1)`; for `|t| < h = 0.05 / sd` (at most half
  the distance to a domain bound) 20-point Gauss-Legendre for `int_0^1 s^k M^(k+1)(st) ds`,
  which is exact at `t = 0`, so `dK0`... come out right without closed forms. `d3K` needs the
  input's `d4K`; no `d4K` is supplied, it falls back to `_d4K_from_d3K`. Used by
  `RuinProbability`.

## Multivariate-only API

- `__getitem__(item)` -- marginals. An `int` returns a
  `UnivariateCumulantGeneratingFunction`; a list/slice/tuple returns a
  multivariate one. Implemented by zeroing the other components (Kolassa 2006,
  ch. 6.8), effectively selecting rows of the scale matrix.
- `ldot(A, inplace=False)` -- the linear map $X \mapsto AX$, using
  $K_{AX}(t) = K_X(A^T t)$. A **2-D** `A` gives a multivariate CGF; a **1-D** `A`
  gives a univariate one (inner product $\langle A, X\rangle$) and forbids
  `inplace`. In-place is only allowed when the dimension is preserved.
- `stack(other)` -> `from_cgfs(self, other)` -- concatenate into a longer random
  vector.
- `from_univariate(*cgfs)` (classmethod) -- stack **independent** univariate CGFs,
  using $K_X(t) = \sum_i K_{X_i}(t_i)$.
- `from_cgfs(*cgfs)` (classmethod) -- the general version accepting a mix.
- `cgfs.multivariate_quadratic_form(A, mu, cov, b, c)` -- the joint cgf of `d` quadratic
  forms in the same normal vector (`A` of shape `(d, n, n)`), via `_rotate_quadratic_forms`
  (shared with `quadratic_form`): `K = tau^T gamma - log det(I - 2M) / 2 + v^T (I - 2M)^{-1} v / 2`
  with `M = sum tau_k A~_k`, closed-form `dK`, `d2K`, `d3K` from one `eigh` of `I - 2M` per
  point; `gamma` is passed as `loc`. No domain is declared: NaN outside. Marginals equal
  `quadratic_form`, and `ldot([1, -r])` equals `quadratic_form(A_1 - r A_2, ...)`.
- `cgfs.multivariate_sample_mean(cgf, n)` -- the mean of `n` i.i.d. copies: multiplies the raw
  callables and raw cumulant caches by `n`, maps `dK_inv` to `dK_inv(x / n)`, and divides
  `scale` by `n`; `loc` and the (standardized) domain are unchanged.

All of these propagate the domain through the corresponding `Domain` method
(`ldot`, `intersect`, `stack`, `from_domains`), which is why `domain.py` carries
an algebra that mirrors this one.
