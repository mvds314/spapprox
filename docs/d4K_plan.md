# Fourth derivative of K and second-order approximations

Status: done. Part 1 (`d4K`, factories, Butler-Wood limit) and part 2 (`order=2` on `pdf`,
`cdf`, `ppf`, `partial_expectation`, `expected_shortfall`). See Outcome at the end.

## Goal

Three approximations need `K''''`, and none can be built without it:

- the second-order partial expectation of Broda and Paolella (2009c), Kwok and Zheng (2018)
  (5.22b); today `partial_expectation` stops at first order, and the Butler-Wood correction is
  interpolated by a cubic near `t = 0` because its limit needs the fourth cumulant;
- the second-order Lugannani-Rice cdf of Daniels (1987), Broda and Paolella (2011) (32.15),
  far more accurate in the tails;
- Daniels' second-order density, which Huang, Oosterlee and van der Weide (2007) show is what
  accurate VaR contributions need (about 0.3% error against about 3% without it).

So: add an optional `d4K` to the univariate CGF, with a numerical fallback and analytic
versions in the factories where they are cheap, then an `order=2` option on `pdf`, `cdf` and
`partial_expectation`.

Two PRs:

1. `d4K` on `UnivariateCumulantGeneratingFunction`, the factories, and the exact Butler-Wood
   limit (no new public approximation, only better numbers near the mean).
2. `order=2` on `pdf`, `cdf`, `partial_expectation` (and `expected_shortfall`, which passes it
   on).

Multivariate `d4K` is out of scope; see Follow-ups.

## Part 1: `d4K` on the CGF

Mirror `d3K` exactly, in `UnivariateCumulantGeneratingFunction`:

- constructor arguments `d4K=None` and `d4K0=None` (raw, i.e. standardized, like `d3K0`),
  stored as `self._d4K` and `self._d4K0_raw_cache`; documented in the class docstring;
- `d4K(t, fillna=np.nan, loc=None, scale=None)`, decorated with `type_wrapper(xloc=1)`:
  `K_X''''(t) = scale^4 K_Z''''(scale t)`, `loc` ignored, with the usual domain mask (substitute
  0 outside the domain, then `np.where(cond, val, fillna)`);
- properties `d4K0` (`scale^4 * _d4K0_raw`, cached in `_d4K0_cache`) and `_d4K0_raw`
  (evaluates `d4K(0, loc=0, scale=1)` when not supplied);
- add `_d4K0_cache` to the cache lists that the algebra clears or forwards (`cgf_base.py`
  lines ~206, ~1051).

Numerical fallback, built lazily on first use like `d3K`'s:

- If `d3K` was supplied analytically: a five-point central difference of `d3K`, step
  `1e-3 * max(1, |t|)` in the standardized variable, falling back to a three-point or
  one-sided difference near a domain bound. This is the univariate twin of
  `MultivariateSaddlePointApprox._d4K_central`, which already works well for the Kolassa
  conditional cdf.
- Otherwise: differentiate `K` directly, `nd.Derivative(K, n=4)` (numdifftools) or
  `PartialDerivative(K, 4)` (findiff). Differentiating a numerical `d3K` once more would
  compound the noise.

Algebra must carry `d4K` along wherever it carries `d3K`:

| Site | `d4K` of the result |
|---|---|
| `cgf + c`, `c * cgf` (copy with new `loc`/`scale`) | forward `self._d4K` and `_d4K0_raw_cache` |
| `cgf1 + cgf2` | `self.d4K(t, scale=ss) + other.d4K(t, scale=so)`; `d4K0` summed when both known |
| `univariate_sample_mean(cgf, n)` | `cgf.d4K(t / n) / n**3` |
| `mcgf.ldot(vector)`, `mcgf[i]` -> univariate | `None` (numerical fallback) until the multivariate class has `d4K` |

Analytic `d4K` in the factories (standardized variable, never with `loc`/`scale` baked in):

| Factory | `K''''(t)` |
|---|---|
| `norm` | `0` |
| `exponential` | `6 / (1 - t)^4` |
| `gamma` | `6 a / (1 - t)^4` |
| `chi2`, `noncentral_chi2` | `48 df / (1 - 2t)^4 + 192 nc / (1 - 2t)^5` |
| `poisson` | `mu e^t` |
| `binomial`, `bernoulli` | `n p_t (1 - p_t)(1 - 6 p_t (1 - p_t))`, `p_t` the tilted `p` |
| `negative_binomial` | next derivative of the existing `d3K` |
| `inverse_gaussian`, `laplace`, `asymmetric_laplace` | one more derivative of the existing `d3K` |
| `weighted_chi2`, `quadratic_form` (`_quadratic_form_cgf`) | the next term of the eigenvalue sums |
| `univariate_empirical` | fourth tilted cumulant of the sample |

The generalized normal family (quadrature) and anything else without a cheap closed form use
the fallback. Each analytic `d4K` is checked against the fallback in the tests, so a sign
slip shows up at once.

With `d4K0` known, the Butler-Wood correction has a known limit at `t = 0`,
`sqrt(K''(0)) (rho_4 - rho_3^2) / 24` (derived with sympy in the expected-shortfall work).
Replace the cubic through `t = +-h, +-2h` by the quadratic through `(-h, c(-h))`,
`(0, limit)`, `(h, c(h))`, as the cdf does. Keep the cubic for a CGF whose `d4K0` is NaN.

## Part 2: `order=2`

Notation as in `cdf`: `w`, `u` at the saddle point `t`, and
`rho_3 = K'''(t) / K''(t)^{3/2}`, `rho_4 = K''''(t) / K''(t)^2`, all evaluated at `t`, not 0.
Write `kappa = rho_4 / 8 - 5 rho_3^2 / 24`.

### Density

Daniels (1954), Butler (2007) (2.32):
`f_2(x) = f_1(x) (1 + kappa)`.

The TODO entry says the univariate density needs no second-order term, because
normalization removes the `1 / n` factor. That holds only where `kappa` is constant in `t`.
It is for the gamma (`kappa = -1 / (12 a)` everywhere), which is why our tests never showed a
gain. It is not for a credit portfolio loss or a noncentral chi-square, and there the tail
shape changes. That is Huang et al.'s point. I'll correct the TODO entry.

- `pdf(..., order=1)`; `order=2` multiplies by `1 + kappa`.
- Normalization: a separate cache, `_pdf_normalization_order2_cache`, as the constructor's
  `pdf_normalization` belongs to order 1. The `_cache` suffix keeps `clear_cache` working.
- Lattice (`delta` given): allowed, the factor is the same (Daniels 1987).

### Cdf

Daniels (1987), Broda and Paolella (2011) (32.15):

```
F_2(x) = F_1(x) - phi(w) [ kappa / u - 1 / u^3 - rho_3 / (2 u^2) + 1 / w^3 ]
```

- `cdf(..., backend="LR", order=1)`; `order=2` adds the bracket. `backend="BN"` with
  `order=2` raises `ValueError`. Lattice (`delta`) with `order=2` raises
  `NotImplementedError`: Daniels' lattice versions are a follow-up.
- Near `t = 0` the bracket cancels like `1 / t^3`, and its limit needs `K^(5)(0)`. So
  interpolate it with `_interpolate_near_zero_cubic`, at the `_pe_singular_width`. Check
  that the window is wide enough: plot the raw bracket against `t` for the gamma and the
  noncentral chi-square before fixing it.
- Before coding, confirm the bracket against the source, then numerically: for the normal it
  must vanish (`u = w`, `rho_3 = rho_4 = 0`).

### Partial expectation

Transcribe Broda and Paolella (2009c) / Kwok and Zheng (2018) (5.22b) from the source, not
from a summary: the expected-shortfall work found three misstated versions of (32.19) in
circulation. Then:

- `partial_expectation(..., backend="Martin", order=1)`; `order=2` gives the second-order
  formula. `backend="BW"` with `order=2` raises `ValueError` (BW is its own correction).
- Same near-zero treatment as the cdf bracket.
- `expected_shortfall(..., order=1)` passes `order` on.

## Tests

CI installs only numdifftools, so every test below must pass on the fallback path too.

Part 1:

- each analytic `d4K` matches the numerical fallback on a grid inside the domain;
- `d4K0` equals the fourth cumulant from `scipy.stats` (excess kurtosis times variance
  squared) for norm, gamma, poisson, binomial, noncentral chi2;
- `loc`/`scale`: `d4K` of `scale * Z + loc` is `scale^4 d4K_Z(scale t)`;
- sums: `d4K` of `gamma(a) + gamma(b)` equals that of `gamma(a + b)`;
- `univariate_sample_mean` forwards `d4K`;
- pandas round-trip through `type_wrapper`;
- Butler-Wood: the existing tests still pass, and the error near the mean does not grow.

Part 2:

- normal: `order=2` equals `order=1` for pdf, cdf and partial expectation (all exact);
- gamma: the normalized order-2 pdf equals the normalized order-1 pdf (`kappa` constant);
- noncentral chi-square against `scipy.stats.ncx2`: the unnormalized order-2 pdf and the
  order-2 tail probabilities beat order 1, at a set of tail points;
- order of the error: for the mean of `n` exponentials (exact: gamma), the relative cdf error
  at a fixed standardized point falls like `n^{-3/2}` at order 1 and `n^{-5/2}` at order 2
  (fit the log-log slope over a few `n`);
- partial expectation against the exact gamma result `a * scale * F_{a+1}(x)`;
- continuity across the `t = 0` window for each new near-zero interpolation;
- `ValueError` / `NotImplementedError` for the refused combinations.

## Docs and housekeeping

- Docstrings in the existing LaTeX style, with References (Daniels 1954, 1987; Broda and
  Paolella 2009c, 2011; Kwok and Zheng 2018; Huang et al. 2007).
- Update the `spapprox` skill (`SKILL.md`, `references/cgf-api.md`, `references/spa-api.md`):
  the CGF now has `d4K`, and the "Things that will bite you" notes about `d4K`.
- `docs/TODO.md`: tick the second-order partial expectation and the second-order LR cdf;
  correct the "density does not need a second-order term" note.
- Bump the version in `pyproject.toml` and `CITATION.cff` in each PR.
- Example: add an `order=2` curve to `examples/example_credit_portfolio_es.py`, whose exact
  benchmark shows the tail gain.

## Risks

- The cdf bracket cancels to a higher order than anything interpolated so far. If the
  window has to be wide, the interpolation error may eat the gain near the mean. The
  order-of-error test will show it.
- A finite difference of `d3K` is accurate to about `1e-8` relative; the order-2 terms are
  small corrections, so that is enough. Differentiating `K` four times numerically (no
  analytic `d3K`) is far noisier; such CGFs may see order 2 do worse than order 1. Document
  it, and warn in the docstring.

## Follow-ups (to `docs/TODO.md`)

- `d4K` on `MultivariateCumulantGeneratingFunction` (rank-4 tensor, loc/scale through
  `einsum`); move `_d4K_central` there, and let `ldot`/`__getitem__` forward it.
- VaR contributions `E[X_i | X = x]` (Martin, Thompson and Browne 2001; Huang et al. 2007),
  first and second order. This is the use that needs the order-2 density most.
- Daniels' second-order lattice cdf (continuity-corrected).
- Second-order conditional density (the existing TODO entry), which can then use `d4K`.

## Outcome

- `d4K`: every analytic version agrees with the difference of `d3K` to `1e-6` relative, and
  `d4K0` with scipy's fourth cumulant. The difference of `d3K` caps its step at 1/200 of the
  distance to a domain bound; without that cap it lost three digits near the bound.
- Butler-Wood: the quartic through the exact limit is about 7x more accurate than the cubic
  near `t = 0` for the gamma (5.8e-10 against 4.2e-9).
- Cdf: (32.15) is as given above. For the mean of `n` exponentials the log-log slope of the
  relative tail error is -1.5 at order 1 and -2.5 at order 2. Order 2 is not better
  everywhere: at the mean of gamma(3) (1.1e-4 against 3e-5) and far in the left tail of a
  noncentral chi-square it is worse. The docstring says so.
- Density: for a noncentral chi-square the normalized order 2 density is ten times more
  accurate (max error 0.4% against 4%). For the gamma it equals order 1 after normalizing.
- Partial expectation: we could not see (5.22b), so the formula is derived, not transcribed.
  `G = mu F + int (y - mu) f(y) dy`, and the integral is an inversion integral with amplitude
  `g(s) = (K'(s) - mu) / s`, which has no pole, so the second-order Laplace expansion applies:
  `-f_hat (g (1 + kappa) + g' K''' / (2 K''^2) - g'' / (2 K''))`. Checks: exact for the
  normal; at `t = 0` it equals the Butler-Wood value (an independent check of both); for the
  gamma the upper tail error drops from 2.6% (Martin) and 0.75% (BW) to 0.05% far in the tail.
  Comparing it with (5.22b) is left in `docs/TODO.md`.
- `ppf(order=2)` was added after all: `expected_shortfall(order=2)` needs the VaR of the
  same order.
- The credit example is unchanged: there order 2 agrees with Butler-Wood to 0.02% at all three
  levels, as the lattice dominates the error.
