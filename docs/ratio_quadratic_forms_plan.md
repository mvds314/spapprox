# Plan: ratios of quadratic forms in normal variables

Status: done (`multivariate_quadratic_form`, `RatioSaddlePointApprox.from_quadratic_forms`,
tests in `tests/test_quadratic_form.py`, `examples/example_ratio_quadratic_forms.py`). Step 2
of `docs/ratio_plan.md`.

Findings while implementing:

- The `KL` NaNs are not a bug: Kolassa and Li (and Wang) evaluate the cgf of `(W, Y)` at the
  projections `(s^, 0)` and `(0, t^ + r s^)` of the saddle point, and for quadratic forms these
  lie outside the bounded domain for many `r`. Documented in `RatioSaddlePointApprox.cdf` and
  the README; `"Kolassa"` stays the default.
- No domain declaration was needed: NaN outside, as planned.
- Durbin-Watson (`n = 20`): the cdf equals the one-form reduction to 1e-14 and Imhof within
  2e-3; the density is within 2.1% of the derivative of Imhof's exact cdf.

Goal: the joint cgf of several quadratic forms in the same normal vector,

```
Q_k = x^T A_k x + b_k^T x + c_k,    k = 1, ..., d,    x ~ N(mu, Sigma),
```

so that `RatioSaddlePointApprox` (PR #62) gives the distribution of `Q_1 / Q_2`, with a
denominator of either sign. A ratio with a positive denominator already reduces to one
quadratic form (`example_quadratic_form.py`), but only for the cdf; this adds the ratio
density and the indefinite case.

## Sources

- Broda and Kan (2016): the ratio approximations (skill `broda-kan-ratios`).
- Butler (2007), section 12.1.6, and Broda and Paolella (2011), section 32.5 (skill
  `broda-paolella-review`): ratios of quadratic forms with a positive denominator, the ratio
  density (eq. 32.55, Lieberman 1994).
- Daniels (1956): serial correlation coefficients, a ratio with a positive denominator.
- Nelson and Startz (1990): the instrumental variables estimator with a weak instrument, a
  ratio whose denominator is often negative.

## The cgf

As in `quadratic_form`, write `x = mu + L w`, `w ~ N(0, I)`, `L L^T = Sigma`, and
`A~_k = L^T A_k L` (symmetrized), `a_k = L^T (2 A_k mu + b_k)`,
`gamma_k = mu^T A_k mu + b_k^T mu + c_k`. For `tau in R^d` let `M = sum_k tau_k A~_k` and
`v = sum_k tau_k a_k`. Then `tau^T Q = w^T M w + v^T w + tau^T gamma` and

```
K(tau) = tau^T gamma - 1/2 log det(I - 2M) + 1/2 v^T (I - 2M)^{-1} v,    I - 2M > 0.
```

The `A~_k` do not commute in general, so there is no joint eigendecomposition. With
`G = (I - 2M)^{-1}`, `B_k = G A~_k`, `u = G v`, `z_k = a_k + 2 A~_k u` and `y_k = G z_k`
(`dG/dtau_k = 2 G A~_k G`, `du/dtau_k = y_k`):

```
K_i   = gamma_i + tr(B_i) + a_i^T u + u^T A~_i u
K_ij  = 2 tr(B_i B_j) + z_i^T y_j
K_ijk = 4 [tr(B_i B_j B_k) + tr(B_i B_k B_j)]
        + 2 [y_j^T A~_i y_k + y_i^T A~_k y_j + y_i^T A~_j y_k]
```

The cumulants are the same at `tau = 0` (`G = I`, `u = 0`, `z_k = a_k`):
`kappa_i = gamma_i + tr A~_i`, `kappa_ij = 2 tr(A~_i A~_j) + a_i^T a_j`, and so on.

**Checked in a scratchpad prototype** (random `4 x 4` forms with means, a correlated
covariance and linear terms): `dK` and `d2K` agree with numdifftools, `d3K` with the
numerical Jacobian of `d2K` to 3e-10, and the means, covariances and a third cumulant with
2e6 Monte Carlo draws.

**Domain.** `{tau : I - 2 sum_k tau_k A~_k > 0}` is convex but not polyhedral. The prototype
declares no domain and returns NaN where the Cholesky factorization fails, as
`jensen_multivariate_gamma` does beyond its outer bound; `dK_inv` and the ratio class coped.
Optionally declare a polyhedral outer bound: for any unit vector `e`,
`sum_k tau_k e^T A~_k e < 1/2` holds on the domain, so the eigenvectors of the `A~_k` give
valid linear inequalities.

## API

```python
spa.multivariate_quadratic_form(A, mu=None, cov=None, b=None, c=None)
spa.RatioSaddlePointApprox.from_quadratic_forms(A, B, mu=None, cov=None, b=None, c=None)
```

- `multivariate_quadratic_form`: `A` of shape `(d, n, n)`, `b` of shape `(d, n)`, `c` of
  length `d`. Returns a `d`-dimensional `MultivariateCumulantGeneratingFunction` with
  analytic `K`, `dK`, `d2K`, `d3K` and cumulants. Pass `gamma` as `loc`, as
  `quadratic_form` does. Validation as in `quadratic_form` (shapes, symmetric positive
  semidefinite `cov`; reject an identically zero form). `d = 1` must equal
  `quadratic_form`.
- `from_quadratic_forms`: the ratio `Q_1 / Q_2` with `Q_1 = x^T A x + b_1^T x + c_1` and
  `Q_2 = x^T B x + b_2^T x + c_2`. It also sets `definite_pair` when the denominator has one
  sign: `Q_2 >= 0` almost surely if and only if `B~ >= 0`, `a_2` lies in the range of `B~`
  and `gamma_2 - a_2^T B~^+ a_2 / 4 >= 0`, giving `(np.inf, 1)`; mirrored for `Q_2 <= 0`.
  That covers Durbin-Watson and serial correlation without the user knowing about definite
  pairs.
- Vectorized over points: stacked `(..., n, n)` matrices, `np.linalg.cholesky` and
  `cho_solve`-style solves rather than `inv`. Cost `O(n^3)` per point.

**Independent observations.** When the forms are sums over independent observations, as in
regression with i.i.d. data, build the form for one observation and use
`multivariate_sample_mean(cgf, n)`: a ratio of sums is a ratio of means. In the IV
prototype below this gives the same numbers with `3 x 3` instead of `30 x 30` matrices.
Document this; no special code.

## Checked already: weak instrument

`beta^ = sum z_i y_i / sum z_i x_i`, with `x_i = pi z_i + v_i`, `y_i = beta x_i + u_i`,
`corr(u, v) = 0.8`, `pi = 0.3`, `beta = 1`, `n = 10`. Both sums are indefinite quadratic forms
in the normal vector `(z, x, y)`; `P(sum z_i x_i < 0) = 18%`. Against 2e6 simulations:

| r    | cdf (Kolassa) | cdf (KL) | simulated | pdf    | simulated |
| ---- | ------------- | -------- | --------- | ------ | --------- |
| -2   | 0.0687        | NaN      | 0.0610    | 0.0180 | 0.0173    |
| 0.5  | 0.2116        | NaN      | 0.2045    | 0.1775 | 0.1757    |
| 0.9  | 0.3078        | 0.2985   | 0.3011    | 0.3345 | 0.3283    |
| 1.5  | 0.6076        | 0.6016   | 0.6015    | 0.6132 | 0.6020    |
| 4    | 0.9295        | NaN      | 0.9277    | 0.0249 | 0.0243    |

Densities within 2%, the Kolassa cdf 0.002 to 0.008 high; `backend="KL"` is closer
(within 0.003) but returns NaN at half of the points, and Wang is off by up to 0.06. 0.4 s
for 8 points with `30 x 30` matrices.

## Tests (`tests/test_quadratic_form.py`, new section)

1. `multivariate_quadratic_form` derivatives against numdifftools; cumulants against the
   trace formulas and Monte Carlo; `d = 1` equals `quadratic_form`; marginals `cgf[k]` equal
   `quadratic_form(A_k, ...)`; `cgf.ldot([1, -r])` equals `quadratic_form(A - rB, ...)`.
2. All `A_k = 0`: a normal vector, equal to `multivariate_norm`; then the ratio is exact
   (Fieller), as tested in `tests/test_ratio.py`.
3. NaN outside the domain, finite inside; a singular `cov` and singular `A_k`.
4. Durbin-Watson through `from_quadratic_forms`: `definite_pair` is set, and the cdf equals
   the existing reduction `quadratic_form(M (A - d I) M)` (to 1e-10) and Imhof
   (`tests/quadratic_form_data.py`) within the usual tolerance; the density against
   simulation.
5. Weak instrument: cdf and pdf against simulation (fixed seed, tolerances from the table
   above), and the per-observation form with `multivariate_sample_mean` equals the full one.
6. `from_quadratic_forms` sign detection: positive definite, positive semidefinite with a
   linear term in the range, a linear term outside the range (not definite), negative.

## Example

`examples/example_ratio_quadratic_forms.py`: (a) the Durbin-Watson density and cdf for a
small regression, against simulation; (b) the weak-instrument IV estimator: the saddle point
density against simulation and the normal approximation, which misses the heavy tails and
the mass below 0.

## Steps

1. `cgfs.py`: `multivariate_quadratic_form`, sharing the rotation code with `quadratic_form`
   (factor out a helper).
2. `spa.py`: `RatioSaddlePointApprox.from_quadratic_forms`.
3. Tests, example, docs (`cgfs.py` and `spa.py` module docstrings, README features and
   cgf table and examples, `__init__.py`, the `spapprox` skill, `docs/TODO.md`), version
   bump in `pyproject.toml` and `CITATION.cff`.

## Open questions

- Why does `backend="KL"` return NaN for the ratio's `(W, Y)` cgf at some `r`? It is the more
  accurate backend here. Find out in this PR if cheap (likely a sign quadrant of the saddle
  point or a domain check); otherwise a `docs/TODO.md` item.
- The polyhedral outer domain bound: add it only if a solver needs it.
- Large `n` (hundreds): `O(n^3)` per point is fine for a cdf at a few points, slow for a
  fitted grid. A low-rank or banded structure (Durbin-Watson's tridiagonal `A`) could be
  exploited later.
