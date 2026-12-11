# Plan: distributions of ratios

Status: step 1 done (`RatioSaddlePointApprox`, `tests/test_ratio.py`,
`examples/example_ratio.py`); step 2 (`bivariate_quadratic_form`) planned in
`docs/ratio_quadratic_forms_plan.md`, as `multivariate_quadratic_form`.

Findings while implementing:

- The sleep data bootstrap distribution has atoms (`P(R = 0) = 0.3%`), so "exact" depends on
  `<` versus `<=`. Enumerated in integer arithmetic, the approximation lies between
  `P(R < r)` and `P(R <= r)` at every `r` of Table 2. The paper's exact column falls in the same
  gaps.
- With Lugannani-Rice univariate terms the estrogen interval is `(0.1348, 0.3622)`, equal to
  Monte Carlo with the printed inputs to four digits; Cox's is `(-3.338, 15.659)` against the
  paper's exact `(-3.310, 15.680)` (the paper's own approximation gave `(-2.240, 15.370)`).
- `UnivariateCumulantGeneratingFunction.dK_inv` raises a bare `Exception` after about 0.4 s
  when 0 lies outside the support; the class uses its own bracketing root finder for the
  monotone 1-d equations instead.

Goal: the density, cdf and quantiles of a ratio `R = X / Y` from the joint cgf of `(X, Y)`,
also when the denominator takes both signs (the Fieller-Creasy setting), following Broda and
Kan (2016). Then ratios of quadratic forms in normal variables on top of it, the follow-up of
`docs/quadratic_forms_plan.md`.

## Sources

- Broda and Kan (2016), On distributions of ratios, Biometrika 103, 205-218. Skill
  `broda-kan-ratios` in the literature repo; it holds a checked Python reference
  implementation (`references/implementation/examples.md`). Equation numbers below are the
  paper's.
- Daniels (1954): the positive-denominator density, the prefactor of (17).
- Kolassa (2003): the bivariate tail probability, already `backend="Kolassa"` here.
- Butler (2007), section 12.1.6, and Broda and Paolella (2011), section 32.5: ratios of
  quadratic forms.

## The method in short

With `W = X - rY`, Lemma 2 of the paper is an identity of events:

```
F_R(r) = P(W < 0) + P(Y < 0) - 2 P(W < 0, Y < 0)                        (7)
```

`(W, Y)` is the linear map `[[1, -r], [0, 1]]` of `(X, Y)`, so `mcgf.ldot(...)` gives its cgf,
and all three probabilities are cdfs we already compute. Theorem 5 of the paper is exactly
this, with Robinson's univariate tail and Kolassa's bivariate one. Three saddle points:

| name                 | equation                     | depends on r |
| -------------------- | ---------------------------- | ------------ |
| outer `(s^, t^)`     | `K'(s^, t^) = 0`             | no           |
| inner `s~0`          | `c_r^T K'(s, -rs) = 0`       | yes (1-d)    |
| denominator `t0`     | `K_2(0, t) = 0`              | no           |

The saddle point of `(W, Y)` at `(0, 0)` is `(s^, t^ + r s^)`: pass it as `t=` to the bivariate
cdf and nothing is solved per `r` in two dimensions.

The density is not the derivative of the three-term cdf; it has its own formula, Theorem 3:

```
f(r) = sqrt(n) phi(w0 sqrt(n)) g0 [1 - 2 {Phi(w^ sqrt(n)) + phi(w^ sqrt(n)) / (w^ sqrt(n))}]   (17)
g0 = K_2(s~0, -r s~0) / sqrt(c_r^T K''(s~0, -r s~0) c_r),  w0 = sgn(s~0) sqrt(-2 K(s~0, -r s~0))
w^ = sgn(t^ + r s^) sqrt(-2 {K(s^, t^) - K(s~0, -r s~0)})
```

with the removable singularity (18) at `r0 = -t^ / s^` and the zero-mean limit (19). The
prefactor is Daniels' density; the bracket corrects for `P(Y < 0) > 0`.

**Definite pairs.** If some `X - beta Y` has one sign almost surely (always so when `Y > 0`),
`K` has no minimum and the outer saddle point does not exist. Then Lemma 1 needs only the
univariate terms:

```
F_R(r) = 2 delta H(r - beta) + (1 - 2 delta) {P(Y < 0) + sgn(r - beta) P(W < 0)},
delta = P(X - beta Y < 0) in {0, 1}
```

and the density is the absolute value of Daniels'. Bootstrap data are a definite pair whenever
the origin lies outside the convex hull of the points `(x_i, y_i)`, as in the paper's own
example.

## Checked already (scratchpad prototype on today's `main`)

- `ratio_cdf` assembled from `ldot`, `UnivariateSaddlePointApprox.cdf` and
  `BivariateSaddlePointApprox.cdf(backend="Kolassa")`: exact for a Gaussian pair (equal to the
  exact value to 2e-10, the accuracy of the bivariate normal cdf), and within 1e-3 of the
  reference and of 4e6 bootstrap resamples on a skewed, non-definite bootstrap pair (`n = 12`, `P(Ybar < 0) = 1.6%`). About 0.02 s per `r`;
  `backend="KL"` agrees to 1e-4.
- Table 2 of the paper (Cushny-Peebles, a definite pair) through Lemma 1 with **Lugannani-Rice**
  tails: 0.28, 0.73, 2.22, 7.78, 26.93, 68.43, 98.23 against exact 0.28, 0.73, 2.22, 7.87,
  26.89, 68.40, 98.24 (percent). As good as the paper's Robinson tails (7.82, 27.00, 68.36), so
  we do not need a Robinson backend.

## API

```python
spa.RatioSaddlePointApprox(cgf, definite_pair=None)
approx.pdf(r)
approx.cdf(r, backend="Kolassa")       # bivariate backend: "Kolassa" or "KL"; univariate LR
approx.ppf(q)
```

- `cgf`: a bivariate `MultivariateCumulantGeneratingFunction` of `(X, Y)`; for a ratio of means
  pass `multivariate_sample_mean(cgf, n)`, so no `sample_size` argument (the `n` of the paper
  is absorbed in the cgf, as elsewhere in the package).
- `definite_pair=(beta, delta)`: switches to Lemma 1. Not given and the outer saddle point
  does not exist: raise with a message that names the definite pair, how to find `beta` and
  the `Y > 0` case (`beta = inf`, `delta = 0`, i.e. Daniels). Open question below on detecting
  it automatically.
- A separate class, not a `SaddlePointApprox` subclass: there is no cgf of `R`, as with
  `EstimatingEquationSaddlePointApprox`. Follow that class for `type_wrapper`, `fillna` and
  the `_cache` naming.
- Outside the support of `R` (no inner saddle point): `pdf = 0`, `cdf` in `{0, 1}`. The
  bootstrap support is bounded; the inner solve must fail fast there, not after the 0.35 s
  per point that multivariate `dK_inv` needs outside the convex hull. The 1-d inner equation
  is monotone in `s`, so bracketing on its sign is enough and cheap.
- `ppf`: root finding on `cdf`, bracket inside the support, outer saddle point cached.

Relation to the estimating equation class: `R` is the root of `S(r) = X - rY`, which is
decreasing in `r` only if `Y > 0`. So `EstimatingEquationSaddlePointApprox` already handles the
positive-denominator case (it is Lemma 1 with `delta = 0`, `beta = inf`), and the new class
must agree with it there. That is a test, and a note in both docstrings.

## Steps

1. `spa.py`: `RatioSaddlePointApprox`, cdf by (7) and Lemma 1, density (17)-(19), `ppf`.
   Outer saddle point via the existing multivariate `dK_inv(0)` (it already rejects `lm`'s
   nonzero least-squares minimum, which is the definite-pair symptom); inner and `t0` by
   bracketing the monotone 1-d equations.
2. `cgfs.py`: `bivariate_quadratic_form(A, B, mu, cov, b1, b2, c1, c2)`, the joint cgf of two
   quadratic forms in the same normal vector,
   `K(s, t) = (s, t).c - 1/2 log det(I - 2M) + 1/2 beta^T (I - 2M)^{-1} beta` with
   `M = s A~ + t B~`, `beta = s b~1 + t b~2` after the rotation of `quadratic_form`. `A~` and
   `B~` do not commute, so no joint eigendecomposition: derivatives by traces of
   `(I - 2M)^{-1}` products, vectorized over points with `np.linalg.solve` on stacked
   matrices. The domain `I - 2M > 0` is convex but not linear: declare an outer linear bound
   and return NaN beyond, as `jensen_multivariate_gamma` does. Cumulants at zero are traces.
3. Docs and the example (below), `__init__.py` exports, README (drop "not implemented yet"),
   the `spapprox` skill (`SKILL.md`, `references/spa-api.md`, `references/cgf-api.md`),
   `docs/TODO.md`, version bump in `pyproject.toml` and `CITATION.cff`.

Step 2 can be a second PR; step 1 stands alone.

## Tests (`tests/test_ratio.py`)

1. Gaussian pair: `pdf` against `int |y| f(ry, y) dy` and `cdf` against `scipy` (bivariate
   normal cdf of `(W, Y)`, exact via (7)), both to 1e-8; both are exact for Gaussians. Include
   `r0 = -t^ / s^` (the removable singularity) and points close to it.
2. Zero means: `pdf` equals (19), the ratio of correlated normals.
3. Table 2 of the paper, through `definite_pair=(1, 1)`, against the exact column at 1e-3
   absolute; the percentile interval `(-0.1812, 0.5866)` to 1e-3.
4. Skewed non-definite bootstrap pair: `cdf` against exact enumeration of the bootstrap
   distribution (small `n`, e.g. 6, `(2n-1)! / (n! (n-1)!)` multisets with multinomial weights)
   to a few 1e-3.
5. Positive denominator: equal to `EstimatingEquationSaddlePointApprox` with
   `S(r) = X - rY`, and `pdf` equal to Daniels.
6. Bebu et al. (2009) generalized confidence intervals (shared chi2, closed-form cgf
   `-nu/2 log(1 - (b^2 s^2 + d^2 t^2 + 2(as + ct))/nu)`, a custom
   `MultivariateCumulantGeneratingFunction`): the outer saddle point equals the closed form
   `(-a/b^2, -c/d^2)`, and the estrogen interval equals `(0.1350, 0.3610)` (our reference; the
   paper's `(0.133, 0.363)` comes from rounded inputs, Monte Carlo with the printed inputs gives
   `(0.1348, 0.3622)`). Cox's example needs `nu = 12`, not 5.
7. Errors: missing `definite_pair` for a definite pair raises with the explanatory message;
   `r` outside the support gives 0 / {0, 1}, fast.
8. Step 2: `bivariate_quadratic_form` derivatives against numdifftools, marginals equal to
   `quadratic_form`, `ldot([1, -r])` equal to `quadratic_form(A - rB, ...)`; ratio cdf against
   Imhof on `A - rB` when `B` is positive definite.

Optional cross-check, not a dependency: Broda and Kan's own package `saddlepoint-expansions`
(PyPI, see README "Related software") has a ratio density; compare once in the scratchpad.

## Example

`examples/example_ratio.py`: (a) Table 2, exact vs saddle point vs ratio of normals; (b) the
Bebu estrogen and Cox intervals; (c) the Gaussian pair, density with and without the
correction factor, to show how far Daniels' density is off when `P(Y < 0)` is not small
(near `r0` it is 0.0008 where the truth is 0.126). Step 2 adds Durbin-Watson as a ratio
`Q1 / Q2` and a ratio with an indefinite denominator.

## Open questions

- Detect a definite pair and its `beta` automatically? When `K` has no minimum, Newton
  iterates run off along the direction `(1, -beta)`; `beta` could be read from it. For an
  empirical cgf, a linear program on the data finds it exactly. Start explicit, add detection
  for `multivariate_empirical` later if it is useful.
- Lattice bootstrap (`delta=`) for the ratio: (7) holds for continuity points only; leave out.
- Higher-order density terms (Supplementary Material of the paper): not now.
- A `ratio` cgf-algebra entry point (`cgf1 / cgf2`)? No: a ratio has no cgf, and the joint
  cgf of numerator and denominator is required anyway.
