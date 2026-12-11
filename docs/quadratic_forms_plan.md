# Plan: quadratic forms in normal variables

Status: in progress. API: `weighted_chi2` for the canonical form, `quadratic_form` built on it.

Goal: saddle point approximations for the distribution of a quadratic form in normal variables,

```
Q = x^T A x + b^T x + c,    x ~ N(mu, Sigma),
```

through two new factories in `spapprox/cgfs.py`: `noncentral_chi2` and `quadratic_form`. The
linear term `b^T x + c` is included from the start because delta-gamma VaR (Kwok; Broda and
Paolella 2011, section 32.6) needs it. Ratios of quadratic forms are a follow-up (see the end).

## Sources

- Kuonen (2001), EPFL thesis, chapter 3 (= Kuonen 1999, Biometrika 86, 929-935): the cgf,
  Lugannani-Rice / Barndorff-Nielsen cdf, and a comparison on 18 quadratic forms (Tables
  3.2-3.4) against Davies' exact method. Section 3.5: p-values in nonparametric regression.
- Butler (2007), section 12.1.6: ratios via `P(R <= r) = P(e^T (A - r B) e <= 0)`, and a closed
  form for all derivatives of the cgf, eq. (12.23).
- Broda and Paolella (2011), review, section 32.5 (skill `broda-paolella-review`,
  `references/extensions/knowledge.md`, sections 6-7): same cgf with derivatives up to order 4,
  ratio density.
- Imhof (1961): exact cdf by one real integral. Not in the literature folder; the formula is
  standard and is checked below against Kuonen's exact column.

## The cgf

Write `x = mu + L w`, `w ~ N(0, I)`, `L L^T = Sigma` (from the eigendecomposition of `Sigma`,
so a singular `Sigma` works). Then

```
Q = w^T (L^T A L) w + (L^T (2 A mu + b))^T w + (mu^T A mu + b^T mu + c).
```

With `L^T A L = P diag(lam) P^T` (take `A` symmetric, replace it by `(A + A^T) / 2`) and
`beta = P^T L^T (2 A mu + b)`, `gamma = mu^T A mu + b^T mu + c`:

```
Q = gamma + sum_i (lam_i w_i^2 + beta_i w_i),           w_i iid N(0, 1)
K(t) = gamma t + sum_i [ -log(1 - 2 t lam_i) / 2 + t^2 beta_i^2 / (2 (1 - 2 t lam_i)) ]
```

finite for `1 / (2 min lam) < t < 1 / (2 max lam)` (a bound is absent when no `lam_i` has that
sign). A component with `lam_i = 0` contributes the normal term `t^2 beta_i^2 / 2`, so a
singular `A` needs no special case. Without the linear term, `beta_i = 2 lam_i nu_i` with
`nu = P^T L^{-1} mu`, and this is Butler's (12.20): `sum lam_i chi2(1, nu_i^2)`.

`dK`, `d2K`, `d3K` are closed form, write `th_i = 1 / (1 - 2 t lam_i)`:

```
K'(t)  = gamma + sum [ lam_i th_i + beta_i^2 t th_i^2 (1 - t lam_i) ]
```

and so on; derive the rest symbolically (sympy, once, not a dependency) and check against
numdifftools in the tests. All sums are vectorized over `t` with one `(n_t, n)` array, so
`n = 200` (Kuonen's typical size) costs nothing. No analytic `dK_inv`; the root finder uses the
domain bounds.

The cumulants are closed form too and go in as `dK0`, `d2K0`, `d3K0`:
`kappa_s = 2^(s-1) (s-1)! sum lam_i^s + 2^(s-3) s! sum lam_i^(s-2) beta_i^2` for `s >= 2`,
`kappa_1 = gamma + sum lam_i`.

**Erratum.** Kuonen's noncentral terms disagree with his own characteristic function (3.2.3).
His (3.2.4) has `sigma_i^2 lam_i / (1 - 2 zeta lam_i)` without the factor `zeta` (so
`K(0) != 0`), and his `K'` (page 24) is the derivative of that wrong term:
`2 sigma_i^2 lam_i^2 / (1 - 2 zeta lam_i)^2` instead of `sigma_i^2 lam_i / (1 - 2 zeta lam_i)^2`.
His `K''` matches neither. Butler (12.23) and the review are right. This explains why his
saddle point column for the only noncentral form, Q8, is off (24.96% error at `q = 4`; the
correct cgf gives -0.34% with Barndorff-Nielsen, -1.86% with Lugannani-Rice).

## API

```python
spa.noncentral_chi2(df=1, nc=0)     # as scipy.stats.ncx2(df, nc); nc=0 gives chi2(df)
spa.quadratic_form(A, mu=None, cov=None, b=None, c=0)
spa.quadratic_form(weights=lam, df=h, nc=delta)   # canonical form, sum lam_i chi2(h_i, delta_i)
```

- `noncentral_chi2`: `K(t) = -df/2 log(1 - 2t) + nc t / (1 - 2t)`, `t < 1/2`, with analytic
  `dK_inv` (a quadratic in `1 / (1 - 2t)`). Reference: `scipy.stats.ncx2`.
- `quadratic_form`: either the matrix form or the canonical weights form that Kuonen's Tables
  use (triplets `lam_i, h_i, delta_i`). Not both; validate shapes, symmetry, positive
  semidefinite `cov`, and reject a degenerate `Q` (all `lam_i` and `beta_i` zero).
  Open question: one factory with two signatures, or a separate `weighted_chi2(weights, df,
  nc)`. I lean to the separate function, with `quadratic_form` building on it.
- Use the `loc`/`scale` convention only where it is free: `gamma` is a location shift, so pass
  it as `loc` rather than baking it into `K`.

## Tests (`tests/test_quadratic_form.py`)

Reference: Imhof's integral, coded in the test module as a helper. Checked in the scratchpad
already: it reproduces Kuonen's exact column (Davies, accuracy `1e-4`) to 5 decimals on Q1,
Q2, Q5, Q7, Q8.

1. `noncentral_chi2`: cumulants and `cdf`/`pdf` against `scipy.stats.ncx2`; `nc = 0` equals
   `chi2`.
2. `quadratic_form`: `K`, `dK`, `d2K`, `d3K` against numerical derivatives; cumulants against
   `tr((A Sigma)^s)` formulas and against Monte Carlo for one case with a linear term; matrix
   form equals canonical form after the rotation; singular `A` and singular `cov`.
3. Accuracy: Kuonen's 18 forms (Tables 3.2-3.4, including the banded `F_n`, `S_n`, `D_n`), both
   cdf backends against Imhof, relative error under a few percent away from the extreme tail.
   Positive, negative and indefinite forms.
4. Reproduce Kuonen's column (iii) with `backend="BN"` for the central forms. It matches to
   rounding in most rows (e.g. Q1 at `q = 0.7`: -1.3566% vs -1.3575%), but not all (Q1 at
   `q = 1.4`, Q5 at `q = 50, 100`); test only the rows that match, and note the others.
5. Domain: `cdf` close to both bounds of `t`, and for a negative definite form.

Keep the 18-form sweep fast; mark it `slow` if it is not.

## Example

`examples/example_quadratic_form.py`: Kuonen's Table 3.2-3.4 side by side (Imhof, LR, BN,
Pearson's three-moment approximation for contrast), and a Durbin-Watson p-value via
`P(D <= d) = P(Q(A - d I) <= 0)` on the residuals of a small regression.

## Docs

`cgfs.py` module docstring, README feature list, `__init__.py` exports, the `spapprox` skill
(public API list in `SKILL.md`, `references/cgf-api.md`), `docs/TODO.md`, version bump in
`pyproject.toml` and `CITATION.cff`.

## Out of scope, follow-ups for `docs/TODO.md`

- Ratios `R = Q1 / Q2` with positive denominator: cdf via the reduction above, the density via
  Broda and Paolella (2011) eq. (32.55) / Lieberman (1994). Needs a new eigendecomposition per
  `r`. Applications: Durbin-Watson as a distribution, serial correlation (Daniels 1956),
  Kuonen section 3.5.
- Ratios with a denominator of either sign: Broda and Kan (2016).
- Imhof's exact method as a public function (now only a test helper).
- Dirichlet bootstrap, Butler section 3.4.2: `sum (w_i - d) G_i`, `G_i ~ Gamma(alpha_i)`; works
  with today's `gamma` factory and `+`, so an example rather than a feature.
