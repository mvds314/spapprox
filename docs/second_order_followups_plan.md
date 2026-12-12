# Second-order follow-ups

Status: done (see Outcome). Picks up the five open items of `docs/d4K_plan.md` and `docs/mvar_d4K_plan.md`
listed in `docs/TODO.md`.

Source found during planning: Kim and Kim (2015), "Saddlepoint methods for conditional
expectations with applications to risk management", arXiv:1510.01858. It gives, with
derivations:

- (6): the second-order partial expectation `E[Y 1{Y >= a}]` that Martin (2006) and Broda and
  Paolella (2010) state;
- (11), Theorem 3.3: `E[X | Y = a]` to `O(n^-2)`, the VaR contribution;
- (17), Theorem 3.7: `E[X | Y >= a]`, the ES contribution;
- (5): the multivariate second-order density, `1 + rho4/8 - rho13/8 - rho23/12`.

Four PRs, stacked in this order, each in its own worktree and each bumping the version
(26.12.10 to 26.12.13; rebump if they merge out of order).

## PR 1: partial expectation check, univariate step (26.12.10)

### Item 1, second-order partial expectation

Already checked while planning. Our `partial_expectation(order=2, tail="upper")` equals
Kim and Kim (6), with `n = 1`,

```
mu Phi_bar(w) + phi(w) [ x/z - mu/w + mu/w^3 - x/z^3 - x rho3/(2 z^2)
                         + (x/z)(rho4/8 - 5 rho3^2/24) + 1/(t z) ],   z = t sqrt(K''(t)),
```

to 1e-15 away from `t = 0` for gamma(3) and ncx2(3, 2), and to 1e-11 inside the
interpolation window. So no code change:

- a test that pins this equality (upper and lower tail, both distributions);
- the `partial_expectation` docstring: replace "has not been compared" with the reference;
- tick the TODO entry; note that we never saw (5.22b) itself, only Kim and Kim's statement.

### Item 5, curvature-scaled step for the univariate `d4K` fallback

`UnivariateCumulantGeneratingFunction._d4K_from_d3K` uses `h = 1e-3 max(1, |t|)`, capped at
1/200 of the distance to a bound. Switch to the multivariate rule, `h = 1e-3 / sqrt(K''(t))`
in the standardized variable (absolute step where `K''` is not finite and positive), and keep
the cap, since univariate bounds are scalars and the cap is cheap.

Decide by measurement, not by symmetry: compare both steps against the analytic `d4K` of
every factory that has one, on grids that run up to the domain bound, plus a
`quadratic_form` with eigenvalues near 10 (where the fixed step failed in the multivariate
review). Adopt the new step only if it is no worse anywhere; otherwise record the numbers and
close the item without a change.

Also: move this plan into `docs/`, version bump.

## PR 2: Daniels' second-order lattice cdf (26.12.11)

Today `cdf(order=2, delta=...)` raises `NotImplementedError`.

Derivation (to be checked with sympy before coding). Write the tail as an inversion integral
with amplitude `G(s)`, which has a simple pole with residue 1 at 0:
`G = 1/s` (continuous), `delta / (1 - e^{-s delta})` (first continuity correction),
`delta / (2 sinh(s delta / 2))` at `x + delta/2` (second). Changing to `w` and applying
Watson's lemma, with `ds/dw` from Kim and Kim (13), gives

```
P(X >= x) ~ 1 - F_1(x) + phi(w) B,
B = kappa G / sqrt(K'') + rho3 G' / (2 K'') - G'' / (2 K''^{3/2}) + 1 / w^3,
```

all at the saddle point `t`. For `G = 1/s` this is exactly the bracket of (32.15) that the
continuous `order=2` uses, which checks the general form. The lattice versions follow by
putting in the other two `G`.

- `cdf(order=2, delta=..., correction=1 or 2)` for `backend="LR"`; reuse `_lattice_u` and
  the near-zero interpolation of `_cdf_order2_term`.
- `ppf(order=2)` with `delta` then works through the cdf; check it.
- Tests: Poisson and binomial against `scipy.stats`; order 2 beats order 1 at tail points;
  the log-log slope of the relative tail error over `n` (Poisson(n mu)) improves by one; the
  bracket tends to the continuous one as `delta -> 0`; continuity across the `t = 0` window.
- Try to find Daniels (1987)'s own second-order lattice formulas (Butler 2007 cites them) and
  compare; if we can't see them, say so in the docstring, as for item 1.

## PR 3: VaR contributions (26.12.12)

New method on `MultivariateSaddlePointApprox`:

```python
var_contributions(x=None, t=None, weights=None, order=1, fillna=np.nan, **solver_kwargs)
```

returns `E[X_i | w^T X = x]` for every component `i`, shape `(n, dim)`; `weights` defaults
to ones (the portfolio sum). `t` is the saddle point of `L = w^T X`, so a sweep needs no root
finding; `x` goes through `cgf.ldot(weights).dK_inv`.

With `g_i(s) = dK_i(s w)`, `g_i' = (d2K(s w) w)_i`, `g_i'' = d3K(s w)[i] : w w`, and
`kappa`, `rho3` of `L` at `s` (from `d2K`, `d3K`, `d4K` contracted with `w`):

- order 1, Martin, Thompson and Browne (2001): `g_i(s)`;
- order 2, Kim and Kim (11), Huang et al. (2007):
  `g_i + (rho3 g_i' / (2 sqrt(K_L'')) - g_i'' / (2 K_L'')) / (1 + kappa)`.

Both satisfy the Euler identity `sum_i w_i E[X_i | L = x] = x` exactly, since
`sum_i w_i g_i = K_L'` and the corrections cancel. For a lattice `L` (credit losses) the
point-mass expansion is the same, so the formula applies unchanged; the docstring says so.

Tests:

- Euler identity, both orders, a dependent bivariate gamma;
- multivariate normal: exact (Kim and Kim 5.1.1);
- independent gammas with a common scale: exact at order 1, correction zero at order 2;
- gamma plus normal, exact by quadrature: order 2 beats order 1;
- independent Bernoulli portfolio, exact by convolution
  (`E[X_i | L = x] = w_i p_i P(L_{-i} = x - w_i) / P(L = x)`): order 2 beats order 1 in the tail.

Example: add VaR contributions to `examples/example_credit_portfolio_es.py`, against the
exact convolution.

Follow-up to TODO, not in this PR: ES contributions `E[X_i | L >= x]`, Kim and Kim (17).

## PR 4: second-order multivariate density (26.12.13)

`MultivariateSaddlePointApprox.pdf(..., order=1)`; `order=2` multiplies by

```
1 + rho4/8 - rho13/8 - rho23/12,
rho4  = K_ijkl K^ij K^kl,
rho13 = K_ijk K_lmn K^ij K^kl K^mn,
rho23 = K_ijk K_lmn K^il K^jm K^kn,
```

(Kim and Kim (5); McCullagh 1987; Butler 2007 (3.38)), with `K^ij` the inverse of `d2K(t)`, by
`einsum`. Normalization in its own `_pdf_normalization_order2_cache`, as in the univariate
class. Marginals and the bivariate subclass inherit it.

Tests:

- dimension 1 (a one-component vector) equals the univariate `order=2` factor;
- independent stack: factor `1 + kappa_1 + kappa_2`;
- normal: factor 1;
- invariance: `order=2` density of `A X` equals that of `X` divided by `|det A|`;
- bivariate gamma against its exact density (one-dimensional quadrature over the shared
  component): the unnormalized order 2 beats order 1.

Not in scope: the second-order conditional density (its own TODO entry), which this makes
easy, so the TODO entry gets a pointer.

## Housekeeping, every PR

Docstrings in the LaTeX style with References; `spapprox` skill (`SKILL.md`,
`references/spa-api.md`, `references/cgf-api.md` for PR 1); tick `docs/TODO.md`; version in
`pyproject.toml` and `CITATION.cff`; `pytest -m "not slow"` and `ruff check .`; draft PR,
no merge.

## Risks

- PR 2: the first continuity correction has `G` with poles at `2 pi i k / delta` as well; they
  are off the steepest-descent path and contribute exponentially small terms, but the
  near-zero window may need widening for small `delta`. The convergence-rate test will show it.
- PR 3: `d4K` of `L` from the multivariate tensor costs `dim^4`; fine for portfolio sizes in
  the tests, but a 100-name credit portfolio needs only `w`-contractions, so contract
  `d4K` lazily or compute `K_L''''` from `cgf.ldot(w).d4K` instead of the full tensor.
- PR 4: `rho13`/`rho23` einsums are `O(dim^6)` if done naively; contract pairwise.

## Outcome

### PR 1

- Partial expectation: `test_partial_expectation_order2_equals_martin` pins the equality with
  Kim and Kim (6) to `1e-12` relative, both tails, gamma and noncentral chi-square.
- Step: the curvature step alone failed. Where `K''` is tiny (the far tails of a Poisson,
  binomial, negative binomial or empirical cgf) it grows without bound, and the difference
  was off by up to 0.2 for the empirical cgf. Capping it by the old step,
  `h = 1e-3 min(max(1, |t|), 1 / sqrt(K''(t)))`, is never worse than the old step at any test
  point (14 factories, grids up to the domain bounds), and near the bounds the maximum error
  falls from about 2e-8 to 1e-10. The 1/200 cap stays.
- The same flaw was in the multivariate fallback: in an empirical cgf's tail (`K_mm` about
  1e-5) it was off by 2e-4. The same cap brings it to 2e-9.

### PR 2

- The bracket for a general amplitude `G` was checked with sympy (Watson's lemma on
  `G(s(w)) s'(w)`), and so were the derivatives and residues of both lattice amplitudes.
- Poisson(5) and binomial(30, 0.2): order 2 is 10 to 100 times more accurate than order 1
  except at the first two lattice points, where it is about as accurate.
- Rate, binomial(n, 0.3) at fixed `k/n` in both tails, both corrections: log-log slope about
  -1 at order 1 and -1.9 to -2.6 at order 2.
- Exception: in the Poisson right tail the first correction at order 1 converges far faster
  than `1/n` (slope -3.6), so order 2 (slope -1.8) is less accurate there for large means.
  The docstring says so.
- As `delta -> 0` the lattice bracket tends to the continuous one, as `O(delta)` (first
  correction) and `O(delta^2)` (second).
- We did not find Daniels' (1987) own second-order lattice formulas; the docstring says the
  form is derived here.
- `ppf(delta=...)` never worked, at any order; listed in `docs/TODO.md`, not fixed here.

### PR 3

- `MultivariateSaddlePointApprox.var_contributions`, as planned. The Euler identity holds to
  rounding at both orders, and both orders are exact for the normal and for gammas with a
  common scale.
- Gamma plus normal, against quadrature: relative error 13% -> 0.6% near zero, 1.6% -> 6e-5
  at `x = 4`.
- Bernoulli portfolios, against convolution: twenty names with unit exposure, 4% -> 0.1%
  from the mean far into the tail. With exposures 1 and 2 and a mean loss near 1, neither
  order works (errors of 50% and more): which combinations of names can reach `x` decides
  the contributions. The docstring says so.
- Example: a new `examples/example_var_contributions.py` instead of extending the credit
  example. That example's exposures run from 1 to 25, where neither order works, and its
  loss is a mixture over the common factor, which needs contributions averaged over the
  factor (now in `docs/TODO.md`).
- `dK_inv` of a sum of Bernoulli cgfs emits hundreds of warnings while it searches; this
  predates the PR and is in `docs/TODO.md`.

### PR 4

- `MultivariateSaddlePointApprox.pdf(order=2)` with `_second_order_correction`, as planned;
  `_pdf_normalization` and the new `_pdf_normalization_order2` share `_integrate_pdf`.
- One dimension equals the univariate `kappa`, and independent corrections add, to 1e-10;
  the correction of `A X` equals that of `X` to 5e-15.
- Bivariate gamma sums (shapes `n a`), against the exact density by quadrature: the relative
  error falls like `n^-1` at order 1 and `n^-2` at order 2, and at `n = 16` order 2 is 10 to
  700 times more accurate. At `n = 1`, unnormalized, it is better at six of seven points
  (about 0.6% against 3%); normalized, at all seven (0.4% to 0.7% against 1.2% to 5.4%).
- Normalization works (the normal integrates to one at order 2) but is slow, as at order 1:
  `nquad` evaluates the density one point at a time, and both orders together took 200 s for
  the bivariate gamma.
