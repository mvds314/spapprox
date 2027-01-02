References to `spapprox/spa.py` below predate its split into the package `spapprox/spa/`
(version 26.12.59).

# Priorities

- [x] First official PyPI release: `v26.11.42`, see `docs/first_release_plan.md`

- [x] Go through bug backlog: all items fixed. The two `tofix` cases of `test_dKinv` (univariate
      gamma sliced from a bivariate gamma) pass since the domain fixes; markers removed
- [x] Review implementation against Alhejaili, AlGhamedi (2025) - A review of saddlepoint
      approximation: done, see "Review: Alhejaili and AlGhamedi (2025)" below. Follow-ups: bug 62 (fixed),
      `Pr1` (done), and the lattice item unconditional bivariate cdf (done)
- Finish bivariate approximation:
  - [x] basically this case: test_bvar_cdf_near_zero (passes, no longer `tofix`)
  - are there more edge cases?
- [ ] Walk through the literature skills one by one, see `docs/literature_walk_plan.md`
- Multivariate approximation: cdf phase A done (`backend="Kolassa"`); phase B done
  (`backend="KL"`, any dimension), see `docs/multivariate_cdf_plan.md`

- Bootstrap distributions (Booth and Butler): done, see `docs/estimating_equations_plan.md`
- [x] Close GitHub issues #1 (transition to pyproject.toml) and #2 (transition to findiff)

- [ ] Smaller items:
  - [x] ppf for multivariate: `MultivariateSaddlePointApprox.ppf(q, loc, scale)`, the
        equicoordinate quantile `loc + c * scale` with joint cdf `q` (as `mvtnorm::qmvnorm`);
        marginal quantiles were already `approx[i].ppf(q)`
  - [x] ppf after conditioning in multivariate or bivariate case: `conditional_ppf(q, given,
        i)`, one variable of interest; replaces the hand-rolled brackets in
        `examples/example_bootstrap_conditional*.py`. A lattice variable of interest:
        `conditional_ppf(q, given, delta=..., correction=...)`, the smallest lattice point
        whose lattice `conditional_cdf` reaches `q`, by doubling steps and bisection over the
        lattice; a NaN cdf (outside the conditional support) counts as 1 above the conditional
        center and 0 below, so quantiles at the bounds come out as well. Tested on a
        conditional binomial against a scan of the lattice cdf and the exact quantiles
  - [x] endless divide by zero warnings in example_bootstrap_conditional.py: the fallback
        root finders now run quietly (`util.root_with_fallback`), and multivariate `dK_inv`
        no longer accepts `lm`'s nonzero least-squares minimum as a saddle point
  - [x] Conditioning syntax unclear, what do we condition on what: `given` may be a dict
        `{index: value}`, e.g. `conditional_cdf(x, given={0: 1.0})` for `X_1 | X_0 = 1`; the
        variables of interest default to those not given, and variables in neither are
        integrated out. The positional form still works
  - [ ] Broda, Paolella (2011)
    - [x] Check the partial expectations in Broda, Paolella (2011): `partial_expectation`
          (Martin and Butler-Wood) and `expected_shortfall`, see `docs/expected_shortfall_plan.md`.
          The second-order version is `partial_expectation(order=2)`, see `docs/d4K_plan.md`.
          Ours is derived from the second-order expansion of the inversion integral of
          `(K'(s) - mu) / s`. It equals, to rounding, Martin's (2006) second-order formula as
          Kim and Kim (2015, arXiv:1510.01858, (6)) state it, citing Broda and Paolella (2010);
          `test_partial_expectation_order2_equals_martin` pins this. Kwok and Zheng's (5.22b)
          itself we still have not seen
    - [x] check student t example 3: `MarginalSaddlePointApprox` (Daniels and Young, 1991)
          reproduces Examples 2 and 3 and the closed form (32.36)-(32.37), see
          `docs/marginal_spa_plan.md` and `examples/example_noncentral_t.py`
    - [x] Check the quadratic forms (in Gaussian variables): done, see `docs/quadratic_forms_plan.md`
    - [x] Reproduce risk factors example: `examples/example_expected_shortfall.py` (Figs.
          32.3-32.4)
  - [ ] Sort out extended empirical saddlepoint approximation
    - [x] How does it work? `docs/extended_empirical_plan.md`
    - [ ] What is the relation with Bayesian statistics?
  - [x] Check Gatto (2019) for M statistics and more bootstrap applications: skill
        `gatto-simplices`
  - [x] Check Gatto, Jammalamadaka (2006) for approximating the distribution of spacings: skill
        `gatto-jamma-spacings`
  - [ ] Check out Holcblat, Sowell (2022) on the empirical saddlepoint estimator -> reformat pdf first
  - [ ] Reproduce some examples from Kwok (credit risk, VaR, CVaR, copulas)
    - [x] VaR and CVaR of a credit portfolio, Table 5.1: `examples/example_credit_portfolio_es.py`
          (Vasicek model, conditional on the factor)
    - [x] Table 5.2 (the Vasicek model again, not CreditRisk+), CreditRisk+
          (`creditrisk_plus`, on the new `discrete`), Gordy's ES via `size_biased` and
          `expected_shortfall(backend="Gordy")`, lattice ES (5.23) with `delta`. See
          `docs/creditrisk_plus_plan.md`, Outcome: (5.23) needs a minus sign, and Table 5.2 is
          0.2% below the exact values
    - [x] copulas (Kwok and Zheng, chapter 5): the Gaussian copula default model of Section
          5.1.2, `MixtureSaddlePointApprox.from_gaussian_copula`, see
          `docs/gaussian_copula_plan.md` and `examples/example_gaussian_copula.py`
    - [x] risk contributions in CreditRisk+ (Kwok and Zheng 5.2.2; Gordy 2002), compound gamma
          sector factors and sector correlation, see "Later" in `docs/creditrisk_plus_plan.md`
  - [x] Work on distributions of quotients: `RatioSaddlePointApprox` and ratios of quadratic
        forms (`multivariate_quadratic_form`), see `docs/ratio_plan.md` and
        `docs/ratio_quadratic_forms_plan.md`
  - [ ] Add some examples and or exercises from Paolella (2007), also look at their Mixture example, and chapter 10
  - [x] Butler, Wood (2004): look into truncated distributions: skill `butler-truncated-mgf`
  - [x] Check out the Bayesian application in Davison, Mastropietro (2009): skill
        `davison-mastropietro-mixtures`
  - [x] Use Ohman-Strickland, Casella (2002) for the cgf of the Gumbel distribution: `gumbel`,
        as `scipy.stats.gumbel_r`. The paper prints this cgf next to the density of
        `gumbel_l`, whose cgf is `log Gamma(1 + scale t) + loc t`: `-1 * gumbel(-loc, scale)`
  - [ ] Check Kuonen (2005) for more advanced bootstrapping
  - [x] Check Schennach (2005) for another Bayesian application: skill `schennach-betel`
  - [x] Sort out: Holcblat (2018) - On the empirical saddlepoint approximation with application
        to asset pricing: skill `holcblat-esp-asset-pricing`
  - [x] Sort out: Broda, Kan - On the distribution of ratios: skill `broda-kan-ratios`, and
        `RatioSaddlePointApprox`, see `docs/ratio_plan.md`
  - [x] `EstimatingEquationSaddlePointApprox.cdf`/`pdf`/`ppf` lost the pandas type: they
        built the `PandasWrapper` after `np.asarray`
  - [x] Detect a definite pair and its `beta` in `RatioSaddlePointApprox`, at least for
        `multivariate_empirical`: `RatioSaddlePointApprox.definite_pair_of_sample(x, y)` (no
        linear program needed in two dimensions: the largest angular gap of the points around
        the origin) and `RatioSaddlePointApprox.from_sample(x, y, sample_size)`
  - [x] Reproduce Kuonen 2001 with package: `examples/example_Kuonen2001.py`, differences in
        `docs/kuonen2001_reproduction.md`

# Bug backlog

Findings from two repo-wide reviews. Every item was reproduced empirically
(unless marked _suspected_):

- **Review 1** at `b0cd9e4` (branch `dev`): items 1-18.
- **Review 2** at `6b4b894` (library code identical to `b0cd9e4`): re-confirmed
  all of 1-18, resolved 17 and 18, and added items 19-56.

Items marked `[x]` below are fixed. The fast suite (`pytest -m "not slow"`, 186 tests)
passes, so none of these are caught by existing tests.

## Status legend

- [ ] not started
- [x] fixed + regression test added

---

## High severity

Wrong numbers, hangs, or hard crashes on normal use.

### [x] 1. `poisson()` declares a wrong domain

- **Where:** `spapprox/cgfs.py:321`
- **What:** declares `Domain(ge=0)`, but `K(t) = mu * (exp(t) - 1)` is finite on
  all of R. Everything below the mean is masked to `nan`.
- **Repro:** `poisson(mu=1).K(-1.0)` -> `nan`; true value `-0.6321205588285577`.
  Knock-on: `UnivariateSaddlePointApprox(poisson(3)).cdf(x=1.)` -> `nan`, and it
  feeds the infinite loop in item 24.
- **Fix:** drop the domain restriction (full real line).
- **Why it hid:** existing tests only probe `t > 0`.
- **Resolved:** domain restriction removed. Regression tests:
  `test_poisson_negative_t` (no optional backend needed), plus `t = -0.4` added to
  the poisson cases of `test_basic` and `test_dKinv` in `tests/test_cgfs.py`.

Manual note: confirmed, see Butler 2007, page 9, example 1.1.6

### [x] 2. `d2K0` / `d3K0` mutate the raw cache in place

- **Where:** `spapprox/cgf_base.py:1133-1135`, `1146-1149`
- **What:** uses `*=` on the same object held by `_d2K0_raw_cache`, so the
  scaling compounds on every access after a scale assignment. Because algebra
  methods forward raw caches, the corruption also leaks into derived objects.
- **Repro:**
  ```python
  c = multivariate_norm(scale=np.array([1., 2.]))
  c.cov  # [[1, 0], [0, 4]]
  c.scale = np.array([1., 2.]); c.cov  # [[1, 0], [0, 16]]
  c.scale = np.array([1., 2.]); c.cov  # [[1, 0], [0, 64]]
  # also: c.cov; c2 = c.mul(1.0); c2.cov -> diag [1, 16], and c.cov now [1, 16]
  ```
- **Fix:** build a new array (`out = raw * factor`) instead of in-place `*=`.
- **Resolved:** 1-D scale branches now build new arrays (`np.outer` / `einsum`).
  Regression test: `test_vector_scale_does_not_mutate_raw_cumulants` in
  `tests/test_cgfs.py` (repeated scale assignment, raw caches, `mul` propagation).

Manual note: I don't believe you, just checked it, but I don't find the result you claim

### [x] 3. `Domain.from_domains` crashes

- **Where:** `spapprox/domain.py:568`, `583`
- **What:** `i, j = 0` -- unpacking an `int`.
- **Repro:** `Domain.from_domains(Domain(dim=2, A=[[1, 1]], a=[1]), Domain(dim=1, l=1))`
  -> `TypeError: cannot unpack non-iterable int object` (both the `A` and `B`
  paths).
- **Fix:** `i, j = 0, 0`.
- **Blast radius:** reaches `from_univariate`, `from_cgfs`, `stack` for any
  domain carrying linear constraints.

### [x] 4. `Domain.ldotinv` sign error on `ge` bounds

- **Where:** `spapprox/domain.py:394-399` (wrong sign at `398`)
- **What:** appends `+ge` where `x >= ge` requires `-x <= -ge`. The strict `g`
  branch alongside it does it correctly. Invisible when `ge == 0`.
- **Repro:**
  ```python
  d = Domain(dim=2, ge=1.0)
  [0., 0.] in d              # False (correct)
  [0., 0.] in d.ldotinv(np.eye(2))  # True (wrong -- domain inverted)
  ```
- **Fix:** negate to match the `g` branch.
- **Resolved:** `ge` is now negated. Regression test: `test_ldotinv_ge_bound` in
  `tests/test_domain.py` (positive, negative and per-component `ge`; identity and
  scaled transforms).

Manual note: indeed, this seems to need a fix

### [x] 6. `dK_inv` can loop forever

- **Where:** `spapprox/cgf_base.py:484`
- **What:** the bracket-expansion call omits `loc=0, scale=1`, which every
  neighbouring call passes. With `loc != 0` the loop never satisfies its exit
  condition.
- **Repro (hangs):**
  `UnivariateCumulantGeneratingFunction(K=lambda t: -np.log(1 - t), domain=Domain(l=1), loc=5.).dK_inv(5.01, method="brentq")`
  (expected about `-49`; correction: the exact value is `-99`, since
  `dK(t) = 1/(1-t) = 0.01`).
- **Fix:** add `loc=0, scale=1` to match siblings, and cap the iterations.
- **Note:** guard the regression test with a timeout or bounded iteration count.
- **Resolved:** `loc=0, scale=1` added; both bracket-expansion loops are capped at
  1000 steps and raise if no bracket is found (previously an unreachable `x`, e.g.
  below the infimum of `dK`, also looped forever). Regression test:
  `test_dKinv_bracket_search_with_loc` in `tests/test_cgfs.py`, run in a
  subprocess with a timeout.

### [x] 7. `fit_ppf` raises `UnboundLocalError`

- **Where:** `spapprox/spa.py:492-499` (read at `497`)
- **What:** `x_range` is only bound in the branch where `_x_cache` is absent,
  but is read unconditionally afterwards.
- **Repro:**
  ```python
  u = UnivariateSaddlePointApprox(norm())
  u.fit_saddle_point_eqn()
  u.fit_ppf()  # UnboundLocalError: cannot access local variable 'x_range'
  ```
- **Fix:** derive `x_range` from the cache in the other branch too, and honour
  the `t_range` argument. See also item 40.
- **Resolved (together with item 40):** `fit_ppf` always builds its grid, honours
  `t_range`/`num`, and stores it in its own `_ppf_t_cache`. Regression tests:
  `test_fit_ppf_after_fit_saddle_point_eqn` and `test_fit_ppf_honours_t_range` in
  `tests/test_spa.py`.

### [x] 8. `atol=1.0 - 8` typo

- **Where:** `spapprox/spa.py:713` (`BivariateSaddlePointApprox.cdf`; recursion
  at `827`)
- **What:** evaluates to `-7.0`; `1e-8` was intended. A negative tolerance means
  the near-`t=0` guard never fires -> `RecursionError`. Exactly `t=0` works only
  because `isclose` treats equal values as close.
- **Repro:** `BivariateSaddlePointApprox(multivariate_norm(dim=2)).cdf(t=np.array([1e-9, 1e-9]))`
  -> `RecursionError`.
- **Fix:** `atol=1e-8` (and see item 23 for the tolerance itself).

### [x] 9. `np.asanayarray` typo (5 sites)

- **Where:** `spapprox/cgf_base.py:518`, `1723`, `1837`, `1885`;
  `spapprox/spa.py:396`
- **What:** misspelling of `np.asanyarray` -> `AttributeError` whenever `t0=` is
  supplied (`dK_inv`, `ppf`), or whenever the `fillna` path is taken (`d2K`,
  `d3K` with a single out-of-domain `t`).
- **Repro:** `u.ppf(np.array([.2, .7]), t0=np.array([0., 0.]))` -> `AttributeError`.
- **Fix:** mechanical rename; confirm no other spellings via
  `grep -rn "asanayarray" --include=*.py .`

### [x] 10. Derived-CGF domains are in the wrong `t` units when `scale != 1`

- **Where:** `spapprox/cgfs.py:260` (`univariate_sample_mean`);
  `spapprox/cgf_base.py:737` (univariate `add`)
- **What:** the parent domain is reused without rescaling by `1/scale`, so the
  domain and `K` disagree. This breaks the package-wide masking contract, where
  `t in cgf.domain` is supposed to predict whether `K(t)` is finite. With
  `scale < 1` it masks valid points instead.
- **Repro:**
  ```python
  sm = univariate_sample_mean(exponential(scale=2), 5)
  4.0 in sm.domain   # True  (true bound is t < 2.5)
  sm.K(4.0)          # nan

  s = exponential(scale=2) + norm()
  0.8 in s.domain    # True
  s.K(0.8)           # nan
  (exponential(scale=0.5) + norm()).K(1.5)  # nan, true 2.511
  ```
- **Fix:** intersect `self.domain.mul(1/self.scale)` with
  `other.domain.mul(1/other.scale)`; same idea for the sample mean.
- **Same family:** items 14, 21, 22.
- **Resolved:** univariate `add` and `univariate_sample_mean` now transform the
  operand domains by `1/scale` (and `n/scale`). Needed item 26 to be fully
  effective. Regression tests: `test_derived_domain_matches_K` and
  `test_derived_domain_scale_values` in `tests/test_cgfs.py`.

### [x] 17. Swapped pairing in the bivariate Lugannani-Rice-style cdf -- RESOLVED: code is wrong

- **Where:** `spapprox/spa.py:912`
- **What:** pairs `Phi(w_tilde) * n` with `Phi(w) * n_tilde`. The docstring's
  pairing is the correct one.
- **Evidence:** for independent components the formula must reduce to
  `(Phi(w_X) + n_X)(Phi(w_Y) + n_Y)`. With `from_univariate(gamma(a=3), gamma(a=5))`
  the current code is off by up to **-0.043** from the exact product of gamma
  cdfs; with the swapped pairing it matches the product of the two univariate
  LR cdfs to <= 1e-4. A correlated bivariate normal cannot discriminate (all
  variants are exact there).
- **Fix:** `Phi(w_tilde) * n + Phi(w) * n_tilde + n * n_tilde` (per docstring).
- **Resolved:** pairing swapped to match the docstring. At 16 points with both
  saddlepoint components nonzero, the max deviation from the product of the
  univariate LR cdfs dropped from 0.041 to 1e-7, and from the exact gamma
  product from 0.040 to 1.5e-4. Regression test:
  `test_bvar_cdf_independent_reduces_to_product` in `tests/test_spa.py`. The
  case where one component is zero still needs item 18.

### [x] 18. `sps.norm.pdf(w)` vs documented `phi(x_tilde)` -- RESOLVED: code is wrong

- **Where:** `spapprox/spa.py:862`, `892`
- **What:** matters when one saddlepoint component is 0. Same gamma pair at
  `t=(0.5, 0)` and `(0, 0.4)`: with only item 17 fixed, errors are **-0.034**
  and **-0.038**; with both fixed, -8e-5 and -5e-5.
- **Fix:** `sps.norm.pdf(tx.T[0])` at `862`, `sps.norm.pdf(tx.T[1])` at `892`.
- **Resolved:** the singular-case `n_tilde` now uses `phi(x_tilde)` (now at
  lines `868` and `898`). At `t=(0.5,0)`, `(-0.8,0)`, `(0,0.4)` and `(0,-1)`, the
  max deviation from the exact gamma product dropped from 0.038 to 7.6e-5.
  Regression test: `test_bvar_cdf_independent_one_saddlepoint_component_zero`
  in `tests/test_spa.py`.

### [x] 19. Cumulants at zero crash on CGFs without analytic derivatives

- **Where:** `spapprox/cgf_base.py:635`, `644`, `653` (univariate), `1160`,
  `1169`, `1178` (multivariate)
- **What:** `_dK0_raw` / `_d2K0_raw` / `_d3K0_raw` call `self._dK(0)` etc.
  before the lazy numerical-derivative object has been built.
- **Repro:** `UnivariateCumulantGeneratingFunction(K=lambda t: t**2 / 2).dK0`
  -> `TypeError: 'NoneType' object is not callable`. Same for
  `UnivariateSaddlePointApprox(...).cdf(t=0.)`, for `univariate_empirical(...).d2K0`
  read before any `d2K(t)` call, and for the multivariate analogues.
- **Fix:** call `self.dK(0, loc=0, scale=1)` etc., which initialises the backend.
- **Resolved:** the six `_d*K0_raw` properties now call the public `dK`/`d2K`/`d3K`
  with `loc=0, scale=1`. Regression tests: `test_cumulants_at_zero_without_analytic_derivatives`
  in `tests/test_cgfs.py` and `tests/test_mvar_cgfs.py`, and
  `test_cdf_at_zero_without_analytic_derivatives` in `tests/test_spa.py`.

### [x] 20. Multivariate findiff gradient applies `loc`/`scale` twice

- **Where:** `spapprox/cgf_base.py:1602`
- **What:** the findiff `Gradient` is built on the transformed `self.K`, and the
  result is then transformed again.
- **Repro:**
  `MultivariateCumulantGeneratingFunction(K=lambda t: np.sum(t**2 / 2 + t, axis=-1), dim=2, loc=[1, 2], scale=2., numdiff_backend="findiff").dK(np.zeros(2))`
  -> `[7, 10]`; expected `[3, 4]` (numdifftools gives `[3, 4]`).
- **Fix:** `Gradient(lambda tt: self.K(tt, loc=0, scale=1), self.domain.dim)`.
- **Resolved:** the findiff `Gradient` is now built on the standardized `K`,
  matching the numdifftools path and the findiff `Hessian`/`Tressian`.
  Regression test: `test_numerical_dK_applies_loc_scale_once` in
  `tests/test_mvar_cgfs.py` (both backends, vector and matrix scale).

### [x] 21. Multivariate + univariate `add` ignores both operands' scale in the domain

- **Where:** `spapprox/cgf_base.py:1362`
- **What:** same family as item 10.
- **Repro:** `s = multivariate_norm(dim=2) + exponential(scale=2)`;
  `[.4, .4] in s.domain` -> True, `s.K([.4, .4])` -> `nan`.
- **Fix:** `self.domain.ldotinv(self.scale_mat.T).intersect(other.domain.mul(1/other.scale).ldotinv(np.ones((1, dim))))`.
- **Resolved:** applied the suggested fix. The domain now matches the analytic
  `K` exactly on a grid for `exp(2)`, `exp(0.5)`, `-exp(2)` and a scaled
  multivariate operand (previously 29-211 mismatching points). Regression
  test: `test_add_univariate_domain_matches_K` in `tests/test_mvar_cgfs.py`.

### [x] 22. `from_univariate` / `from_cgfs` combine domains of the standardized variables

- **Where:** `spapprox/cgf_base.py:1973`, `2067`
- **What:** the operands' domains are stacked untransformed, but the new object
  has scale 1.
- **Repro:** `MultivariateCumulantGeneratingFunction.from_univariate(exponential(scale=.5), norm()).K([1.5, 0])`
  -> `nan` (true 1.386). With `scale=2`, `[0.8, 0]` is reported in-domain but
  `K` is `nan`.
- **Fix:** transform each domain by its operand's scale before `from_domains`.
- **Note:** confirmed again while fixing items 14/26: the sum of
  `from_univariate(exponential(scale=2), norm(loc=3))` and
  `from_univariate(norm(loc=-1), gamma(a=2, scale=0.5))` reports `[0.6, 0]` in
  domain while `K` is `nan`.
- **Resolved:** both methods now stack each operand's domain in actual `t`
  units via a new helper `_domain_in_t_units` (`mul(1/scale)` for univariate,
  `ldotinv(scale_mat.T)` for multivariate operands). The domain matches the
  analytic `K` exactly on a grid in all tested cases, including the note above
  (previously 34-184 mismatching points). Regression test:
  `test_stacked_domain_matches_K` in `tests/test_mvar_cgfs.py`.

### [x] 23. LR/BN `t=0` guard is far too tight -> catastrophic cancellation near the mean

- **Where:** `spapprox/spa.py:182`, `215`; bivariate `827`, `854`, `885`
- **What:** `np.isclose(t, 0)` (atol 1e-8) only catches `t` essentially at 0;
  just outside it the `1/w - 1/u` terms cancel catastrophically.
- **Repro:** `UnivariateSaddlePointApprox(gamma(a=3)).cdf(t=1e-7)` -> **-12028**
  (expected 0.5768); at `t=1e-5` -> 0.5663 (error 0.01). After
  `fit_saddle_point_eqn()`, `cdf(x=3.0)` (the mean) -> `nan`. Bivariate
  `t=(0.3, 1e-6)` -> about 5.0.
- **Fix:** widen the guard (e.g. `|w| < 1e-4`) or use a series expansion near 0.
- **Resolved:** within `|t| sqrt(K''(0)) < 1e-2` (`_cdf_singular_width`) the
  cdf is now quadratically interpolated through the exact limit at 0 and the
  direct formula at `+-h`. That window was chosen from measurements against
  mpmath: roundoff is ~1e-11 at the nodes, interpolation error ~1e-8. The
  bivariate cdf interpolates per near-zero component (tensor product); the
  value at `t=(0,0)` uses Richardson extrapolation of axis averages, replacing
  the old average at `+-1e-7`, which was itself broken (`cdf(t=(0,0))` was
  ~1e8). Also fixed the BN `t=0` value: it used the LR limit instead of
  `Phi(rho3/6)` (off by 4.7e-4). Errors near 0 are now <= 5e-8 (univariate and
  bivariate). Regression tests in `tests/test_spa.py`:
  `test_cdf_near_zero_no_cancellation`,
  `test_cdf_at_mean_after_fit_saddle_point_eqn`,
  `test_bvar_cdf_near_axes_no_cancellation`.

### [x] 24. `infer_t_range` loops forever on lattice / bounded-support CGFs

- **Where:** `spapprox/spa.py:444-466`
- **What:** the expansion loop has no iteration cap and waits for the LR cdf to
  reach 0/1, which it never does for lattice CGFs. Default `normalize_pdf=True`
  calls it, so `pdf()` hangs.
- **Repro (hangs):** `UnivariateSaddlePointApprox(binomial(10, .3)).pdf(t=.1)`;
  same for `poisson(3)` (worse with item 1: `lb=-0.0` never moves).
- **Fix:** cap iterations; treat `nan`, cdf < 0 or cdf > 1 as end of range;
  raise if no range is found.
- **Resolved:** each bound is expanded by a helper with an iteration cap
  (`max_iter=500`). A step is accepted only if `dK` is finite and the cdf stays in
  [0, 1] and moves towards its target; otherwise a smaller step is tried, and when
  those run out the last valid bound is returned with a `RuntimeWarning`. (For
  lattice CGFs the LR cdf turns around in the lower tail, e.g. it bottoms out at
  ~0.015 for `binomial(10, .3)`.) Raises `ValueError` if the initial bounds give
  no valid increasing cdf. Ranges for continuous distributions are unchanged.
  Regression test: `test_infer_t_range_lattice_terminates` in `tests/test_spa.py`
  (subprocess with timeout).

### [x] 25. CI install step cannot work

- **Where:** `.github/workflows/python-app.yml:30`
- **What:** runs `python setup.py install`, but there is no `setup.py` (flit
  backend). The workflow only triggers on `main` and has never run, so this has
  gone unnoticed. Also uses outdated `@v3` actions and tests only 3.11.
- **Fix:** `pip install -e ".[numdiff]"`; bump actions; consider a version
  matrix that includes the declared floor (see item 16).

### [x] 65. `dK_inv` loops forever for `x` outside the support

- **Where:** `spapprox/cgf_base.py:792`, `UnivariateCumulantGeneratingFunction.dK_inv`
- **What:** the list fallback calls `self.dK_inv(xx, ...)` without `_safeguard=False`. A
  point with no saddle point goes back to the safeguarded Newton step, whose failures are
  sent (line 680) to the general root finders, whose failure lands in the list fallback
  again. Item 6 capped the bracket loops, but this cycle passes through them.
- **Repro (hangs, checked with a 60 s timeout):**
  `x = np.array([1.2, 2.4, 1.3, 1.3, 0.0, 1.0, 1.8, 0.8, 4.6, 1.4])`,
  `spa.UnivariateSaddlePointApproxMean(spa.univariate_empirical(x), 10).pdf(x=5.0, normalize_pdf=False)`.
  The same call at `x=2.0` returns 0.5078. Any point outside `(min x, max x)` of an
  empirical cgf hangs; a permutation statistic just above its maximum (`cdf(x=M+0.1)`) too.
- **Fix:** pass `_safeguard=False` in the fallback, or return `fillna` for `x` outside the
  range of `dK` (`dK(-inf)`, `dK(inf)`) before any root finding. Regression test in a
  subprocess with a timeout, as for item 6.
- **Resolved:** both. The fallback no longer returns to the safeguarded step, and what
  Newton's method leaves unsolved is compared with the limits of `K'` (`_dK_limits`, moved
  from `UnivariateSaddlePointApprox.support`) first: at and beyond them `dK_inv` returns
  `fillna`, in about 0.05 s, also for one such point in an array. An explicit `method` or
  `bracket` still raises. Regression test: `test_outside_support_terminates` in
  `tests/test_support_ends.py`.

### [x] 66. Upper-tail cdf at the support maximum is not 0

- **Where:** `UnivariateSaddlePointApprox.cdf(..., tail="upper")`, all backends
- **What:** at `x` equal to the largest attainable value the upper tail should be 0 (or the
  atom there), but the approximation returns nonsense. Just below the maximum LR is not
  monotone.
- **Repro:** sign-flip statistic of Robinson (1982), sleep data without the zero:
  `a = np.array([1.2, 2.4, 1.3, 1.3, 1.0, 1.8, 0.8, 4.6, 1.4])`,
  `cgf = spa.MultivariateCumulantGeneratingFunction.from_univariate(*[2*spa.binomial(1, .5) - 1]*9).ldot(a)`,
  `spa.UnivariateSaddlePointApprox(cgf).cdf(x=a.sum(), tail="upper", backend=b)` gives 10.93
  for `"LR"` and 0.319 for `"BN"` (Kolassa gave 4990); at `a.sum() - 0.1` both give 0.0010.
- **Fix:** return the exact value at and beyond the support ends (from `support()`), and
  check monotonicity near them. The lattice route (`delta=0.2`) already gives Robinson's
  0.002.
- **Resolved:** `cdf` returns the exact value at and beyond a finite support end
  (`_bound_cdf`): 0, 1, or the atom `lim exp(K(t) - t e)` at the lower end. Just inside, where
  the formulas diverge (10.7 at `a.sum() - 1e-12`), the tail is capped at the Chernoff bound
  `exp(K(t) - t x)`, which tends to the atom, 1/512; an impossible second-order value (-5914
  at `a.sum() - 1e-6`) is replaced by the first-order one. The continuous formula for this
  discrete statistic is still not monotone near the maximum, 0.0010 at `a.sum() - 0.1` against
  0.00195 closer by, but it stays below the bound. The searches over `t` (`ppf`,
  `infer_t_range`) use the formula without the bounds, `_smooth_cdf`, as before. The batched
  mixture cdf (`MixtureSaddlePointApprox._batched_cdf`) had the same bug, 8.1 and -2947 for a
  Vasicek portfolio, and has the same cap (`_chernoff_cap` in `spa/base.py`). Regression
  tests in `tests/test_support_ends.py`. See also item 71.

---

## Medium severity

Contract violations and silently wrong results in narrower situations.

### [x] 5. `__getitem__` slices cumulants on one axis only

- **Where:** `spapprox/cgf_base.py:1261`, `1266`
- **What:** `d2K0[item]` where `d2K0[np.ix_(item, item)]` is meant; `d3K0` needs
  the rank-3 equivalent.
- **Repro:** slicing a cached 3-D CGF with `[0, 2]` yields a 2x3 "covariance"
  `[[4, 1, 0.5], [0.5, 0.2, 1]]` instead of `[[4, 0.5], [0.5, 1]]`.
- **Fix:** use `np.ix_` on all axes.
- **Resolved:** cached cumulants are now sliced with `np.ix_(item, item)` and
  `np.ix_(item, item, item)`. Regression test: `test_slicing_cached_cumulants` in
  `tests/test_mvar_cgfs.py`, which compares against analytic cumulants of a linear map
  of independent gammas. (The existing `test_slicing` cases never cached the cumulants
  before slicing, which is why this went unnoticed.)

### [x] 11. In-place scaling mutates caller / user arrays

- **Where:** `spapprox/diff.py:48` (`transform_rank3_tensor`, `T *= ...`);
  `spapprox/cgf_base.py:1804`, `1865` (multivariate `d2K` / `d3K`)
- **What:** writes through to the caller's array and returns the same object.
  When a user-supplied `d2K`/`d3K` returns a fixed array, it compounds on every
  call. With an int `T` and float diagonal it raises `UFuncTypeError`.
- **Repro:** `C = np.eye(2)`; `MultivariateCumulantGeneratingFunction(..., d2K=lambda t: C, scale=2.)`;
  three calls to `d2K(0)` -> `4, 16, 64` and `C` is modified (expected `4` each
  time). `d3K` with a vector scale: `8, 64, 512`.
- **Fix:** `y = y * scale**2`; `T = T * Ai.reshape(shape)` (copy, not in place).
- **Resolved:** applied as proposed, plus the same change for the scalar-scale
  branch of `d3K` (`y = y * scale**3`). Regression tests:
  `test_scaled_derivatives_do_not_mutate_user_arrays` in `tests/test_mvar_cgfs.py`
  (scalar, vector and matrix scale) and
  `test_transform_rank3_tensor_does_not_mutate_input` in `tests/test_diff.py`.

### [x] 12. `transform_rank3_tensor` returns index-reversed output

- **Where:** `spapprox/diff.py:50`
- **What:** `tensordot` moves each contracted axis to the front, reversing the
  axis order. With three distinct matrices the result equals
  `einsum('il,jm,kn,lmn->ijk', A, B, C, T).transpose(2, 1, 0)`. Also wrong for a
  single matrix with non-symmetric `T`, and for mixed vector/matrix inputs.
- **Note:** masked in current use because callers pass one matrix and a
  symmetric `T`.
- **Fix:** `np.einsum('il,jm,kn,lmn->ijk', A, B, C, T)`.
- **Resolved:** applied as proposed; vector inputs are converted to diagonal
  matrices first. Regression test: `test_transform_rank3_tensor_axis_order` in
  `tests/test_diff.py` (distinct matrices, non-symmetric `T`, mixed inputs).

### [x] 13. `bivariate_gamma` domain omits `t1 + t2 < 1`

- **Where:** `spapprox/cgfs.py:217`
- **Repro:** `t = [0.9, 0.9]` reports `in domain` -> `True` while `K(t)` -> `nan`.
- **Fix:** add `B=[[1, 1]], b=[1]`.
- **Resolved:** the constraint is added when `a[0] > 0`. For `a[0] = 0` the
  components are independent and `K` is finite for `t1 + t2 >= 1`, but `K`
  returned `0 * log(negative) = nan` there; that term is now skipped. Regression
  test: `test_bivariate_gamma_domain_matches_K` in `tests/test_mvar_cgfs.py`.

### [x] 14. Multivariate `add` builds the wrong domain

- **Where:** `spapprox/cgf_base.py:1405-1407`
- **What:** uses `domain.ldot(S).add(loc)`. For `Y = loc + S X` the t-domain is
  `{t : S^T t in D}`: `loc` plays no role, and the operation should be
  `ldotinv(S.T)`. Separately, `self.loc_vect` is used for `other` (copy-paste).
- **Repro:** `multivariate_norm(loc=[3, 3]) + M(K=-sum(log(1 - t)), domain l=[1, 1])`:
  `[2, 2]` is reported in-domain but `K` is `nan`. Also wrong with `scale=2` on
  the other operand.
- **Fix:** `self.domain.ldotinv(self.scale_mat.T).intersect(other.domain.ldotinv(other.scale_mat.T))`.
- **Resolved:** applied as proposed. Surfaced by the item 26 fix (the union-style
  intersect had hidden it; `test_stack` started failing). Regression test:
  `test_add_domain_matches_K` in `tests/test_mvar_cgfs.py`.

### [x] 15. `from_cgfs` crashes on mixed univariate/multivariate input

- **Where:** `spapprox/cgf_base.py:2048`, `2064`
- **What:** fails when cumulants are already cached and the inputs mix
  dimensionalities.
- **Repro:** `norm()` and `multivariate_norm(dim=2)` with cached cumulants;
  `from_cgfs(a, b)` -> `ValueError: zero-dimensional arrays cannot be concatenated`.
- **Fix:** `np.atleast_1d(cgf.dK0)` and `np.reshape(cgf.d3K0, (d, d, d))`.
- **Resolved:** applied as proposed, plus `np.atleast_2d` on `d2K0` for
  robustness. Regression test: `test_from_cgfs_mixed_dims_cached_cumulants` in
  `tests/test_mvar_cgfs.py` (both orders, compared to analytic cumulants).

### [x] 26. `Domain.intersect` returns a union for like-kind bounds

- **Where:** `spapprox/domain.py:446-495`
- **What:** takes the max of upper bounds and min of lower bounds (reversed).
  NaN entries also drop bounds.
- **Repro:** `1.5 in Domain(l=1).intersect(Domain(l=2))` -> True (expected
  False); same for `g`, `le`, `ge`, and in 2-D.
  `Domain(dim=2, l=[nan, 1]).intersect(Domain(dim=2, l=[1, nan])).l` ->
  `[nan, nan]` (expected `[1, 1]`).
- **Note:** used by univariate `cgf + cgf` (`cgf_base.py:737`); actual impact
  there may be dampened because each component masks its own domain.
- **Fix:** `min`/`np.fmin` for `l`/`le`, `max`/`np.fmax` for `g`/`ge`.
- **Resolved:** applied as proposed via a NaN-aware helper. Regression test:
  `test_intersect` in `tests/test_domain.py`.

### [x] 27. Bound-ordering validation is wrong and inconsistent

- **Where:** `spapprox/domain.py:12`, `46`, `61`
- **What:** the code enforces `l > le > ge > g` while docstring and messages say
  `g > ge > le > l`. Valid combinations are rejected: `Domain(l=1, le=2)`,
  `Domain(l=inf, le=inf)`, and `Domain(le=1, ge=1)` in 1-D (accepted in 2-D,
  where the check is non-strict). Consequently
  `Domain(l=1).intersect(Domain(le=2))` -> `AssertionError`.
- **Fix:** only require upper bounds >= lower bounds, consistently across
  dimensions; fix the docstring.
- **Resolved:** applied as proposed: a single elementwise check (NaN entries
  ignored) for every dimension; equal strict bounds (empty domain) are allowed.
  Regression tests: `test_valid_bound_combinations`,
  `test_invalid_bound_combinations`, `test_intersect_mixed_strictness` in
  `tests/test_domain.py`.

### [x] 28. List bounds are only converted to arrays when several are given

- **Where:** `spapprox/domain.py:62-65`
- **Repro:** `d = Domain(dim=2, l=[1, 2])`: `d + 1` -> `TypeError` (list
  concatenation); `d * 2` -> `AssertionError` (list repeated); `d.l_vect`,
  `d.stack(...)` -> `ValueError`.
- **Fix:** convert outside the `len(specified_bounds) > 1` block.
- **Resolved:** applied as proposed. Regression test:
  `test_single_list_bound_converted_to_array` in `tests/test_domain.py`.

### [x] 29. `Domain.ldotinv` with a 1-D `C` calls `ldot`

- **Where:** `spapprox/domain.py:376-380`
- **Repro:** `1.0 in Domain(dim=2, l=1).ldotinv([2., 3.])` -> True (with `l=5`);
  expected False (`y < 1/3`). The 2-D column form is correct.
- **Fix:** `return self.ldotinv(other[:, None])`.
- **Resolved:** applied as proposed. Regression test:
  `test_ldotinv_vector_matches_column` in `tests/test_domain.py` (compares with
  the definition `C y in D` pointwise).

### [x] 30. `Domain.ldot` ignores negative entries of `C`

- **Where:** `spapprox/domain.py:330-360`
- **What:** the result is not even a superset of the true domain; it can be
  disjoint from it.
- **Repro:** `[0, 0] in Domain(dim=2, l=1).ldot(-np.eye(2))` -> False; true
  domain is `y > -1`.
- **Fix:** route through `ldotinv(inv(C))` when invertible; otherwise combine
  `C+ @ upper` and `C- @ lower` per output component.
- **Resolved:** applied as proposed. The interval path uses the tightest of the
  strict/inclusive bounds per input component and marks an output bound strict
  if any contributing bound is. Regression test: `test_ldot_matches_image` in
  `tests/test_domain.py` (exact for invertible `C`; superset with attained
  bounds otherwise).

### [x] 31. `PartialDerivative` with `acc > 2` always crashes

- **Where:** `spapprox/diff.py:173`
- **What:** grid size is `2*order+1` regardless of `acc`.
- **Repro:** `PartialDerivative(np.exp, 1, acc=4)(0.3)` -> `ValueError`
  (broadcast); `Tressian(..., acc=4)` -> `IndexError`.
- **Fix:** size the grid from `acc` (e.g. `2*((order+1)//2 - 1 + acc//2) + 1`)
  plus one-sided headroom.
- **Resolved:** findiff applies the stencil to the whole grid (forward/backward
  stencils at the edges), which needs `center_half + forward_max` points; the
  half-width is now derived from `fd.coefficients(order, acc)` (at least
  `order`, so `acc=2` grids are unchanged). Regression tests:
  `test_partial_derivative_higher_acc`, `test_tensor_derivatives_higher_acc` in
  `tests/test_diff.py`.

### [x] 32. Default finite-difference step is poorly chosen

- **Where:** `spapprox/diff.py:192`
- **What:** `min(1e-9**(1/n), 1e-4)` gives `h=1e-9` for first derivatives and
  caps third derivatives at `1e-4`.
- **Evidence (exp at 0.3):** d1 error 2.7e-8 (vs 2e-11 at `h=1e-5`); d3 error
  1.6e-4 (vs 3e-7 at `h=1e-3`). Log-sum-exp `Tressian` error 1.9e-4 (vs 1.6e-7);
  under findiff 0.11 one 2-D entry is ~2% off.
- **Fix:** `max(...)`, or `eps**(1/(n+2))` scaling.
- **Findings (left as is, by decision):** `eps**(1/(n+acc))` is much better for
  well-scaled functions (max rel. error, old -> new: d3 exp/poisson/empirical
  `1e-4 -> 2e-7..4e-6`; d1 `~3e-8 -> ~1e-11`), but worse for CGFs evaluated
  close to a domain singularity, where `K` is small and steep: d3 of
  `laplace(scale=3)` at `t=0.2` `1.7e-6 -> 9.4e-5`, `-log(1-t)` at `1-t=0.01`
  `3e-4 -> 1.7e-2`. It also breaks the findiff reference (not the CGF) in
  `test_basic[univariate laplace from multivariate]`. A scale-aware step would
  be needed to win in both regimes.
- **Resolved:** scale-aware default step, `eps**(1/(n+acc)) * L` with `L` the minimum of one
  and the distance to the nearest NaN of `f` along each axis (probed at `t +- 2^-k`).
  Max rel. error, old -> new: d1 exp `2e-8 -> 6e-12`; d3 exp/poisson/empirical/laplace
  `1e-4..7e-4 -> 1e-7..1e-6`; d3 `-log(1-t)` at `1-t=0.01` `3e-4 -> 3e-5`, at `1e-3`
  `3e-2 -> 2e-6`; log-sum-exp `Tressian` `2e-4 -> 3e-7`. A function that is badly scaled
  away from any boundary gets worse (`exp(50t)` d3 `6e-6 -> 3e-4`); CGFs are differentiated
  standardized, and `univariate_empirical` now standardizes its sample (it was off by
  `3e4` in d3 for data with std 0.01, with either step). The probing costs one evaluation of
  `f` at `t +- 1` per axis, plus 53 points per side within distance one of a boundary
  (slow `test_basic` cases with `quad` reference CGFs: up to 4x slower). Regression tests: `test_default_step` in `tests/test_diff.py`,
  `test_univariate_empirical_scale` in `tests/test_cgfs.py`.

### [x] 33. `block_diag_3d` takes its dtype from the first tensor

- **Where:** `spapprox/diff.py:63`
- **Repro:** `block_diag_3d(np.ones((1, 1, 1), int), 0.5 * np.ones((1, 1, 1)))[1, 1, 1]`
  -> 0 (expected 0.5). Lists -> `AttributeError`; no arguments -> `IndexError`.
- **Fix:** `np.result_type(*tensors)` and `np.asarray` on each input.
- **Resolved:** applied as proposed, plus a `ValueError` for no arguments.
  Regression test: `test_block_diag_3d_dtype_and_inputs` in `tests/test_diff.py`.

### [x] 34. Singular-scale range check in multivariate `dK_inv` ignores `loc`

- **Where:** `spapprox/cgf_base.py:1720`
- **Repro:** `(multivariate_norm(dim=2).ldot([[1, 1], [1, 1]]) + [1, 1]).dK_inv([2, 2])`
  -> `[nan, nan]` (a valid `t` exists; works with `loc=0`).
- **Fix:** `np.allclose(scale @ scale_inv @ (x - loc), x - loc)`.
- **Resolved:** applied as proposed. Regression test:
  `test_dK_inv_singular_scale_with_loc` in `tests/test_mvar_cgfs.py`.

### [x] 35. Numerical derivatives use `self.dim` instead of `self.domain.dim`

- **Where:** `spapprox/cgf_base.py:1602`, `1789`, `1853`
- **What:** breaks projections where the underlying dimension differs.
- **Repro:** `M(K=-sum(log(1 - t)), dim=2, domain=...).ldot(np.array([[1., 1.]]))`:
  with findiff, `dK`/`d2K`/`d3K` raise "Dimensions do not match"; with
  numdifftools, `d3K` does.
- **Fix:** pass `self.domain.dim`.
- **Resolved:** applied as proposed for `Gradient`, `Hessian` and `Tressian`.
  Regression test: `test_numerical_derivatives_of_projection` in
  `tests/test_mvar_cgfs.py`.

### [x] 36. `from_cgfs` with only univariate inputs drops keyword arguments

- **Where:** `spapprox/cgf_base.py:1994`
- **Repro:** `from_cgfs(norm(), norm(), d2K0=7 * np.eye(2), numdiff_backend="findiff")`
  -> `d2K0` is `I`, backend `numdifftools`.
- **Fix:** forward the kwargs to `from_univariate`.
- **Resolved:** applied as proposed. Regression test:
  `test_from_cgfs_univariate_forwards_kwargs` in `tests/test_mvar_cgfs.py`.

### [x] 37. Multivariate `add` defaults to `inplace=True`

- **Where:** `spapprox/cgf_base.py:1278`
- **What:** univariate `add` defaults to `False`. `c.add(np.array([1, 1]))`
  mutates `c.loc` and returns `c`; `c.add(other_mcgf)` ->
  `AssertionError: inplace not supported`.
- **Fix:** default `inplace=False`.
- **Resolved:** applied as proposed. Regression test:
  `test_add_not_inplace_by_default` in `tests/test_mvar_cgfs.py`.

### [x] 38. Multivariate + univariate `add` late-binds `self`

- **Where:** `spapprox/cgf_base.py:1332-1341`
- **What:** the lambdas read `self.loc`/`self.scale` at call time, so mutating
  an operand changes an already-built sum.
- **Repro:** `s = a + norm(); s.K([.5, .5])` -> `0.75`; after `a.loc = [10, 10]`
  -> `10.75`.
- **Fix:** capture as lambda defaults, like the multivariate + multivariate
  branch.
- **Resolved:** `loc`/`scale` of both operands are bound at construction and
  passed explicitly (the univariate `other` late-bound too). Regression test:
  `test_add_univariate_binds_operands` in `tests/test_mvar_cgfs.py`.

### [x] 39. `clear_cache` evaluates every property

- **Where:** `spapprox/spa.py:100`
- **What:** `inspect.getmembers` triggers the expensive `_pdf_normalization`
  integration (hangs for `binomial`, item 24) and deletes a user-supplied
  `pdf_normalization`.
- **Fix:** iterate over `vars(self)`.
- **Resolved:** applied as proposed; a user-supplied `pdf_normalization` is
  kept (stored separately and restored). Regression tests:
  `test_clear_cache_does_not_evaluate_properties`,
  `test_clear_cache_keeps_user_pdf_normalization` in `tests/test_spa.py`.

### [x] 40. `fit_ppf` and `fit_saddle_point_eqn` share `_t_cache`

- **Where:** `spapprox/spa.py:486`, `499`, `317`
- **Repro:** `fit_ppf()` then `fit_saddle_point_eqn(num=200)`; `ppf(0.5)` ->
  `ValueError: fp and xp are not of the same length`.
- **Fix:** give the ppf grid its own cache names.
- **Resolved (together with item 7):** ppf grid now lives in `_ppf_t_cache`.
  Regression test: `test_fit_ppf_and_saddle_point_eqn_caches_are_independent`.

### [x] 41. Interpolated `dK_inv` silently clamps outside the fitted grid

- **Where:** `spapprox/spa.py:504`
- **Repro:** `gamma(a=3)`, grid ends at `x=30`; after fitting, `pdf(x=40)` ->
  5.34e-15 vs 3.49e-15 unfitted (50% off).
- **Fix:** `np.interp(..., left=np.nan, right=np.nan)` and fall back to the root
  solver.
- **Resolved:** applied as proposed. Regression test:
  `test_fitted_dK_inv_outside_grid_uses_solver` in `tests/test_spa.py`.

### [x] 42. `laplace().dK_inv(0)` is `0/0`

- **Where:** `spapprox/cgfs.py:231`
- **What:** `cdf(x=0)` and `pdf(x=0)` -> `nan` (cdf should be 0.5); same at
  `x=loc`.
- **Fix:** `x / (1 + sqrt(1 + x**2))` -- stable and 0 at 0.
- **Resolved:** applied as proposed. Regression test:
  `test_laplace_dK_inv_at_mean` in `tests/test_cgfs.py`.

### [x] 67. Analgesia data in the two-sample permutation example has a sign typo

- **Where:** `examples/example_permutation_two_sample.py:74`
- **What:** Class II ends in `10.5`; Robinson (1982, p. 98, Table 2) prints `-10.5`. This is
  why the example misses the published level (see the analgesia item under Applications).
  Exact one-sided level by full enumeration of the 19,448 splits: 0.0440 with `+10.5`,
  0.00591 with `-10.5`, i.e. 0.0118 two-sided, the published 0.012. On the corrected data
  the Skovgaard conditional cdf gives 0.0110 (Booth and Butler 0.011) and the 95% interval
  (1.915, 13.571) against their (1.92, 13.56).
- **Fix:** change the value, drop the note at lines 54-56 of the example, and check the
  example's other printed numbers.
- **Resolved:** the value is `-10.5` and the note is gone. The example now prints 0.012 exact
  and 0.011 saddle point (two-sided), and the intervals (1.88, 13.53) and (1.92, 13.57), as
  published up to 0.01. The other numbers do not use this value.

### [x] 68. `MarginalSaddlePointApprox` normalization is very slow on an infinite support

- **Where:** `spapprox/spa/ratio.py:743-756`, `MarginalSaddlePointApprox._normalization`;
  also `RatioSaddlePointApprox._pdf_normalization` (`ratio.py:481`)
- **What:** `quad` over `(-inf, inf)` follows the continuation out to huge `|y1|`. For the
  Daniels and Young (1991) normal-mixture `lambda` marginal, `pdf(normalize_pdf=True)` ran
  over 10 minutes; with `support=(-6, 6)` it takes 12 s. The ratio density of Daniels (1954)
  Ex. 9.1 takes 7-9 s with one Python call per point; with `definite_pair=(np.inf, 1)` it
  could integrate over `(0, inf)` only.
- **Fix:** find the effective support first (where the log density drops below a threshold)
  and integrate there, vectorized.
- **Resolved:** `_outward_masses` integrates over panels that double in width from `alpha`
  outwards, and stops where a panel is negligible or, for a power tail, where the rest is a
  geometric series. The saddle point solver is a damped Newton method that fails fast, and the
  continuation no longer retries the full step after each halving. The `lambda` marginal takes
  10-20 s on the infinite support. `RatioSaddlePointApprox` still uses `quad` (0.2-2 s),
  now in units of the spread around the center: with a narrow peak far from 0 it missed the
  peak and returned 0. Tests: `test_normalize_*` in `tests/test_marginal.py`,
  `test_normalization_narrow_peak_away_from_zero` in `tests/test_ratio.py`.

### [x] 69. `MarginalSaddlePointApprox._solve` can land on a maximum

- **Where:** `spapprox/spa/ratio.py:657`
- **What:** it root-finds the stationarity condition in the nuisance variable. When the
  inner function has two wells, e.g. the Daniels and Young (1991) mixture with `c = 2` and
  `s <= 1.7`, it finds the stationary point at `lambda = 0`, which is a maximum, and the
  Laplace marginal of `s` comes out NaN at those six points. NaN is better than the paper's
  silent half value, but there is no integrated backend to fall back on.
- **Fix:** minimize instead of root finding (check the second derivative), or offer a
  `backend="integrate"` for the marginal.
- **Resolved:** `pdf`, `cdf` and `ppf` take `backend="integrate"`, which integrates the joint
  density over `y_2` and reproduces the integrated columns of Tables 2 (a) and (b) up to 5e-4.
  With the default `"laplace"`, points where the solution is a maximum use it too, with a
  `RuntimeWarning`. Minimizing instead does not help: near the split the Laplace value is up to
  twice too large, below it about half. Tests: `test_two_peaks*`, `test_integrate_student_t*`.
- **Follow-up, resolved:** if the peaks differ in height, the Laplace backend followed one of them
  without noticing the other, and `"integrate"` missed a peak beyond a gap where the integrand is
  below `exp(-40)` of the first: 60 times too low for a mixture of `N(-4, 1)` and `N(4, 1)` with
  weights 0.4 and 0.6. Both now look for peaks on a grid of plausible `y_2` (`_scan`, `_second_peak`).
  Laplace integrates where the other peak is at least `exp(-5)` times as high. The normalization
  takes up to twice as long. Tests: `test_unequal_peaks`, `test_peaks_beyond_a_gap`.
- **Follow-up, resolved:** for those unequal mixtures the normalizing integral took minutes, see item 79.

---

## Low severity / robustness

### [x] 70. Bare assertions without a message

- `spapprox/spa/univariate.py:264`: `_integrate_pdf` raises `AssertionError: ()` when the
  integrand is NaN, e.g. `K = log(sinh t / t)` given alone, NaN at `t = 0`, so the default
  normalized pdf of a mean of uniforms fails without a hint.
- `spapprox/cgf_base.py:176`: `assert isinstance(domain, Domain)`; passing a lambda as
  `domain` gives an empty `AssertionError`.
- **Fix:** raise `ValueError`/`TypeError` with a message.
- **Resolved:** both raise with a message, and so do the other checks of user input that had
  none: neither `x` nor `t` given, a `cgf` of the wrong type, `q` outside `[0, 1]`, a bad
  `sample_size`, `loc`/`scale` or `decimals`, a derivative of something not callable. The bare
  assertions left guard internal invariants, or `None` as an operand in `domain.py`. Tests:
  `tests/test_error_messages.py`.

### [x] 71. `partial_expectation` diverges at an atom at the end of the support

- **Where:** `spapprox/spa/univariate.py`, `_tilted_tail_expectation`
- **What:** the same breakdown as item 66, which was fixed for `cdf` only.
- **Repro:** for the statistic of item 66, `partial_expectation(x=a.sum(), tail="upper")` is
  172.7 and 1.08 at `a.sum() - 1e-6`; the exact value just below the maximum is
  `a.sum() / 512 = 0.0309`.
- **Fix:** use the atom at the end of the support, and a bound near it.
- **Resolved:** exact at and beyond a finite end (`_partial_expectation_at_ends`): 0, the mean,
  or the lower end times its atom. Elsewhere `_bound_partial_expectation` splits the value into
  `x P(X > x)` and the mean excess over `x`. The probability is capped as in `cdf`; the excess
  is kept between 0 and bounds from the Chernoff argument and from the support, so that the mean
  of `X` on either side of `x` stays inside the support. Only impossible values change. For
  `gamma(0.1)` this also removes negative values of the lower tail over its whole lower half.
  For a coarse discrete variable the bounds can move a value slightly away from the exact one,
  where the continuous formula underestimates the probability. `expected_shortfall` bounds only
  the excess, as its quantile solves the formula for the probability. Regression tests in
  `tests/test_support_ends.py`.

### [x] 72. `inverse_gaussian` accepts negative `x`

- **Where:** `spapprox/cgfs.py`, `inverse_gaussian`
- **What:** its `dK_inv` gives the same saddle point for `x` and `-x`, so the cdf at -1 equals
  that at 1. `support()` returns `(-inf, inf)` instead of `(0, inf)`: `K'` tends to 0 like
  `|t|^(-1/2)`, too slowly to be recognized as converging.
- **Repro:** `UnivariateSaddlePointApprox(inverse_gaussian(1)).cdf(x=-1.0)` gives 0.699.
- **Fix:** return NaN for `x <= 0` in `dK_inv`, and let a cgf declare its support.
- **Resolved:** `dK_inv` returns NaN for `x <= 0`. Instead of a declared support, `_dK_limit`
  now doubles `t` up to 120 times rather than 60, which is enough to recognize a limit
  approached like `|t|^(-1/2)`. That also covers cgfs derived from this one: for a sum, a
  marginal, `ldot` or `size_biased`, `cdf(x=-1.0)` raised "Could not find valid lb".
  Regression tests in `tests/test_support_ends.py`.

### [x] 73. The Lugannani-Rice cdf leaves [0, 1] at and above the mean of a very skewed variable

- **Where:** `_bound_cdf` in `spapprox/spa/univariate.py`, `_chernoff_cap` in `spapprox/spa/base.py`
- **What:** at the mean the formula gives `1/2 + rho3 / (6 sqrt(2 pi))`, with `rho3` the
  skewness, which exceeds 1 for `rho3 > 7.52`: `inverse_gaussian(mu)` with `mu > 6.3`,
  `gamma(a)` with `a < 0.07`. The Chernoff bound caps the tail in the direction of `t` from
  above only. Above the mean the upper tail is negative, so the cap does nothing, and the cdf
  stays above 1. Just below the mean it is capped at 1, also far off. `order=2` gives the same
  values above the mean and negative ones at the mean itself.
- **Repro:** `UnivariateSaddlePointApprox(inverse_gaussian(100)).cdf(x=100.0)` gives 2.495 and
  `cdf(x=100.0, tail="upper")` -1.495; exact 0.929 and 0.071. With `order=2` the cdf is -47.4.
  `gamma(0.01)` at its mean gives 1.830; exact 0.960.
- **Fix:** keep the result in [0, 1], perhaps by falling back on `backend="BN"` where
  Lugannani-Rice leaves it. That stays a probability in these cases, but is still off: 0.943
  for `inverse_gaussian(10)` at its mean, exact 0.822.
- **Resolved:** `_chernoff_cap` replaces values outside [0, 1] by the Barndorff-Nielsen ones, also
  just below the mean, before it applies the bound; `_batched_cdf` of the mixtures does the same,
  and so does `ExtendedEmpiricalSaddlePointApprox`, whose cdf reached 18 for a sample with an outlier.
  Clipping to [0, 1] would give an upper tail of 0 at the mean. `partial_expectation` takes the
  same probability: its upper tail was negative from the mean on (-149.5 for
  `inverse_gaussian(100)` at its mean). Possible values are not changed, so the cdf jumps down
  where the formulas change over, by at most 0.115 in the cases tried; `backend="BN"` does not.
  Regression tests in `tests/test_support_ends.py`. What is left is item 74.

### [x] 74. Possible but inaccurate cdfs of very skewed variables, above all with `order=2`

- **Where:** `cdf(order=2)` and `partial_expectation(order=2)` in `spapprox/spa/univariate.py`
- **What:** values inside [0, 1] are kept, however far off. The second-order term is large for a
  very skewed variable, also well above the mean.
- **Repro:** `UnivariateSaddlePointApprox(inverse_gaussian(10)).cdf(x=50.0, order=2)` gives 0.558;
  exact 0.956. It breaks Markov's inequality `P(X >= x) <= mu / x` for a positive variable, and
  `partial_expectation(x=50.0, tail="upper", order=2)` is 22.1, above the mean of 10.
- **Fix:** perhaps fall back on order 1 where the second-order term is not small, or bound the
  probability by the mean and the ends of the support, as Markov's inequality does.
- **Resolved:** `_order2_unreliable` in `spapprox/spa/base.py` picks the first-order value, for
  `cdf`, `partial_expectation` and `_batched_cdf` of the mixtures, where the second-order term
  exceeds half the probability of the smaller tail (the larger of `Phi(-|w|)` and the first-order
  value), or where `|kappa| > 1/2`. The bound 1/2 comes from 27 distributions (inverse Gaussian,
  gamma, Poisson, noncentral chi-square, binomial, negative binomial): between 0.3 and 0.6 it
  hardly matters, and the largest error of order 2 falls from 0.60 to 0.29, that of order 1. It
  changes nothing for the milder ones. The repro gives 0.994: still 0.04 off, as the first order
  is rough there too. The partial expectation is 10, exact 5.3. Regression tests in
  `tests/test_support_ends.py`. What is left is item 78.

### [x] 76. The pdf at the smallest or largest observation is an arbitrary number

- **Where:** `spapprox/spa/univariate.py`, `UnivariateSaddlePointApprox.pdf`
- **What:** with a `univariate_empirical` cgf, also of a sample mean, `pdf(x)` exactly at an end
  of the sample returned the density where the solver happened to stop, e.g., 58,812 for the
  sample 1, 2, 4, 7.5 at 1, and -2.8e15 with `order=2`. There is no saddle point at an end, and
  the density grows without bound towards one with an atom. For the other cgfs the solver fails
  there and the value was NaN already. Found while turning Fasiolo et al. (2018) into a skill.
- **Resolved:** `fillna` (NaN by default) at a finite end of the support, up to rounding; `cdf`
  gives the probability of the atom. Test: `test_pdf_at_support_ends` in
  `tests/test_support_ends.py`.

### [x] 77. The normalized second-order pdf fails for the mean of a sample

- **Where:** `spapprox/spa/univariate.py`, `UnivariateSaddlePointApprox._integrate_pdf`
- **What:** `UnivariateSaddlePointApproxMean(univariate_empirical(x), 5).pdf(v, order=2)` raises
  "its integral is inf" for 50 exponential draws, and gives a normalizing constant of -2.3e13
  for 20 normal draws (`np.random.default_rng(3)`, the exponential sample drawn first), so the
  density comes out as -3e-14. Presumably the second-order terms diverge towards the atoms at
  the ends. `normalize_pdf=False` works.
- **Fix:** perhaps stop the integral where the second-order term is no longer small.
- **Resolved:** the relative correction diverges towards the atoms faster than the density
  vanishes: -1e43 against 1e-32. `_second_order_factor` uses the first-order density where it
  exceeds 0.5 in absolute value, the bound that `cdf(order=2)` has (`_order2_unreliable`), in
  `pdf` too, so the unnormalized density is no longer negative there. The constants of the repro
  are 1.0000 and 1.0018. Tests in `tests/test_order2_pdf.py`.

### [x] 78. Quantiles of very skewed variables are far off

- **Where:** `ppf` and `expected_shortfall` in `spapprox/spa/univariate.py`
- **What:** they invert the formula itself (`_smooth_cdf`), without the corrections of `cdf`
  (items 73 and 74), as a root finder cannot handle a jump. Where the formula rises above 1 before
  the mean, the quantile comes out far too low.
- **Repro:** `UnivariateSaddlePointApprox(inverse_gaussian(10)).ppf(0.99)` gives 4.97; exact 146.6.
  After `fit_ppf()`, which uses the Barndorff-Nielsen cdf there, 33.9. `gamma(0.05)` raises "cdf
  is assumed to be increasing".
- **Fix:** invert the Barndorff-Nielsen cdf where the Lugannani-Rice one is not increasing within
  [0, 1], or raise.
- **Resolved:** `_ppf_backend` checks the formula on a grid of `t`, and picks the Barndorff-Nielsen
  one for all quantiles of the variable if Lugannani-Rice fails and that one does not; with a
  warning that the result is rough. From `inverse_gaussian(3)` and `gamma(0.08)` on. The quantile
  of the repro is 33.9, still far below 146.6: no formula here is accurate for such a variable. With
  that quantile the partial expectation gave an expected shortfall of -494 (exact 249), so
  `_mean_beyond` averages the quantiles beyond the level instead: 95.9. `backend="Gordy"` gives
  604, and is kept above the quantile. Tests in `tests/test_skewed_quantiles.py`. What is left is
  item 80.

### [x] 80. Quantiles near an atom at an end of the support are wrong, fail or hang

- **Where:** `_ppf_t` in `spapprox/spa/univariate.py`, without `delta`
- **What:** near an end with an atom both cdf formulas turn around, so the root finder can stop at
  the wrong end, find no bracket, or search forever. Not only for skewed variables.
- **Repro:** `ppf(0.99)` of `univariate_empirical([1, 2, 4, 7.5, 8])` gives 1.0 and `ppf(0.01)` gives
  8.0; `ppf(0.1)` raises an `AssertionError`. `bernoulli(0.5)`: 0.0007 and 0.9993.
  `compound_poisson(0.5, exponential())` does not return for `ppf(0.5)`.
- **Fix:** invert the cdf with the bounds of `_bound_cdf`, its running maximum as in `fit_ppf`, and
  return the end of the support where the atom covers the level.
- **Resolved:** `_bounded_quantile` does so, with the crossing nearest to the mean where a hump next
  to the atom gives more than one, and a warning there. `expected_shortfall` is exact where the
  quantile is an end, and a value that the quantile, the mean or the support rules out is replaced.
  The repro gives 1.0, 1.0 and 8.0 for 0.01, 0.1 and 0.99. Two more faults found on the way:
  `_end_atom` missed an atom whose limit converges slowly, so `cdf(0)` of the compound Poisson was 0
  instead of 0.607; and since item 78 `compound_poisson(5, exponential())` was taken for a very
  skewed variable. With `delta` nothing changed. Tests in `tests/test_atom_quantiles.py`.

### [x] 79. `MarginalSaddlePointApprox` normalizes very slowly for unequal normal mixtures

- **Where:** `spapprox/spa/ratio.py`, `MarginalSaddlePointApprox._path`, called by `_masses`
- **What:** for the standard deviation of a sample of 10 from `0.4 N(-2, 1) + 0.6 N(2, 1)`
  (`standard_deviation(2.0, p=0.4)` in `tests/test_marginal.py`), `pdf(normalize_pdf=True)` and
  `cdf(backend="integrate")` take minutes. A stack trace shows the continuation from `alpha`
  still solving on the panel that runs down to 0. Not new in 26.12.81.
- **Fix:** perhaps the solution that is followed ends on the way to 0, and each point beyond it
  repeats the 40 halvings of the step; not confirmed. Then stop following it after a failure, or
  start again from a peak that `_scan` finds.
- **Resolved:** three causes. (1) The Laplace density jumps where the integral takes over, from
  0.0995 to 0.122 at 1.2955, and diverges there as an inverse square root for equal weights;
  `_adaptive_gauss` halved its interval 20 times around that point. It now splits there
  (`regime`). (2) Close to 0 rounding errors of the numerical derivatives of `g`, times a large
  `t`, kept `_solve` from converging, and `_path` went on with ever smaller steps, each of which
  succeeded in the end. `_solve` accepts a solution at roundoff, and `_path` gives up after 200
  failures. (3) Much time went to points with a negligible density: the panels now halve towards
  a finite end at which the density vanishes. 20-40 s instead of minutes, and the same for
  equal weights, with peaks further apart (`c = 4`) up to 80 s. What is left is the integral over
  `y_2`, about 1-10 s per 32 points. Tests: `test_normalize_unequal_mixture` and the four
  before it in `tests/test_marginal.py`.

### [x] 81. The bivariate `"KL"` cdf is off just inside the domain boundary

- **Where:** `spapprox/spa/multivariate.py`, `BivariateSaddlePointApprox._kl_cdf`
- **What:** it blends the two orders of integration by weight and leaves one out only if it is
  NaN, i.e., if it needs `K` outside its domain. Just inside the boundary the order still has a
  value, but a bad one, and it can get most of the weight. No warning.
- **Repro:** two quadratic forms in 9 standard normals, with an exact cdf (chi-square times F):

  ```python
  def approx(t1, t2):
      A = [np.eye(9) / t1, np.diag([1 - t2] * 8 + [1.0])]
      return BivariateSaddlePointApprox(multivariate_quadratic_form(A, c=[-10, 0]))


  def exact(t1, t2):
      return stats.chi2.cdf(10 * t1, 9) * stats.f.cdf((t2 - 1) * 8, 1, 8)
  ```

  `approx(0.5, 1.3).cdf([0, 0])` gives 0.1793; exact 0.1392, `"Kolassa"` 0.1365. The two orders
  give 0.1389 and 0.1898. At `(0.5, 1.32)` it is 34% too high; at `(0.5, 1.35)`, where the bad
  order is NaN, it is right (0.1433, exact 0.1437). Found while turning the thesis of Jeganathan
  (2016) into a skill.
- **Fix:** perhaps lower the weight of an order as its nested saddle point nears the boundary, or
  leave it out there.
- **Resolved:** the first. The variance blows up at the boundary, so the weight of an order is
  multiplied by `min(1, r)^3`, with `r` the variance at the saddlepoint over that at the point
  `(t_1, 0)` or `(0, t_2)` where the order evaluates `K`, see `_order_reliability` in
  `spapprox/kl.py`. The general `"KL"` cdf does the same for its nested minimizers. Where only one
  order exists, nothing changes. Test: `test_kl_cdf_order_near_domain_boundary` in
  `tests/test_spa.py`.

### [x] 82. The bivariate `"KL"` cdf raises on the domain boundary

- **Where:** `_mvn_logtail` in `spapprox/mvn.py`, called for `_kl_cdf` in
  `spapprox/spa/multivariate.py`
- **What:** where one order of integration needs `K` on the boundary of its domain, up to
  rounding, the cdf raises `LinAlgError: Matrix is not positive definite`, although the other
  order is fine.
- **Repro:** `approx(0.7, 2.0).cdf([0, 0])`, with `approx` of item 81; exact 0.3548, `"Kolassa"`
  0.3517. At `(0.7, 2.01)` it gives 0.3546, exact 0.3550.
- **Fix:** perhaps treat the error as NaN, so that `_kl_cdf` leaves the order out. Best done
  together with item 81.
- **Resolved:** as proposed, in `_kl_tail`; the general `"KL"` cdf already did so. Test:
  `test_bvar_kl_cdf_on_domain_boundary` in `tests/test_spa.py`.

### [x] 75. The normalized pdf of a chi-square(1) is negative

- **Where:** `spapprox/spa/univariate.py`, `UnivariateSaddlePointApprox._integrate_pdf`
- **What:** `chi2(1)` at `x=1` gives -3596, exact 0.242. The density is infinite at 0, so the
  inferred range of `t` is -7e7 to 0.48, and `quad` over it misses the mass around `t = 0`: the
  normalizing constant is -8e-5 instead of 1.166. The same for `gamma(a)` with `a < 1` (0.5,
  0.1), scaled and shifted versions, and `order=2`; `chi2(2)` and up were fine.
- **Resolved:** beyond 32 / standard deviation the integral runs over `log|t|`, without the
  location, which would cancel in the exponent with a rounding error. Exact up to 1e-6. Test:
  `test_normalized_pdf_infinite_at_end_of_support` in `tests/test_spa.py`.
- **Follow-up, resolved:** for a very skewed variable (`gamma(a)` with `a` of 0.07 or less,
  `inverse_gaussian(mu)` with `mu` of 4 or more) `infer_t_range` raised a `ValueError`, as the
  saddle point cdf exceeds 1 at its first bounds. It now uses the Chernoff bound on the tails
  there. The normalized pdf is exact up to 1e-7 down to `a = 0.05`, and 2e-5 off at 0.03. For
  `a = 0.01` the range would have to exceed the largest float: a warning, and 3% off. `fit_ppf`
  adds points equally spaced in `log|t|`: before, the median of `gamma(0.1)` came out as 1e-42.
  Tests: `test_normalized_pdf_very_skewed`, `test_fit_ppf_wide_t_range` in `tests/test_spa.py`.

### [x] 64. Univariate cdf is inaccurate near the mean after `fit_saddle_point_eqn`

- **Where:** `spapprox/spa.py`, `UnivariateSaddlePointApprox._dK_inv`
- **What:** after `fit_saddle_point_eqn`, the saddle point is linearly interpolated and is
  slightly off (about 2e-5 for `gamma(a=3)`). Close to the mean, where t is small, the
  Lugannani-Rice cdf amplifies this: the relative error rose from 6e-5 to 0.13 at `x = 3.025`.
  Found by a speed comparison with saddlepoint-expansions.
- **Fixed:** as for the multivariate class (item 60), the interpolated t is polished by up to
  five Newton steps, and the root solver is used where the residual stays large. Regression
  test: `test_fit_saddle_point_eqn_polishes_interpolation_near_mean` in `tests/test_spa.py`.

### [x] 63. pdf normalization fails for a cgf with only numerical derivatives near a domain bound

- **Where:** `spapprox/spa.py`, `UnivariateSaddlePointApprox._pdf_normalization`
- **What:** the tail integral runs up to the domain bound, where numerical derivatives
  (both backends) break down, so the integral is not finite and the assertion fails.
- **Repro:** `UnivariateSaddlePointApprox(UnivariateCumulantGeneratingFunction(K=lambda t:
-np.log1p(-t), domain=Domain(l=1))).pdf(t=0.5)` raises `AssertionError`. With the analytic
  derivatives (`exponential()`) it works.
- **Cause:** numdifftools steps across the bound, so `d2K` is NaN there and the integrand is
  `0 * NaN`.
- **Fixed:** the tail integrals (beyond where the cdf reached 0 or 1) treat NaN as 0; the bulk
  integral stays strict. Regression test:
  `test_pdf_normalization_numerical_derivatives_near_domain_bound` in `tests/test_spa.py`.

### [x] 43. `ndarray * Domain` is hijacked by numpy

- **Where:** `spapprox/domain.py:304-308`
- **Repro:** `type(np.array([2, -1]) * Domain(dim=2, l=1))` -> `ndarray` (object
  array of Domains). `Domain * array` is fine.
- **Fix:** `__array_ufunc__ = None` on the class.
- **Fixed:** Regression test: `test_ndarray_times_domain` in `tests/test_domain.py`.

### [x] 44. Plain lists rejected for `Domain` vector add/mul

- **Where:** `spapprox/domain.py:197-208`, `237-245`
- **Repro:** `Domain(dim=2, l=1) + [1, 2]` -> `ValueError`.
- **Fix:** `is_list_like` + `np.asarray`.
- **Fixed:** List-likes are converted with `np.asanyarray`; `Domain - list` fixed too. Regression
  test: `test_domain_list_add_mul` in `tests/test_domain.py`.

### [x] 45. A list `h` breaks `PartialDerivative`

- **Where:** `spapprox/diff.py:225`
- **Repro:** `PartialDerivative(lse, 1, 1, 0, h=[1e-3] * 3)(t0)` -> `ValueError`.
- **Fix:** use `self._h_vect`.
- **Fixed:** Grid construction and domain shifts now use `_h_vect`. Regression test:
  `test_partial_derivative_vector_h` in `tests/test_diff.py`.

### [x] 46. All-zero derivative orders crash

- **Where:** `spapprox/diff.py:192`
- **Repro:** `PartialDerivative(f, 0)` -> `ZeroDivisionError`.
- **Fix:** validate `sum(orders) >= 1`.
- **Fixed:** `orders` must be non-negative with at least one positive order. Regression test:
  `test_partial_derivative_invalid_orders` in `tests/test_diff.py`.

### [x] 47. `type_wrapper` breaks on keyword arguments

- **Where:** `spapprox/util.py:35`
- **Repro:** `Domain(l=1).is_in_domain(t=0.5)` -> `IndexError`.
- **Fix:** fall back to `kwargs` by parameter name.
- **Fixed:** Falls back to the keyword argument with the decorated parameter's name. Regression
  test: `test_is_in_domain_keyword_argument` in `tests/test_domain.py`.

### [x] 48. Multivariate `cgf - list` fails

- **Where:** `spapprox/cgf_base.py:216`
- **What:** `-1 * other` on a list yields `[]`.
- **Repro:** `multivariate_norm(dim=2) - [1., 2.]` -> `AssertionError`.
- **Fix:** `self.add(-np.asanyarray(other))`.
- **Fixed:** Regression test: `test_multivariate_list_and_numpy_scalar_algebra` in
  `tests/test_mvar_cgfs.py`.

### [x] 49. NumPy scalars rejected in CGF algebra

- **Where:** `spapprox/cgf_base.py:676`, `757`, `1304`, `1427`
- **Repro:** `norm() + np.int64(2)`, `norm() * np.float32(2)` -> `ValueError`.
- **Fix:** `numbers.Real` / `pd.api.types.is_number`.
- **Fixed:** NumPy scalars and 0-d arrays are unwrapped to Python scalars (`_unwrap_scalar`).
  Regression tests: `test_numpy_scalar_algebra` in `tests/test_cgfs.py`,
  `test_multivariate_list_and_numpy_scalar_algebra` in `tests/test_mvar_cgfs.py`.

### [x] 50. Unformatted error message and list `loc` rejected

- **Where:** `spapprox/cgf_base.py:928`
- **Repro:** `M(K=..., dim=2, loc=[1., 2.])` -> message
  `"...vector of length {self.dim}"`.
- **Fix:** add the `f` prefix; `np.asanyarray(loc)` before validation.
- **Fixed:** The multivariate `loc` and `scale` setters convert to arrays before validation.
  Regression test: `test_multivariate_list_loc` in `tests/test_mvar_cgfs.py`.

### [x] 51. `univariate_empirical` overflows

- **Where:** `spapprox/cgfs.py:273`, `281`
- **Repro:** data `[1000, 1001, 1003]`: `K(1)` -> `inf` (true 1002.07),
  `dK(1)` -> `nan`.
- **Fix:** logsumexp / max-shifted softmax.
- **Fixed:** Regression test: `test_univariate_empirical_no_overflow` in `tests/test_cgfs.py`.

### [x] 52. `ppf(0)` / `ppf(1)` return arbitrary finite values

- **Where:** `spapprox/spa.py:315`, `361-380`
- **Repro:** `norm()`: `ppf(0.)` -> -64, `ppf(1.)` -> 16.
- **Fix:** return the support bounds (e.g. `-inf`/`inf`).
- **Fixed:** `ppf(0)` and `ppf(1)` return `support()`, the limits of `K'(t)` at the bounds of
  the domain of `K`, found by stepping `t` geometrically towards each bound (Aitken
  extrapolated), e.g. `(0, inf)` for `gamma`, `(min(x), max(x))` for `univariate_empirical`.

### [x] 53. pdf normalization over a truncated `t` range biases exact cases

- **Where:** `spapprox/spa.py:248`
- **What:** normalized `norm` pdf has relative error +1e-4.
- **Fix:** tighter tolerance or integrate over the full domain.
- **Fixed:** The tail beyond the inferred `t` range is now integrated up to the domain bound on
  each side where the cdf reached 0/1 (lattice tails stay excluded). The remaining
  exponential bias came from `_spapprox_pdf` treating `d2K < 1e-8` as zero (via
  `np.isclose`), which also made the pdf `nan` everywhere for small scales, e.g.
  `norm(scale=1e-5)`; it now requires `d2K > 0`. Regression test:
  `test_normalized_pdf_exact` in `tests/test_spa.py`.

### [x] 54. _Suspected:_ `K` returning shape `(1,)` breaks multivariate `loc`

- **Where:** `spapprox/cgf_base.py:1554`
- **Repro:** `M(K=lambda t: np.atleast_1d(np.sum(t**2) / 2), dim=2, loc=[1, 2]).K([1, 1])`
  -> `ValueError: shapes (2,1) and (2,) not aligned`.
- **Fix:** `val += np.dot(t, loc)`. Arguably user error; decide on the contract.
- **Fixed:** Contract: a shape `(1,)` return for a single point is accepted and treated as
  a scalar, i.e., `K` squeezes it and the `loc` term is now `np.sum(loc * t)`. Derivatives,
  `dK_inv`, `ldot`, marginals and the pdf were checked to match a scalar-returning `K` on
  both backends. Regression test: `test_multivariate_K_returning_shape_one` in
  `tests/test_mvar_cgfs.py`.

### [x] 55. README and config drift

- `README.md:49`: example uses `spa.SaddlePointApprox`, which doesn't exist
  (should be `UnivariateSaddlePointApprox`).
- `README.md:65`: optional dependencies omit `findiff`.
- `README.md:67-77`: mismatched code fences; refers to `setup.py`.
- `pyproject.toml:14`: ruff comment claims "bugbear, isort", but only `E/F/W`
  are selected.
- **Fixed:** All four points fixed.

### [x] 57. Multivariate CGFs handle wrongly shaped points inconsistently

- **Where:** `spapprox/cgf_base.py`, `MultivariateCumulantGeneratingFunction.K`, `dK`,
  `d2K`, `d3K`, `dK_inv`
- **What:** a point is a vector of length `dim`, also for `dim=1`, but this was not
  enforced. For `dim=1`, a `(3,)` input made `K` return `[14, 14, 14]` (treated as one
  3-vector), `dK` treat it as 3 points, and `d2K` crash. A scalar `x` in `dK_inv` crashed
  (`dim=1`) or raised an `AssertionError` (`dim=2`).
- **Fixed:** `_validate_points` broadcasts scalars to a point and raises a `ValueError`
  for any other shape whose last axis does not match the dimension. Regression test:
  `test_multivariate_point_shapes` in `tests/test_mvar_cgfs.py`.

### [x] 58. Univariate `dK_inv` fails at the end of its initial bracket

- **Where:** `spapprox/cgf_base.py`, `UnivariateCumulantGeneratingFunction.dK_inv`
- **What:** when `x` equals `dK` at an end of the initial bracket, the bracket expansion
  stopped on equality, after which the strict bracket assertion failed. Hit by
  `fit_saddle_point_eqn`/`fit_cdf`, whose grid ends are `dK` at the inferred `t` range.
- **Fixed:** the expansion continues only while `x` lies strictly outside the bracket.
  Regression test: `test_dK_inv_at_initial_bracket_end` in `tests/test_cgfs.py`.

### [x] 61. Vector estimating equation solver stalls near the minimum

- **Where:** `spapprox/spa.py`, `MultivariateEstimatingEquationSaddlePointApprox._solve`
- **What:** close to the minimum, the Newton decrement (e.g. 1e-16) is below the
  resolution of the objective, so the Armijo test fails by roundoff and backtracking shrinks
  the step until it no longer moves the iterate. The solver then stalled for all iterations
  and `pdf` returned NaN, for about 0.5% of points in the bootstrap of a vector mean.
  Whether a given point stalls depends on roundoff, which made
  `test_vector_estimating_equation_mean_cut` fail intermittently in CI.
- **Fixed:** below a decrement of 1e-10, full Newton steps are taken without line search,
  until the decrement stops decreasing. Regression test:
  `test_vector_estimating_equation_newton_roundoff` in `tests/test_spa.py`.

### [x] 59. Bivariate `"KL"` cdf fails close to the domain boundary

- **Where:** `spapprox/spa.py`, `BivariateSaddlePointApprox._kl_cdf`
- **What:** for `from_univariate(gamma(a=3), gamma(a=2)).ldot([[1, 0], [0.5, 1]])`,
  the `"KL"` cdf is NaN or far outside `[0, 1]` (e.g. -4.24, -12.45) at valid points in the
  support whose saddlepoint has `t1 >~ 0.97`, near the boundary `t1 < 1`, e.g.
  `x = (4.325, 3.025)`. `"Kolassa"` is fine there. `fit_cdf` treats such values as failures
  and fills them from the neighbours.
- **Fix:** the prefactor exp(b'A^{-1}b/2) overflowed while the normal tail probability T
  underflowed to 0, so the cubic correction, a near-total cancellation, was garbage.
  `_bvn_tail_derivatives` now takes a `logscale` and computes T and its derivatives in log
  space (T via `_mvn_logtail` for large scales), and `_kl_tail` passes the log prefactor.
  Close to the boundary, KL is now within about 0.02 of `"Kolassa"` and Monte Carlo.
  Regression test: `test_bvar_kl_cdf_near_domain_boundary`.

### [x] 60. Bivariate `"Wang"` cdf raises for a dependent gamma

- **Where:** `spapprox/spa.py`, `BivariateSaddlePointApprox._wang_cdf`
- **What:** for the cgf of item 59, `cdf(x=[[2, 3], [4, 5]], backend="Wang")` raises
  `AssertionError: Something is wrong`. `"KL"` and `"Kolassa"` give 0.21 and 0.68.
- **Correction:** on a fresh object it works; it raised after a coarse
  `fit_saddle_point_eqn` (e.g. `num=8`), because `_dK_inv` returned linearly
  interpolated saddlepoints that were far off (t = -4.6 instead of 0.08), so that x was not
  the gradient at t. `"KL"` and `"Kolassa"` silently gave wrong values there.
- **Fix:** `MultivariateSaddlePointApprox._dK_inv` polishes the interpolated t by up to five
  Newton steps, and solves directly, starting from it, where the residual stays large.
  Regression test: `test_bvar_fit_saddle_point_eqn_polishes_interpolation`.

### [x] 62. Multivariate `cdf(..., delta=...)` is forwarded to the root finder

- **Where:** `MultivariateSaddlePointApprox.cdf` / `BivariateSaddlePointApprox.cdf`, which take
  `**solver_kwargs` but have no `delta`, unlike the univariate and conditional cdfs.
- **What:** `delta=1` ends up in `dK_inv`. For `from_univariate(poisson(3), poisson(4))` at
  `x=(2, 3)`, `"KL"` and `"Wang"` raise "Failed to solve the saddle point equation", and
  `"Kolassa"` returns `nan`: the message hides the real cause.
- **Fix:** `cdf` and `fit_cdf` take an explicit `delta=None` and raise a clear
  `NotImplementedError` otherwise, until the lattice cdf below is implemented. Regression test:
  `test_mvar_cdf_rejects_delta`. The bivariate `"KL"` cdf now supports `delta` (see the lattice
  items), and so do `"Kolassa"` in any dimension, `"Wang"`, and `fit_cdf`.

---

## Findings from the docstring pass

Spotted while documenting the public API (first release plan, item 3).

- [x] `bivariate_gamma.dK` (`cgfs.py`) has unreachable code after a `return`: removed.
- [x] The `bivariate_gamma` docstring cites "Huzurbazar (2012)" with the title of Butler's book:
      reference removed.
- [x] `MultivariateCumulantGeneratingFunction.d3K` is findiff-only, whatever `numdiff_backend` is:
      the numdifftools backend now takes the Jacobian of `d2K`. Regression test:
      `test_d3K_numerical_backends` in `tests/test_mvar_cgfs.py`.
- [x] `from_univariate` asserts at least one cgf, but its message says "at least 2": message fixed.
- [x] `loc_vect` does not cache its result when `loc` is a 1-d array: now cached.
- [x] `_get_scale_mat_inv` uses `self.scale_inv` instead of its `scale_inv` argument in the
      1-d branch: fixed (latent, the only caller passes no argument). Regression test:
      `test_get_scale_mat_inv_uses_argument`.
- [x] Univariate `d2K`/`d3K` accept a `loc` argument and ignore it: not a bug, derivatives of
      order two and higher do not depend on the location (documented as such).
- [x] `fit_ppf` solves `dK_inv` on its x grid, where the t grid would avoid root finding: it now
      uses `_dK_inv`, which reuses a fit of the saddle point equation when there is one.

## Findings from the literature check (2026-12)

Found while turning eleven papers into skills in the `literature_skills` repository and
checking their tables against spapprox: Reid (1988), Daniels (1954), Lugannani and Rice
(1980), Daniels (1987), Robinson (1982), Feuerverger (1989), Monti and Ronchetti (1993), Wang
(1990, resampling), Wang (1992), Daniels and Young (1991), Jing, Feuerverger and Robinson
(1994). Most methods agree with the papers and with independent numpy/scipy code to many
digits. Bugs are items 65-70 above; the rest is below. Each skill's
`references/implementation/` has the comparison code.

Accuracy and interface:

- [x] The marginal `cdf` methods (`spa/bootstrap.py:1396`, `spa/ratio.py:758`) are lower tail
      only, so an upper-tail p-value is `1 - cdf` and loses relative accuracy below about
      1e-12, against a relative-error theorem (Jing et al. 1994). Add `tail="upper"`, or an
      r\* backend. Done: `tail="upper"` in `marginal_cdf`, the `cdf` of the studentized classes
      and `MarginalSaddlePointApprox.cdf`, all backends. The integrating backends integrate the
      density from the point outwards; for Student's t, `backend="integrate"` is within 1e-8 at
      1e-40. `tests/test_marginal_upper_tail.py`. Not done:
  - [ ] the lower tail of `backend="laplace"` and `"integrate"` still ends with the grid, at
        about 1e-10: for a small lower tail, negate the data or use `backend="temme"`
  - [x] `marginal_ppf` and the `ppf` of these classes have no `tail`. Done (26.12.123), on the log scale;
        `EstimatingEquationSaddlePointApprox.ppf` and `RatioSaddlePointApprox.ppf` still have none
- [x] After a large jump in `y_1`, `MarginalSaddlePointApprox._path` could end in the mirror
      image of the solution (`y_2 < 0` for Student's t) and keep it as a start for later points,
      so that `backend="integrate"` returned NaN there. Steps that `g_inv(g(y))` does not map
      back are now refused.
- [x] Lattice `tail="upper"` means `P(X > x)` in the univariate class (`spa/univariate.py:490`)
      but the orthant `P(X >= x)` in the multivariate class, so `P(S >= s)` needs `x=s-1` in
      one and `x=s` in the other. Documented in the univariate `cdf`.
- [ ] Near the mean the order-2 cdf term is interpolated (`spa/univariate.py:537-553`, "its
      limit needs K^(5)"). Daniels (1987) (4.8) gives the limit in closed form, with `λ₃³`
      where the paper misprints `λ₃²`. The at-mean Lugannani-Rice formula (17) of Lugannani
      and Rice (1980) also has a closed second term, where `_interpolate_near_zero_poly`
      (`spa/univariate.py:1254`) interpolates.
- [x] Bootstrap `cdf` calls of `UnivariateSaddlePointApproxMean` on an empirical cgf were
      noted here as taking 0.2-0.5 s each. Not reproduced: about 5 ms for samples of 10 to
      1000, also on the commit that added this item. Slow were points outside the range of the
      data (50 ms, and 1.2 s for a sample of 100,000), where Newton's method took all its 100
      steps. `univariate_empirical` and `discrete` now give the cgf the range of `K'`
      (`_dK_range`), and `dK_inv` returns NaN beyond it at once (2 ms and 10 ms).

Docs (all in the docstrings and the README now):

- [x] `UnivariateSaddlePointApproxMean.pdf(delta=)` needs the span of the mean, `1/n`;
      `delta=1` silently gives n times the pmf.
- [x] `order=2` in the univariate cdf is Daniels (1987) (4.5)-(4.6), the LR form with `b₁`,
      not his Esscher-type `Q⁽²⁾` (3.11); the docstrings cite "Daniels (1987), B-P (32.15)".
- [x] `backend="BN"` is Barndorff-Nielsen's 1986 tail formula, not his p\* density of the
      MLE (Reid 1988, (13)).
- [x] The default lattice `correction=2` is Daniels' `2 sinh` form; Wang (1990) is
      `correction=1`.
- [x] `cgfs.py:2869`: the `damping` docstring says a numeric damping raises if `K` is not
      convex with it, but `cgfs.py:2930` only checks when the undamped cgf is non-convex. For
      Wang (1992) Table 1, `damping=0.5/np.sqrt(33)` is accepted although the damped `K''`
      goes negative far out (results stay correct). `damping="auto"` is not Wang's rule for
      `b`, `max(1/2, inf{a : R''(T; a) >= 0})`.
- [x] The README (line 377) and the items near 60 and 990 cite Wang (1990) on bivariate
      distributions (J. Appl. Probab. 27). Wang (1990) "Saddlepoint approximations in
      resampling analysis" (Ann. Inst. Statist. Math. 42) is a different paper; disambiguate.
- [x] `StudentizedMeanSaddlePointApprox` works with `λ = (X̄* - x̄)/S*`, without the `√n` in
      the `a₁` of Jing et al. (1994) and Daniels and Young (1991) Section 6.

Missing features (only if wanted):

- [ ] Lugannani-Rice terms past order 2 (`_check_order`, `spa/base.py:170`, allows 1 or 2):
      the recurrence (13)-(14) of Lugannani and Rice (1980), Daniels' higher density terms,
      and the error bound (31). For order 3 and up, compute `f₀` without cancellation near
      the mean (`f₀ = -N ∫₀^{t₀} s φ''(s) ds`).
- [ ] Barndorff-Nielsen's p\* density of the MLE, conditioning on an ancillary, the Bartlett
      correction and the signed root `R⁺` (Reid 1988).
- [ ] Robinson's (1982) first approximation `A₁` and his two-sample `B₁`; spapprox has the
      one-sample `B₁` (Kolassa, `d = 1`) and Skovgaard/Kolassa for two samples.
- [ ] Wang (1990): the half-step `G̃₁`, the atom term at `c = 0`, the higher-order terms.
- [ ] Wang (1992): his rule for `b` as an option; the AR(1) bootstrap cumulants (lag products
      under resampling are not a weighted functional, so `von_mises_cumulants` cannot give
      them).
- [ ] Owen's empirical likelihood and the `Γ` correction linking it to the empirical
      saddlepoint (Monti and Ronchetti 1993).
- [ ] An Edgeworth density and the tilted family (4.3) of Daniels (1954); a uniform cgf
      factory.
- [ ] A p-value helper for `H0: μ = μ0`, and exact enumeration for small bootstrap and
      permutation distributions (practical up to n of about 11).
- [ ] Feuerverger (1989): a check of the zone `I/2` (where `M(2t)` is finite) and a warning when
      the cgf is estimated from the same sample (`m` must be much larger than `n²` unless the
      approximation is normalized and centred).

Corrections to make in the `literature_skills` repository (not in spapprox):

- [ ] `skills/davison-hinkley-resampling/references/applications/examples.md`, Example 4 (bootstrap
      cdf of the ratio of means): the `u` and `v` arrays are scrambled and are not the 25 pairs of
      Davison and Hinkley (1988), Table 3, so its output is wrong. Copy the pairs from
      `skills/diciccio-conditional-cdf/references/conditional-bootstrap/examples.md` and check
      the result against their Table 4.
- [ ] `skills/butler-saddlepoint-applications/references/ratios-estimating-equations/examples.md`
      (Butler's Table 12.4) and that skill's `progress.md:100`: pair 13 is printed `(195, 224)`,
      and the skill suggests 2224, which leaves the centre 0.01 off. Try 2242, which fits the
      tables of DiCiccio, Martin and Young (1993) and of Davison and Hinkley. It is inferred from
      those fits; no source prints it. Keep 224 for Butler's Table 12.7, which is consistent
      with it.

## Findings from the literature check, second part (2026-12-27)

From the papers turned into skills after the first eleven. Every item marked "retested" was run on
26.12.87; the notes that no longer hold were dropped. Line numbers are those of 26.12.87. Bugs that give a wrong
number without a warning come first.

### [x] 83. `conditional_cdf` leaves [0, 1]

- **Where:** `spapprox/spa/multivariate.py:666`, `return point(xi)`
- **What:** Skovgaard's formula is returned as it is; it can exceed 1 or be negative. No warning. The cause is the
  formula, not the code.
- **Repro (retested):** 30 cells, multinomial with total 60, `Z` the sum of the squared counts, as independent Poisson
  counts given their total, `delta=2`: `P(Z <= 200)` is 1.045 (200,000 simulations: 0.926), `P(Z <= 220)` 1.008 (0.991).
- **Very skewed variables:** one of two `gamma(0.005)` given that the sum is 0.01: 1.149 at 0.002 (exact 0.497), NaN at 0.005
  (exact 0.5) and -0.149 at 0.008 (exact 0.503).
- **Fix:** at least a warning; perhaps the bounds of the univariate `_bound_cdf`, or a `"BN"` backend, `Phi(r*)`.
- **Resolved:** `backend="BN"` in `conditional_cdf` and `conditional_ppf`. The other backends return its value where they leave
  [0, 1], with a `RuntimeWarning`; for several variables of interest the value is clipped. The NaN is gone too: the window of
  the interpolation shrinks until it lies inside the support. The replacement is a probability, not an accurate one: 0.997 for
  the multinomial at 200, 0.938 for the gammas at 0.002. Tests: `tests/test_conditional_bounds.py`.
  - [x] `conditional_ppf` still inverts the formulas as they are, without a warning where they leave [0, 1].
        **Fixed (26.12.123):** it inverts `conditional_cdf`, with its `"BN"` values there, and warns

### [x] 84. `MarginalSaddlePointApprox.cdf` interpolates over a window that ignores the spread

- **Where:** `spapprox/spa/ratio.py:1354`, `h = 1e-3 * (1 + abs(self.alpha))`
- **What:** with a mean far from zero or a small spread the window covers much of the distribution. No warning.
- **Repro (retested):** `multivariate_norm([200, 0], cov=diag(0.01, 1))` with `g` and `g_inv` the identity: at 1.55 standard
  deviations below the mean 0.132, exact 0.061; at 0.5 below 0.381, exact 0.309.
- **Fix:** scale `h` with the standard deviation of the statistic.
- **Resolved:** the window is a thousandth of the standard deviation, `u` at `alpha`, on either side (`_window`), for both
  tails. The repro is now within 1e-7. Regression test: `test_cdf_window_scales_with_spread` in `tests/test_marginal.py`.

### [x] 85. The normalized multivariate pdf is too high under dependence

- **Where:** `spapprox/spa/multivariate.py:1334` (`_integrate_pdf`), with the box of `infer_t_ranges` (`:1569`)
- **What:** the box cuts off mass, so the normalizing constant is too small. No warning. `normalize_pdf=False` is fine.
- **Repro (retested):** a bivariate standard normal at its mean, ratio to the exact density: 1.001 at correlation 0.5, 1.126 at
  0.9, 1.347 at 0.95.
- **Resolved:** `_integrate_pdf` integrates over the argument of the cgf of the uncorrelated variables, in a box that grows until
  the rest is negligible, on a vectorized grid instead of with `nquad`. The normal is within 1e-6 at any correlation, in 0.1 s
  instead of 3 s. An empirical cgf (30 points) gives 1.240 in 10 s, where the box gave 1.149 in 45 s. Tests:
  `tests/test_mvar_pdf_normalization.py`. Found on the way: `cgf + vector` failed in three or more dimensions, as the new
  cgf had lost its dimension. Not done:
  - [ ] strong skewness, e.g. a gamma with shape 0.1, converges slowly, above all with `order=2`, where fourth cumulants take
        0.5 ms per point; there is a `RuntimeWarning` then. Vectorizing `d4K` of `from_univariate` would help

### [x] 86. `backend="Wang"` returns NaN, or picks the undefined order

- **Where:** `spapprox/spa/multivariate.py:2761`
- **What:** the order of integration is chosen by comparing two `w_0`. If one is NaN the comparison is false and order 0 is
  taken, also if that is the undefined one. The result depends on the order of the variables.
- **Repro (retested):** with `Y0 ~ gamma(6)`, `X1` Poisson with mean `Y0` and `X2 = Y0 + gamma(3)`, `P(X1 <= 12, X2 <= 8)` is 0.304 with
  `delta=[1, 0]`, NaN with the variables swapped; exact 0.4065. `"KL"` is right there.
- **Fixed (26.12.101):** `_inner_order` takes the order that exists if the cgf is infinite at the projection the other one needs. Both
  orders of the variables now give 0.304, with a `RuntimeWarning` that points to `"KL"` and `"Kolassa"`: the value is still 25% off,
  as the order that exists is not the one the rule would want. Tests: `tests/test_silent_wrong_answers.py`, also for 89, 96 and 99.

### [x] 87. The multivariate pdf can be wrong at the edge of the support

- **Where:** `spapprox/spa/multivariate.py`, `MultivariateSaddlePointApprox.pdf`
- **What:** finite and far off where the saddle point runs off to infinity in one direction. No warning.
- **Repro (retested):** the infection data of Kolassa (2003), at `(29, 50, 112)`: 4.24e-7, exact 5.63e-10; at `(30, 50, 112)` it is
  7.30e-9, exact 6.63e-9. Since item 88 also at a corner, where the old test on the determinant happened to give NaN: two
  binomials with 10 trials (probabilities 0.3 and 0.4) at `(0, 0)` give 905, and at `(0, 4)` 22, as before. Code: `literature_skills`, `skills/kolassa-conditional-algorithms/references/implementation/examples.md`.
- **Resolved:** NaN (`fillna`) on the boundary of the convex hull of the support, as in one dimension. The saddle point has no
  solution there; `_at_support_boundary` finds this by moving it on by a tenth: if `K'` does not move away from `x` as `K''`
  predicts, it has diverged. A small `K''` is not enough, since a gamma variable at 1e-30 has a genuine solution. Only for `pdf(x=...)`; a
  given `t` is used as it is. Tests: `tests/test_mvar_pdf_boundary.py`. Not done:
  - [ ] an approximate lattice probability on a face, from the variables that are not fixed there, as Kolassa (2003) does

### [x] 88. The multivariate pdf is NaN or 0 for small or large determinants

- **Where:** `spapprox/spa/multivariate.py:1311`, `np.isclose(detd2Kt, 0)`
- **What:** any determinant of `K''` below 1e-8 counts as zero, and a large one overflows.
- **Repro (retested), `normalize_pdf=False`, at the mean:** `N(0, 0.01 I_5)` gives NaN, exact 1010.5; `N(0, 1e4 I_100)` gives 0, exact 1.2e-240.
- **Fix:** `np.linalg.slogdet`, and test its sign.
- **Resolved:** `_logdet_covariance` takes the log-determinant, inside the exponential, from the eigenvalues of the correlation
  matrix, and calls a matrix singular if the smallest is at rounding level. The sign of the determinant is not enough: rounding
  can make it positive for a singular matrix. Regression tests: `tests/test_mvar_pdf_determinant.py`.

### [x] 89. A jump in the score makes a bootstrap density 0

- **Where:** `MultivariateEstimatingEquationSaddlePointApprox`, default `dpsi` (`spapprox/spa/bootstrap.py`)
- **What:** central differences of a score with jumps are zero, so the Jacobian and the density are. No warning.
- **Repro (retested):** `psi = sign(x - tau)`, `weights=poisson(1)`, `given=n`: `pdf(normalize_pdf=False)` is 0.0 for the bootstrapped median.
- **Fix:** warn when the Jacobian is exactly zero, and say in the docstring that the score must be differentiable or `dpsi` given.
- **Fixed (26.12.101):** a `RuntimeWarning` where a row of the numerical Jacobian is exactly zero, and the docstring. The
  one-dimensional `EstimatingEquationSaddlePointApprox.pdf` had the same problem and warns too; its `cdf` is fine. Not done:
  - [x] a score that jumps and also moves between its jumps is still wrong without a warning; only the docstrings say so.
        **Fixed (27.1.5):** it is searched for jumps, once, by halving the cells of a grid where it changes most (`_has_jump`)

### [x] 90. `conditional_cdf(backend="Kolassa")` takes minutes in many dimensions

- **Where:** `np.einsum` without `optimize=True` in `spapprox/diff.py:54`, `:82` and `spapprox/spa/multivariate.py:321-323`
- **Repro (retested), equicorrelated normal:** dimension 9 takes 2.2 s; 19 does not finish in 60 s. With `optimize=True` everywhere
  dimension 9 gives the same value at once and 19 takes 0.1 s.
- **Resolved:** `transform_rank3_tensor` and `transform_rank4_tensor` transform one axis at a time (`_transform_axes`), and
  `_conditional_invariants` contracts in steps: `optimize=True` plans the order again in every call, about 0.2 ms, which is
  slower in two or three dimensions. Dimension 19 takes 0.03 s. Regression test: `test_kolassa_conditional_many_dimensions`.

### [x] 91. A Vasicek mixture fails from about 400 nodes

- **Where:** `spapprox/spa/mixture.py:385`, `hermegauss`
- **What:** numpy's weights are NaN there; the error, "A mixture needs at least one component or atom", hides the cause.
- **Repro (retested):** `from_vasicek(np.ones(20), np.full(20, 0.02), 0.2, nodes=400)`; `nodes=300` works.
- **Fixed (26.12.102):** the first way. `roots_hermitenorm` agrees with `hermegauss` to rounding up to 300 nodes, and its weights are
  finite and give the normal moments up to 5000 nodes. Regression test: `test_vasicek_many_nodes`.

### [x] 93. The ratio cdf is exactly 0 far in the lower tail

- **Where:** `support()` (`spapprox/spa/univariate.py:2425`) and `_at_support_end` (`:721`), reached from
  `RatioSaddlePointApprox.cdf` (`spapprox/spa/ratio.py:535`)
- **What:** for the variable `X_r = U - rV` at a very negative `r`, `support()` infers `(0, inf)`, though `X_r` takes both signs.
  `cdf` then treats 0 as an end of the support and returns 0, without a warning.
- **Repro (retested, 26.12.91):** `e2/e1` with means 2 and 0.2:
  `S = RatioSaddlePointApprox.from_quadratic_forms(np.array([[0, .5], [.5, 0]]), np.diag([1., 0]), mu=np.array([.2, 2.]))`.
  `S.cdf(-3e5)` is 3.18e-6 (exact 2.63e-6), but `S.cdf(-5e5)` and `S.cdf(-1e6)` are 0.0 (exact at -1e6: 7.89e-7; the formula itself
  gives 9.54e-7). `1 - S.cdf(5e5)` is 0 as well.
- **Also:** `RatioSaddlePointApprox.cdf` has no `tail="upper"`, so a small upper tail is lost in `1 - cdf`.
- **Source:** `butler-quadratic-ratios` in literature_skills (Butler and Paolella 2008).
- **Fixed (26.12.100):** the cgf of `X_r` ends at a finite `t` that its domain does not declare. `K'` is almost constant for long
  before it diverges there, and `_dK_limit` (`spapprox/cgf_base.py`) took that for the end of the support. It now follows `K'` up to
  the first NaN (`_dK_moves_before_nan`). `RatioSaddlePointApprox.cdf` has a `tail="upper"`.
- **Left:** in this example, from about `|r| = 1e8` rounding in `K'` of `multivariate_quadratic_form` spoils the saddle point: at
  -1e9 the cdf is 1.15e-9, where the formula gives 9.5e-10 and the exact value is 7.9e-10.

### [x] 94. The default upper tail of a very skewed inverse Gaussian is far too small

- **Where:** `cdf(tail="upper")`, `backend="LR"`, `order=1`; `_bound_cdf` (`spapprox/spa/univariate.py:657`) falls back to
  Barndorff-Nielsen only when the value leaves [0, 1]
- **What:** the formula, not the code. With shape/mean `phi`, the Lugannani-Rice error is worst just above `phi = 0.5`, and there is
  no warning.
- **Repro (retested, 26.12.91):** `UnivariateSaddlePointApprox(inverse_gaussian(1 / phi, phi))`, approximation over exact:

  | `phi` | exact tail | default | `backend="BN"` | `order=2` |
  | ----- | ---------- | ------- | -------------- | --------- |
  | 0.51  | 1e-3       | 0.189   | 0.679          | 1.268     |
  | 0.51  | 3e-7       | 0.086   | 0.748          | 1.121     |
  | 1     | 3e-7       | 0.559   | 0.835          | 1.051     |
  | 2     | 3e-7       | 0.800   | 0.904          | 1.019     |

- **Resolved:** `_lr_too_small` in `spapprox/spa/base.py` picks Barndorff-Nielsen where Lugannani-Rice gives the tail in the direction
  of `t` less than 0.7 times as much and `|w| > 1`, for `cdf` (also where `order=2` falls back on order 1) and `_batched_cdf` of the mixtures. Outside [0, 1] is now a
  special case. The default column above becomes 0.679, 0.748, 0.835 and 0.800. The ratio 0.7 comes from 38 distributions: there
  Barndorff-Nielsen is the better one, except for a gamma with shape 0.02 or 0.05, where both are rough. `ppf` and the expected
  shortfall follow: at `phi = 0.51` and level 1 - 3e-7 the shortfall was 8.3 times too large, now 0.98 times the exact one.
  Around the
  mean the rule does not apply: for a sample with an outlier Lugannani-Rice is the better one there.
  Regression tests: `tests/test_skewed_upper_tail.py`. Not done:
  - [x] `partial_expectation(backend="BW")` of the upper tail is still too small there, e.g. 0.33 times the exact one at `phi = 0.6`
    and an upper tail of 0.01. The default `"Martin"` is within 11%, but 2.7 times too large for `inverse_gaussian(4)`.
    **Fixed (27.1.7)** for the default, which integrates the cdf with a nonnormal base for skewed variables. The formulas `"BW"` and
    `"Martin"` themselves did not change; the docstring warns
- **Source:** `butler-tauberian-errors` in literature_skills (Butler and Wood 2019).

### [x] 95. `multivariate_quadratic_form` is slow for a few dozen observations

- **Where:** the two `np.einsum` calls in `fourth` (`spapprox/cgfs.py:1056`, `:1060`), called in the constructor for `d4K0` (`:1084`)
- **Repro (retested, 26.12.91):** 3 lag matrices, one thread: 0.2 s for `n = 20`, 5 s for `n = 44`.
- **Fix:** `optimize=True` is not enough (2.2 s for `n = 44`, 14 s for `n = 70`). Form the matrix products first:
  `P = einsum("iab,jbc->ijac", B, B)`, then `tr4[i,j,k,l] = sum(P[i,j] * P[k,l].T)`; and for `W` first `(y_p A_q) G` and `A_r y_s`.
  Same values, 7 ms for both at `n = 70`.
- **Fixed (26.12.102):** as proposed, with the batch axes, and the same for the triple trace in `third` and for `At` in
  `_rotate_quadratic_forms`. Regression test: `test_multivariate_quadratic_form_many_observations`.
- **Source:** `butler-serial-correlograms` in literature_skills (Butler and Paolella 1998).

### [x] 96. A zero-truncated lattice sum: `pdf` at the lower end of the support is nonsense

- **Where:** `_at_support_end` (`spapprox/spa/univariate.py:721`), for `compound(..., given_positive=True)`
- **What:** `pdf` returns a large number without a warning, where `geometric` and other lattice cgfs give `fillna`.
- **Repro (retested, 26.12.97):** `c = compound(poisson(2), geometric(0.4), given_positive=True)`;
  `UnivariateSaddlePointApprox(c).pdf(1., delta=1)` is 335.24 (exact 0.1252). At 5 it is fine. `cdf(1., delta=1)` is 0.1186.
- **Cause (probable):** `c.support()` is `(0.9999999939, inf)`, so 1 is not recognized as the end (tolerance 1e-14). Read from the
  code; no fix tried.
- **Fix:** give the truncated cgf its exact lower end, or widen the tolerance for a lattice.
- **Fixed (26.12.101):** the first way. `_zero_truncated` extends the cgf linearly below a floor, but kept the derivatives at the floor,
  with their rounding error of 1e-8. They are now the smallest value of the count and zeros. `support()` is `(1.0, inf)` and `pdf(1.)`
  is `fillna`, as for the other lattice cgfs.
- **Source:** `davison-birth-death` in literature_skills (Davison, Hautphenne and Kraus 2021).

### [x] 97. `RuinProbability.psi` loses small probabilities, and accepts `tail`

- **Where:** `spapprox/spa/ruin.py:272`, `out[pos] = ... * (1 - F)`
- **What:** `1 - F` has no digits left below about 1e-15. With `t` and `backend="Skovgaard"` the result is multiplied by `psi(u)`, so
  it is lost too; the default `"Seal"` is fine.
- **Repro (retested, 26.12.97):** `r = RuinProbability(exponential(), intensity=0.7, premium=1)`, exact `0.7 exp(-0.3 u)`:

  | `u` | exact     | `r.psi(u)` | `0.7 * r.approx.cdf(u, tail="upper")` |
  | --- | --------- | ---------- | ------------------------------------- |
  | 10  | 0.034851  | 0.035028   | 0.035028                              |
  | 120 | 1.624e-16 | 1.554e-16  | 1.689e-16                             |
  | 150 | 2.004e-20 | 0.0        | 2.091e-20                             |

- **Also:** `r.psi(10., tail="upper")` passes `tail` on to `cdf` and returns 0.66497, `rho F`, without a warning.
- **Fix:** call `cdf(..., tail="upper")` and drop `1 -`; refuse a `tail` from the caller.
- **Source:** `butler-analytic-continuation` in literature_skills (Butler 2019).
- **Fixed (26.12.100):** as proposed. `psi(150)` is 2.09e-20. `tail` raises a `TypeError`.

### [x] 98. `RatioSaddlePointApprox.cdf` ignores unknown keywords for a definite pair

- **Where:** `_cdf_at` (`spapprox/spa/ratio.py:517`): the branch `if self.definite_pair is not None` returns without using
  `**solver_kwargs`
- **What:** a caller who asks for the upper tail gets the lower one, without an error.
- **Repro (retested, 26.12.97):** F(3, 5) as a ratio:
  `S = RatioSaddlePointApprox.from_quadratic_forms(np.diag([1 / 3] * 3 + [0] * 5), np.diag([0] * 3 + [1 / 5] * 5))`.
  `S.cdf(2.5)`, `S.cdf(2.5, tail="upper")`, `S.cdf(2.5, order=2)` and `S.cdf(2.5, nonsense=1)` are all 0.8249 (exact lower tail 0.8261,
  upper 0.1739).
- **Fix:** raise a `TypeError` for keywords that are not used. Item 93 asks for a real `tail="upper"`.
- **Fixed (26.12.100):** keywords that a definite pair does not use raise a `TypeError`; `tail="upper"` is real, see item 93. A pair
  that is not definite had the same trouble: `tail="upper"` went to the bivariate cdf only, which gave a negative probability.

### [x] 99. `von_mises_cumulants` of a trimmed mean is far off, without a warning

- **Where:** `spapprox/cgfs.py:2799`
- **What:** a trimmed mean has kinks in the weights, so the numerical derivatives fail. The docstring rules out quantiles but does not name
  trimmed means.
- **Repro (retested, 26.12.97):** 10% trimmed mean, `x = np.random.default_rng(0).exponential(size=n)` with one generator for all `n` in turn, against
  100,000 bootstrap samples. The first row is a kink exactly at the equal weights, the second is not:

  | `n` | `step` | mean  | bootstrap mean | variance | bootstrap variance |
  | --- | ------ | ----- | -------------- | -------- | ------------------ |
  | 10  | 0.01   | 37.28 | 1.17           | 897      | 0.293              |
  | 11  | 0.01   | 1.026 | 1.067          | 0.0529   | 0.0653             |

- **Fix:** name trimmed means and other L statistics with a kinked weight function in the docstring; perhaps compare two steps and warn. That catches
  `n = 10` (`step=0.05` gives a mean of 8.27), not `n = 11`, where both steps give the same wrong answer.
- **Fixed (26.12.101):** the docstring names trimmed means and L statistics, and a `RuntimeWarning` compares the second derivatives at
  `step` and `step / 2`. At a kink they double; for smooth statistics they moved by less than 0.1%. Not done:
  - [x] a kink away from the equal weights, as for `n = 11`, still gives no warning. **Fixed (27.1.5):** the slope in the weight of
        one observation is searched for a jump up to a change of 80%, which always passes the kink of an L statistic (`_largest_kink`).
        A Huber estimate warns too, as its score has kinks
- **Source:** `easton-l-statistics` in literature_skills (Easton and Ronchetti 1986).

### [x] 100. `jensen_multivariate_gamma` declares too small a domain: NaN densities

- **Where:** `spapprox/cgfs.py:1634`, `domain=Domain(l=1 / np.diag(sigma), dim=dim)`, and the docstring ("the linear outer bound
  `t_i < 1/Sigma_ii`")
- **What:** `t_i < 1/Sigma_ii` bounds the cgf of a marginal, where the other `t` are 0. The joint cgf is finite wherever
  `Sigma^{-1} - T` is positive definite, and there `t_i` goes up to `(Sigma^{-1})_ii >= 1/Sigma_ii` when another `t_j` is negative
  enough. So the declared bound cuts off part of the domain. `K` is NaN there, and points with their saddle point in that part get
  no density, without a warning.
- **Repro (retested, 26.12.106):** shape 2, `sigma = [[1, r], [r, 1]]`, `r = sqrt(0.5)`; the exact density is Kibble's (Bessel form).
  `c.K([-5, 1.5])` is NaN, exact 0.575364 (by integration; `multivariate_quadratic_form` gives it too).
  `MultivariateSaddlePointApprox(c).pdf(x, normalize_pdf=False)`:

  | `x`     | now      | with the fix | exact    |
  | ------- | -------- | ------------ | -------- |
  | (2, 3)  | 4.961e-2 | 4.961e-2     | 4.589e-2 |
  | (1, 6)  | NaN      | 9.087e-4     | 8.404e-4 |
  | (15, 3) | NaN      | 7.282e-8     | 6.866e-8 |

  Of 300 random points from the law itself, 3% are NaN at correlation 0.5 (shape 2), 28% at 0.8 (shape 2) and 21% at 0.5 (shape 0.5).
- **Fix:** `Domain(l=np.diag(sigma_inv), dim=dim)`. With that bound none of the 900 points is NaN. `K` already returns NaN where
  `Sigma^{-1} - T` is not positive definite. Correct the docstring and the line under "Additional distributions" too.
- **Fixed (26.12.116):** as above. The marginals `c[i]` are unchanged: `K` is NaN beyond their own bound `1/Sigma_ii`.
- **Source:** `kotz-multivariate-continuous` in literature_skills (Kotz, Balakrishnan and Johnson 2000, Chapter 48).

### [x] 101. Quantiles depend on the unit of measurement, and a scale of 1e8 raises

- **Where:** `_ppf_t` in `spapprox/spa/univariate.py` (the `np.isclose(cdf(t=res.root), q, atol=ttol)` that accepts a root), and
  `Domain.mul` in `spapprox/domain.py` (`assert not np.isclose(other, 0), "Cannot multiply with zero"`)
- **What:** two faults, both for variables with a large scale, such as a loss in euros:
  - `ppf(q)` accepts any root whose cdf is within `ttol=1e-4` of `q`. In the upper tail that is coarse, and for a large scale, where the
    saddle points are tiny, the root finder stops that early. There is no warning. `ttol=1e-10` helps only in part, since
    `np.isclose` also allows its default `rtol=1e-5`.
  - `pdf`, `cdf` and `ppf` raise `AssertionError: Cannot multiply with zero`: `Domain.mul(1 / scale)` takes `1e-8` for zero.
- **Repro (retested, 26.12.112):** `UnivariateSaddlePointApprox(gamma(3, scale=s))`, quantiles divided by `s`; exact 11.228872

  | `s` | `ppf(0.999) / s` | upper tail there | `ppf(0.001, tail="upper") / s` |
  | --- | ---------------- | ---------------- | ------------------------------ |
  | 1   | 11.232674        | 1.0000e-3        | 11.232674                      |
  | 1e5 | 11.232726        | 0.99996e-3       | 11.232674                      |
  | 1e6 | 11.246583        | 0.98842e-3       | 11.232674                      |
  | 1e7 | 11.233022        | 0.99971e-3       | 11.232674                      |
  | 1e8 | raises           |                  | raises                         |

- **Workaround:** divide the variable by its scale, or use `ppf(1 - q, tail="upper")` below a scale of 1e8.
- **Fix:** solve for `t` times the standard deviation, so that the unit drops out, and test the root relative to `min(q, 1 - q)`; compare
  with exactly 0 in `Domain.mul`, also in the branch for vectors. Test that `ppf(q) / s` is the same for `s` from 1e-9 to 1e9.
- **Fixed (26.12.117):** as above; `ttol` is now relative to `min(q, 1 - q)`. The same fault sat in five other places, also fixed: the
  array `ppf` for a tiny scale (off by half at 1e-9), the t range of `fit_ppf` (off by 2% at 1e7), the tolerance of the saddle points
  after `fit_saddle_point_eqn`, the stopping rule of `dK_inv` (`cdf` of a sum off by 2e-6 at 1e9), and the tail integral of the pdf's normalization. A `q` below an atom at the end of the support made the
  bracket search run forever (`compound_poisson(20, exponential()).ppf(1e-20)`); it stops now.
- **Source:** `gordy-creditrisk-plus` in literature_skills (Gordy 2002), which found the first fault on a CreditRisk+ portfolio.

### [x] 102. Very skewed variables: the cdf that replaces Lugannani-Rice is far off

- **What:** where Lugannani-Rice leaves [0, 1] or is far too small, `cdf` took the Barndorff-Nielsen value, also normal based. No warning.
- **Repro:** the first passage time of a random walk with `p = 0.51`, `P(X >= 23)`: 0.00026, exact 0.100. The 99% quantile of
  `inverse_gaussian(10)`: 33.9, exact 146.6.
- **Fixed (27.1.4):** `backend="chi2"`, `"IG"` and `"auto"` in `cdf` and `ppf`, and `"auto"` as the replacement, see
  `docs/nonnormal_base_plan.md`. Exact for gamma and inverse Gaussian variables. Also fixed: the lower expected shortfall at a quantile close
  to the bound of the domain, where the integral of `_mean_beyond` was too coarse. Not done:
  - [x] the default can still be far off where Lugannani-Rice gives a possible probability, as it is then not replaced:
    `cdf(10, tail="upper", delta=1)` of `negative_binomial(0.05, 0.05)` is 0.00054, exact 0.0264, `"auto"` 0.0264. Perhaps make
    `"auto"` the default for a large skewness. **Fixed (27.1.7):** `"auto"` is the default of `cdf`, `ppf`, `expected_shortfall` and
    `partial_expectation` at order 1 for an absolute skewness above 1.5; where neither base fits it is now Lugannani-Rice. See
    `docs/nonnormal_base_plan.md`, "Default for skewed variables". Tests in `tests/test_skewed_default.py`
  - [ ] `"auto"` with `order=2`
  - [ ] `ppf` takes seconds for a level below an atom that `_end_atom` misses, e.g. the median of `compound_poisson(0.05, gamma(0.1))`:
    6 to 15 s, 9 s before. The atom is missed for a shape of about 0.15 or less
- **Source:** `wood-nonnormal-base` in literature_skills (Wood, Booth and Butler 1993).

### [ ] 92. Smaller bugs

- [x] `multivariate_norm(cov=...)` (`spapprox/cgfs.py:139`) is documented for a float and a vector; both raise `LinAlgError`. A
      singular `cov` raises too, while `scale=` with a square root works. Retested.
      **Fixed (26.12.118):** a float and a vector are variances; a singular matrix uses its symmetric square root.
- [x] `binomial` (`spapprox/cgfs.py:3534`): `K` is inf for `t` above 709, `d2K` is 0 at -400 and NaN at -720. Retested.
      **Fixed (26.12.118):** within 1e-13 of 600-digit arithmetic for `t` from -720 to 1e6 and `p` from 1e-9 to 1 - 1e-9.
- [x] `_bound_cdf` (`spapprox/spa/univariate.py:703`) uses the exact end atom of a lattice only at the upper end with `correction=1`.
      Difference of the means of `binomial(10, 0.5)` and `binomial(15, 0.3)`: lower end 7.2e-12, exact 1.40e-11; upper end with
      `correction=2` 2.6e-6, exact 4.6e-6. Retested.
      **Fixed (26.12.121):** both ends are exact with either correction, `tests/test_cdf_ends.py`.
- [x] The same at the lower end of a Poisson: `cdf(0, delta=1)` of `poisson(1.8)` is 0.1587, exact 0.1653.
      And of a binomial: `cdf(0, delta=1)` of `binomial(10, 0.5)` is 0.000925, exact 0.000977; `cdf(0)` without `delta` is exact. The `cdf`
      docstring (`spapprox/spa/univariate.py:477`) promises the exact value at the ends. Retested on 26.12.97.
      **Fixed (26.12.121):** as the previous item.
- [x] The cdf of a compound Poisson sum can fall below its atom: for `compound_poisson(5, exponential())` `cdf(0)` is 0.00674 but
      `cdf(0.01)` is 0.00640, exact 0.00708. The atom could serve as a floor.
      **Fixed (26.12.121):** the atoms at the ends are a floor and a cap, also in `partial_expectation` and for the components of a
      mixture. `MixtureSaddlePointApprox.cdf` at the lower end of a component ignored its atom: 0 at 0 for a Vasicek portfolio, exact
      0.990. Not done:
  - [x] the cdf still has a hump next to the atom: in the example 0.00775 at 0.001 (exact 0.00677), then 0.00674 at 0.01
    **Fixed (27.1.2):** `cdf` is kept within the increasing table that `ppf` inverts, so it is flat across the hump: 0.00674 at 0.001.
    `_end_atom` also missed the atom of sums whose severity has a shape of about 0.4 or less, as its limit converges too slowly:
    `cdf(0)` of `compound_poisson(1, gamma(0.3))` was 0, exact 0.368. Tests in `tests/test_atom_hump.py`. Not done:
    - [ ] the hump is still there in `partial_expectation` of a variable with a skewness below 1.5 (27.1.7: no longer above), for discrete variables without `delta`, and for severities with a
          positive minimum, where no density reaches the atom (`_density_at_atom`)
- [x] `MixtureSaddlePointApprox.from_compound` (`spapprox/spa/mixture.py`) splits off `P(N = 0)` only, so a severity that can be
      zero leaves part of the atom in the smooth component. `poisson(2)` with `binomial(1, 0.5)` severities: `cdf(0)` is 0.135,
      exact 0.368. The multivariate version says that severities should have no atom at zero; this docstring does not. Either
      say so, or thin the count: severities given that they are positive, with the count's cgf taken at `log(q + (1 - q) e^t)`,
      `q = P(Y = 0)`; for this example that gives the exact 0.368. Retested on 26.12.89.
      **Fixed (26.12.118):** by thinning the count for a `discrete` or empirical severity; for others that can be zero, `S` given
      `S > 0` directly (`_given_positive`), in any unit. The multivariate version still needs severities without an atom at zero.
- [x] Quantiles of a very uneven portfolio (100 names, one 150 times the median): `ppf(0.99)` is 1.88, exact 13;
      `expected_shortfall(0.99)` 143.7, exact 26.9. It warns now, but the warning says to distrust a level next to an atom, not
      that the cdf itself is not monotone there. The cdf is 0.9995 at 2 and 0.9435 at 13. Retested.
      **Fixed (27.1.3):** `split="auto"` (or indices) in `from_gaussian_copula` and `from_vasicek` mixes over the defaults of the
      large names: 13 and 26.93 for this portfolio with `delta=1`, 12.7 and 26.93 without. Splitting on the largest name only is not
      enough (30). Without `split` such a portfolio gives a `RuntimeWarning`, and the one of `ppf` now says that the cdf is wrong.
- [x] `conditional_cdf(..., t0=vector)` raises `ValueError: cannot broadcast a non-scalar to a scalar array`, also with `t0=np.zeros(2)`: the
      one-dimensional denominator gets the same `t0` (`_conditional_denominator_saddle`, `spapprox/spa/multivariate.py:281`). Retested on 26.12.97.
      **Fixed (26.12.118):** `t0` has one value for each variable, also with a dict `given` and variables that are integrated out.
- [x] `conditional_cdf` is NaN, without a warning, when the conditioning value is far below its mean. For
      `(sum g_j log u_j, sum u_j)` with independent `u_j ~ gamma(g_j)`, `g = (2, 3, 4)`, the answer does not depend on the scale: 0.05379 for a
      sum of 0.1 to 1000. Without a `domain` in the cgf it is NaN from 0.01 down; with one it is right at 0.003 and NaN from 0.001 down.
      The joint solver starts at zero and the root is near `-9 / sum`. The caller can rescale; say so in the docstring, or warn. Retested on
      26.12.97.

Accuracy and documentation:

      **Fixed (26.12.118):** multivariate `dK_inv` follows its first root finder with a damped Newton method whose stopping rule has
      no unit. The example is right for sums from 1e-4 to 1e9. Below about 1e-6 times the mean it is still NaN, as the saddle point is
      then taken to have diverged, and it still needs the `domain`; the docstring says both.
- [x] `_upper_orthant` (`spapprox/spa/multivariate.py:1739`) says that every backend keeps its relative accuracy far in the upper
      tail. Not so for `"Wang"`: for `bivariate_gamma([2, 1, 3])` the ratio to the exact upper tail is 1.04 at (6, 9), 1.35 at
      (10, 14) and 4.55 at (15, 20); `"KL"` stays at 0.97. Retested.
      **Fixed (26.12.122):** the docstring says that `"Wang"` does not, with these ratios.
- Not a fix for `"Wang"`: our note from Wang (1990) (18) that the inner term should use `phi(w~)` instead of `phi(v0)`. Tried:
      the three ratios become 0.89, -0.36 and -6.7, and the lower tail gets worse too.
- [x] `bivariate_gamma` (`spapprox/cgfs.py`): the density in the docstring lacks `exp(y_0)` in the integral. For shapes (2, 1.5, 2.5) at
      (3, 4) it gives 0.0115; with the factor 0.0588, as the direct convolution. Retested.
      **Fixed (26.12.122):** the factor is there.
- [x] (26.12.120) `spapprox/spa/univariate.py:1449`, "presumably the same formula": it is Kwok and Zheng (2018), (5.22b). Drop "presumably" and
      "was not available to us".
- [x] McCullagh, _Tensor methods in statistics_, is of 1987, not 1985 (`spapprox/cgf_base.py:664`, also "methdos") or 1995 (`:2794`).
      `:2788`: "Tression". `spapprox/diff.py:35` writes `T = A T A^T A^T A^T`, four matrices for three indices.
      **Fixed (26.12.122):** the years, the typos, and the sum over the indices instead of the matrix notation.
- [ ] Low priority: the window in which `conditional_cdf` interpolates near the conditional mean (`_conditional_cdf_at`,
      `_conditional_singular_width`) ignores the skewness; the univariate `_singular_width` divides by `max(1, |rho3|)`. For
      `gamma(a)` given its sum with `gamma(b)`, the largest difference from the formula in 40 digits is 3.5e-7 for (a, b) =
      (2, 5), 5e-6 for (0.1, 0.3) and 9e-5 for (0.05, 0.2). The formula's own error is far larger there (item 83). Instead of the cubic
      through four points one can use the closed-form limit and slope of Yang and Kolassa (2002), (3.1); for a lattice their slope
      needs an extra term. Both are in `literature_skills`, `skills/yang-near-mean`. Retested on 26.12.89.
- [x] `from_bootstrap_outlier` quotes Kuonen's rule, that the plain approximation fails beyond about 3 interquartile ranges. The
      threshold moves with `n`. Normal scores plus one outlier at 3, 5, 8 and 12 ranges, largest cdf error against 40,000
      bootstrap means: 0.003, 0.010, 0.030, 0.068 for `n = 10`; 0.002, 0.003, 0.016, 0.035 for `n = 20`; 0.005, 0.008, 0.004, 0.014
      for `n = 50` (simulation noise is about 0.003). Retested on 26.12.89.
      **Fixed (26.12.122):** the docstring says that the threshold moves with `n`, and why.
- [x] To check: `spapprox/cgfs.py:1822` and `spapprox/spa/mixture.py:105` cite "Kuonen (2000), Section 5.2"; the thesis of 2001, cited
      elsewhere, is probably meant.
      **Fixed (26.12.122):** it is the thesis; "Saddlepoint approximations in resampling methods" is by Davison and Hinkley (1988).
- [ ] Low priority: `K` of `laplace` (`spapprox/cgfs.py:2166`) and of `asymmetric_laplace` (`:2422`) loses its digits near `t = 0`.
      `laplace().K(1e-9)` is 0, exact 1e-18; at 1e-7 the relative error is -8e-4. `asymmetric_laplace(1.0).K(1e-9)` is -1.1e-16,
      negative although the mean is 0. Use `-np.log1p(-t * t)`, and `-np.log1p(-t / k) - np.log1p(k * t)`: 1e-18 and 1.00000015e-18.
      No effect on a cdf seen (mean of 400 Laplace variables, from 1e-6 to 0.5 standard deviations). Retested on 27.1.14.
      The same in `noncentral_chi2` (`:1414`): `noncentral_chi2(3, 2).K(1e-12)` has a relative error of -1.3e-5 (27.1.17). Use
      `np.log1p(-2 * t)`.
- [ ] `EstimatingEquationSaddlePointApprox.pdf` refuses any lattice cgf, "the estimator is discrete". Not so for continuous data with
      a lattice score, such as a sample quantile (Daniels 1983, (5.4)).
- [x] `EstimatingEquationSaddlePointApprox.cdf` has no `tail` argument, so small upper tails lose digits.
      **Fixed (26.12.123):** `tail="upper"`, also in `conditional_cdf` for one variable of interest, on which it runs with `given`.
      For an increasing score it was the lower tail that lost digits; it no longer does.
- [x] `MixtureSaddlePointApprox.pdf` (`spapprox/spa/mixture.py:607`) normalizes by default, also with `delta=1`; the univariate `pdf(delta=1)` does
      not. For `poisson(2)` and `geometric(0.4)` at 5: 0.08693 against 0.09011. Use the same default, or say so in the docstring. Retested on
      26.12.97.
      **Fixed (26.12.123):** the same default, not normalized with `delta`.
- [x] `expected_shortfall(backend="x")` says "backend must be either 'Martin' or 'BW'" (`_check_pe_options`, `spapprox/spa/univariate.py:2719`), but
      it takes `"Gordy"` too. Retested on 26.12.97.
      **Fixed (26.12.122):** the message names all three, for mixtures too.
- [x] `docs/expected_shortfall_plan.md` still lists the second-order partial expectation and Gordy's alternative as open; both exist.
      **Fixed (26.12.122):** moved to a list of what was done since.
- [x] README, "The pdf is normalized by numerical integration by default": ratios are not (`normalize_pdf=False`).
      **Fixed (26.12.122):** the README names the exceptions.

Missing features, only if wanted. Searched for in the code, not found:

- [x] Logarithms of gamma and beta variables, from the `johnson-continuous-vol1` skill (chapter 17): `loggamma`, `logbeta`; products and
      ratios of gammas, the generalized gamma, the logistic and Wilks' lambda follow, see `examples/example_products.py`. Not done:
  - [x] the exact law of `R = log(arithmetic mean / geometric mean)` of a gamma sample, whose cgf is
        `n log Gamma(a - t/n) - n log Gamma(a) + log Gamma(n a) - log Gamma(n a - t) - t log n`, for tests and confidence intervals of
        the shape: `gamma_log_ratio` and `GammaShapeInference`, see `examples/example_gamma_shape.py`
  - [x] a truncated gamma: `truncated_gamma(a, lower, upper, scale)`, by quadrature. The prototype with `hyp1f1` hung in the cdf because
        `_dK_limit`, which finds the support, evaluated `K'` at `t` up to 2^119, and the run time of scipy's `hyp1f1` is proportional
        to a positive argument (3.5 s at 2^40). `_dK_limit` now steps in blocks and stops at the first NaN
- [ ] Cgfs: multivariate normal inverse Gaussian.
- [x] Sampling without replacement: `finite_population_sum(x, n)` (Wang 1993), `K` to `d4K` exact.
  - [ ] the same for a population of vectors, for the studentized mean and for a ratio without fixing its value. The Fourier sum
        of `_finite_population_contour` generalizes: `u` becomes a matrix, and the derivatives tensors. Strata need nothing new:
        add their cgfs
- [x] A beta factory, from the `johnson-continuous-vol2` skill (Johnson, Kotz and Balakrishnan 1995, Chapter 25); `beta(1, 1)` is the
      uniform. `K(t) = log 1F1(a; a + b; t)`, finite for every real `t`, so `Domain()`. With `s = a + b` and
      `m_j = (a)_j / (s)_j * 1F1(a + j; s + j; t) / 1F1(a; s; t)`: `dK = m_1`, `d2K = m_2 - m_1^2`, `d3K = m_3 - 3 m_1 m_2 + 2 m_1^3`.
  - For `t > 0` use `K(t; a, b) = t + K(-t; b, a)`: no overflow above `t = 700`, no loss of digits when `dK` is near 1. With this
    `scipy.special.hyp1f1` had relative errors of at most `4e-11` up to `d3K` for `|t| <= 2000` and shapes from 0.2 to 50.
  - `dK_inv` on `(0, 1)`: start at `t = b / (1 - x) - a / x`, then Newton on `logit(dK(t)) = logit(x)`; 12 steps gave rounding error
    for `x` from `1e-4` to `1 - 1e-4`.
  - Test values `(K, dK, d2K, d3K)`: `a = 2.3`, `b = 3.7`, `t = 1.5`: `(0.613958233015, 0.435820571395, 0.035932048699, 0.000849970075504)`;
    `t = -20`: `(-3.8443592242, 0.0992536081387, 0.00417841185175, 0.000341294624199)`; `a = 0.5`, `b = 1.5`, `t = 800`:
    `(789.40165673, 0.998123823707, 2.34669628471e-6, -5.87044446255e-9)`.
  - Tried with `UnivariateSaddlePointApprox`: the cdf of `Beta(2.3, 1.7) + Beta(3.1, 2.4)` is within 2.2% of the exact smaller tail. One
    beta alone is off by up to 17% (shapes 0.5), so point to `scipy.stats.beta` there. Code: the skill's
    `references/beta-implementation/examples.md`.
  - **Done (26.12.119):** `beta`. By quadrature instead of `hyp1f1`, which underflows to NaN for large shapes and a large `|t|`, such as
    (200, 300) at -1e5, where the search for the support goes.
- [x] Laws around the logistic, from the same skill (Chapter 23). The logistic itself and the generalized types I to IV (EGB2) are
      `loggamma(p) + -1 * loggamma(q)`, checked; the `r`-th order statistic of `n` logistics has `p = r`, `q = n - r + 1`. New would be:
  - [x] the generalized hyperbolic secant, characteristic function `sech(theta t)^rho`: `K = -rho log(cos(theta t))` for
        `|t| < pi / (2 theta)`; with `u = tan(theta t)`: `dK = rho theta u`, `d2K = rho theta^2 (1 + u^2)`,
        `d3K = 2 rho theta^3 u (1 + u^2)`, `d4K = 2 rho theta^4 (1 + u^2) (1 + 3 u^2)`, `dK_inv(x) = arctan(x / (rho theta)) / theta`.
        `rho = 1`, `theta = pi / 2` is the density `sech(y) / pi`. `rho = 1.7`, `theta = 0.8`, `t = -1.2`:
        `(0.9451362393, -1.942566188, 3.307743173, -7.559423582)`
  - [x] the half logistic `|Y|`: `K = log(M)`, `M = 1 + t (digamma(1 - t / 2) - digamma((1 - t) / 2))` for `t < 1`; with
        `d_j = (-1/2)^j (polygamma(j, 1 - t / 2) - polygamma(j, (1 - t) / 2))` the derivatives are `M^(j) = t d_j + j d_(j-1)`.
        `t = 0.5`: `(0.9442157057, 2.647216724, 4.723467725, 17.04938429)`; `t = -3`:
        `(-1.839586672, 0.3053052496, 0.08707218178, 0.04706104966)`
  - Both tried with `UnivariateSaddlePointApprox`: within 3.3% (secant, `rho = 1`) and 1% (sum of two half logistics) of the exact
    tails. Code: `references/logistic-implementation/examples.md`.
  - **Done (27.1.1):** `hyperbolic_secant(rho, loc, scale)`, with `theta = pi / 2 * scale`, so that `rho = 1` is
    `scipy.stats.hypsecant`, and `half_logistic(loc, scale)`. The closed form of the half logistic loses its digits for a very
    negative `t`, so below -19 it uses Gauss-Laguerre quadrature. Tests in `tests/test_logistic_laws.py`.
- [x] A chi factory, `chi(df=1, scale=1)`, as `scipy.stats.chi(df)` (27.1.11), from the `johnson-continuous-vol1` skill (Johnson,
      Kotz and Balakrishnan 1994, Chapter 18): `df = 1` is `half_normal`, `df = 2` the Rayleigh, `df = 3` the Maxwell law. No separate
      factories for those. `K` to `d4K` by a double exponential quadrature in `log y` around the mode of the tilted density
      (`_chi_tilted`), instead of the Gauss rules tried in the skill: within 1e-15 to 1e-13 of 60-digit values, in units of the tilted
      standard deviation, for `df` from 0.05 to 400 and `t` from -50 to 40. It needs no switch for a large `|t|`. Tests in
      `tests/test_chi.py`. For a single variable point to `scipy.stats.chi`, which is exact.
- [ ] Optional: a skew-Laplace factory, `skew_laplace(lam, loc, scale)`, from the `johnson-continuous-vol2` skill (Johnson, Kotz and
      Balakrishnan 1995, Chapter 24, (24.92) with `theta = 0`): density `2 f(x) F(lam x)`, with `f` and `F` the density and cdf of the
      standard Laplace law. This is not `asymmetric_laplace`. The book gives no cgf; the formula is derived in the skill.
  - With `b = 1 + lam`, `lam >= 0`: `K = log(1 / (1 - t) - t / (b^2 - t^2))` for `-b < t < 1`. For `lam < 0` it is the law of `-X` with
    `-lam`. Derivatives from `M = 1 / (1 - t) - 1 / (2 (b - t)) + 1 / (2 (b + t))`; the mean is `1 - 1 / b^2`.
  - It can be built today, for `lam > 0`, so a factory only saves typing: with `e = exponential()`,
    `mixture([e, e + (1 / b) * e, -(1 / b) * e], [1 / 2, lam / (2 * b), 1 / (2 * b)])`. Agrees with the formula on 27.1.14.
  - Test values `(K, dK, d2K, d3K, d4K)`, `lam = 2`: `t = 0.6`:
    `(0.888119854907, 2.51984126984, 6.48659926934, 31.3484346193, 234.590362228)`; `t = -1.5`:
    `(-0.474457979595, -0.13968253968, 0.644756865709, -0.44437239399, 1.35292347957)`
  - Tried with `UnivariateSaddlePointApprox`: the tail of a sum of five is within 1.1% of the exact one. Code: the skill's
    `references/laplace-implementation/examples.md`.
- [ ] Optional: a noncentral chi factory, `noncentral_chi(df, nc, scale)`, the law of `sqrt(X)` with `X` as `noncentral_chi2(df, nc)`, from
      the `johnson-continuous-vol2` skill (Johnson, Kotz and Balakrishnan 1995, Chapter 29). `df = 2` is the Rice law,
      `scipy.stats.rice(sqrt(nc))`; `df = 1` the absolute value of a normal with mean `sqrt(nc)`; `nc = 0` is `chi`. Not in the library on
      27.1.17. The book gives no cgf; the formulas are derived in the skill.
  - Finite for every real `t`; `dK` runs over `(0, inf)`. Density `y^(df/2) d^(1-df/2) I_(df/2-1)(d y) exp(-(y^2 + nc) / 2)`, `d = sqrt(nc)`.
    Closed form for `df = 1`: `K = t^2/2 + log(exp(t d) Phi(t + d) + exp(-t d) Phi(t - d))`. None for `df = 2`: integrate the tilted
    density, as `_chi_tilted` does for `chi`; use `scipy.special.ive`, as `iv` overflows.
  - Test values `(K, dK, d2K, d3K, d4K)`, `df = 2, nc = 4`: `t = 1`:
    `(2.71202047032, 3.16833793398, 0.937514814011, 0.0533051961484, -0.0679407728262)`; `t = -2.5`:
    `(-3.62061369442, 0.858959095802, 0.301943259147, 0.158768731441, 0.0830835745697)`
  - Tried with `UnivariateSaddlePointApprox`: upper tails within 0.6% for one Rice variable and 0.2% for a sum of three.
    Code: the skill's `references/ncchisq-implementation/examples.md`. For a single variable point to `scipy.stats.rice`, which is exact.
- [ ] Optional: the logarithm of a noncentral chi-squared variable, for products of independent ones (same skill and chapter). `t > -df/2`:
      `K = t log 2 + gammaln(df/2 + t) - gammaln(df/2) + log 1F1(-t; df/2; -nc/2)`. For the derivatives use the Poisson mixture over `j` with
      weights `(nc/2)^j / j! * Gamma(df/2 + j + t) / Gamma(df/2 + j)`, normalized: `dK` is `log 2` plus the mean of `psi(df/2 + j + t)`, `d2K`
      the mean of `psi'` plus the variance of `psi`. Nothing cancels. `nc = 0` is a shifted `loggamma`.
  - Test values `(K, dK, d2K, d3K, d4K)`, `df = 3, nc = 2`: `t = 1.5`:
    `(2.59349096915, 2.05979979153, 0.34180177615, -0.134614048178, 0.107231013529)`; `t = -1`:
    `(-0.619748947373, -0.569555467182, 4.72981995682, -16.6593469166, 97.1893636926)`
- [ ] Documentation, low priority: `noncentral_chi2` refuses `df = 0`, which is a proper law with an atom `exp(-nc/2)` at 0 (Siegel 1979). It is
      `compound_poisson(nc / 2, 2 * exponential())`, and that works (27.1.17). A line in the docstring would help.
- [ ] A generalized inverse Gaussian factory, as `scipy.stats.geninvgauss(theta, sqrt(psi * chi), scale=sqrt(chi / psi))`, from the
      `johnson-continuous-vol1` skill (Johnson, Kotz and Balakrishnan 1994, Chapter 15): density proportional to
      `x^(theta-1) exp(-(chi / x + psi x) / 2)`. `theta = -1/2` is `inverse_gaussian`. Not in the library on 27.1.10. The book gives
      no cgf; the formulas are derived in the skill.
  - With `q = psi - 2 t`, `w = sqrt(q chi)`, `w0 = sqrt(psi chi)`: `K = theta / 2 * log(psi / q) + log(K_theta(w) / K_theta(w0))`, for
    `t < psi / 2`. Use `scipy.special.kve` and add `w0 - w`. With `e = sqrt(chi / q)`, `R = K_(theta+1)(w) / K_theta(w)`: `dK = e R`,
    `d2K = e^2 (1 + 2 (theta + 1) R / w - R^2)`. Higher ones from the tilted moments `e^r K_(theta+r)(w) / K_theta(w)`.
  - For `theta < -1`, `dK` ends at the finite value `chi / (2 (-theta - 1))` for `t -> psi / 2`: larger `x` have no saddle point, and
    the cdf is NaN there. So refuse or warn for `theta < -1`. For `theta >= -1`, `dK` runs over `(0, inf)`.
  - Its logarithm has a cgf for every real `t`: `t / 2 * log(chi / psi) + log(K_(theta+t)(w0) / K_theta(w0))`.
  - Test values `(K, dK, d2K, d3K, d4K)`, `psi = 1.3`, `chi = 0.9`, from 40-digit arithmetic:
    - `theta = 1.7`, `t = 0.3`: `(1.174524764431, 5.292226469096, 14.10380033283, 79.83819550375, 682.2692682575)`
    - `theta = 0`, `t = 0.3`: `(0.4198507322163, 1.732609411385, 3.234091517252, 15.8506463625, 124.0570850957)`
    - logarithm, `theta = 1.7`, `t = 0.3`: `(0.2826040957394, 1.013786452953, 0.464238257448, -0.1400543319598, 0.03493339446624)`
  - Tried with `UnivariateSaddlePointApprox`, upper tails from 0.5 to `1e-5`: within 1.1% for `theta = 1.7`, 3.3% for `theta = 0`.
  - Birnbaum-Saunders and the reciprocal of an inverse Gaussian need no factory: they follow from `inverse_gaussian`, `gamma(0.5)` and
    `mixture`. Code: the skill's `references/invgauss-implementation/examples.md`.
- [ ] A truncated normal factory, as `scipy.stats.truncnorm`, from the `johnson-continuous-vol1` skill (Johnson, Kotz and Balakrishnan
      1994, Chapter 13). Only `truncated_gamma` exists. The book gives no cgf; the formula is derived in the skill.
  - Normal `(xi, sigma)` cut to `(A, B)`, `a = (A - xi) / sigma`, `b = (B - xi) / sigma`, all real `t`, one end may be infinite:
    `K = xi t + sigma^2 t^2 / 2 + log((Phi(b - sigma t) - Phi(a - sigma t)) / (Phi(b) - Phi(a)))`. `dK` runs over `(A, B)`.
  - `dK = xi + sigma^2 t + sigma m` and `d2K = sigma^2 v`, with `m`, `v` the mean and variance of a standard normal cut to
    `(a - sigma t, b - sigma t)`; `d3K` and `d4K` are its third and fourth cumulant times `sigma^3` and `sigma^4`. The closed forms
    cancel in the tail. Gauss-Legendre quadrature from the mode does not: `trunc_cum` in the skill's `jkb_normal.py`.
  - Test values `(K, dK, d2K, d3K, d4K)`, `xi = 0.5`, `sigma = 1.2`:
    - `(-1, 2)`, `t = -1`: `(-0.210508498629, -0.054018291909, 0.462612624421, 0.228671632538, -0.037746213656)`
    - `(-1, 2)`, `t = 1.5`: `(1.369547706376, 1.256761415752, 0.349767867178, -0.212770148802, 0.081638846839)`
    - `(1, inf)`, `t = 1.5`: `(3.366391394802, 2.860594890990, 1.066774170664, 0.480432622772, -0.193967463867)`
  - Tried with `UnivariateSaddlePointApprox`: the tail of a sum of four is within 1.3% of the exact one down to `5e-4`.
  - It also gives the absolute value of a normal with a mean other than 0, which `folded` refuses: a `mixture` of two truncated ones.
    Code: the skill's `references/normal-implementation/examples.md`.
- [ ] A Fourier-inversion cdf and a copula (Papapantoleon); domains bounded by an ellipse, which `Domain` cannot state.
- [x] Finance: a stop-loss or call helper `E[(X - K)^+]`: `expected_excess` of `UnivariateSaddlePointApprox` and
      `MixtureSaddlePointApprox`, also for a lattice (26.12.120).
- [ ] Finance: conditional covariances and the systematic part of the shortfall (Martin).
- [ ] Bootstrap: BCa and ABC intervals (DiCiccio and Efron); balanced and antithetic resampling (Gigli); an `r*` form of the
      conditional tail.
- [x] More than two means (DiCiccio, Martin and Young): `SmoothFunctionSaddlePointApprox` (27.1.12), see
      `docs/smooth_function_cdf_plan.md`. Open there: a bootstrap wrapper, conditioning.
- [x] `SmoothFunctionSaddlePointApprox` searches for a second constrained maximum and warns (27.1.17, `starts=`).
- [x] `SmoothFunctionSaddlePointApprox` adds up several constrained maxima, without what they share (27.1.18).
- [x] `SmoothFunctionSaddlePointApprox` past a fold: the path goes on at another maximum, and an integral across the fold
      replaces the sum near it (27.1.20).
- [ ] Speed of `SmoothFunctionSaddlePointApprox` with folds: one or two minutes for 14 means, mostly numerical Hessians of `g`. A `g` that takes
      many points at once would help most.
- [ ] A hazard from the scaled density.
- [ ] A Weibull factory, `weibull(shape, scale)`, as `scipy.stats.weibull_min`, which also gives the generalized extreme value law, from
      the `johnson-continuous-vol2` skill (Johnson, Kotz and Balakrishnan 1995, Chapter 22, (22.183)). The book gives no cgf.
  - Shape `c > 1`: `V = E^(1/c)`, `E` standard exponential, has a cgf for every real `t`, without closed form. Integrate over
    `w = log(e)`: the exponent `w - exp(w) + t exp(w / c)` has one peak; go 45 log units down on both sides. The derivatives are the
    cumulants of the tilted law. `c = 1` is `exponential`, `c = 2` is `chi(2, 2**-0.5)`. Refuse `c < 1`: infinite for `t > 0`.
  - `scipy.stats.genextreme(g, xi, theta)` for `0 < g < 1` is `xi + theta / g - (theta / g) V` with `c = 1 / g`; `g = 0` is `gumbel`. For
    `g < 0`, the heavy tails, the mgf is infinite for `t > 0`. The book exchanges the types for `g > 0` and `g < 0` on p. 76.
  - Test values `(K, dK, d2K, d3K, d4K)`, from 30-digit arithmetic:
    - Weibull, `c = 2`, `t = 1.2`: `(1.23685646933, 1.19142055215, 0.295369399201, 0.0691135702262, -0.0023352786323)`
    - Weibull, `c = 1.5`, `t = 2`: `(3.06493574396, 2.52812583192, 1.48781328621, 0.924800349841, 0.296505543268)`
    - `genextreme(0.3)`, `t = 1.7`: `(1.854770535, 1.721923741, 0.5823007618, -0.280562229, 0.07612607732)`
    - `genextreme(0.3)`, `t = -4`: `(5.666755679, -2.881272212, 0.6036420326, 0.07129889928, 0.0209621269)`
  - Tried with `UnivariateSaddlePointApprox`: one variable with `g = 0.3` is within 3% of the exact tails. Code: the skill's
    `references/extreme-implementation/examples.md`.
- [ ] A Gompertz factory for sums of lifetimes, `gompertz(c, scale)`, as `scipy.stats.gompertz`, from the same chapter, (22.204): hazard
      `k exp(a y)` for `y >= 0`, with `c = k / a` and `scale = 1 / a`. The book gives no cgf; the formula is derived in the skill.
  - `K = c - (t / a) log(c) + log(Gamma(1 + t / a, c))`, with the upper incomplete gamma function, finite for every real `t`.
    `scipy.special.gammaincc` refuses `1 + t / a <= 0`, so integrate the tilted density over `y > 0` instead, exponent
    `(a + t) y - c (exp(a y) - 1)`, which works for every `t` and gives the derivatives too.
  - Test values `(K, dK, d2K, d3K, d4K)`, `k = 0.05`, `a = 0.8`:
    - `t = 1.2`: `(4.50578487036, 4.34604546013, 0.759710233329, -0.431367128147, 0.411926160866)`
    - `t = -2`: `(-3.26397249644, 0.719020885807, 0.444909958347, 0.455457344411, 0.542824297263)`
  - Tried with `UnivariateSaddlePointApprox`: one variable is within 2% of the exact tails, but 9% in the lower tail at 1, near the
    end at 0. Code: as above.
- [ ] More cgfs: Weibull (Ohman-Strickland and Casella; see the item above), generalized Poisson (a Lagrangian law, see `srivastava-generating-functions`),
      Wilks and related MANOVA statistics (Butler and Wood); the null distribution of Wilks' lambda is a sum of `logbeta`s. The
      logarithm of a Weibull variable is `-1 * gumbel(...)` or `loggamma(1, loc, scale)`.
- [ ] A random loss given default in `from_gaussian_copula` and `from_vasicek` (Huang and Oosterlee).
- [ ] Bootstrap: strata or case-control weights in `MultivariateEstimatingEquationSaddlePointApprox` (Wang and Carroll); scores built
      from GMM moment conditions (Sowell); Kaplan-Meier weights (Jeganathan); control variates (Gigli).
- [ ] Conditional: enumerating a conditional sample space (Kolassa); a probability of a rectangle, and p-values for the largest or
      smallest of several variables (Butler and Sutton).

## Tooling / packaging

### [x] 16. Python version floor conflicts with the syntax in use

- **Where:** `spapprox/diff.py:345`, `496` use `retval.T[*sel]` /
  `self._partials[*ijk]` -- star-in-index is Python 3.11+, while
  `pyproject.toml` declares `requires-python = ">=3.9"`.
- **Symptom:** `ruff check .` fails with 7 errors: 4 invalid-syntax (2 here, 2
  in `examples/`), 2 F401, 1 E741.
- **Decide:** either raise the floor to `>=3.11`, or rewrite the indexing
  expressions as `tuple(...)` subscripts.
- **See also:** item 25 (CI).
- **Fixed:** Raised the floor to `requires-python = ">=3.11"`, and fixed the remaining F401 and
  E741 in `examples/`; `ruff check .` passes.

---

## Needs a literature check (unresolved)

### [x] 56. Bivariate cdf converges too slowly under dependence

- **Where:** `spapprox/spa.py:836-912`
- **What:** even with items 17 and 18 fixed, the error for dependent pairs only
  shrinks like `n^(-1/2)` as shape parameters grow by a factor `k`, whereas a
  second-order method should give `1/n` (as the independent case does).
- **Evidence (max abs error):**

  | Case                                                    | k=1   | k=4   | k=16   | k=64   |
  | ------------------------------------------------------- | ----- | ----- | ------ | ------ |
  | `(Z1, Z1+Z2)`, exact by quadrature                      | 0.043 | 0.042 | 0.029  | 0.0175 |
  | `bivariate_gamma([2, 1, 3]) * k` vs 4M-draw Monte Carlo | 0.023 | 0.016 | 0.0095 | --     |

- **Diagnosis:** the code matches Paolella (2007) eq. (5.22) and Wang (1990) eq. (25)
  term by term (Paolella's undefined `w0` is Wang's `w_{u0}`, i.e. `w_tilde`). What was
  missing is the order-of-integration rule of Wang (1990) section 5 / Paolella Remark
  (a): integrate first over the variable whose `w_tilde_0` is smaller. The code always
  integrated over the second variable first. With the rule, Wang's Table 1 (n=10,
  bivariate gamma) is reproduced to the printed digits; without it, e.g. 0.053 instead of
  0.125.
- **Partially fixed:** `_bivariate_formula` picks the order per point (consistently
  across a near-axis interpolation stencil). Max abs error for `bivariate_gamma([2, 1, 3] * k)`
  vs exact quadrature:

  | k                 | 1     | 4      | 16     | 64     | 256     |
  | ----------------- | ----- | ------ | ------ | ------ | ------- |
  | before            | 0.245 | 0.076  | 0.033  | 0.015  | 0.0073  |
  | with Wang's order | 0.035 | 0.0050 | 0.0023 | 0.0013 | 0.00073 |

  Regression tests: `test_bvar_cdf_wang_1990_table_1`, `test_bvar_cdf_dependent_accuracy`,
  `test_bvar_cdf_invariant_to_relabeling`.

- **Limitation of Wang's method:** the error still shrinks like `n^(-1/2)` at fixed
  standardized points.
  This is intrinsic to Wang's formula (Wang's own table has errors of ~0.009 at n=10;
  Kolassa & Li (2010) note that Wang's argument is incomplete near the pole). Two more
  findings:
  - Wang's formula can exceed 1 in the upper-right corner, e.g. 1.0012 for
    `bivariate_gamma([10, 10, 10])` at `x=(40, 40)`.
  - Replacing the factor `1/w_tilde_0 - 1/u_tilde_0` in Wang's `I21` with the marginal
    Lugannani--Rice correction `1/x_tilde - 1/(t_tilde_0 sqrt(K_tt))` is 3--20x more
    accurate at k=1, but does not change the rate. It is not in the literature, so it was
    not adopted.
- **Resolved:** the default is now `cdf(..., backend="KL")`, the method of Kolassa & Li
  (2010) / Li (2009, PhD thesis, ch. 3), which has relative error `O(1/n)`. Wang's method
  is kept as `backend="Wang"`. Max abs error for `bivariate_gamma([2, 1, 3] * k)` vs
  exact quadrature:

  | k    | 1      | 4      | 16     | 64     | 256    |
  | ---- | ------ | ------ | ------ | ------ | ------ |
  | Wang | 0.035  | 0.0050 | 0.0023 | 0.0013 | 7.3e-4 |
  | KL   | 4.1e-3 | 8.9e-4 | 2.5e-4 | 6.5e-5 | 1.7e-5 |

  Three things were needed that the paper omits:
  - The cubic term of `I^∅`, which the thesis only references to Kolassa (2003). Only
    `w_tilde_2(w_1)` is non-quadratic, so `g_111 = 3 w2' w2''`, `g_112 = w2''`, and the
    other cubic derivatives vanish. The Gaussian integrals follow by applying
    `(-d/db_i - u_hat_i)` to the bivariate normal tail. Without this term the error is
    `O(n^(-1/2))` and worse than Wang's. (Also: the thesis prints the correlation as
    `c/(1+c^2)`; it is `c/sqrt(1+c^2)`.)
  - Applying the upper-tail formula in the orthant where both saddlepoint components are
    positive (reflect `K(±s, ±t)`), then inclusion--exclusion with univariate
    Lugannani--Rice marginals. Without this, `C = exp(...)` blows up when the orthant
    probability is close to 1.
  - The reflection makes the result jump across the axis `t_2 = 0` (up to 3.4e-3 at
    k=1), because the `X_1` marginal tail implied by KL differs from Lugannani--Rice at
    `O(1/n)`. It is continuous across `t_1 = 0`. The two variable orders are therefore
    blended with weight `z_2^2/(z_1^2+z_2^2)` on the given order (`z` the standardized
    saddlepoint). This is continuous (jumps < 1e-7), symmetric in the variables, and as
    accurate as either order. Picking the order with the smaller `|z|` still left jumps of
    6.6e-4.

  The general-`d` version of these three steps (nested roots, cubic term via
  `(-d/db_i - u_hat_i)`, reflection, blending over the `d!` orders) is derived in phase B of
  `docs/multivariate_cdf_plan.md` and implemented in `spapprox/kl.py`; still not checked
  against the literature.

  Regression tests: `test_bvar_cdf_dependent_accuracy` (both backends),
  `test_bvar_cdf_kl_continuous_near_singularities`, `test_bvar_cdf_invariant_to_relabeling`
  (both backends), KL checks in the independence and near-axis tests.

- **Remaining findings (not fixed):**
  - KL does not factorize exactly under independence: max error 4.6e-3 for
    `gamma(3) x gamma(5)`, versus 1.3e-4 for the product of the Lugannani--Rice marginals
    (and for Wang, which factorizes exactly). Adding the `O(1/n)` term
    `I^{12} = phi(w1) phi(w2) [G(t) - G(t1, 0) - G(0, t2) + 1] / (w1 (w2 - w2_check))`
    restores factorization (1.3e-4), but trades accuracy under dependence: max error with
    vs without it 2.1e-3 vs 5.1e-3 at correlation 0.09, but 2.0e-2 vs 6.6e-3 at 0.75. Not
    adopted.
  - The "Wang can exceed 1" and `I21` variant findings above still apply to
    `backend="Wang"`.

---

## Working notes

- Full suite takes ~16 min (~4 min with `-m "not slow"`); iterate with targeted `pytest tests/test_X.py`.
- Numerical tests compare against `scipy.stats` with tolerances. If a fix shifts
  results, establish whether it is a regression or a genuinely better
  approximation _before_ touching any tolerance.
- Check for `tofix`-marked tests that may already document some of these
  behaviours -- those markers should be removed as the corresponding items land.
- Several items share a root cause; fix them together:
  - domain/scale units: 10, 14, 21, 22 (and 26 for `intersect`);
  - in-place mutation: 2, 11.
- The univariate lattice cdf is continuity-corrected with `cdf(..., delta=span)`
  (`poisson(3)` at `x=3`: 0.646 vs exact 0.647; without `delta` 0.538).
- Suggested first batch (unambiguous one-liners, high impact): items 9, 3, 8, 6,
  7, 19, 1, 17, 18. Then the hangs (24) and the near-zero cdf guard (23).

# Plans

The plan is to work on applications, and add more functionality based on what can be found in the literature.

All the funtionality in this package should make the results achieved in most papers trivial.

## Additional distributions

These would go into cgfs.py

- [x] add asymmetric laplace: `asymmetric_laplace`
- [x] add generalized normal distribution: `generalized_normal`, the cgf by quadrature, `beta >= 1`;
      exact for `beta` 1 (Laplace) and 2 (normal, split normal in the asymmetric version)
- [x] add asymmetric generalized normal distribution: `asymmetric_generalized_normal`, the
      asymmetric exponential power version (shape and scale per side, or a skewness `kappa` as in
      `asymmetric_laplace`). Hosking's log-normal-type
      skewed version is not possible: its cgf is infinite on one side of zero
- [x] skewed version of any symmetric distribution: `two_piece`, from the cgf of its absolute
      value, `folded` (quadrature of the density) or `half_normal`, see `docs/two_piece_plan.md`
- [x] faster (asymmetric) generalized normal cgf: fixed double exponential quadrature,
      vectorized over `t`, see `docs/asym_gen_norm_speed.md`
- add Cheriyan and Ramabhadran's multivariate gamma distribution (Kotz 2000, Section 48.3.1). No new cgf needed: for shapes
      `theta_0, ..., theta_k` it is `MultivariateCumulantGeneratingFunction.from_univariate(*[gamma(s) for s in theta]).ldot(A)` with
      `A = np.hstack([np.ones((k, 1)), np.eye(k)])`. Checked for `k = 3`: `K`, `dK` and `d2K` are exact. Other 0/1 matrices `A` give McKay's
      law, running sums (Mathai and Moschopoulos 1992) and Prekopa and Szantai's law, so a factory that takes `A` covers them all.
      `(0.7, 1.1, 2, 0.4)` at `t = (0.2, -0.3, 0.4)`: `K = 0.174732087774`, `dK = (2.375, 2.5384615385, 1.6666666667)`
- add Gaver's multivariate gamma (Kotz 2000, Section 48.3.2): shape `a`, one correlation `r` for all pairs,
      `K = -a log((P - r) / (1 - r))`, `P = prod(u_j)`, `u_j = 1 - (1 - r) t_j`, finite for `u_j > 0` and `P > r`. With `e_j = (1 - r) / u_j`
      and `D = P - r`: `K_j = a P e_j / D`, `K_ij = a r P e_i e_j / D^2`, `K_jj = a P^2 e_j^2 / D^2`. In two dimensions it is
      `jensen_multivariate_gamma` with squared correlation `r`. `a = 1.3`, `r = 0.4`, `t = (0.2, -0.3, 0.4)`: `K = 0.562740640434`,
      `dK = (1.7973606315, 1.3404045387, 2.0811544154)`, `K_12 = 0.9393111592`
- add the Farlie-Gumbel-Morgenstern bivariate gamma (Kotz 2000, eq. 48.19, misprinted there): shapes `a, b`, `|lam| <= 1`, also
      negative correlation, at most `1/pi` in size. `K = -a log(1 - t_1) - b log(1 - t_2) + log(1 + lam m_a(t_1) m_b(t_2))` for `t_i < 1`,
      `m_a(t) = 2 betainc(a, a, 1 / (2 - t)) - 1`, `m_a'(t) = 2 (1 - t)^(a - 1) (2 - t)^(-2a) / B(a, a)`. `a = 1.7`, `b = 2.6`, `lam = -0.8`,
      `t = (0.3, -0.4)`: `K = -0.215301451739`, `dK = (2.6286781063, 1.7524598092)`, `K_12 = -0.3835299411`
- [x] add Jensen's multivariate Gamma (See Butler 2007, page 77): `jensen_multivariate_gamma`;
      the domain is declared as the linear outer bound `t_i < (sigma^{-1})_ii`, K is NaN beyond the
      positive definiteness boundary
- [x] multinomial distribution (see Butler 2007, page 80): `multinomial`, cgf of the first k-1 counts
- [x] add bivariate poisson distribution (see Butler 2007, page 81): `bivariate_poisson`
- add multivariate exponential as special case of gamma: shape 1 in `jensen_multivariate_gamma` (Moran-Downton in two dimensions) or in Gaver's law above
- also see Butler 2007, page 90 for higher order expansions
- [x] add multinomial bootstrap of the mean: `multivariate_empirical` with
      `multivariate_sample_mean`, the vector analogues of the univariate factories
- [x] negative binomial distribution: `negative_binomial`, and `geometric`
- [x] inverse Gaussian distribution: `inverse_gaussian`, as `scipy.stats.invgauss`
- see the exercise in Butler for the multivariate logistic distribution

## Applications

First application would be bootstrapping, and the various froms it can take.

Additional approximations would go into spa.py
Or into a separate model, e.g., bootstrap.py

- conditional distribution, `X_i | X_J = x_J` (done on branch `feature/conditional-skovgaard`, see
  `docs/conditional_cdf_plan.md`): `MultivariateSaddlePointApprox.conditional_cdf` (Skovgaard,
  `backend="Kolassa"` for second order, `delta=` for a lattice `X_i`) and `conditional_pdf`.
  Marginal approximations are available as `spa[i]`, `spa[[i, j]]`. Follow ups, in order:
  - [x] normalize `conditional_pdf`: `normalize_pdf=True` by default, quadrature in `tau_i`
        along the profile saddle path. The second-order pdf correction is still open
  - [x] the `condition()` stub was removed, use `conditional_cdf` / `conditional_pdf`
  - [x] `P1`, the first continuity correction of Butler (4.15)-(4.16), for comparison with `P2`:
        `conditional_cdf(..., delta=..., correction=1)`, Skovgaard backend and one variable of
        interest only. On the binomial test it is ~4x less accurate than `P2`
  - vector of interest, `P(X_I >= x_I | X_J = x_J)`: phase F, Kolassa & Li (2010) section 4,
    see `docs/conditional_vector_plan.md`. F1, two variables of interest, is done:
    `conditional_cdf(x, given, i=[a, b], delta=...)`, continuous and lattice. F2, three or
    more variables of interest, is done too: `conditional_cdf(x, given, i=[a, b, c, ...],
delta=...)`, on the general-`d` engine of phase B (`spapprox/kl.py`)
  - [x] the bivariate `"KL"` cdf, also conditional, dropped the `I^{1,2}` term of Kolassa & Li
        (2010), so its relative error did not vanish at a fixed large deviation point (-2.4%,
        -1.2%, -0.85% for two independent gamma(n) means at (1.3, 1.25), n = 10, 40, 160). Added,
        together with the remainder of `I^{2}`, which evaluates `H^{2}` at `w1 = 0`. Now equal
        to the product of the Lugannani-Rice marginals for independent components, and O(1/n) at
        large deviations for dependent ones. Dirichlet Table 3 errors: -1.1/-12.8/-12/-12% ->
        +1.0/+3.5/+3.4/+3.4%. On the conditional lattice multinomial test the error at s = 12 is
        -1.5% at (1, 2), was +0.5%: it is now about the sum of the errors of the conditional
        marginals (-1.4%), which the old version partly cancelled by accident. It converges at
        O(1/s), the old one did not (+1.7% at s = 192).
        `_bvn_tail_derivatives` now uses the log-scale tail whenever `A^{-1} b >= 0`, the normal
        cdfs lost relative accuracy in small tails
  - non-linear conditioning `Z = g(X, Y)`: phase G, Wang (1993). Lower priority
- conditional bootstrap, Booth, Hall and Wood (1992):
  - [x] saddle point approximation of the nonpivotal conditional bootstrap of a vector mean,
        their Section 4: `multivariate_empirical`, `multivariate_sample_mean` and
        `conditional_cdf`, see `examples/example_bootstrap_conditional.py` (Table 3)
  - [x] Monte Carlo conditional bootstrap in `spapprox/bootstrap.py` (`ConditionalBootstrap`,
        `optimal_tilt`, `conditional_bootstrap_bandwidth`), see
        `examples/example_bootstrap_conditional_coverage.py` (Table 2) and
        `docs/conditional_bootstrap_plan.md`: the kernel-smoothed
    (windowed) conditional bootstrap, nonpivotal and pivotal (Studentized, which has error
    O(n^{-1}) instead of O(n^{-1/2})), importance resampling with exponential tilting
    (Section 2.5), the plug-in bandwidth of Section 2.4 and conditional confidence intervals
- resampling distributions, Booth and Butler (1990): done with
  `EstimatingEquationSaddlePointApprox` (scalar estimating equations, multinomial and Dirichlet
  bootstrap, delete-m jackknife) plus examples for the permutation tests using the existing
  algebra, see `docs/estimating_equations_plan.md`. Follow ups:
  - [x] vector-valued estimating equations (several parameters):
        `MultivariateEstimatingEquationSaddlePointApprox`, see
        `docs/vector_estimating_equations_plan.md` and `examples/example_bootstrap_regression.py`.
        Follow up: marginal tail approximations (Jensen & Wood) instead of the tabulated grid
  - [x] continuity correction for the permutation and jackknife distributions:
        `EstimatingEquationSaddlePointApprox(..., delta=span)`, for a lattice `S(tau)`, e.g. a
        mean of integer data, see `examples/example_bootstrap_lattice.py`; Wilcoxon rank sum test
        in `examples/example_permutation_two_sample.py`. The paper calls the correction for its
        Table 1 negligible, but for the pain relief data it moves the one-sided level from 0.0486
        to 0.0502 (exact 0.0507)
  - [x] the analgesia data of Booth and Butler (1990), Table 1 (b), did not reproduce the
    published exact significance level: a sign typo in our data, fixed, see item 67
- implement multivariate saddle point approximations
  - cdf for any dimension: phase A of `docs/multivariate_cdf_plan.md` is done,
    `MultivariateSaddlePointApprox.cdf(backend="Kolassa")` (Kolassa 2003). Error
    `O(1/n)`, about 1.5x that of `"KL"` in 2-D; exact for the normal; continuous;
    symmetric
  - [x] phase B: `MultivariateSaddlePointApprox.cdf(backend="KL")`, Kolassa & Li (2010) for
        any `d` (`spapprox/kl.py`), with the general-`d` cubic term of `I^∅`, all `2^d` subset
        terms, reflection and inclusion-exclusion, and a recursive blend over the `d!` orders.
        `d = 2` reproduces the bivariate `"KL"`; for a 3-D gamma it is 1.7-2.6x more accurate
        than `"Kolassa"` in absolute error and up to 10x in relative tail error, `O(1/n)`.
        Lattice when all spans are positive. Default stays `"Kolassa"` (cost about 0.7 s per
        point for `d = 3`). Open: direction-dependent limits where two or more saddlepoint
        components vanish, an `n^{-3/2}` slope kink across `t_j = 0` for `d = 3`, and mixed
        lattice/continuous spans for `d > 2` (the bivariate `"KL"` supports them); see "Phase B: outcome" in `docs/multivariate_cdf_plan.md`
  - [x] `fit_cdf` for the multivariate case: tabulates the cdf on a tensor grid in `x` and
        interpolates (PCHIP by default), see `docs/multivariate_fit_cdf_plan.md`
  - [x] lattice variables: continuity-corrected version of Kolassa (2003) eq. (13),
        `MultivariateSaddlePointApprox.cdf(x, delta=...)`, any dimension, also mixed lattice and
        continuous components, see `docs/multivariate_lattice_cdf_plan.md`
  - [x] bivariate `"KL"` and `"Wang"` cdf returned NaN, plus `invalid value in sqrt` warnings,
        in `examples/example_Wang1990.py`, e.g. cells (x=0, y=1.0) and (x=-1.0, y=0.0). Cause: `x`
        at a marginal mean up to roundoff, so the _marginal_ saddlepoint is ~1e-15 and
        `2 (t x - K(t))` came out slightly negative. Fixed by clipping these arguments at zero
        (`_signed_root`); regression test `test_bvar_cdf_at_marginal_mean_from_t`
- implement other bootstraps
- conditional distributions
- approximation for discrete distributions (lattice variables). Open items:
  - [x] univariate cdf continuity correction (Daniels, 1987; Butler ch. 1.2.3):
        `cdf(..., delta=span)`, LR and BN. `infer_t_range` still excludes lattice tails
  - [x] univariate lattice pmf: `pdf(..., delta=span)` returns `delta * f(x)`, not
        normalized by default (integrating the density is a poor normalization for a lattice,
        e.g. 41% relative error for `poisson(0.5)` vs 8% unnormalized). Possible refinement:
        normalize by summing over the lattice, and Daniels' second-order terms
  - [x] univariate first continuity correction `Pr1` (Daniels 1987; Butler (1.27)-(1.29)):
        `u1 = (1 - exp(-t)) sqrt(K''(t))` at the uncorrected saddlepoint of `k`, and
        `F(k - 1) = 1 - Pr1(X >= k)`. Butler 1.2.6 recommends computing both `Pr1` and `Pr2`,
        as neither dominates (Pr1 often slightly better, e.g. Poisson/binomial left tails,
        Tables 1.12-1.13). Done: `cdf(..., delta=..., correction=1)` reproduces Butler Tables 1.7
        and 1.12; the default `correction=2` is `Pr2`.
        `Pr3` and the alternative left tail `F1a` are not competitors, skip them
  - [x] unconditional bivariate cdf for lattice variables:
        `BivariateSaddlePointApprox.cdf(x, delta=...)`, `"KL"` only, Kolassa & Li (2010) Section 3
        at `x + delta/2` with `rho(tau) = 2 sinh(tau delta / 2) / delta` (`_LatticeBivariateApprox`;
        plan: `docs/bivariate_lattice_cdf_plan.md`). Two independent Poissons (3, 4) at (2, 3):
        0.181 vs exact 0.183 (uncorrected 0.102); reproduces the paper's Table 2 to within 0.7%.
        Done: `"Kolassa"`, any `d`, also mixed (Kolassa (2003) eq. (13)); `"Wang"` (Wang (1990)
        Theorems 2-3: `t0` replaced by `(1 - exp(-t0 delta)) / delta` in the factors, evaluated at
        `x + delta`, as the univariate `correction=1`; the review's `1 - e^{t0}` at `x`, the
        reflected version, is less accurate and fails at the lower support boundary). Poissons
        (3, 4): within 0.24% of exact (product of the univariate `Pr1`); Table 2 binomial sums:
        within 4.2% (`"KL"` 0.1%, uncorrected `"Wang"` 26%). Mixed lattice/continuous components
        for `"KL"` and `"Wang"` (`delta=[1, None]`, same convention as `"Kolassa"`): Poisson(3) and
        independent gamma(4) give the product of the marginals, KL within 5% (at x1 = 0) / Wang
        0.6%; dependent `(N0 + N1, N0 + G)`: KL 0.8% -> 0.2% for 4 times the means, Wang 3.7%.
        `fit_cdf(delta=)`: tabulates the smooth corrected approximation `cdf(x, delta=)` on the
        usual grid (no lattice origin needed), used only for the same backend and `delta`
        (plan: `docs/bivariate_lattice_cdf_plan.md`, follow-ups)
  - near-lattice variables: for `N + G`, with `N` on a lattice with span `delta` and a small
    independent continuous `G`, neither the continuous nor the lattice approximation is
    accurate. Add the alias saddlepoints `tau + 2 pi i k / delta`, `k != 0`, to the inversion,
    which interpolates between both; their relative weight is
    `|M_G(tau + 2 pi i / delta) / M_G(tau)|`, `exp(-2 pi^2 sigma^2 / delta^2)` for normal
    `G`, see `docs/multivariate_lattice_cdf_plan.md`. Research level, start with `d = 1`
  - conditional cdf for a vector of interest `P(X_I >= x_I | X_J = x_J)`, continuous and
    lattice: phase F above (Kolassa & Li, 2010, section 4). Done for two variables of
    interest, `conditional_cdf(i=[a, b], delta=...)`, and for three or more (F2)
  - [x] `bernoulli(p)` factory in `cgfs.py` (wraps `binomial(n=1, p)`). Example 2 of
        `examples/example_Kolassa2003.py` now builds its null CGF as
        `from_univariate(*[binomial(n=m_j, p=0.5)]).ldot(Z.T)` and shows the first and second
        continuity corrections side by side. Bonferroni sums: 0.01756 (first), 0.01727 (second).
        Explained with the lattice `"Kolassa"` cdf: the paper's 0.01709 is Boole's law with the
        pair and triple orthants (eq. (13)), which the example now reproduces; exact 0.01713
- bootstrap for robust estimators (Kuonen, 1998): `EstimatingEquationSaddlePointApprox` with
  Poisson weights covers monotone M-estimators. Done: Huber location estimate in
  `examples/example_bootstrap_robust_estimator.py`
- Kuonen (2001), "Computer-intensive statistical methods: saddlepoint approximations with
  applications in bootstrap and robust inference", EPFL thesis 2449 (open access on
  Infoscience). Chapter 5 ("Bootstrap distributions") was listed here as "saddlepoint
  approximation of the EDF"; its sections 5.1 and 5.3 (bootstrap of the mean, estimating
  equations, Huber M-estimates) are covered by `EstimatingEquationSaddlePointApprox`. Open:
  - [x] quadratic forms in normal variables (chapter 3; Kuonen 1999, Biometrika): done,
        `noncentral_chi2`, `weighted_chi2` and `quadratic_form` (with a linear term), see
        `docs/quadratic_forms_plan.md`; reproduces Tables 3.2-3.4. Kuonen's noncentral cgf is
        misprinted. Example: `examples/example_quadratic_form.py` (also Durbin-Watson). Open:
    - [x] ratios `R = Q1 / Q2` with a positive denominator as a feature:
          `RatioSaddlePointApprox.from_quadratic_forms` detects the positive denominator; the
          density is Daniels' (the first-order density of Broda and Paolella (2011) eq.
          (32.55) / Lieberman (1994)). Durbin-Watson in `example_ratio_quadratic_forms.py`.
          Open: serial correlation (Daniels 1956)
    - [x] ratios with a denominator of either sign (Fieller-Creasy): Broda and Kan (2016),
          `RatioSaddlePointApprox` with `multivariate_quadratic_form`
    - [ ] other applications: variance component tests, Cramer-von Mises / Anderson-Darling
          (infinite weighted chi2 sums, truncated).
          Done: delta-gamma VaR (`examples/example_delta_gamma_var.py`), expected shortfall
          (`expected_shortfall`), the test for no effect, Kuonen section 3.5.1
          (`examples/example_test_no_effect.py`), and the test for linearity, section 3.5.2
          (`examples/example_test_linearity.py`), both on simulated data; on his Great Barrier
          Reef subsamples in `examples/example_Kuonen2001.py`; Box-Pierce / Ljung-Box for AR(1) residuals and the
          weighted version of Fisher and Gallagher (2012), whose limits are weighted chi2 sums
          (`examples/example_portmanteau.py`)
    - [x] Imhof's exact method as a public function: `spa.imhof_sf`
  - [x] saddlepoint mixture approximation for bootstrap distributions with an outlier
        (section 5.2): with an outlier `x_j` the bootstrap mean is multi-modal (one mode per
        resample count `r` of `x_j`), the plain saddle point approximation is unimodal. Use
        `P(X* <= x) = sum_r F_s(x | f_j* = r) Binom(r; n, 1/n)`, truncated at `r ~ 4`, with `F_s` the
        saddle point cdf given `f_j* = r`. Benchmark: Daniels and Young (1991) data,
        `-0.4621, -0.4608, -0.4492, -0.3830, -0.3109, -0.2282, -0.0896, 0.0927, 0.2183, 2.0723`.
        (Daniels and Young print `0.2183` for the squared datum; recomputing it gives `0.2186`,
        which moves the density by at most 0.0002.)
        Natural on top of a generic mixture combinator (below). Kuonen's rule of thumb: the plain
        approximation fails beyond the boxplot fence at about 3 IQR. Done:
        `MixtureSaddlePointApprox.from_bootstrap_outlier`, keeping every `r` (truncating at 4
        and renormalizing lifts the upper tail); exact enumeration as the benchmark;
        `examples/example_bootstrap_outlier.py`, see `docs/outlier_bootstrap_plan.md`. Open:
    - [x] several outliers: multinomial joint counts, one component per count vector:
          `from_bootstrap_outlier(x, outlier=[i, j])`, see `docs/several_outliers_plan.md`
    - [x] statistics other than the mean: `outlier=` of `StudentizedMeanSaddlePointApprox` (cdf
          error 0.085 to 0.002 for the EMT6 data) and `StudentizedHuberSaddlePointApprox` (0.068
          to 0.002 with proposal 2 and `k = 2.5`; no gain with `k = 1.345` and n >= 20). Huber
          with a fixed scale, not studentized, does not need it. See
          `docs/outlier_studentized_plan.md`. Open: densities in separate pieces in the nuisance
          (copper data, proposal 2, `k = 2.5`), of which `"integrate"` finds one
  - [ ] studentized bootstrap distributions (chapter 6; Daniels and Young 1991; Kuonen 2001,
        Statistics and Computing; Davison and Hinkley 1997, section 9.5): the bootstrap
        distribution of `(t* - t) / v*^(1/2)` for the mean and for (studentized) Huber M-estimates,
        including Huber's proposal 2. Plan: `docs/studentized_bootstrap_plan.md`
    - [x] steps 1-4: the studentized mean and bootstrap-t intervals,
          `StudentizedMeanSaddlePointApprox`, on Laplace, Temme and integrated marginals of
          `MultivariateEstimatingEquationSaddlePointApprox` (`backend=`); reproduces Daniels
          and Young's Table 3
    - [x] step 5: Huber M-estimates, fixed scale, MAD scale and proposal 2:
          `StudentizedHuberSaddlePointApprox`, with the count within `k` fixed as in Davison and
          Hinkley's Example 9.20. The count random: `count="random"`, now the default, the count as a lattice
          estimating equation, within 0.007 of Monte Carlo of the full statistic, which the
          fixed count misses by up to 0.04; see `docs/huber_random_count_plan.md`. Open: the
          coverage study with the random count
    - [x] step 6: coverage example after Kuonen's Table 7.4,
          `examples/example_studentized_bootstrap_coverage.py`. The mean's saddle point matches
          the Monte Carlo bootstrap-t; Temme undercovers by 1-2 points for proposal 2 (kinks);
          fixing the count costs 0.2-1.4 points
    - [x] Temme for piecewise smooth `psi`: smoothing its derivatives across the kinks, or
          `psi` itself, does not reach the accuracy of `"integrate"`. Instead `"integrate"` now
          solves its saddle points in batches: 1-2 s instead of 6-15 s, with the same accuracy
  - [x] coupon collector's problem (chapter 4): saddle point approximation of the number of
        draws needed, a sum of independent geometric variables: the `geometric` factory and
        `examples/example_coupon_collector.py`
- mixture models, `K(t) = log sum_i p_i exp(K_i(t))`: not expressible with the current algebra,
  needs a combinator in `cgf_base.py` next to `+` and `ldot`.
  Plan: `docs/mixture_compound_plan.md`. Cases:
  - [x] finite mixtures (scale mixtures of normals, regime models): `spa.mixture`, and
        `MixtureSaddlePointApprox` to mix component approximations
  - [x] compound / random sums, `K(t) = K_N(K_Y(t))`, e.g. compound Poisson
        `lambda (M_Y(t) - 1)`, for aggregate losses in insurance and operational risk:
        `spa.compound`, `spa.compound_poisson`, and `MixtureSaddlePointApprox.from_compound`
        for the atom at zero
  - [x] multivariate mixtures and compound sums (vector severity, or a vector count with one
        severity per component): `spa.mixture` and `spa.compound` with multivariate arguments,
        see `docs/multivariate_mixture_compound_plan.md`
  - [x] splitting off the atoms of a multivariate compound sum, and a multivariate
        `MixtureSaddlePointApprox` (mixing joint approximations):
        `MultivariateMixtureSaddlePointApprox` and its `from_compound`, see
        `docs/multivariate_mixture_atoms_plan.md`
  - [x] VaR and ES contributions per coordinate for `MultivariateMixtureSaddlePointApprox`,
        atoms included: `var_contributions`, `es_contributions`, see
        `docs/multivariate_mixture_contributions_plan.md`
  - [x] conditional distributions for `MultivariateMixtureSaddlePointApprox`:
        `conditional_cdf`, `conditional_pdf`, `conditional_ppf` (lattice with `delta`), and
        `conditional_weights` for the probabilities of the parts, see
        `docs/multivariate_mixture_conditional_plan.md`. Open: a faster normalization of the
        conditional densities of compound sums; the conditional cdf given a lattice value at a
        bound of its support (NaN now), e.g., the smallest possible loss of a line
  - [x] follow-ups: a more accurate finite-horizon ruin
        probability, especially with diffusion: a generalized Seal formula, `psi(u, t)` with
        `backend="Seal"` (default), within 1% at second order, see `docs/ruin_seal_plan.md`.
        Open: speed (about 5 s per distinct `t`, mostly the generic saddle point solver).
        Done: the outlier bootstrap mixture (above),
        `MixtureSaddlePointApprox.from_bootstrap_outlier`; ruin probabilities,
        `RuinProbability` and `equilibrium`, see `docs/ruin_probability_plan.md`; their
        sensitivity to the claim distribution, `RuinProbability.sensitivity`, see
        `docs/ruin_sensitivity_plan.md`; diffusion and the finite horizon,
        `RuinProbability(..., diffusion)` and `psi(u, t)`, see `docs/ruin_finite_horizon_plan.md`
- [x] extended empirical saddlepoint (Feuerverger 1989; Fasiolo, Wood, Hartig and Bravington
      2018, Electron. J. Stat. 12(1), R package `esaddle`): `ExtendedEmpiricalSaddlePointApprox`,
      see `docs/extended_empirical_plan.md`. Left out: synthetic likelihood fitting, sampling,
      marginals, conditionals and a cdf in more than one dimension
- [x] truncated cgf for general statistics: the cgf from given cumulants, `truncated_cgf`, and
      the cumulants from data, `von_mises_cumulants`, see `docs/truncated_cgf_plan.md` (Easton and Ronchetti 1986; Gatto and Ronchetti
      1996; Wang 1992): build an approximate cgf from the first 3-4 cumulants of a statistic
      (e.g. from its von Mises expansion) and apply the saddle point approximation, for
      statistics without a tractable cgf (correlation coefficient, variance ratios)
- [ ] saddlepoint smoothers for discrete data (Davison and Wang 2002, Biometrika): saddle point
      approximation as a smoother of discrete distributions, e.g. p-values of exact conditional
      tests. Read the paper before scoping

## Review: Alhejaili and AlGhamedi (2025)

"A review of saddle-point approximation: theory and applications", Adv. Appl. Stat. 92(3),
343-390. Sections 1-2 and 4 are a literature survey; section 3 states the formulas. Coverage of
section 3 by the package, checked against the primary sources (Butler 2007, Wang 1990):

| Review    | Formula                            | Status                                              |
| --------- | ---------------------------------- | --------------------------------------------------- |
| (4)-(5)   | univariate pdf/pmf                 | `pdf`, `pdf(delta=)`                                |
| (6)-(7)   | Lugannani-Rice, limit at the mean  | `cdf(backend="LR")`, interpolated near `t=0`        |
| (8)-(9)   | first continuity correction `Pr1`  | `cdf(..., delta=, correction=1)`                    |
| (10)-(12) | second continuity correction `Pr2` | `cdf(delta=)`, matches Butler Table 1.7             |
| (13)      | third approximation `Pr3`          | missing, by choice (Butler: not a competitor)       |
| (14)-(21) | Wang (1990) bivariate cdf          | `cdf(backend="Wang")`, plus `"KL"` and `"Kolassa"`  |
| (22)-(23) | Wang (1990) discrete versions      | `cdf(backend="Wang", delta=)`, at `x + delta`       |
| (24)-(25) | multivariate pdf                   | `MultivariateSaddlePointApprox.pdf`                 |
| (27)-(33) | double saddlepoint pdf             | `conditional_pdf` (normalized)                      |
| (39)-(41) | Skovgaard conditional cdf          | `conditional_cdf`, plus Kolassa (1996) second order |
| (42)-(44) | conditional `Pr1`                  | `conditional_cdf(..., delta=, correction=1)`        |
| (45)-(48) | conditional `Pr2`                  | `conditional_cdf(delta=)`                           |

Typos in the review, do not implement from it: in (6) the roles of `phi` and `Phi` are swapped
in the text; Theorem 3.2 has `1 - e^{t0}`, Wang (1990) has `1 - e^{-t0}`; (44) should read
`K_t'(t0, 0) = j`; (48) should use the offset saddlepoint `(t~, u~)` in the Hessian; in (32)
`u0^T x` should be `t0^T x`.

Mentioned in the survey, candidate applications: non-normal base
distributions (Wood, Booth and Butler 1993; done, item 102), and not implemented: saddlepoint approximations from a truncated CGF
for general statistics (Easton and Ronchetti 1986; Gatto and Ronchetti 1996), empirical and
extended empirical saddlepoint (Feuerverger 1989; Fasiolo et al. 2018), and saddlepoint
smoothers for discrete data (Davison and Wang 2002); these are listed under "Applications"
above. The remark on non-convex support (exclude
points outside the support when normalizing a multivariate pdf) does not apply yet: no factory
has a non-convex support.

## Review: Barndorff-Nielsen and Cox (1979)

"Edgeworth and saddle-point approximations with statistical applications", J. R. Statist.
Soc. B 41(3), 279-312. Reproduced in `examples/example_BarndorffNielsenCox1979.py`: the
inverse Gaussian density (3.21), exact after normalization (`inverse_gaussian`), the
bioassay Table 2 to all printed digits (double saddle point, `conditional_pdf`), and the
conditional MLE for Fisher's twins (Section 6.2, Figure 1), and the Lake Constance trend test
(Section 5.2, double saddle point `conditional_cdf`). The boundary points of Table 2,
where the approximation is undefined, now give NaN instead of garbage.

- [x] Lake Constance freezes (Section 5.2), the time-dependent Poisson process: given the
      number of events, the event times are iid with density proportional to `exp(beta t)` on
      [0, 1], and the trend test conditions on `r = sum t_i` to test `s = sum t_i^2`. Added to the
      example, with the cgf of (t, t^2) by Gauss-Legendre quadrature and `conditional_cdf`. The
      double saddle point gives 0.00799 (Kolassa: 0.00799), against an exact Monte Carlo value of
      0.00790 (standard error 0.0001). The paper's single saddle point gives 0.008594 for the
      normal leading term, and 0.008370 and 0.008180 with one and two correction terms; it uses
      the rounded r/n = 0.5394 and s/n = 0.3443, from which the double saddle point gives 0.00810.
      The paper's normal term is reproduced exactly from those rounded values (0.008485 from the
      data)
- [x] second-order correction of the conditional density: `conditional_pdf(order=2)`,
      `f(x | x_J) (1 + O_joint(tau) - O_J(tau_0))`, `O = rho_4 / 8 - rho_13 / 8 - rho_23 / 12`,
      the bracket of the Kolassa conditional cdf. Normalized or not. On `bivariate_gamma` it is
      4 to 50 times more accurate than order 1, and the error falls like `n^-2` (8.8e-3 to
      6.6e-4 for `a -> 4 a`). An earlier note here deferred it because "normalizing achieves
      most of that already"; on `bivariate_gamma` the normalized order 1 is no better than the
      unnormalized one (6.1e-2 against 4.6e-2), so that does not hold in general
- [x] `conditional_pdf` normalization hung when the conditional support is bounded, e.g.
      `X_1 | X_1 + X_2 = s` for independent gammas: the integrand decays only as a power of
      `tau_i`, the steps went far out, and `_ConditionalProfile` took ever longer to solve
      there. Fixed in three parts. The loop stops once the Lugannani-Rice mass beyond the last
      step is below `1e-8` of the integral, and adds it; the tail pieces are integrated in
      `log|tau_i|`, with steps growing fourfold. The profile starts Newton on the tangent of the
      last solution, continues from it rather than from zero, and accepts a gradient at the
      rounding level of `K''` times `eps |tau|`. The second-order correction rounds badly far
      out, where `K''` is nearly singular, so beyond eight steps it is held at its value there.
      On `s Beta(a_1, a_2)` the normalized density is exact to `1e-5` (shapes 0.5) or `1e-8`,
      in 2 to 8 s; the old unbounded cases are as accurate and a little faster
- [x] second-order Lugannani-Rice cdf for the univariate approximation (Daniels, 1987):
      `cdf(order=2)`, with `pdf(order=2)`, `ppf(order=2)` and `partial_expectation(order=2)`, on
      the new `UnivariateCumulantGeneratingFunction.d4K`; see `docs/d4K_plan.md`. The relative
      tail error falls like `n^{-5/2}` instead of `n^{-3/2}` (tested on the gamma). An earlier
      note here said the univariate density needs no second-order term, as normalizing removes
      the `1/n` factor. That holds only where `rho_4 / 8 - 5 rho_3^2 / 24` is constant in `t`,
      as for the gamma; for a noncentral chi-square the normalized order 2 density is ten
      times more accurate
- [x] `d4K` on the multivariate cgf, with `diff.Quadressian`, exact tensors in all
      multivariate factories, and the Kolassa conditional cdf on `cgf.d4K`; see
      `docs/mvar_d4K_plan.md`
- [ ] follow-ups of `docs/d4K_plan.md`, planned in `docs/second_order_followups_plan.md`:
  - [x] VaR contributions `E[X_i | X = x]` (Martin, Thompson and Browne 2001; Huang et al.
        2007; Kim and Kim 2015), first and second order: `var_contributions`
  - [x] ES contributions `E[X_i | L >= x]`, Kim and Kim (2015), (17), first and second order:
        `es_contributions`, see `docs/es_contributions_plan.md`
  - [x] VaR and ES contributions in CreditRisk+ from tilted means:
        `creditrisk_plus_tilted_mean`, univariate `var_contributions` / `es_contributions`,
        lattice and `backend="Gordy"`
  - [x] the coherent lattice ES contribution, splitting the atom at the VaR as
        `expected_shortfall(backend="Gordy", delta=...)` does: `es_contributions(q=...)`, see
        the end of `docs/es_contributions_plan.md`
  - [x] `es_contributions(backend="Gordy")` took about 0.2 s per obligor and point on a
        CreditRisk+ portfolio: `creditrisk_plus` is now a closed form, 35 ms per obligor, see
        the end of `docs/creditrisk_plus_plan.md`. What is left is generic overhead (the cgf
        wrappers, the tilted means of all obligors evaluated for each one)
  - [x] VaR contributions in a conditionally independent model (Vasicek, as in
        `examples/example_credit_portfolio_es.py`): average numerator and density over the
        factor, as the tail probabilities there: `MixtureSaddlePointApprox.var_contributions`
        and `es_contributions`, see `docs/mixture_contributions_plan.md`
  - [x] a `vasicek` factory for the mixture over the factor and its tilted means, and `q` for
        a lattice mixture: `MixtureSaddlePointApprox.from_vasicek`, `from_gaussian_copula`,
        `ppf(delta=...)`, see `docs/gaussian_copula_plan.md`
  - [x] a batched saddle point solver over the components of a Gaussian copula mixture
        (shared exposures), and `MixtureSaddlePointApprox.expected_shortfall(delta=...)`
        (`backend="Gordy"`), see the end of `docs/gaussian_copula_plan.md`. Then also the
        components' `cdf` in one go (`MixtureSaddlePointApprox._batched_cdf`), see there.
        Then the Gordy ES contributions (`_batched_gordy_parts`): under obligor `i`'s
        size-biased measure the portfolio is again a Bernoulli portfolio, with `p_i = 1`, so
        all (node, obligor) pairs go through the batched solver and cdf. 100 obligors on
        144 nodes: 3.4 s instead of 206 s. Fixed on the way: the batched solver failed with
        more than one chunk, and the per-component Gordy path set a tail to 1 at a point on
        an exposure (the numerical support bound came out as 5.000000000000001 for 5).
        Left, one component at a time but under a second for 144 nodes and 100 obligors:
        `partial_expectation` (0.4-0.6 s), `var_contributions` (0.1-0.2 s), the Martin
        `es_contributions` (0.25-0.5 s)
  - [x] `dK_inv` of a sum of Bernoulli cgfs emits hundreds of overflow and "Derivative was
        zero" warnings while it searches; quiet them as `util.root_with_fallback` does
  - [x] Daniels' second-order lattice cdf: `cdf(order=2, delta=...)`, both corrections; see
        the plan's Outcome
  - [x] ppf for a lattice variable: `ppf(q, delta=..., correction=...)` returns the smallest
        lattice point with `cdf >= q`, at either order. The lattice contains the lower bound of
        the support if finite, else the upper bound, else 0
  - [x] second-order multivariate density: `MultivariateSaddlePointApprox.pdf(order=2)`
  - [x] the curvature-based difference step for the univariate `d4K` fallback: adopted, as a
        cap on the old step (the curvature step alone is far too large where `K''` is tiny,
        e.g. in an empirical cgf's tails). Near domain bounds the error drops from about
        2e-8 to 1e-10. The same cap now applies to the multivariate fallback, whose step was
        off by 2e-4 in an empirical cgf's tail
  - [x] second-order partial expectation compared with the literature, see above
- [x] test the exact case (3.19)-(3.20): for a normal sample, the double saddle point
      approximation of the conditional density of `sum V_i` given `sum V_i^2 = r` is exact after
      normalization (the ratio to the exact numerator `exp(s mu / sigma^2) (r - s^2/n)^((n-3)/2)` is
      constant in `s`). `test_conditional_pdf_normal_exact`, with the joint cgf of
      `(sum V_i, sum V_i^2)` from `multivariate_quadratic_form`: the ratio is constant to 1e-10,
      and the normalized density exact to 1e-9 (slow: normalizing takes 7 s per case, against
      0.13 s for eleven unnormalized points)
- not planned: the single (mixed) saddle point (3.16)-(3.18), the normal leading term with
  Edgeworth corrections at the restricted MLE. The paper uses it where the extended cgf has
  no usable form; the double saddle point backends (Skovgaard, Kolassa) are more accurate per
  term and cover the cases where the cgf is available, also numerically
- not planned: direct and indirect Edgeworth expansions (outside the scope of the package;
  the saddle point approximation is the leading term of the indirect expansion), and the
  Bartlett adjustment of the likelihood ratio statistic (Section 6.3)
- not planned: the circular normal test (Section 5.3), with the cgf of
  (cos A, sin A, cos 2A, sin 2A) for the von Mises distribution, and the gamma dispersion
  test (Section 5.4), with the cgf of (U, log U, U^2). The paper only uses the normal leading
  term of the single saddle point expansion for both. Revisit if a user needs them

## Compare with saddlepoint-expansions

[saddlepoint-expansions](https://github.com/s-broda/saddlepoint-expansions) (Broda and Kan;
Python port of `SaddlepointExpansions.jl`, MIT, on PyPI, first released October 2026) is the
closest Python package. It implements saddlepoint expansions of arbitrary order, with
derivatives from Taylor-mode automatic differentiation of a numpy `K`.

- [x] cross-check accuracy against their 0.3.0, see `tests/test_saddlepoint_expansions.py`
      (their Julia reference values, copied from `tests/reference_values.csv`). Same formula,
      same numbers, to 1e-11 or better: the density of orders 1 and 2 (univariate, multivariate,
      lattice pmf), the unnormalized conditional density of order 1, and the orthant probability
      of order 1, which is our `cdf(backend="Kolassa")`, also for saddle points with negative
      components. Their tail probabilities of orders 1 and 2 are other formulas (expansions with
      relative error `O(n^{-M})`, of Hauschildt-Robinson type in the conditional case), so they
      differ from ours by 1e-5 to 3e-2. Against exact values ours are mostly the more accurate.
      At order 1: `LR` in 8 of 10 univariate tails (not `ncx2(5, 10)` at 30, e.g. upper 1.8e-3
      against 1.5e-3), the lattice `Pr2` in all 5 lattice tails, Skovgaard in both conditional
      beta tails, and `KL` against their orthant order 1 (common component pairs and triples:
      4e-3 to 9e-3 against 1.3e-2 to 1.4e-2). At order 2, `cdf(order=2)` is more accurate in
      the gamma and lattice tails (e.g. gamma(5) at 8: 1.1e-4 against 5.7e-4), except
      gamma(3) at 20 (6.1e-4 against 5.0e-4); the two are equal for `ncx2(5, 10)`, and the
      Kolassa conditional cdf is more accurate. Their orders 3 and up have no counterpart here
- [x] an upper orthant `P(X >= x)` in the multivariate cdf: `cdf(x, tail="upper")`, all
      backends and lattices, as `P(-X <= -x)`; inclusion-exclusion over lower orthants cancels
      badly in the tail (for the trivariate common component case at 1.2e-6 it gives 2.9e-6)
- [x] compare speed and robustness, e.g. close to the domain boundary and for dependent
      components, where our numerical derivatives are weakest: see
      `docs/saddlepoint_expansions_comparison.md` and
      `benchmarks/compare_saddlepoint_expansions.py`. With exact derivatives we are about 200
      times faster over a curve and as accurate or more at the same order; with numerical
      ones our multivariate cdfs take 13-195 s per point and return NaN at 6 of 27 points.
      Follow-ups:
  - [x] an upper tail for the univariate cdf (`tail="upper"` or `sf`): `1 - cdf` returns 0
        below about 1e-16, where theirs stays accurate to 1e-40; also for `ppf`. Done:
        `cdf(x, tail="upper")` computes `Phi(-w) - phi(w) (1/w - 1/u)` (BN, order 2, lattice
        alike), and `ppf(q, tail="upper")` solves `log P(X > x) = log q`. Order 2 is within
        0.06% of a gamma's tail at 1e-100. `tests/test_upper_tail.py`. Also for a mixture:
        `MixtureSaddlePointApprox.cdf(x, tail="upper")` mixes the components' upper tails
        (the batched cdf of `from_gaussian_copula` included); for a homogeneous Vasicek
        portfolio order 2 is within 5e-4 of the exact tail at 1e-49. The Gordy expected
        shortfall (univariate and mixture) now takes the size-biased tail directly. Not done:
        `MixtureSaddlePointApprox.ppf(tail="upper")`
  - [x] the `KL` bivariate backend takes 1.2 s per point in the tails of the common component
        model, against 0.03 s for `Kolassa`, and is less accurate there at low correlation.
        The time went into the marginal saddle points: the univariate `dK_inv` started plain
        Newton at 0, whose first step leaves the domain of a gamma or chi-square sum, and
        then wasted 50 NaN iterations per method. `_dK_inv_newton`, a bracketed Newton that
        halves steps leaving the domain, now runs first: 10-70 ms per marginal saddle point
        instead of 0.5-1.2 s, `KL` 0.1-0.2 s per point instead of 1.2-6.8 s. The accuracy at
        low correlation is the approximation itself (same values)
  - [x] a second-order orthant probability: their order 2 is 10-500 times more accurate at
        correlation 0.8 and 0.95 (see "features they have and we lack" below). Done:
        `cdf(backend="Kolassa", order=2)`, up to three dimensions, equal to theirs to 1e-10,
        see `docs/second_order_orthant_plan.md`. With lattice spans too (`delta`): the lattice
        factor of Kolassa's eq. (13) expanded along, 10-300 times more accurate than order 1
        on a bivariate Poisson; see the plan's Outcome
  - [ ] the second-order univariate cdf with numerical derivatives breaks down far in the
        lower tail (22% at 1e-12 for a gamma), from the numerical `d4K`. Only for a cgf
        given as `K` alone: the numerical derivatives of `K` lose their digits at large
        `|t|`. The saddle point itself is fine there (to 1e-9 for a `K`-only gamma). Every
        shipped cgf has exact derivatives up to `d4K`, so it does not arise for them
- [ ] features they have and we lack: higher-order expansions, ratios and Studentized means
      (`ratio_density`, `studentized_tailprob`; ratios done, the studentized bootstrap mean
      done: `StudentizedMeanSaddlePointApprox`), Wishart cgfs (quadratic forms in normal
      variables and noncentral chi-squared: done), conditional distributions with more tail components
- [ ] consider automatic differentiation instead of (or alongside) numdifftools/findiff for
      cgfs without analytic derivatives. The comparison above shows where it would pay: the
      multivariate cdfs with numerical derivatives (13-195 s per point, some NaN) and the
      numerical `d4K` far in a tail. Low priority: those numbers come from cgfs given as `K`
      alone, which the benchmark builds on purpose. Every shipped cgf, and every cgf built
      from them by `+`, scaling, `from_univariate`, `ldot` or a marginal, has exact
      derivatives up to `d4K`, so AD would only help users who write their own `K`. It would
      mean a JAX dependency and rewriting each `K` in `jax.numpy`
- [ ] an exact `d4K` for `size_biased` and `equilibrium`, which now take it from their exact
      `d3K` by a five-point difference (within 1e-10, four `d3K` calls). An exact one needs
      `d5K` of the underlying cgf, which no factory has. Not worth adding on its own; add
      `d5K` (and `d6K`) to the factories together with higher-order expansions, which need
      them anyway
- [x] features we have and they lack, worth highlighting in the README: estimating equations
      and resampling (bootstraps, jackknife, permutation tests), the empirical cgf, cgf operators
      and `Domain` algebra, pandas round-trip
- [x] mention the package in the README (section "Related software")

## Compare with two R packages of Kolassa for two variables

Checked on 2027-01-01 (version 27.1.2), by reading the R code.

- [ ] Minor, only for a real case: joint quantiles, one component after the other, as `cornish2` of
      [bivcornish](https://github.com/kolassa-dev/bivcornish) 1.2 (GPL-2, do not copy code). Given
      `(a1, a2)`, find `x1` with `P(X1 >= x1) = a1`, then `x2` with `P(X1 >= x1, X2 >= x2) = a2`.
      `MultivariateSaddlePointApprox.ppf` solves another problem: one `q`, along a line. Their
      two-dimensional Cornish-Fisher expansion is not needed: take `x1 = approx[0].ppf(1 - a1)`,
      and search for the root `x2` of `approx.cdf(x=[x1, x2], tail="upper") - a2`. For
      `bivariate_gamma(a=[n, n, n])` and `(0.05, 0.01)`, the exact joint tail at our `x2`, which
      should be 0.01:

      | n  | `KL`    | `Kolassa`, `order=2` |
      |----|---------|----------------------|
      | 1  | 0.01058 | 0.01012              |
      | 5  | 0.01014 | 0.01001              |
      | 20 | 0.01003 | 0.01000              |

- not planned: `bivtail` of the same package, an Edgeworth tail for two variables (Edgeworth
  expansions are outside the scope of the package)
- not planned: `twodsp` 1.2 (Kolassa and Lee, 2024; not on CRAN), a Lugannani-Rice type upper tail
  for two variables. It is close to `backend="KL"`, but replaces the curved boundary by a secant
  plus a curvature term, where `KL` uses the tangent at the saddlepoint. In a Python port, not
  checked against the package, it was less accurate than `KL` at most points for
  `bivariate_gamma(a=[n, n, n])`, and than `backend="Kolassa", order=2` at all of them. Look again
  when the method is published

## Literature to review

- Find complete version of Alya Omar's master thesis (2015)

## Fixed outside the plans

- [x] `support()` could report a finite upper bound for a cgf that diverges at a finite
      domain bound (CreditRisk+), when `K'(t)` stalled at rounding level next to the bound on
      the CI machine; the Examples workflow failed on `example_creditrisk_plus.py` from PR 84
      to PR 94, which blocked releases. `_support_bound` now ignores `t` within 1e-12 of the
      bound (`test_support_ignores_rounding_plateau_at_domain_bound`).
