# Plan: cdfs with a nonnormal base

Status: done in 27.1.3, except a `ppf(backend=...)` for a lattice. The rest of this document is the plan as it was; see "Outcome".

**Problem.** Lugannani-Rice compares a variable with a normal one. For a very skewed variable it leaves [0, 1], and `cdf` then returns
the Barndorff-Nielsen value (`_replace_too_small`, `spapprox/spa/base.py`), also normal based and also wrong. First passage of a random
walk with `p = 0.51` from 1 (Wood, Booth and Butler 1993, Section 5.2): `P(X >= 23)` is 0.00026, exact 0.100. No warning.

**Source.** Wood, Booth and Butler (1993), JASA 88(422), 680-686; notes, misprints and code in `literature_skills`,
`skills/wood-nonnormal-base`. The choice by the fourth cumulant below is ours.

## Formulas

With `w`, `u` as in `cdf` (also the lattice versions) and the tilted cumulants `rho3`, `rho4` at the saddle point:

- **Inverse Gaussian base**, in closed form. For `rho3 > 0`, `B = w + 6 / rho3` and `M(B) = (1 - Phi(B)) / phi(B)`:
  `P(X >= x) = LR + phi(w) (1 / B - M(B))`. For `rho3 < 0`: `|B|`, and the sign of the term turns. Exists only for `w rho3 > -3`.
- **Chi-square base** with `alpha = 8 / rho3^2` degrees of freedom; its saddle point through Lambert's W. Reflected for `rho3 < 0`.
- **Choice.** `R = rho4 / rho3^2` is 3/2 for a gamma and 5/3 for an inverse Gaussian variable, at every saddle point. So mix the two:
  weight `clip(6 (R - 3/2), 0, 1)` on the inverse Gaussian value. Exact for both families.

## Prototype

Upper tails from 0.5 to 1e-6, both against exact values. "Typical" and "worst" are the median and the largest factor by which a value is
off. Fitted: gamma, inverse Gaussian, negative binomial, passage times. Held out: compound Poisson-gamma, gamma + inverse Gaussian.

| points where `cdf` now replaces Lugannani-Rice | Barndorff-Nielsen (now) | mixed base |
| ---------------------------------------------- | ----------------------- | ---------- |
| fitted, 67 points: typical / worst             | 2.4 / 8000              | 1.00 / 1.01 |
| held out, 11 points: typical / worst           | 4.1 / 7.6               | 1.09 / 1.49 |

Where Lugannani-Rice is kept, the held-out points are typically 11% off, against 3% with the mixed base (worst 1.69 and 1.79).
One base for everything is no option: the chi-square one is up to 8 times too small for a passage time, and the inverse Gaussian one
6 times too large for a gamma with shape 0.02.

## Steps

1. `_nonnormal_base(x, t, Kt, d2Kt, d3Kt, d4Kt, ...)` in `spa/base.py`, elementwise as `_lugannani_rice`, both tails without `1 - p`.
   For a small `rho3` it is Lugannani-Rice; no inverse Gaussian base: the chi-square one; neither: Barndorff-Nielsen, as now.
2. `cdf(backend="chi2" | "IG" | "auto")`, continuous and lattice, and `ppf` by inverting it. Near `t = 0` the interpolation that exists,
   with the limit (9) of the paper (corrected: `G''(0)^(1/2)`) and its lattice term.
3. The default `backend="LR"` uses the mixed base instead of Barndorff-Nielsen where it replaces a value. Nothing else changes there.
   The same in `MixtureSaddlePointApprox._batched_cdf`, which has the derivatives already. **To decide**: this changes default results.
4. Tests: both tables of the paper; exact for gamma and inverse Gaussian; the held-out families; both tails; `rho3 < 0`; lattice;
   `ppf` against `cdf`; scalar against batched.
5. Docs: `cdf` docstring, README, skill, `docs/TODO.md`, `docs/literature_walk_plan.md`.

## Risks

- `R` needs `d4K`, by numerical differentiation where a cgf has none. Where it is not finite, use the chi-square base.
- The default still jumps where the formulas change over. `backend="auto"` does not.
- Regression tests of `tests/test_skewed_upper_tail.py` and the expected shortfall may move. Compare each with the exact value first.
- Not checked yet: lower tails, and variables with `rho3 < 0`.

## Outcome

- Lower tails and `rho3 < 0`, on log-gamma, Gumbel, Laplace, noncentral chi-square, binomial, negative binomial and compound Poisson
  variables: `"auto"` typically is as good as the default or better, e.g. a noncentral chi-square lower tail is off by 0.3% instead of 16%.
  The largest error was a factor 1.85, next to the atom of a compound Poisson sum; the default has 6.4 there.
- Neither base fits a variable with nearly two values, such as a sample with an outlier, where `R` is about 1: between the bulk and the
  outlier the cdf was 0.78, exact 0.976, and Barndorff-Nielsen right. On 2500 points of compound Poisson sums and samples the bases are
  the better choice from `R` of about 1.4. So `"auto"` is Barndorff-Nielsen below 1.35 and goes over to the bases up to 1.45.
- The default improves only where it replaced a value before. It keeps Lugannani-Rice at points where that is possible but wrong, by a
  factor of 49 in the worst case seen. See TODO item 102.

Not in this plan: conditional and multivariate cdfs with a base, and a base for `E[(X - K)^+]` (`zhang-tail-expectations`).
