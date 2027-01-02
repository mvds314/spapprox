# Plan: the distribution of a smooth function of several means

Status: phase 1 done in 27.1.12, phase 3 in 27.1.17 (a warning) 27.1.18 (adding up) and 27.1.20 (folds), the rest open.

**Goal.** The cdf and the quantiles of `W = g(X)`, for a random vector `X` of any dimension `k` with
a known joint cgf `K` and a smooth scalar function `g`. The leading case is the bootstrap: `X` is a
vector of resampled means, and `W` a correlation (`k = 5`), a regression slope (`k = 4`) or a variance
(`k = 2`). `MarginalSaddlePointApprox` covers `k = 2` only, and needs an inverse map.

**Sources.** DiCiccio and Martin (1991), Biometrika 78, the tail formula; DiCiccio, Martin and Young
(1994), Statistica Sinica 4, 281-295, its use for the bootstrap, formulas (1)-(6) and Table 1. The
skill `diciccio-bootstrap-distributions` has a checked implementation and the exact bootstrap cdf.

## Math

The saddle point density of `X` is `b(x) exp(l(x))`, up to a constant, with `K'(t) = x`,
`l(x) = K(t) - <t, x>` and `b(x) = |K''(t)|^(-1/2)`. So `l' = -t` and `l'' = -K''(t)^(-1)`. Its
maximum is the mean `mu`, where `t = 0`; write `w0 = g(mu)`.

For each `w`, maximize `l(x)` subject to `g(x) = w`. With the multiplier `lam`:

    t + lam g'(x) = 0,    x = K'(t),    g(x) = w        k + 1 equations in (t, lam)

With `S = K''(t)^(1/2)`, `a = S g'(x)` and `B = I + lam S g''(x) S`, both at the solution, and `B_T`
the restriction of `B` to the space orthogonal to `a`:

    r = sign(w - w0) sqrt(2 (<t, x> - K(t)))
    q = -lam |a| sqrt(det B_T)
    P(W <= w) = Phi(r) + phi(r) (1/r - 1/q)             formula (3)
    P(W <= w) = Phi(r)                                  formula (2)
    f(w)      = phi(r) / (|a| sqrt(det B_T))            the density by Laplace's method

The paper has `q = -lam sqrt(Q |J| / |J(w0)|) b(mu) / b(x)`, `J = K''(t)^(-1) + lam g''(x)`,
`Q = g'^T J^(-1) g'`. The determinants at the mean cancel, `|J| |K''(t)| = |B|`, and
`|B| a^T B^(-1) a = |a|^2 det B_T`. This form needs no inverse and says more: the solution is a
constrained maximum exactly if `B_T` is positive definite.

Special cases: for linear `g`, `B = I` and (3) is Lugannani-Rice for `<c, X>`. For `k = 2` it is the
Temme formula of `MarginalSaddlePointApprox`. (3) does not change under an increasing transformation
of `g`, nor under a linear map of `X`.

## API

    SmoothFunctionSaddlePointApprox(cgf, g, dg=None, d2g=None, support=(-inf, inf), starts=10)
        .cdf(w, tail="lower", backend="LR", fillna=nan)
        .ppf(q, tail="lower", backend="LR", fillna=nan)
        .pdf(w, fillna=nan)

- `g` maps a vector of length `k` to a number; `dg` and `d2g` give its gradient and Hessian.
- `backend="LR"` is (3). `"BN"` is the `r*` form `Phi(r + log(q/r)/r)`. `"signed_root"` is (2).
- `support` holds known bounds of `W`, such as `(-1, 1)`: the cdf is 0 and 1 from there on.
- No `t` argument: a point is a `w`, not a saddle point. Not a `SaddlePointApprox` subclass, as `W`
  has no cgf. Module `spa/smooth.py`, which needs only `cgf_base`, `util` and scipy.

## Solving the constrained problem

- **Standardize.** `X` is replaced by `y = P^T (X - mu)` with covariance `I`, and `g` by
  `(g - w0) / sd`, `sd = |g'|` in these coordinates: the delta-method standard deviation of `W`. So no
  step or tolerance depends on a unit.
- **Newton** on the symmetric system `[[B, a], [a^T, 0]]`, with step halving.
- **Derivatives of `g`**, if not given, by fourth-order central differences along the columns of `S`,
  so the steps follow the spread of the tilted distribution. No complex step: it gives wrong results
  without an error for a `g` that uses `abs` or casts to float. No optional package is needed.
- **Continuation.** Start at `w0`, where `t = 0`, and walk outwards with steps of about a third of a
  (local) standard deviation, each solve starting from the tangent of the last. The nodes of the walk
  do not depend on the `w` that are asked for, so the result does not depend on earlier calls.
- **The centre.** `1/r - 1/q` is 0/0 at `w0`. Within 0.05 standard deviations it is interpolated by
  the cubic through the points at 0.05 and 0.1 on both sides. In units of `sd`, never of `w`.

## Folds and double maxima

- **Fold.** The path can end at some `w`: there `det B_T = 0`, and the constrained maximum we follow
  disappears. The walk shrinks its step, stops, and the result beyond it is NaN. The same happens at the
  edge of what `X` can reach, e.g. at a correlation of 1.
- **A jump** to another solution is refused: a step much longer than the tangent predicts, or a
  solution where `B_T` is not positive definite, counts as a failure.
- **Two maxima.** Before the fold, another constrained maximum can already be higher. Formula (3)
  has no single peak then, and the path from the centre does not notice. The paper's 14-dimensional
  statistic has such a case. The class searches for it and adds it, see below.
- **Out of [0, 1].** (3) is not bounded. Where it leaves `[0, 1]`, the `r*` form replaces it.

## Several maxima

**Search**
- The cgf gives no resamples, so the starts come from 200 random directions of `t` and the axes, with
  a fixed seed. `g(K'(t))` is tabulated along them once. Each crossing of `g = w` is a start; the
  likeliest ten are used that are not close together.
- From each, SLSQP, stopped close to a known maximum, then the same Newton. SLSQP often circles around
  the maximum until its last iteration, so its success flag is ignored.
- One search can miss a maximum that the next finds. So they are done at the nodes of the walk, in
  steps of 0.5 in `r`, and each find is followed along the walk: both ways and through the centre up
  to `|r| = 3`, outwards beyond. This takes the same nodes whatever `w` is asked for.

**Adding up.** A maximum is a half-space `u_j^T z > b_j` of a standard normal `z`: `P_j` its tail by
(3), `b_j = Phi^(-1)(1 - P_j)`, `u_j` the direction of `t_j` in the standardized coordinates. This is the
series system of structural reliability. With `P_ij` the probability of both, by the bivariate normal
distribution:
- `g` moves on away from the centre beyond it (`lam` of the usual sign): `P_j - max_i P_ij` is added.
- `g` turns back (`lam` of the other sign, e.g. the far root of `x^2` below the centre): `max_i P_ij`
  is taken off.
- The density is the derivative of this: each `phi(r_j) / (|a| sqrt(det B_T))` times the share of its
  boundary outside the others.
- It is exact for the square of a normal variable, on both sides of the centre.

**Near a fold** `det B_T -> 0` and `P_j` blows up. With several maxima the eigenvalues of `B_T` are at
least 0.25, so each at most doubles the tail. 0.5 was better for the one sample of Section 4 that was
tried, and worse for correlations.

**Warning** where that bound applies to, or where there disappears, a maximum with over 10% of the tail,
unless the integral below replaces the sum there.

**Checked** against 400,000 resamples at 15 points between the 0.1% and the 99.9% quantile, the root
mean square of the log ratio of the tails (of 28 samples, the 14 that changed, medians): 15 normal
pairs 0.175 -> 0.109, 50 lognormal pairs 0.151 -> 0.076, Section 4 0.215 -> 0.130. Two samples got
slightly worse, 0.041 -> 0.049 and 0.047 -> 0.049.

## Folds

**The path goes on.** Where the walk ends, it switches to the likeliest other maximum beyond which `g`
moves on, and the old one is dropped.

**An integral across the fold** (`_FoldIntegral`). With `c` the direction between the maximum that
disappears and the likeliest that stays, and `Y = c^T y`:

    P(W > w) = int P(W > w | Y = y) f_Y(y) dy

- `f_Y` is the saddle point density of a linear function, normalized.
- `P(W > w | Y = y)` is Lugannani-Rice with two constraints. With `d = S c`, `d_0 = S_0 c` at the maximum for
  `Y = y` only, `a_p` the part of `a` orthogonal to `d`, and `B_T` orthogonal to both:
  `r_c^2 = r^2 - r_Y^2`, `q_c = -lam |a_p| |d| sqrt(det B_T) / |d_0|`.
- A maximum that disappears is only a shoulder of the integrand, so nothing is singular.
- The trapezoidal rule, step 0.25, walking along `y` from every known maximum. Pieces of `g = w` with the same
  `y` that differ are combined as independent events. Taking the larger one lost half the tail in a sample of
  Section 4.
- It fails (then the sum is used) if the pieces leave a gap, or end where the integrand is not small.

**Mixing.** The integral is calculated at points 0.5 apart in `r` around the fold, with a smooth curve through
the normal quantiles. It is used in full up to 1 in `r` from the fold, and not at all from 2 on. The density is the
slope of the curve.

**Checked**
- Variance of 8 values, all 8^8 resamples: at 0.05, 0.1 and 0.4 exactly 0.0004, 0.0021, 0.1727;
  now 0.0003, 0.0024, 0.1697; one maximum 0.0001, 0.0012, 0.1801.
- The lognormal sample of the tests: largest error near the fold 0.065 before, 0.02 now.
- Of 33 samples as above 11 changed. Median root mean square log ratio of the tails: normal pairs
  0.110 -> 0.074, lognormal pairs 0.102 -> 0.054. One got worse, 0.049 -> 0.053. No NaN is left in Section 4.
- A normal variable plus a bump of another one, by integration: past the end of the old path mostly within 5%.

**Not solved**
- A sharp bump of `g`: just before its top the cdf can be off by half, with or without a fold, as the
  formula itself fails there.
- Time: one or two minutes for 14 means, most of it numerical Hessians of `g`.

## Tests

1. `k = 1` and linear `g` of any `k`: `UnivariateSaddlePointApprox(cgf.ldot(c))`, `backend="LR"`.
2. Ratio of means, `k = 2`: Lugannani-Rice for `Y - w X`. Studentized mean: `MarginalSaddlePointApprox`.
   Both fail if a Jacobian is missing.
3. Invariance under `tanh^(-1)`, and under a shift and a scale of `g` by `1e-6` and `1e6`.
4. Law school data: (2) and (3) against Table 1, and (3) against the exact bootstrap cdf from all
   77 558 760 resamples (computed in the skill).
5. Near the centre: smooth, no jump at the border of the interpolation.
6. Beyond the reachable range: NaN. Result independent of the order of the calls.
7. Both tails sum to 1; a small upper tail keeps its digits; `ppf` inverts `cdf`.
8. A second maximum: the square of a normal variable, where both roots are known; a lognormal
   sample; a smooth maximum of two normals, by integration; the statistic of Section 4. No warning for the law school correlation.

## Phases

1. [x] The class above, an example with the law school correlation, documentation.
2. [ ] A wrapper for the bootstrap: data and a function of the observations in, e.g.
   `from_sample(z, g)`, with percentile intervals.
3. [x] Several maxima: search, warn (27.1.17), add the contributions (27.1.18), folds (27.1.20).
4. [ ] Conditioning on other functions of the means: DiCiccio, Martin and Young (1993) and Wang (1993),
   phase G of `conditional_cdf_plan.md`. The same system with more multipliers, but the 1993 paper
   loses a Jacobian in its written-out example (see the skill `diciccio-conditional-cdf`).
5. [ ] A normalized density, and lattice variables. Not before someone needs them.
