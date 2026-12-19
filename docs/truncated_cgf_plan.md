# Plan: saddle point approximation from a statistic's first four cumulants

Status: PR 1 (`truncated_cgf`) and PR 2 (`von_mises_cumulants`) done.

**Goal.** Take the mean, variance, skewness and kurtosis terms of any statistic, build an approximate cgf from them, and get `pdf`, `cdf` and `ppf` from the existing `UnivariateSaddlePointApprox`.

**The formula.** For the standardized statistic, `K(t) = t^2/2 + r3 t^3/6 + r4 t^4/24`, with `r3 = k3/k2^1.5` and `r4 = k4/k2^2`. `loc` and `scale` carry `k1` and `k2`, as everywhere else in the package.

**What a throwaway test showed** (400,000 simulated draws per case)
- It works when `K` is convex. For the correlation coefficient (normal data, n = 20, rho = 0.5), the true 1%, 5%, 95% and 99% points come out at 1.0%, 5.0%, 95.7% and 98.7%. The normal approximation gives 0.3%, 3.4%, 92.3% and 96.5%.
- It fails when `K` is not convex, which happens unless `r4 > 0` and `r3^2 < 2 r4` (or both are 0). The correlation at rho = 0 is such a case: the saddle point exists only within 1.3 standard deviations of the mean.
- Multiplying the cubic and quartic terms by `exp(-b^2 t^2/2)`, with `b` just large enough to keep `K` convex, restores the whole range. The price at rho = 0, n = 10: the 5% point comes out at 3.5%, worse than the normal's 5.0%.
- Strong skewness stays poor: at rho = 0.8, n = 10, the 95% point comes out at 91.9%.

**PR 1: the cgf**
1. Make the worktree `../spapprox-truncated-cgf` on `feature/truncated-cgf`, and commit this plan as `docs/truncated_cgf_plan.md`.
2. Write failing tests first, in `tests/test_truncated_cgf.py`.
3. Add `truncated_cgf(k1, k2, k3=0, k4=0, damping="auto")` to `cgfs.py`, with exact derivatives up to `d4K`. `"auto"` uses `b = 0` if `K` is convex and otherwise the smallest safe `b`; a number sets `b`; `None` restricts the domain to where `K` is convex.
4. Warn when damping is used, because accuracy drops there.
5. Supply `dK_inv` with a bracketed solver that returns NaN outside the reachable range. This is needed for `None`: the general solver had not returned after about 35 s on one such point.
6. Export it; add `examples/example_correlation_coefficient.py`; update the README, the skill, `docs/TODO.md` and both version numbers.

**PR 2: cumulants from data**
7. Add `von_mises_cumulants(statistic, x)`: estimate the four cumulants from how the statistic reacts to small changes in the weight of each observation (its von Mises expansion). `statistic` must accept weights.
8. Use terms up to third order, since `k4` is wrong at its leading order without them. Check against exact cumulants of the sample mean and variance, and against a bootstrap.

**Tests.** Normal input gives the exact normal; derivatives match numerical ones; cumulants at 0 match the input; `K''` stays positive over a grid of `r3, r4`; `cdf` against the exact gamma and the exact correlation distribution; `ppf` inverts `cdf`; pandas input works. Then `pytest -m "not slow"` and `ruff check .`.

**Not planned.** Vector statistics, and repairing a `cdf` that leaves the statistic's own bounds (a correlation beyond 1). The docs will advise transforming first, e.g. Fisher's z.

**Decided.** `damping="auto"` with a warning is the default, as a restricted domain silently loses the tails. Two PRs.

**Sources.** [Easton and Ronchetti (1986)](https://search.usi.ch/publications/2061/general-saddlepoint-approximations-with-applications-to-l-statistics), read only through Wang; [Wang (1992)](https://ideas.repec.org/a/eee/stapro/v13y1992i1p61-66.html), read in full.

**What Wang (1992) settled**
- The damping is their equation (13). Their constant is `sqrt(n) b` in our standardized scale. They take the larger of 1/2 and the smallest value that makes `K` convex.
- `damping=0.5 / sqrt(n)` reproduces all ten values of the "Modified ER" column of their Table 2, and `damping=None` the "ER" column. Both are tests.
- The smallest `b` that makes `K` convex is too small: `K''` almost touches 0 and the tail suffers (0.0008 for a true 0.0039 at x = 0.12 in Table 2). Wang's floor of 1/2 hides this, but needs `n`.
- So `"auto"` asks for `K'' >= 0.4`. Over ten cases (means of beta and uniform variables, the correlation at rho = 0), the largest cdf error averages 0.009, against 0.018 for a bound of 0.05, 0.010 for 0.5, 0.016 for 0.8 and 0.014 for the normal approximation.
- The figures for the damped case under "What a throwaway test showed" used the bound 0.05.

**What PR 2 settled**
- The variance also needs its `1/n^2` term, which uses the same derivatives. Without it the variance has a relative error of order `1/n`; with it, of order `1/n^2`.
- The reference is the exact bootstrap: for a sample of three distinct values, each repeated `m` times, all outcomes can be listed. When `n` doubles, the errors of the four cumulants of a variance, a skewness and a correlation fall by about 4, 8, 8 and 16, as they should.
- The cumulants are those of the bootstrap distribution, as the sample takes the place of the unknown distribution.
- The cost is about `n^2 + 5n` evaluations of the statistic, nearly all for the full matrix of second derivatives in the variance.
