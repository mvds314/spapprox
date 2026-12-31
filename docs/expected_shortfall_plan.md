# Partial expectations and expected shortfall

Status: done. `UnivariateSaddlePointApprox.partial_expectation` and `expected_shortfall`.

## Goal

Value-at-risk is already a quantile (`ppf`). The expected shortfall
`ES_q = E[L | L > VaR_q]` needs the partial expectation `E[L 1{L > x}]`. Add saddle point
approximations of it, on top of the Lugannani-Rice quantities `w` and `u`, with no new solver.

## Formulas

With `mu = K'(0)` and `w`, `u` as in the cdf:

- Martin (2006), Broda and Paolella (2011) (32.19):
  `G(x) = E[X 1{X <= x}] ~ mu Phi(w) + phi(w) (mu / w - x / u)`. Rewritten as
  `mu F_LR(x) - phi(w) (x - mu) / u`, the only singularity at `t = 0` is the cdf's, which is
  already interpolated; `(x - mu) / u -> sqrt(K''(0))`. Exact for the normal.
- Butler and Wood (2004), B-P (32.20), Kwok and Zheng (2018) (5.22c) for the upper tail:
  `G~(x) = G(x) + phi(w) ((x - mu) / w^3 - 1 / (t u))`. The correction cancels as `1 / t^2`;
  its limit at `t = 0` is `sqrt(K''(0)) (rho_4 - rho_3^2) / 24` (derived with sympy), which
  needs the fourth cumulant. No CGF supplies `d4K`, so near `t = 0` the correction is
  interpolated by a cubic through `t = +-h, +-2h`. Also exact for the normal.
- The second-order formula of Broda and Paolella (2009c) / Kwok (5.22b) needs `K''''`: not
  part of this plan, added later as `order=2`, see `docs/d4K_plan.md`.

The upper tail `H(x) = E[X 1{X > x}]` is computed directly, with the LR survival function, to
avoid the cancellation in `mu - G(x)` far in the right tail.

The `broda-paolella-review` literature skill misstated (32.19) in three different ways
(`phi(w) (w - x) / u`, `phi(w) (w / u - mu / u)`, `phi(w) (w mu / u - x / u)`) and (32.18)
with `M'(0) / (2 pi)` for `M'(0) / 2`. The paper (p. 960) prints both correctly; Kwok's
(5.22a) and the normal case confirm the form above. The skill is fixed, and the
`partial_expectation` docstring warns about the wrong forms.

## API

- `partial_expectation(x=None, t=None, tail="lower", backend="Martin", fillna=np.nan)`
- `expected_shortfall(q, tail="upper", backend="Martin", ...)`: `H(VaR) / (1 - q)` for losses,
  `G(VaR) / q` for `tail="lower"` (returns). The quantile solver was split out of `ppf` as
  `_ppf_t`, returning the saddle point, so the ES needs no second root solve. This also fixed
  the per-point fallback of the vector `ppf`, which passed quantiles on as saddle points.

Continuous variables only. Kwok applies the continuous formulas to lattice losses.

## Results

- Gamma(3): BW within 0.4%, Martin within ~2% (upper tail); in the lower tail BW 3% vs 31%.
- Broda and Paolella (2011), Section 32.6, `Q = S + S^2`: partial expectation relative errors
  match Fig. 32.3 (Martin to -15%, BW in between); ES within 0.7% (BW) vs ~10% (Martin), as
  in Fig. 32.4. `examples/example_expected_shortfall.py`.
- Delta-gamma portfolio of #61: ES within 0.1% of Monte Carlo. `example_delta_gamma_var.py`.
- Kwok and Zheng (2018), Table 5.1, Vasicek model: the unconditional cgf (by quadrature over
  the factor) is correct but the loss has an atom at zero, and LR returns a cdf of 1.66.
  Conditional on the factor, as in Huang et al. (2007): VaR 194.8 / 60.5 / 28.0 vs Kwok's
  194.47 / 60.43 / 27.95; ES 314.0 / 146.0 / 93.6 vs Kwok's 311.77 / 145.44 / 93.28. The exact
  loss distribution (recursion over obligors on the quadrature nodes) gives `E[L | L >= VaR]` =
  313.72 / 145.17 / 91.24 and the coherent discrete ES (5.23) 315.16 / 147.13 / 95.11; the
  saddle point ES lies between the two at every level. Kwok and Zheng call this portfolio
  Example 4 of Huang et al., but Huang's Example 4 (from Glasserman 2006) has factor loading
  0.5, i.e. correlation 0.25: its ES contributions match 0.25 (largest 3.671 exact vs 3.68
  printed), not 0.5 (4.735). `examples/example_credit_portfolio_es.py`.

## Bug found on the way

The near-zero interpolation window of the cdf was `0.01 / sqrt(K''(0))` in `t`. For a rare
default with a large exposure (`p = 1e-12`, skewness ~2.5e4) that covered the whole tail and
gave NaN. The expansions are in `rho_3 t sqrt(K''(0))`, so the window is now divided by
`max(1, |rho_3|)` (`_singular_width`). No existing test changed.

## Open

- Lattice partial expectations (continuity corrections): `partial_expectation` has no `delta`.

Done since:

- Second-order partial expectation: `partial_expectation(order=2)`, see `docs/d4K_plan.md`.
- Gordy (2004)'s alternative, `ES = mu / (1 - q) P(L~ > VaR)` with
  `K~(t) = K(t) + log K'(t) - log K'(0)`: `expected_shortfall(backend="Gordy")`. With `delta` it
  is the discrete ES (5.23), see `docs/creditrisk_plus_plan.md`.
- Conditional (factor) models: `MixtureSaddlePointApprox.from_vasicek` and
  `from_gaussian_copula`, see `docs/gaussian_copula_plan.md`.
- Kwok's Table 5.2 (weights 1..100, `p = 0.1`, `rho = 0.2`):
  `examples/example_credit_portfolio_es.py`.
