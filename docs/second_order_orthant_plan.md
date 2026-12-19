# Second-order orthant probability (Broda and Kan)

Follow-up of `docs/saddlepoint_expansions_comparison.md`: in the common component model their
order 2 orthant probability `P(X >= x)` is 10-500 times more accurate than our `KL` and
`Kolassa` backends at correlation 0.8 and 0.95. Our `Kolassa` backend is already their order 1
(to all digits, `tests/test_saddlepoint_expansions.py`). This plan adds their order 2.

## The expansion

Broda and Kan, *Uniform saddlepoint expansions for multivariate tail probabilities*, Theorem 1.
At the saddle point `tau` of `K'(tau) = x`, with `K''(tau) = L L'` and the whitened variable
`Y = L^{-1} X`, write the cumulant generating function of the tilted, whitened variable as

    K_Y(u) - K_Y(0) - u' K_Y'(0) - |u|^2 / 2 = theta(u) = sum_{k >= 3} theta_k(u),

with `theta_k` the homogeneous Taylor polynomial of degree `k` (`theta_k = sum_|n|=k
K^(n)(tau) (T u)^n / n!`, `T = L^{-T}`). Exponentiate: `exp(theta) = sum_r theta^r / r!`, whose
coefficients `a_r[n]` (`r` factors, total degree `|n| >= 3 r`) multiply the orthant integrals

    I(n) = integral over {z >= t} of He_n(z - t; Sigma) phi(z; Sigma) dz,   t = K''(tau) tau,

in conditioned coordinates. Then

    P(X >= x) ~ E * sum_{m=0}^{2M-1} sum_{r=1}^{m} sum_{|n| = m + 2r} a_r[n] I(n),
    E = exp(K(tau) - tau' x + tau' K''(tau) tau / 2),

and order `M` (relative error `O(n^-M)`) keeps the terms `m <= 2M - 1`. Order 1 (`m <= 1`) is
Kolassa (2003). Order 2 keeps `m <= 3`: `theta_3, theta_4, theta_5` (derivatives up to the
**fifth**), products up to `r = 3`, and Hermite polynomials up to degree 9.

Saddle points with negative components are handled by inclusion-exclusion over orthants with
negated components, as our `Kolassa` backend already does for order 1.

## Decisions

1. **Bivariate first.** Phase 1 is `BivariateSaddlePointApprox.cdf(x, backend="Kolassa",
   order=2)` (and `tail="upper"`), the case the comparison measured. Phase 2 (later, own PR):
   any dimension, on the same pieces.
2. **Fifth derivatives by differencing `d4K`.** `MultivariateCumulantGeneratingFunction.d4K`
   is exact in all multivariate factories; the fifth derivatives along the whitened directions
   come from central differences of `d4K` (step about `1e-3` in whitened units, error about
   `1e-6` relative, enough for a term that is itself `O(1/n)` of the result). Only the
   symmetric degree-5 polynomial `theta_5(u)` is needed, so 6 coefficients in two dimensions,
   from `d4K` at `tau +- h T e_j`. No `d5K` API now; if differencing proves too noisy for
   numerically differentiated cgfs, add exact `d5K` to the univariate factories and propagate
   it through `from_univariate` and `ldot` (sums of `K_j^(5)(a_j . t) (a_j . u)^5`).
3. **Orthant integrals by quadrature, our own implementation.** In conditioned coordinates
   (`z_1`, then `z_2 | z_1`) the bivariate `I(n)` is a one-dimensional integral of a univariate
   Gaussian tail moment, done by Gauss-Legendre as `mvn._mvn_logtail` already does for the
   leading term, with the same log-scale bookkeeping so far tails do not underflow. We write
   this from the paper's formulas rather than port their code; their MIT code is the reference
   for checking it.
4. **API.** `order=2` on the existing `cdf` with `backend="Kolassa"`; other backends with
   `order=2` raise `ValueError`. Lattice spans: not in phase 1 (`NotImplementedError`).

## Tests

- Order 2 against saddlepoint-expansions 0.3.0 on the models of
  `tests/test_saddlepoint_expansions.py` (exponential sums, common component), values copied
  from their package as before: agreement to the differencing error (about 1e-6 relative).
- Against exact orthant probabilities of the common component model (1-d integrals, as in the
  comparison script): order 2 at least 10 times more accurate than order 1 at correlation 0.8.
- Order 2 reduces to the univariate second-order cdf for independent components? No: the
  bivariate expansion is in another form. Instead: for a bivariate normal, `theta = 0` and
  order 2 equals order 1 equals the exact orthant probability.
- Negative saddle point components (inclusion-exclusion), `tail="upper"` and `"lower"`.

## Outcome

- Phase 1 and most of phase 2 in one go: `_orthant_expansion` in `spapprox/mvn.py` works in
  one, two and three dimensions (four would need `96^4` quadrature nodes:
  `NotImplementedError`), and `cdf(backend="Kolassa", order=2)` uses it in the inclusion-
  exclusion recursion of the `Kolassa` backend, for both tails, in
  `MultivariateSaddlePointApprox` and `BivariateSaddlePointApprox`.
- The orthant integrals: with `z = S tau + w`, the factor `exp(tau' S tau / 2)` of the
  prefactor cancels against the normal density at `S tau`, leaving
  `exp(K - tau x) / ((2 pi)^(d/2) sqrt(det S))` times integrals of Hermite polynomials
  against `exp(-tau w - w' S^-1 w / 2)` over `w >= 0`: no overflow, and plain tensor
  Gauss-Legendre (96 nodes per dimension on a range bounded by `e^-50`) converges, 1e-12
  between 96 and 400 nodes. Simpler than their conditioned-coordinate grids with breakpoints
  and frequency-domain switch.
- Fifth derivatives: five-point differences of `d4K` alone left a 7e-7 relative error in
  `d5K` next to a domain bound (`tau = 0.18`, pole at `0.25` per axis); with Richardson
  extrapolation over `h` and `h / 2` the orthant probability agrees with
  saddlepoint-expansions to 1e-10 or better at every test point, 8e-14 with exact tensors.
  So no `d5K` API was needed.
- Order 1 of the expansion equals `_kolassa_orthant` to 1e-12, as it should.
- Accuracy against exact orthant probabilities of the common component model: order 2 equals
  theirs; at correlation 0.8 the error drops from 2.6-4.8% to 0.05-0.08%, at 0.95 from 1.8-5.4%
  to 0.16-0.45%, at 0.2 from 15-19% to 1.8-2.2%.
- Speed: 0.06-0.2 s per bivariate point, 6 s per trivariate point (theirs 0.03 s and 10 s).
- Lattice spans (`delta`) with order 2, added later: the lattice factor `g(s) = prod s_j /
  rho_j(s_j)`, `rho_j(s) = 2 sinh(s delta_j / 2) / delta_j`, of Kolassa (2003) eq. (13) has no
  pole, so `g(tau)` joins the prefactor and `g(tau + T u) / g(tau)` multiplies `exp(theta)` as
  one more series in the whitened `u`. Its degree-`q` terms are `O(n^{-q/2})`, like
  `theta_{q+2}`, so a product of `r` factors of `theta` of degree `k` with a lattice term of
  degree `q` belongs to `m = k - 2r + q`, kept for `m <= 2M - 1`. Derived here, not from the
  paper. Order 1 equals `_kolassa_orthant(..., delta)` to 1e-13. Against exact bivariate
  Poisson orthant probabilities, order 2 errs by 1e-5 to 1.5e-3 where order 1 errs by 3e-4 to
  5%, both tails and negative saddle point components; mixing a Poisson and a gamma component
  gives 2e-6 to 5e-4 against 1e-3 to 1.4%. `tests/test_orthant_order2.py`.
- Not done: orders above 2.
