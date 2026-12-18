# Marginal saddle point approximation of a transformed vector (Daniels and Young)

From `docs/TODO.md`: "Broda, Paolella (2011): check student t example 3". Example 3 of Broda and
Paolella (2011), Section 32.4.3, is the (doubly) noncentral t by the marginal approximation of
Daniels and Young (1991), (32.29)-(32.30), which the package did not have.

## Method

`X = g(Y)` for a bijection `g`, `X` bivariate with cgf `K`. For each `y_1`, solve
`K'(t) = g(y)`, `t' d g / d y_2 = 0` for `(t, y_2)`; then `f = phi(w) / u` and
`F = Phi(w) + phi(w) (1/w - d/u)` with `w`, `u`, `d` as in (32.29)-(32.30).

## API

`MarginalSaddlePointApprox(cgf, g, g_inv, dg=None, d2g=None, support=(-inf, inf))` with `pdf`
(optionally normalized by quadrature over `support`), `cdf` and `ppf`. `g_inv` gives
`alpha = g^{-1}(K'(0))_1` and the start `t = 0`. Derivatives of `g` by central differences
unless given. The saddle point equations are solved by continuation from `alpha` outwards,
halving a step that fails, and solved points are cached as starts for later calls.

## Outcome

- Example 2 (Student's t): the density equals (32.31) to 1e-8 and is exact after normalizing.
- Example 3: the general solver reproduces the closed form (32.36)-(32.37) to 1e-9. The text
  of the paper reads "n" for the degrees of freedom `k` in the saddle point equations and the
  cubic; with `k` the printed coefficients `a_3, ..., a_0` are right, and the root is
  `sqrt(-4q) cos(arccos(r / sqrt(-q^3)) / 3) - c_2 / 3`.
- Accuracy (`examples/example_noncentral_t.py`): singly noncentral t(5, 1) against
  `scipy.stats.nct`, normalized density within 0.21%, cdf within 7e-4; doubly noncentral
  t''(6, 1, 2) against numerical integration, 0.31% and 2.3e-4.
- With it, two small TODO items: `imhof_sf` is public (`spapprox/imhof.py`), with a QUADPACK
  Fourier-integral fallback (QAWF) when the truncated integral needs too many oscillations, as
  for a single chi-square(1); and the README lists what spapprox has that the related packages
  lack.
