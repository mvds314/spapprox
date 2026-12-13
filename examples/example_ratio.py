#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Distributions of ratios ``R = X / Y`` whose denominator may take both signs, Broda and Kan
(2016), with ``RatioSaddlePointApprox``.

1. The bootstrap distribution of a ratio of means, Cushny and Peebles' sleep data (Broda and
   Kan, Table 2), against exact enumeration of all resamples. The data form a definite pair:
   ``x_i <= y_i`` for all ``i``.
2. Generalized confidence intervals for a ratio of regression coefficients (Bebu et al.,
   2009; Broda and Kan, Section 5.1). Their inputs are rounded, which explains the last
   digit of the estrogen interval.
3. A normal pair with ``P(Y < 0) = 29%``: the saddle point density is exact, while the
   density of Daniels (1954), which assumes a positive denominator, is far off.
"""

import itertools
from math import factorial

import matplotlib.pyplot as plt
import numpy as np
import scipy.integrate as si
import scipy.stats as sps

import spapprox as spa

plt.close("all")

# 1. Bootstrap distribution of a ratio of means
y = np.array([1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4])  # drug A
x = np.array([0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0])  # drug B
n = len(x)
# x_i < y_i for all i, so X - beta Y < 0 for beta near 1: a definite pair, which from_sample
# detects from the data
approx = spa.RatioSaddlePointApprox.from_sample(x, y)
print(f"Sleep data: definite_pair = {approx.definite_pair}")

with spa.Timer("Exact bootstrap distribution, all resamples", decimals=1):
    counts = np.array(
        [np.bincount(c, minlength=n) for c in itertools.combinations_with_replacement(range(n), n)]
    )
    probs = np.array(
        [factorial(n) / np.prod([factorial(int(k)) for k in row]) / n**n for row in counts]
    )
    # The data lie on a grid of 0.1, so integer sums in tenths make the comparisons exact
    sx, sy = counts @ np.round(10 * x).astype(int), counts @ np.round(10 * y).astype(int)

r = np.array([-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6])
with spa.Timer("Saddle point approximation", decimals=3):
    F = np.asarray(approx.cdf(r))
# The bootstrap distribution has atoms, e.g., P(R = 0) = 0.08%: show P(R < r) and P(R <= r)
print(f"{'r':>5} {'P(R<r) %':>9} {'P(R<=r) %':>10} {'SPA %':>8}")
for rr, f in zip(r, F):
    m = int(round(10 * rr))  # R < r  <=>  10 sx < m sy for sy > 0, reversed for sy < 0
    lhs, rhs = 10 * sx * np.sign(sy), m * sy * np.sign(sy)
    lt, le = probs[lhs < rhs].sum(), probs[lhs <= rhs].sum()
    print(f"{rr:5.1f} {100 * lt:9.2f} {100 * le:10.2f} {100 * f:8.2f}")
lo, hi = approx.ppf([0.025, 0.975], bracket=(-0.5, 0.7))
print(f"95% percentile interval: ({lo:.4f}, {hi:.4f}), exact (-0.1812, 0.5866)\n")


# 2. Generalized confidence intervals, Bebu et al. (2009)
def bebu_cgf(bi, bj, si_, sj, rho, nu):
    r"""
    The interval for :math:`\beta_i/\beta_j` uses the quantiles of
    :math:`(\hat\beta_i-\hat\sigma_iT_1)/(\hat\beta_j-\hat\sigma_jT_2)`, with
    :math:`(T_1, T_2)` bivariate t. Removing the correlation and multiplying through by the
    chi2 variable gives :math:`R=\tilde X/\tilde Y+q` with the closed-form cgf
    :math:`K(s,t)=-\nu/2\log[1-\{b^2s^2+d^2t^2+2(as+ct)\}/\nu]`.
    """
    q = rho * si_ / sj
    a, b, c, d = bi - q * bj, -si_ * np.sqrt(1 - rho**2), bj, -sj
    Q = np.diag([2 * b**2, 2 * d**2]) / nu

    def parts(t):
        t = np.asanyarray(t, float)
        s, tt = t[..., 0], t[..., 1]
        u = 1 - (b**2 * s**2 + d**2 * tt**2 + 2 * (a * s + c * tt)) / nu
        g = np.stack([2 * (b**2 * s + a), 2 * (d**2 * tt + c)], -1) / nu
        return np.where(u > 0, u, np.nan), g

    def d2K(t):
        u, g = parts(t)
        u = u[..., None, None]
        return nu / 2 * (Q / u + g[..., :, None] * g[..., None, :] / u**2)

    def d3K(t):
        u, g = parts(t)
        u = u[..., None, None, None]
        Qg = np.einsum("ij,...k->...ijk", Q, g)
        sym = Qg + np.einsum("...ijk->...ikj", Qg) + np.einsum("...ijk->...kij", Qg)
        return nu / 2 * (sym / u**2 + 2 * np.einsum("...i,...j,...k->...ijk", g, g, g) / u**3)

    centre = np.array([-a / b**2, -c / d**2])
    half = np.sqrt(nu + a**2 / b**2 + c**2 / d**2) / np.abs([b, d])
    cgf = spa.MultivariateCumulantGeneratingFunction(
        K=lambda t: -nu / 2 * np.log(parts(t)[0]),
        dK=lambda t: nu / 2 * parts(t)[1] / parts(t)[0][..., None],
        d2K=d2K,
        d3K=d3K,
        dim=2,
        domain=spa.Domain(g=centre - half, l=centre + half, dim=2),
    )
    return cgf, q


examples = {
    # name: (beta_i, beta_j, sigma_i, sigma_j, rho, nu, transformation, exact interval in [1])
    "estrogen, exp(beta_3 / beta_2)": (
        -34.84, 21.86, 11.40, 5.93, -0.93, 30, np.exp, (0.133, 0.364)
    ),
    "Cox (1985) gravel, beta_1 / beta_2": (
        10.91, 3.94, 1.83, 1.83, 0.0, 12, lambda v: v, (-3.310, 15.680)
    ),
}
for name, (*args, transform, exact) in examples.items():
    cgf, q = bebu_cgf(*args)
    gci = spa.RatioSaddlePointApprox(cgf)
    with spa.Timer(f"Saddle point interval, {name}", decimals=2):
        spa_ci = transform(np.asarray(gci.ppf([0.025, 0.975])) + q)
    p_neg = gci._prob_Y_negative("LR")
    print(f"  P(Y < 0) = {100 * p_neg:.3f}%, saddle point ({spa_ci[0]:.4f}, {spa_ci[1]:.4f}),")
    print(f"  exact according to Broda and Kan {exact}")
print(
    "Cox's lower bound sits where the cdf is almost flat: a cdf error of 1e-4 moves it by"
    " tenths.\n"
)

# 3. A normal pair with a denominator that is negative 29% of the time
mu, cov = np.array([1.0, 0.5]), np.array([[1.0, 0.3], [0.3, 0.8]])
cgf = spa.multivariate_norm(loc=mu, scale=np.linalg.cholesky(cov))
approx = spa.RatioSaddlePointApprox(cgf)
daniels = spa.RatioSaddlePointApprox(cgf, definite_pair=(np.inf, 1))  # pretends Y > 0
mvn = sps.multivariate_normal(mu, cov)
r = np.linspace(-3, 4, 141)
exact = [si.quad(lambda v: abs(v) * mvn.pdf([rr * v, v]), -np.inf, np.inf)[0] for rr in r]
fig, ax = plt.subplots(facecolor="w")
ax.plot(r, exact, lw=4, alpha=0.4, label="exact")
ax.plot(r, approx.pdf(r), label="Broda and Kan (2016)")
ax.plot(r, daniels.pdf(r), ls="--", label="Daniels (1954), assumes Y > 0")
ax.set_xlabel("r")
ax.set_title("Density of X / Y for a normal pair with P(Y < 0) = 29%")
ax.legend()
plt.show()
