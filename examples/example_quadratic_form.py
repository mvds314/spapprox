#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quadratic forms in normal variables, ``Q = x^T A x`` with ``x ~ N(mu, Sigma)``.

1. A few of the quadratic forms of Kuonen (1999; 2001, Tables 3.2-3.4): P(Q > q) by Davies'
   exact method as printed there, and the Lugannani-Rice and Barndorff-Nielsen saddle point
   approximations from ``weighted_chi2`` and ``quadratic_form``.
2. The null distribution of the Durbin-Watson statistic ``D = e^T A e / e^T e`` of the
   residuals ``e`` of a regression. A ratio with a positive denominator reduces to a quadratic
   form, ``P(D <= d) = P(eps^T M (A - d I) M eps <= 0)``, with ``M`` the residual maker. Compared
   with simulation.
"""

import matplotlib.pyplot as plt
import numpy as np

import spapprox as spa

plt.close("all")


# 1. Kuonen's tables
def F(n):
    """Tridiagonal, diagonal (1, 2, ..., 2, 1), off-diagonal -1: the Durbin-Watson matrix."""
    A = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    A[0, 0] = A[-1, -1] = 1
    return A


forms = {
    # name: (cgf, [(q, P(Q > q) by Davies' method)])
    "Q2 = 0.6 chi2_2 + 0.3 chi2_2 + 0.1 chi2_2": (
        spa.weighted_chi2([0.6, 0.3, 0.1], df=2),
        [(0.2, 0.99356), (2.1, 0.37177), (6, 0.01612)],
    ),
    "Q7 = -0.6 chi2_2 + 0.3 chi2_4 + 0.1 chi2_6": (
        spa.weighted_chi2([-0.6, 0.3, 0.1], df=[2, 4, 6]),
        [(-4, 0.99002), (1, 0.40199), (4, 0.00979)],
    ),
    "Q8 = 0.6 chi2_1(0.1) + 0.3 chi2_2(0.2) + 0.1 chi2_1(0.2)": (
        spa.weighted_chi2([0.6, 0.3, 0.1], df=[1, 2, 1], nc=[0.1, 0.2, 0.2]),
        [(0.4, 0.86944), (3.2, 0.07751), (4, 0.03751)],
    ),
    "Q10 = -x^T F_5 x": (spa.quadratic_form(-F(5)), [(-25, 0.97308), (-5, 0.40513), (-1, 0.04101)]),
}
print(f"{'form':58} {'q':>6} {'exact':>8} {'LR':>8} {'BN':>8}")
for name, (cgf, rows) in forms.items():
    approx = spa.UnivariateSaddlePointApprox(cgf)
    for q, exact in rows:
        lr = 1 - approx.cdf(x=q)
        bn = 1 - approx.cdf(x=q, backend="BN")
        print(f"{name:58} {q:6.1f} {exact:8.5f} {lr:8.5f} {bn:8.5f}")

# 2. Durbin-Watson: regression on a constant and a trend, n = 20
n = 20
X = np.column_stack([np.ones(n), np.arange(n)])
M = np.eye(n) - X @ np.linalg.solve(X.T @ X, X.T)
A = F(n)

d = np.linspace(0.6, 3.4, 30)
cdf = [spa.UnivariateSaddlePointApprox(spa.quadratic_form(M @ (A - di * np.eye(n)) @ M)).cdf(x=0)
       for di in d]

rng = np.random.default_rng(1)
e = rng.standard_normal((100_000, n)) @ M
D = np.sum(np.diff(e, axis=1) ** 2, axis=1) / np.sum(e**2, axis=1)
print(f"\nDurbin-Watson, n = {n}: P(D <= 1.2) = "
      f"{spa.UnivariateSaddlePointApprox(spa.quadratic_form(M @ (A - 1.2 * np.eye(n)) @ M)).cdf(x=0):.4f}"
      f" (saddle point), {np.mean(D <= 1.2):.4f} (simulation)")

fig, ax = plt.subplots(facecolor="w")
ax.plot(d, cdf, label="Saddle point (Lugannani-Rice)")
ax.plot(np.sort(D), np.arange(1, len(D) + 1) / len(D), "--", label="Simulation")
ax.set_xlabel("d")
ax.set_ylabel("P(D <= d)")
ax.set_title(f"Null distribution of the Durbin-Watson statistic, n = {n}")
ax.legend()
plt.show()
