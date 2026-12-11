#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ratios of quadratic forms in normal variables, with ``multivariate_quadratic_form`` and
``RatioSaddlePointApprox.from_quadratic_forms``.

1. The Durbin-Watson statistic ``D = e^T A e / e^T e`` of the residuals ``e`` of a regression,
   a ratio with a positive denominator: its density and cdf, against simulation.
2. The instrumental variables estimator ``sum z_i y_i / sum z_i x_i`` with a weak, random
   instrument. Both sums are indefinite quadratic forms in the normal vector ``(z, x, y)``,
   and the denominator is negative 18% of the time. The saddle point approximation (Broda and
   Kan, 2016) against simulation and against the usual normal approximation, which misses
   the heavy tails and the skewness.
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as sps

import spapprox as spa

plt.close("all")
rng = np.random.default_rng(0)

# 1. Durbin-Watson: regression on a constant and a trend, n = 20. The residuals are
# e = M eps ~ N(0, M), a singular normal vector.
n = 20
X = np.column_stack([np.ones(n), np.arange(n)])
M = np.eye(n) - X @ np.linalg.solve(X.T @ X, X.T)
A = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
A[0, 0] = A[-1, -1] = 1
dw = spa.RatioSaddlePointApprox.from_quadratic_forms(A, np.eye(n), cov=M)
print(f"Durbin-Watson: definite_pair = {dw.definite_pair} (a positive denominator, detected)")

e = rng.standard_normal((200_000, n)) @ M
D = np.sum(np.diff(e, axis=1) ** 2, axis=1) / np.sum(e**2, axis=1)
d = np.linspace(0.5, 3.5, 61)
with spa.Timer("Saddle point density and cdf at 61 points", decimals=2):
    pdf_d, cdf_d = dw.pdf(d), dw.cdf(d)
for q in [1.0, 1.5, 2.0]:
    print(f"  P(D < {q}) = {dw.cdf(q):.4f} (saddle point), {np.mean(D < q):.4f} (simulation)")

fig, axs = plt.subplots(1, 2, figsize=(11, 4), facecolor="w")
axs[0].hist(D, bins=100, density=True, alpha=0.4, label="Simulation")
axs[0].plot(d, pdf_d, label="Saddle point")
axs[0].set_title(f"Density of the Durbin-Watson statistic, n = {n}")
axs[1].plot(d, cdf_d, label="Saddle point")
axs[1].plot(np.sort(D), np.arange(1, len(D) + 1) / len(D), "--", label="Simulation")
axs[1].set_title("Distribution function")
for ax in axs:
    ax.set_xlabel("d")
    ax.legend()

# 2. Weak instrument: x = pi z + v, y = beta x + u, corr(u, v) = rho, n observations
n, pi, beta, rho = 10, 0.3, 1.0, 0.8
T = np.array([[1.0, 0.0, 0.0], [pi, 1.0, 0.0], [beta * pi, beta, 1.0]])
S = T @ np.array([[1.0, 0.0, 0.0], [0.0, 1.0, rho], [0.0, rho, 1.0]]) @ T.T  # of (z, x, y)
E1, E2 = np.zeros((3, 3)), np.zeros((3, 3))
E1[0, 2] = E2[0, 1] = 1  # z y and z x for one observation
# The observations are independent: a ratio of sums is a ratio of means, so build the forms
# of one observation and take the mean of n copies, instead of 3n x 3n matrices
cgf = spa.multivariate_sample_mean(spa.multivariate_quadratic_form([E1, E2], cov=S), n)
iv = spa.RatioSaddlePointApprox(cgf)

xi = rng.multivariate_normal(np.zeros(3), S, (1_000_000, n))
den = np.sum(xi[..., 0] * xi[..., 1], axis=1)
bh = np.sum(xi[..., 0] * xi[..., 2], axis=1) / den
print(
    f"\nWeak instrument, n = {n}, pi = {pi}: P(sum z x < 0) = "
    f"{iv._prob_Y_negative('LR'):.3f} (saddle point), {np.mean(den < 0):.3f} (simulation)"
)
# First-order asymptotics: beta^ ~ N(beta, var(u) / (n pi^2 var(z)))
normal = sps.norm(beta, np.sqrt(1 / (n * pi**2)))
print(f"{'r':>5} {'saddle point':>13} {'simulation':>11} {'normal':>8}")
for q in [-2.0, 0.0, 0.5, 1.0, 1.5, 2.0, 4.0]:
    print(f"{q:5.1f} {iv.cdf(q):13.4f} {np.mean(bh < q):11.4f} {normal.cdf(q):8.4f}")

r = np.linspace(-3, 5, 161)
with spa.Timer("Saddle point density at 161 points", decimals=2):
    pdf_r = iv.pdf(r)
fig, ax = plt.subplots(facecolor="w")
ax.hist(bh[np.abs(bh) < 6], bins=240, density=True, alpha=0.4, label="Simulation")
ax.plot(r, pdf_r, label="Saddle point (Broda and Kan, 2016)")
ax.plot(r, normal.pdf(r), "--", label="Normal approximation")
ax.set_xlim(-3, 5)
ax.set_xlabel("r")
ax.set_title(f"IV estimator with a weak instrument, n = {n}, beta = {beta}")
ax.legend(loc="upper left")
plt.show()
