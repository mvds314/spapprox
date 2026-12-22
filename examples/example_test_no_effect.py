#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Testing for no effect in nonparametric regression (Kuonen 2001, Section 3.5.1; Azzalini,
Bowman and Haerdle 1989; Bowman and Azzalini 1997, Section 5.2).

Compare ``H0: E(y_i) = mu`` with ``H1: E(y_i) = m(x_i)``, ``m`` smooth, by the
pseudo-likelihood ratio statistic ``T = (RSS0 - RSS1) / RSS1``. Here ``RSS0`` is the residual
sum of squares around the mean and ``RSS1`` the one around a local linear fit ``S y`` with a
normal kernel of bandwidth ``h``. Both are quadratic forms in ``y``, so ``T = y^T B y / y^T C y``
with ``C = (I - S)^T (I - S)`` and ``B = I - 11^T / n - C``. Under ``H0`` with normal errors,

    P(T > t) = P(eps^T (B - t C) eps > 0),    eps ~ N(0, I),

a quadratic form, whatever the mean and variance of the errors. Plotting the p-value against
``h`` gives the "significance trace" (Bowman and Azzalini 1997, Figure 5.1; Kuonen 2001,
Figure 3.2).

Kuonen uses a subsample of the Great Barrier Reef data (catch score against bottom depth), see
``example_Kuonen2001.py``. The data below are simulated, with a weak effect, so that, as in
Kuonen's example, the verdict at the 5% level depends on ``h``. The saddle point p-values are
compared with simulation of the null distribution of ``T``.
"""

import matplotlib.pyplot as plt
import numpy as np

import spapprox as spa

plt.close("all")

rng = np.random.default_rng(3)
n = 40
x = np.sort(rng.uniform(10, 40, n))
y = 1 + 0.25 * np.sin(x / 6) + 0.4 * rng.standard_normal(n)


def smoother(x, h):
    """Local linear smoothing matrix S with a normal kernel: the fit at x is S @ y."""
    S = np.empty((len(x), len(x)))
    for i, x0 in enumerate(x):
        w = np.exp(-(((x - x0) / h) ** 2) / 2)
        X = np.column_stack([np.ones_like(x), x - x0])
        S[i] = np.linalg.solve(X.T @ (w[:, None] * X), X.T * w)[0]
    return S


def statistic_matrices(h):
    I_S = np.eye(n) - smoother(x, h)
    C = I_S.T @ I_S
    B = np.eye(n) - np.ones((n, n)) / n - C
    return B, C


hs = np.arange(2, 18.1, 1)
p_spa, p_mc = [], []
eps = rng.standard_normal((20_000, n))  # null samples; T does not depend on mu and sigma
for h in hs:
    B, C = statistic_matrices(h)
    t_obs = (y @ B @ y) / (y @ C @ y)
    # P(T > t) = P(eps^T (B - t C) eps > 0)
    cgf = spa.quadratic_form(B - t_obs * C)
    p_spa.append(1 - spa.UnivariateSaddlePointApprox(cgf).cdf(x=0))
    T = np.einsum("ij,jk,ik->i", eps, B, eps) / np.einsum("ij,jk,ik->i", eps, C, eps)
    p_mc.append(np.mean(T > t_obs))

print(f"{'h':>4} {'saddle point':>13} {'simulation':>11}")
for h, ps, pm in zip(hs, p_spa, p_mc):
    print(f"{h:4.0f} {ps:13.4f} {pm:11.4f}")

fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), facecolor="w")
ax = axs[0]
ax.plot(x, y, "o", label="Data")
ax.axhline(y.mean(), color="k", lw=0.8, label="No effect")
ax.plot(x, smoother(x, 6) @ y, "--", label="Local linear, h = 6")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend()
ax = axs[1]
ax.plot(hs, p_spa, label="Saddle point")
ax.plot(hs, p_mc, "o", ms=4, label="Simulation (20,000 samples)")
ax.axhline(0.05, color="k", lw=0.8, ls=":")
ax.set_xlabel("Smoothing parameter h")
ax.set_ylabel("p-value")
ax.set_title("Significance trace")
ax.legend()
plt.show()
