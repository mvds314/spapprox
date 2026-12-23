#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Testing for a linear relationship by nonparametric regression (Kuonen 2001, Section 3.5.2;
Azzalini and Bowman 1993; Bowman and Azzalini 1997).

Compare ``H0: E(y_i) = alpha + beta x_i`` with ``H1: E(y_i) = m(x_i)``, ``m`` smooth. The data
are replaced by the residuals ``e = V y`` of the straight line, with ``V = I - P`` and ``P`` the
least squares projection, and the residuals are tested for an effect of ``x``, as in
``example_test_no_effect.py``. With ``S`` the matrix of a local linear smoother with bandwidth
``h`` and ``C = (I - S)^T (I - S)``, the statistic is

    T = (e^T e - e^T C e) / e^T C e.

Under ``H0`` with normal errors ``e`` is normal with covariance ``sigma^2 V``, so

    P(T > t) = P(eps^T V (I - (1 + t) C) V eps > 0),    eps ~ N(0, I),

a quadratic form, whatever the line and the variance of the errors. (Kuonen takes residuals as
the statistic in terms of ``y`` depends on ``beta`` for a general smoother. A local linear
smoother reproduces straight lines, ``S x = x``, so for the one here it makes no difference.)

Kuonen applies the test to the Great Barrier Reef data, see ``example_Kuonen2001.py``, and to
radiocarbon data. The data below are simulated, with a slight curve. As in his Table 3.8, the p-values
as a function of ``h`` (the "significance trace") are compared with exact values, here by Imhof's
method, and with Pearson's three-moment chi-squared approximation.
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as sps

import spapprox as spa

plt.close("all")

rng = np.random.default_rng(5)
n = 40
x = np.sort(rng.uniform(0, 10, n))
y = 1 + 0.5 * x + 0.5 * np.sin(x / 1.6) + 0.5 * rng.standard_normal(n)


def smoother(x, h):
    """Local linear smoothing matrix S with a normal kernel: the fit at x is S @ y."""
    S = np.empty((len(x), len(x)))
    for i, x0 in enumerate(x):
        w = np.exp(-(((x - x0) / h) ** 2) / 2)
        X = np.column_stack([np.ones_like(x), x - x0])
        S[i] = np.linalg.solve(X.T @ (w[:, None] * X), X.T * w)[0]
    return S


def pearson_sf(q, weights):
    """P(sum_i weights_i chi2_1 > q) by a shifted and scaled chi-squared variable with the same
    first three cumulants (Pearson 1959)."""
    k1, k2, k3 = (c * np.sum(weights**r) for r, c in ((1, 1), (2, 2), (3, 8)))
    df = 8 * k2**3 / k3**2
    z = (q - k1) / np.sqrt(k2) * np.sqrt(2 * df) * np.sign(k3) + df
    return sps.chi2.sf(z, df) if k3 > 0 else sps.chi2.cdf(z, df)


X = np.column_stack([np.ones(n), x])
V = np.eye(n) - X @ np.linalg.solve(X.T @ X, X.T)
e = V @ y

hs = np.array([0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8])
rows = []
for h in hs:
    I_S = np.eye(n) - smoother(x, h)
    C = I_S.T @ I_S
    t = (e @ e - e @ C @ e) / (e @ C @ e)
    U = V @ (np.eye(n) - (1 + t) * C) @ V
    approx = spa.UnivariateSaddlePointApprox(spa.quadratic_form(U))
    weights = np.linalg.eigvalsh(U)
    weights = weights[np.abs(weights) > 1e-10 * np.abs(weights).max()]
    rows.append(
        [
            t,
            spa.imhof_sf(0.0, weights, tol=1e-9),
            approx.cdf(x=0, tail="upper"),
            approx.cdf(x=0, tail="upper", order=2),
            pearson_sf(0.0, weights),
        ]
    )
rows = np.array(rows)

print("p-values of the test for a straight line")
print(f"{'h':>5} {'T':>8} {'exact':>9} {'order 1':>9} {'order 2':>9} {'Pearson':>9}")
for h, r in zip(hs, rows):
    print(f"{h:5.2f} {r[0]:8.4f} " + " ".join(f"{p:9.6f}" for p in r[1:]))

fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), facecolor="w")
ax = axs[0]
ax.plot(x, y, "o", label="Data")
ax.plot(x, y - e, "k", lw=0.8, label="Straight line")
ax.plot(x, smoother(x, 1) @ y, "--", label="Local linear, h = 1")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend()
ax = axs[1]
ax.plot(hs, rows[:, 1], "k", label="Exact (Imhof)")
ax.plot(hs, rows[:, 2], "o", ms=4, label="Saddle point")
ax.plot(hs, rows[:, 4], "--", label="Pearson, three moments")
ax.axhline(0.05, color="k", lw=0.8, ls=":")
ax.set_xlabel("Smoothing parameter h")
ax.set_ylabel("p-value")
ax.set_yscale("log")
ax.set_title("Significance trace")
ax.legend()
fig.tight_layout()
plt.show()
