#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Delta-gamma Value-at-Risk of an option portfolio with ``quadratic_form``.

Over a short horizon the change in the value of an option portfolio is approximated to second
order in the changes ``dS ~ N(0, Sigma)`` of the underlying prices,
``dV = delta^T dS + dS^T Gamma dS / 2``, with ``delta`` and ``Gamma`` the portfolio's
Black-Scholes delta and gamma. The loss ``L = -dV`` is a quadratic form with a linear term,
``quadratic_form(A=-Gamma / 2, cov=Sigma, b=-delta)``, and the VaR at level ``alpha`` is its
``alpha`` quantile, from ``ppf``, and the expected shortfall ``E[L | L > VaR]`` comes from
``expected_shortfall``, here with the Butler and Wood (2004) partial expectation.

Compared with Monte Carlo simulation of the same delta-gamma model, and with the delta-normal
VaR that ignores ``Gamma``. The portfolio is short gamma, so its loss distribution has a long
right tail that the delta-normal VaR misses.

References: Broda and Paolella (2011), Saddlepoint approximations: a review and some new
applications, Section 6; Butler and Wood (2004), Saddlepoint approximation for moment
generating functions of truncated random variables; Kwok and Zheng (2018), Saddlepoint
Approximation Methods in Financial Engineering.
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as sps

import spapprox as spa

plt.close("all")

# Three stocks, options with three months to maturity, a ten-day horizon
S = np.array([100.0, 50.0, 80.0])
vol = np.array([0.25, 0.35, 0.30])
corr = np.array([[1.0, 0.6, 0.4], [0.6, 1.0, 0.5], [0.4, 0.5, 1.0]])
r, T, dt = 0.02, 0.25, 10 / 252


def bs_delta_gamma(S, K, vol, call):
    """Black-Scholes delta and gamma of a European option."""
    d1 = (np.log(S / K) + (r + vol**2 / 2) * T) / (vol * np.sqrt(T))
    delta = sps.norm.cdf(d1) - (0 if call else 1)
    gamma = sps.norm.pdf(d1) / (S * vol * np.sqrt(T))
    return delta, gamma


# (asset, strike, call, number held): short straddles on stock 0, short puts on stock 2,
# long calls on stock 1
positions = [(0, 100, True, -100), (0, 100, False, -100), (1, 55, True, 150), (2, 75, False, -200)]
delta = np.zeros(3)
gamma = np.zeros(3)  # options on a single stock have no cross gammas
for i, K, call, n in positions:
    d, g = bs_delta_gamma(S[i], K, vol[i], call)
    delta[i] += n * d
    gamma[i] += n * g
Sigma = np.outer(S * vol, S * vol) * corr * dt

loss = spa.quadratic_form(-np.diag(gamma) / 2, cov=Sigma, b=-delta)
approx = spa.UnivariateSaddlePointApprox(loss)

# Monte Carlo of the same delta-gamma model
rng = np.random.default_rng(0)
dS = rng.multivariate_normal(np.zeros(3), Sigma, size=1_000_000)
L = -(dS @ delta + np.einsum("ij,j,ij->i", dS, gamma, dS) / 2)

print(
    f"Mean loss {loss.mean:.2f}, standard deviation {loss.std:.2f} (Monte Carlo: {L.mean():.2f}, {L.std():.2f})"
)
sd_dn = np.sqrt(delta @ Sigma @ delta)
print(f"{'':6} {'VaR':>36} | {'ES':>36}")
header = f"{'saddle point':>12} {'Monte Carlo':>11} {'delta-normal':>12}"
print(f"{'alpha':>6} {header} | {header}")
for alpha in [0.95, 0.99, 0.999]:
    var_spa = approx.ppf(alpha)
    var_mc = np.quantile(L, alpha)
    var_dn = sd_dn * sps.norm.ppf(alpha)
    es_spa = approx.expected_shortfall(alpha, backend="BW")
    es_mc = L[L > var_mc].mean()
    es_dn = sd_dn * sps.norm.pdf(sps.norm.ppf(alpha)) / (1 - alpha)
    print(
        f"{alpha:6.3f} {var_spa:12.2f} {var_mc:11.2f} {var_dn:12.2f}"
        f" | {es_spa:12.2f} {es_mc:11.2f} {es_dn:12.2f}"
    )

fig, ax = plt.subplots(facecolor="w")
x = np.linspace(np.quantile(L, 0.001), np.quantile(L, 0.9995), 200)
ax.hist(L, bins=300, density=True, alpha=0.4, label="Monte Carlo")
ax.plot(x, approx.pdf(x=x), label="Saddle point")
ax.plot(x, sps.norm(0, np.sqrt(delta @ Sigma @ delta)).pdf(x), "--", label="Delta-normal")
ax.axvline(approx.ppf(0.99), color="k", lw=0.8, label="99% VaR (saddle point)")
ax.set_xlim(x[0], x[-1])
ax.set_xlabel("Ten-day loss")
ax.set_title("Delta-gamma loss distribution of an option portfolio")
ax.legend()
plt.show()
