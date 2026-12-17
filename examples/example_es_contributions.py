#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Expected shortfall contributions E[X_i | L >= x] by the saddle point method, first and second
order (Kim and Kim, 2015, (17)).

Left: ``X_1`` gamma with shape 3, ``X_2`` standard normal, and ``L = X_1 + X_2``. The exact
``E[X_1 | L >= x]`` is a ratio of one-dimensional integrals. The first-order error is about
1.7% in the right tail, the second-order one below 3e-4.

Right: three independent losses, a gamma, a normal and an exponential, with weights
``w = (0.5, 1, 2)``. At the 99% value at risk of ``L = w^T X`` the weighted contributions
``w_i E[X_i | L >= VaR]`` add up to the expected shortfall of ``L`` (Euler allocation). The exact
values come from a two-dimensional Gauss-Laguerre rule. The exponential, with the heaviest tail, drives
the loss: order 1 overstates its contribution by 9%, as Martin's first-order expected
shortfall overstates the total by 4%; order 2 is within 2% for every loss and 0.01% for the
total.

References: Kim and Kim (2015), Saddlepoint methods for conditional expectations with
applications to risk management, arXiv:1510.01858; Martin (2006), The saddlepoint method and
portfolio optionalities; Tasche (2008), Capital allocation to business units and
sub-portfolios: the Euler principle.
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as sps
from scipy.integrate import quad
from scipy.special import roots_genlaguerre, roots_laguerre

import spapprox as spa

plt.close("all")
MCGF = spa.MultivariateCumulantGeneratingFunction

# Gamma plus normal against quadrature
G = sps.gamma(3)
approx = spa.MultivariateSaddlePointApprox(MCGF.from_univariate(spa.gamma(3), spa.norm(0, 1)))
t = np.linspace(-1.5, 0.8, 50)
x = approx.cgf.ldot(np.ones(2)).dK(t)
exact = np.array(
    [
        quad(lambda y, x=x: y * G.pdf(y) * sps.norm.sf(x - y), 0, np.inf)[0]
        / quad(lambda y, x=x: G.pdf(y) * sps.norm.sf(x - y), 0, np.inf)[0]
        for x in x
    ]
)
c1 = approx.es_contributions(t=t, order=1)[:, 0]
c2 = approx.es_contributions(t=t, order=2)[:, 0]

# Three losses at the 99% value at risk
w = np.array([0.5, 1.0, 2.0])
cgfs = [spa.gamma(2, scale=2), spa.norm(1, 1.5), spa.exponential(scale=1)]
approx3 = spa.MultivariateSaddlePointApprox(MCGF.from_univariate(*cgfs))
L = spa.UnivariateSaddlePointApprox(approx3.cgf.ldot(w))
q = 0.99
var = L.ppf(q, order=2)
es = L.expected_shortfall(q, order=2)
contrib = {o: w * approx3.es_contributions(x=var, weights=w, order=o) for o in (1, 2)}



def exact_contributions(v, n=100):
    """w_i E[X_i | L >= v], by Gauss-Laguerre quadrature over the gamma and the exponential;
    the normal ``Z ~ N(1, 1.5^2)`` is integrated out with
    E[Z 1{Z >= z}] = P(Z >= z) + 1.5^2 phi_Z(z)."""
    ua, wa = roots_genlaguerre(n, 1)  # X_1 = 2u, density u e^{-u}
    ue, we = roots_laguerre(n)  # 2 X_3 = 2u, density e^{-u}
    a, e = 2 * ua[:, None], 2 * ue[None, :]
    W = wa[:, None] * we[None, :]
    z = v - 0.5 * a - e
    p = sps.norm.sf(z, 1, 1.5)
    num = [np.sum(W * f) for f in (0.5 * a * p, p + 1.5**2 * sps.norm.pdf(z, 1, 1.5), e * p, p)]
    return np.array(num[:3]) / num[3]


exact3 = exact_contributions(var)

print(f"VaR_{q} = {var:.4f}, ES_{q} = {es:.4f}")
print("         w_i E[X_i | L >= VaR]")
print("          order 1    order 2      exact")
for i, name in enumerate(["gamma", "normal", "expon."]):
    print(f"{name:7s} {contrib[1][i]:9.4f}  {contrib[2][i]:9.4f}  {exact3[i]:9.4f}")
print(f"sum     {contrib[1].sum():9.4f}  {contrib[2].sum():9.4f}  {exact3.sum():9.4f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].semilogy(x, np.abs(c1 / exact - 1), label="order 1")
ax[0].semilogy(x, np.abs(c2 / exact - 1), label="order 2")
ax[0].set_xlabel("$x$")
ax[0].set_ylabel("relative error")
ax[0].set_title(r"$E[X_1 \mid X_1 + X_2 \geq x]$, gamma plus normal")
ax[0].legend()
pos = np.arange(3)
ax[1].bar(pos - 0.25, contrib[1], 0.25, label="order 1")
ax[1].bar(pos, contrib[2], 0.25, label="order 2")
ax[1].bar(pos + 0.25, exact3, 0.25, label="exact")
ax[1].set_xticks(pos, ["gamma", "normal", "exponential"])
ax[1].set_ylabel(r"$w_i E[X_i \mid L \geq \mathrm{VaR}_{0.99}]$")
ax[1].set_title(f"Contributions to ES$_{{0.99}}$ = {es:.2f}")
ax[1].legend()
fig.tight_layout()
plt.show()
