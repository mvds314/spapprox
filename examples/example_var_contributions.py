#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VaR contributions E[X_i | L = x] by the saddle point method, first and second order.

Left: a portfolio of twenty independent Bernoulli defaults with unit exposure and default
probabilities between 0.5% and 5%. The loss ``L`` is the number of defaults. The exact
contribution of name ``i`` is ``p_i P(L_{-i} = x - 1) / P(L = x)``, with ``L_{-i}`` the loss
without name ``i``; its probability function follows by adding one name at a time. The first
order approximation of Martin, Thompson and Browne (2001) is off by about 4%, the second
order one of Kim and Kim (2015) and Huang et al. (2007) by about 0.1%, from the mean far into
the tail. Both add up to ``x`` exactly (Euler allocation).

Right: ``X_1`` gamma with shape 2, ``X_2`` normal with standard deviation 0.5, and
``L = X_1 + X_2``. The exact ``E[X_1 | L = x]`` is a ratio of one-dimensional integrals.

References: Martin, Thompson and Browne (2001), VAR: who contributes and how much?; Huang,
Oosterlee and van der Weide (2007), Higher-order saddlepoint approximations in the Vasicek
portfolio credit loss model; Kim and Kim (2015), Saddlepoint methods for conditional
expectations with applications to risk management, arXiv:1510.01858.
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as sps
from scipy.integrate import quad

import spapprox as spa

plt.close("all")
MCGF = spa.MultivariateCumulantGeneratingFunction


def loss_pmf(p):
    """Probability function of the number of defaults, adding one name at a time."""
    f = np.zeros(len(p) + 1)
    f[0] = 1
    for pi in p:
        f[1:] = f[1:] * (1 - pi) + f[:-1] * pi
        f[0] *= 1 - pi
    return f


p = np.sort(np.random.default_rng(3).uniform(0.005, 0.05, 20))
approx = spa.MultivariateSaddlePointApprox(MCGF.from_univariate(*[spa.bernoulli(pi) for pi in p]))
fL = loss_pmf(p)
xs = np.arange(2, 9)
exact = np.array(
    [[p[i] * loss_pmf(np.delete(p, i))[x - 1] / fL[x] for i in range(len(p))] for x in xs]
)
first = approx.var_contributions(x=xs.astype(float), order=1)
second = approx.var_contributions(x=xs.astype(float), order=2)

print("Bernoulli portfolio: largest relative error over the names")
print(" x   P(L >= x)   order 1   order 2")
for k, x in enumerate(xs):
    e1 = np.max(np.abs(first[k] / exact[k] - 1))
    e2 = np.max(np.abs(second[k] / exact[k] - 1))
    print(f"{x:2d}   {fL[x:].sum():9.1e}   {e1:7.1e}   {e2:7.1e}")

# Gamma plus normal
G, N = sps.gamma(2), sps.norm(0, 0.5)
approx2 = spa.MultivariateSaddlePointApprox(MCGF.from_univariate(spa.gamma(2), spa.norm(0, 0.5)))
t = np.linspace(-3, 0.8, 60)
x2 = approx2.cgf.ldot(np.ones(2)).dK(t)
exact2 = np.array(
    [
        quad(lambda y, x=x: y * G.pdf(y) * N.pdf(x - y), 0, np.inf)[0]
        / quad(lambda y, x=x: G.pdf(y) * N.pdf(x - y), 0, np.inf)[0]
        for x in x2
    ]
)
c1 = approx2.var_contributions(t=t, order=1)[:, 0]
c2 = approx2.var_contributions(t=t, order=2)[:, 0]

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
k = np.searchsorted(xs, 5)
ax[0].plot(p, exact[k], "ko", label="exact")
ax[0].plot(p, first[k], "x", label="order 1")
ax[0].plot(p, second[k], "+", label="order 2")
ax[0].set_xlabel("default probability $p_i$")
ax[0].set_ylabel(r"$E[X_i \mid L = 5]$")
ax[0].set_title("Twenty Bernoulli names, $L = 5$")
ax[0].legend()
ax[1].semilogy(x2, np.abs(c1 / exact2 - 1), label="order 1")
ax[1].semilogy(x2, np.abs(c2 / exact2 - 1), label="order 2")
ax[1].set_xlabel("$x$")
ax[1].set_ylabel("relative error")
ax[1].set_title(r"$E[X_1 \mid X_1 + X_2 = x]$, gamma plus normal")
ax[1].legend()
fig.tight_layout()
plt.show()
