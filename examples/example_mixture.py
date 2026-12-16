#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Finite mixtures: a two-regime model of daily returns.

On a calm day (probability 0.8) the return is normal with mean 0.05 and standard deviation 1;
on a stressed day it is normal with mean -0.5 and standard deviation 3. The mixture cgf is
``K(t) = log(0.8 exp(K_1(t)) + 0.2 exp(K_2(t)))``, ``spa.mixture``.

Left: the density of one day. The saddle point approximation of the mixture cgf is about 20%
low at the peak and too heavy in the shoulders: one draw from a mixture is far from normal.
Middle: with a well separated second regime it also misses the trough between the modes.
Mixing the approximations of the components, ``MixtureSaddlePointApprox``, is exact in both,
as each component is normal.

Right: the mean return over 20 independent days, ``univariate_sample_mean`` of the mixture cgf.
Mixing component approximations would take ``2^20`` terms; the saddle point approximation of
the mixture cgf needs one. The exact distribution is a binomial mixture of normals over the
number of calm days.
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as sps

import spapprox as spa

plt.close("all")

p, (m1, s1), (m2, s2) = 0.8, (0.05, 1.0), (-0.5, 3.0)
calm, stressed = spa.norm(loc=m1, scale=s1), spa.norm(loc=m2, scale=s2)
day = spa.mixture([calm, stressed], [p, 1 - p])

fig, axs = plt.subplots(1, 3, figsize=(15, 4))

# One day, and the same calm regime next to a well separated one
setups = [("One day", stressed, (m2, s2)), ("Separated regimes", spa.norm(loc=6.0), (6.0, 1.0))]
for ax, (title, other, (loc2, scale2)) in zip(axs[:2], setups):
    comps = [calm, other]
    direct = spa.UnivariateSaddlePointApprox(spa.mixture(comps, [p, 1 - p]))
    mixed = spa.MixtureSaddlePointApprox(comps, [p, 1 - p])
    x = np.linspace(-8, 9, 200)
    exact = p * sps.norm.pdf(x, m1, s1) + (1 - p) * sps.norm.pdf(x, loc2, scale2)
    ax.plot(x, exact, "k", label="Exact")
    ax.plot(x, direct.pdf(x=x), "--", label="Saddle point of the mixture cgf")
    ax.plot(x, mixed.pdf(x), ":", label="Mixed component approximations")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.legend(fontsize=8)

# Mean of 20 days
n = 20
mean_cgf = spa.univariate_sample_mean(day, n)
approx = spa.UnivariateSaddlePointApprox(mean_cgf)
k = np.arange(n + 1)[:, None]
pk = sps.binom.pmf(k, n, p)
mu_k = (k * m1 + (n - k) * m2) / n
sd_k = np.sqrt(k * s1**2 + (n - k) * s2**2) / n
x = np.linspace(-1.6, 1.0, 120)
exact_cdf = (pk * sps.norm.cdf(x, mu_k, sd_k)).sum(0)
ax = axs[2]
ax.semilogy(x, exact_cdf, "k", label="Exact")
ax.semilogy(x, approx.cdf(x=x), "--", label="Saddle point")
ax.set_title(f"cdf of the mean of {n} days")
ax.set_xlabel("x")
ax.legend(fontsize=8)

print(f"{'x':>6} {'exact cdf':>11} {'saddle point':>13}")
for xx in [-1.5, -1.0, -0.5, 0.0]:
    ex = float((pk * sps.norm.cdf(xx, mu_k, sd_k)).sum())
    print(f"{xx:6.2f} {ex:11.3e} {approx.cdf(x=xx):13.3e}")
plt.tight_layout()
plt.show()
