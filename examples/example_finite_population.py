#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
The mean of a sample drawn without replacement, Wang (1993).

The population is that of the paper's Table 1: 36 values, strongly skewed to the right. Three ways
to approximate the distribution of the mean of ``n`` of them, next to the exact one:

- ``finite_population_sum``, the exact cgf of a sample drawn without replacement
- a sample drawn with replacement, as in the bootstrap, shrunk to the right variance
- the normal distribution with the right mean and variance

The printed table has the columns of the paper's Table 2. The second way has the wrong skewness:
without replacement it vanishes when half the population is drawn, and changes sign beyond. So at
``n = 5`` it does reasonably well, but at ``n = 18`` it is worse than the normal distribution.
The exact distribution comes from counting all samples, as the data have three decimals.

Reference: Wang (1993), Saddlepoint expansions in finite population problems, Biometrika 80(3),
583-590.
"""

from math import comb

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as sps

import spapprox as spa

plt.close("all")

population = """-4.528 25.813 2.381 -5.782 -5.129 -8.253 22.201 2.422 -0.232 3.922 -2.255 -4.910
9.792 -2.491 -1.982 -7.918 4.787 6.158 1.280 -6.613 -8.058 -3.767 -1.785 -6.974 -7.229 9.627
-7.232 -2.167 13.929 3.930 -8.033 -3.818 -1.405 2.498 -3.192 -4.989"""
population = np.array(population.split(), dtype=float)
N = len(population)


def exact_cdf(x, n):
    """Count the samples of size ``n`` by their sum, in units of 0.001."""
    units = np.rint(1000 * population).astype(int)
    low = units.min()
    units = units - low
    counts = np.zeros((n + 1, np.sort(units)[-n:].sum() + 1))
    counts[0, 0] = 1
    for unit in units:
        for k in range(n, 0, -1):
            counts[k, unit:] += counts[k - 1, : counts.shape[1] - unit]
    total = np.floor(1000 * n * np.asarray(x) + 1e-6).astype(int) - n * low
    return np.cumsum(counts[n])[total] / comb(N, n)


def cdfs(x, n):
    without = spa.finite_population_sum(population, n) / n
    shrink = np.sqrt((N - n) / (N - 1))
    replaced = spa.univariate_sample_mean(shrink * spa.univariate_empirical(population), n)
    return [
        exact_cdf(x, n),
        spa.UnivariateSaddlePointApprox(without).cdf(x=x),
        spa.UnivariateSaddlePointApprox(replaced).cdf(x=x),
        sps.norm.cdf(x, without.dK0, np.sqrt(without.d2K0)),
    ]


names = ["exact", "without", "with", "normal"]
for n, x in [
    (5, [-7.2, -6.0, -4.8, -3.6, -1.6, 1.2, 3.6, 6.0, 8.8, 12.8]),
    (10, [-5.8, -4.6, -3.4, -2.6, -1.0, 0.2, 2.6, 3.8, 5.4, 7.4]),
]:
    print(f"\nP(mean <= x) for n = {n}\n" + f"{'x':>6}" + "".join(f"{s:>9}" for s in names))
    for row in zip(x, *cdfs(np.array(x), n)):
        print(f"{row[0]:6.1f}" + "".join(f"{p:9.4f}" for p in row[1:]))

fig, axs = plt.subplots(1, 3, figsize=(13, 4), facecolor="w", sharey=True)
for ax, n in zip(axs, [5, 10, 18]):
    sd = population.std() * np.sqrt((N - n) / (N - 1) / n)
    x = population.mean() + sd * np.linspace(-2.2, 2.8, 60)
    exact, *approximations = cdfs(x, n)
    for p, name, style in zip(approximations, names[1:], ["-", "--", ":"]):
        ax.plot(x, p - exact, style, label=name if name == "normal" else f"{name} replacement")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title(f"n = {n} of {N}")
    ax.set_xlabel("x")
axs[0].set_ylabel(r"error in $P(\bar X\leq x)$")
axs[0].legend()
plt.tight_layout()
plt.show()
