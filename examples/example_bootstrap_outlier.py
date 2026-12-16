#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
The bootstrap of the mean with an outlier (Kuonen, 2001, section 5.2).

The Daniels and Young (1991) sample has one outlier, 2.0723, about 4 interquartile ranges above
the upper quartile. Each time a resample draws it, the mean shifts by about 0.25, so the
bootstrap distribution of the mean has one bump per number of draws ``r`` of the outlier.

The plain saddle point approximation, of ``n K(t / n)`` with ``K`` the empirical cgf, draws one
smooth curve through the bumps. ``MixtureSaddlePointApprox.from_bootstrap_outlier`` instead
approximates the mean given ``r`` for each ``r`` and mixes these with the binomial chance
``Binom(r; n, 1/n)`` of drawing the outlier ``r`` times.

With n = 10 there are only 92,378 distinct resamples, so the exact bootstrap distribution
follows by enumeration.

Left: the cdf. Right: the densities, against a histogram of the exact distribution.
"""

import itertools

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln

import spapprox as spa

plt.close("all")

x = np.array(
    [-0.4621, -0.4608, -0.4492, -0.3830, -0.3109, -0.2282, -0.0896, 0.0927, 0.2183, 2.0723]
)
n = len(x)

# Exact: every resample count vector, with its multinomial probability
counts = np.array(
    [
        np.diff(np.r_[-1, bars, 2 * n - 1]) - 1
        for bars in itertools.combinations(range(2 * n - 1), n - 1)
    ]
)
prob = np.exp(gammaln(n + 1) - gammaln(counts + 1).sum(axis=1) - n * np.log(n))
means = counts @ x / n
order = np.argsort(means)
means, cum = means[order], np.cumsum(prob[order])


def exact_cdf(v):
    i = np.searchsorted(means, v, side="right") - 1
    return np.where(i >= 0, cum[np.maximum(i, 0)], 0.0)


plain = spa.UnivariateSaddlePointApprox(spa.univariate_sample_mean(spa.univariate_empirical(x), n))
mixture = spa.MixtureSaddlePointApprox.from_bootstrap_outlier(x)

grid = np.linspace(-0.45, 1.0, 300)
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
ax = axs[0]
ax.step(grid, exact_cdf(grid), "k", where="post", label="Exact (enumeration)")
ax.plot(grid, plain.cdf(x=grid), "--", label="Plain saddle point")
ax.plot(grid, mixture.cdf(grid), ":", label="Outlier mixture")
ax.set_title("Bootstrap cdf of the mean")
ax.set_xlabel("mean")
ax.legend(fontsize=8)

ax = axs[1]
ax.hist(means, bins=80, weights=prob[order], density=True, color="0.8", label="Exact")
ax.plot(grid, plain.pdf(x=grid), "--", label="Plain saddle point")
ax.plot(grid, mixture.pdf(grid), ":", label="Outlier mixture")
ax.set_title("Bootstrap density of the mean")
ax.set_xlim(grid[0], grid[-1])
ax.set_xlabel("mean")
ax.legend(fontsize=8)

print(f"{'x':>6} {'exact':>8} {'plain':>8} {'mixture':>8}")
for v in [-0.35, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]:
    print(f"{v:6.2f} {exact_cdf(v):8.5f} {plain.cdf(x=v):8.5f} {mixture.cdf(v):8.5f}")
plt.tight_layout()
plt.show()
