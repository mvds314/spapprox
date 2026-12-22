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

The second row adds a second outlier, 3.1. With both named as outliers, the mixture has one
component per pair of counts, with a multinomial probability. Splitting off only one of them
leaves the bumps of the other. The exact distribution is now an n-fold convolution, as the data
lie on a lattice with span 0.0001.

Left: the cdf (first row), its error (second row). Right: the densities, against a histogram of
the exact distribution.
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
fig, axs = plt.subplots(2, 2, figsize=(12, 8))
ax = axs[0, 0]
ax.step(grid, exact_cdf(grid), "k", where="post", label="Exact (enumeration)")
ax.plot(grid, plain.cdf(x=grid), "--", label="Plain saddle point")
ax.plot(grid, mixture.cdf(grid), ":", label="Outlier mixture")
ax.set_title("Bootstrap cdf of the mean")
ax.set_xlabel("mean")
ax.legend(fontsize=8)

ax = axs[0, 1]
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

# Two outliers
x2, delta = np.r_[x, 3.1], 1e-4
n2 = len(x2)
z = np.round((x2 - x2.min()) / delta).astype(int)
size = n2 * z.max() + 1
pmf = np.bincount(z, minlength=size) / n2
pmf = np.fft.irfft(np.fft.rfft(pmf, 2 * size) ** n2, 2 * size)[:size]
means2, cum2 = x2.min() + np.arange(size) * delta / n2, np.cumsum(pmf)

plain2 = spa.UnivariateSaddlePointApprox(
    spa.univariate_sample_mean(spa.univariate_empirical(x2), n2)
)
one = spa.MixtureSaddlePointApprox.from_bootstrap_outlier(x2, outlier=10)
two = spa.MixtureSaddlePointApprox.from_bootstrap_outlier(x2, outlier=[9, 10])

grid = np.linspace(-0.35, 1.6, 300)
exact2 = cum2[np.searchsorted(means2, grid, side="right") - 1]
ax = axs[1, 0]
ax.plot(grid, plain2.cdf(x=grid) - exact2, "--", label="Plain saddle point")
ax.plot(grid, one.cdf(grid) - exact2, "-.", label="Mixture, one outlier split off")
ax.plot(grid, two.cdf(grid) - exact2, "k", label="Mixture, both split off")
ax.set_title("Two outliers: error of the cdf")
ax.set_xlabel("mean")
ax.legend(fontsize=8)

ax = axs[1, 1]
ax.hist(means2, bins=120, weights=np.clip(pmf, 0, None), density=True, color="0.8", label="Exact")
ax.plot(grid, plain2.pdf(x=grid), "--", label="Plain saddle point")
ax.plot(grid, two.pdf(grid, normalize_pdf=False), ":", label="Mixture, both split off")
ax.set_title("Two outliers: bootstrap density of the mean")
ax.set_xlim(grid[0], grid[-1])
ax.set_xlabel("mean")
ax.legend(fontsize=8)

print("\nTwo outliers")
print(f"{'x':>6} {'exact':>8} {'plain':>8} {'one':>8} {'both':>8}")
for v in [-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]:
    e = cum2[np.searchsorted(means2, v, side="right") - 1]
    print(f"{v:6.2f} {e:8.5f} {plain2.cdf(x=v):8.5f} {one.cdf(v):8.5f} {two.cdf(v):8.5f}")
plt.tight_layout()
plt.show()
