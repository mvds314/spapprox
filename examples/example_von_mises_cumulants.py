#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bootstrap distribution of a correlation coefficient, without resampling.

``spa.von_mises_cumulants`` takes a statistic and a sample, and gives the first four cumulants of
the bootstrap distribution of the statistic, from how it reacts to small changes of the weights of
the observations. ``spa.truncated_cgf`` turns these into an approximate cgf.

The data are the 15 law schools of Efron (1979): the average LSAT score and grade point average of
their students. The reference is a bootstrap with 100,000 resamples. The same is done for Fisher's
``z = arctanh(r)``. With 15 observations and a correlation of 0.78 this is a hard case: ``r`` is
skewed and cannot exceed 1, which the approximation does not know.

References: Easton and Ronchetti (1986), General saddlepoint approximations with applications to
L statistics; Wang (1992), General saddlepoint approximations in the bootstrap; Efron (1979),
Computers and the theory of statistics: thinking the unthinkable.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import spapprox as spa

plt.close("all")

lsat = [576, 635, 558, 578, 666, 580, 555, 661, 651, 605, 653, 575, 545, 572, 594]
gpa = [3.39, 3.30, 2.81, 3.03, 3.44, 3.07, 3.00, 3.43, 3.36, 3.13, 3.12, 2.74, 2.76, 2.88, 2.96]
x = np.column_stack([lsat, gpa])
n = len(x)


def correlation(x, w):
    """Correlation coefficient of the rows of x with weights w."""
    d = x - w @ x
    cov = (w * d.T) @ d
    return cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])


def fisher_z(x, w):
    return np.arctanh(correlation(x, w))


rng = np.random.default_rng(1)
resamples = rng.multinomial(n, np.full(n, 1 / n), size=100_000) / n
r = np.array([correlation(x, w) for w in resamples])
simulated = {"r": r, "z": np.arctanh(r)}

qs = np.array([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for ax, (name, statistic) in zip(axs, (("r", correlation), ("z", fisher_z))):
    sample = simulated[name]
    k = spa.von_mises_cumulants(statistic, x)
    k_sim = [stats.kstat(sample, order) for order in (1, 2, 3, 4)]
    print(f"\nCumulants of {name}")
    print("  expansion " + " ".join(f"{v:10.6f}" for v in k))
    print("  bootstrap " + " ".join(f"{v:10.6f}" for v in k_sim))

    approx = spa.UnivariateSaddlePointApprox(spa.truncated_cgf(*k))
    normal = stats.norm(k[0], np.sqrt(k[1]))
    xq = np.quantile(sample, qs)
    print(f"{name:>7} {'bootstrap':>9} {'normal':>9} {'saddle':>9}")
    for row in zip(xq, qs, normal.cdf(xq), approx.cdf(x=xq)):
        print(f"{row[0]:7.3f} " + " ".join(f"{v:9.4f}" for v in row[1:]))

    grid = np.linspace(*np.quantile(sample, [0.001, 0.999]), 200)
    ax.hist(sample, bins=np.linspace(grid[0], grid[-1], 80), density=True, alpha=0.3)
    ax.plot(grid, normal.pdf(grid), ":", label="normal")
    ax.plot(grid, approx.pdf(x=grid), "-", label="saddle point")
    ax.set_xlabel(name)
    ax.set_title(f"Bootstrap distribution of {name}, n = {n}")
    ax.legend()
plt.tight_layout()
plt.show()
