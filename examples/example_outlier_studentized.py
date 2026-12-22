#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
The studentized bootstrap with an outlier, split by the number of times it is resampled.

The EMT6 data (Kuonen, 2001, Table 6.2) are 19 values between 7.7 and 10.9, and an outlier at
22.2. The standard deviation of a resample depends mostly on how often it holds the
outlier, so the studentized mean has a different distribution for each count r. One saddle
point approximation for all resamples misses that. ``StudentizedMeanSaddlePointApprox(x,
outlier=19)`` approximates the distribution given r for each r, and mixes these with the
binomial chance of drawing the outlier r times.

Huber's M-estimate bounds the influence of the outlier. With the usual k = 1.345 it needs no
split. With k = 2.5 the outlier can lie within k scale units when it is resampled more often, and
the split helps again (here with the count of observations within k fixed, which is faster).

Compared with Monte Carlo bootstraps: the cdf, the density and the 95% bootstrap-t intervals.
"""

import matplotlib.pyplot as plt
import numpy as np

import spapprox as spa

x = np.array(
    [7.7, 7.8, 8.2, 8.4, 8.5, 8.7, 8.8, 8.9, 9.0, 9.1]
    + [9.1, 9.5, 9.8, 10.3, 10.4, 10.4, 10.4, 10.5, 10.9, 22.2]
)
n = len(x)
rng = np.random.default_rng(0)
X = x[rng.integers(0, n, (100_000, n))]


def huber_statistic(X, h, iterations=300):
    """The studentized Huber estimate (proposal 2, count fixed) of each row of X."""
    theta = np.median(X, axis=1)
    sigma = np.maximum(np.median(np.abs(X - theta[:, None]), axis=1), 1e-3)
    for _ in range(iterations):
        e = np.clip((X - theta[:, None]) / sigma[:, None], -h.k, h.k)
        sigma = sigma * np.sqrt((e**2).mean(axis=1) / h.gamma)
        e = (X - theta[:, None]) / sigma[:, None]
        inside = np.maximum((np.abs(e) < h.k).sum(axis=1), 1)
        theta = theta + sigma * np.clip(e, -h.k, h.k).sum(axis=1) / inside
    return (theta - h.theta) / sigma * h.c * np.sqrt(n / h.gamma)


mean = spa.StudentizedMeanSaddlePointApprox(x)
mean_split = spa.StudentizedMeanSaddlePointApprox(x, outlier=19)
huber = spa.StudentizedHuberSaddlePointApprox(x, k=2.5, count="fixed")
huber_split = spa.StudentizedHuberSaddlePointApprox(x, k=2.5, count="fixed", outlier=19)
cases = {
    "Studentized mean": (mean, mean_split, (X.mean(axis=1) - x.mean()) / X.std(axis=1)),
    "Studentized Huber, k = 2.5": (huber, huber_split, huber_statistic(X, huber)),
}

fig, axs = plt.subplots(2, 2, figsize=(12, 8))
for (name, (plain, split, Z)), row in zip(cases.items(), axs):
    q = np.quantile(Z, [0.025, 0.975])
    print(f"\n{name}\n{'z':>7} {'MC':>8} {'plain':>8} {'split':>8}")
    points = np.quantile(Z, [0.01, 0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975, 0.99])
    F, G = plain.cdf(points, backend="integrate"), split.cdf(points)
    for v, a, b in zip(points, F, G):
        print(f"{v:7.3f} {(Z <= v).mean():8.4f} {a:8.4f} {b:8.4f}")
    print("95% bootstrap-t intervals")
    for label, (lo, hi) in {
        "Monte Carlo": (plain.estimate - plain.se * q[1], plain.estimate - plain.se * q[0]),
        "plain": plain.interval(0.95, backend="integrate"),
        "split": split.interval(0.95),
    }.items():
        print(f"  {label:<12} ({lo:6.2f}, {hi:6.2f})")

    grid = np.linspace(*np.quantile(Z, [0.002, 0.998]), 200)
    empirical = np.searchsorted(np.sort(Z), grid, side="right") / len(Z)
    row[0].plot(grid, plain.cdf(grid, backend="integrate") - empirical, "--", label="Plain")
    row[0].plot(grid, split.cdf(grid) - empirical, label="Outlier split off")
    row[0].set_title(f"{name}: error of the cdf")
    row[1].hist(Z, bins=150, range=(grid[0], grid[-1]), density=True, color="0.8")
    row[1].plot(grid, plain.pdf(grid, backend="integrate"), "--", label="Plain")
    row[1].plot(grid, split.pdf(grid), label="Outlier split off")
    row[1].set_title(f"{name}: density")
    for ax in row:
        ax.set_xlabel("z")
        ax.legend()
plt.tight_layout()
plt.show()
