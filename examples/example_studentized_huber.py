#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bootstrap distribution of the studentized Huber M-estimate of location, and its bootstrap-t
confidence interval, without resampling, with ``StudentizedHuberSaddlePointApprox``.

The data are Kuonen's (2001) copper data, Example 6.7: 24 determinations of copper in
whole meal flour, one of which (28.95) is out by a factor of ten. The location and scale are
estimated with Huber's proposal 2, so the estimate is location and scale equivariant.

Like Davison and Hinkley (1997, Example 9.20) and Kuonen, the default approximation fixes the
number of observations within k scale units of the estimate at its observed value;
``count="random"`` lets that count vary, as in the bootstrap itself. The script compares both
saddle point cdfs with Monte Carlo bootstraps of the two statistics, and the bootstrap-t
intervals with the normal interval and with the interval for the mean, which the outlier
inflates.
"""

import matplotlib.pyplot as plt
import numpy as np

import spapprox as spa

x = np.array(
    [2.20, 2.20, 2.40, 2.40, 2.50, 2.70, 2.80, 2.90, 3.03, 3.03, 3.10, 3.37]
    + [3.40, 3.40, 3.40, 3.50, 3.60, 3.70, 3.70, 3.70, 3.70, 3.77, 5.28, 28.95]
)
n = len(x)
with spa.Timer("Saddle point approximation (integrate backend)", decimals=3):
    h = spa.StudentizedHuberSaddlePointApprox(x)
    h.cdf(0.0)
with spa.Timer("Saddle point approximation, random count", decimals=3):
    r = spa.StudentizedHuberSaddlePointApprox(x, count="random")
    r.cdf(0.0)
print(f"proposal 2: location {h.theta:.3f}, scale {h.sigma:.3f}, standard error {h.se:.3f}")
print(f"{round(h.c * n)} of {n} observations within k = {h.k} scale units")


def proposal2(X, iters=300):
    """Huber's proposal 2 for each row of X, from the median and the MAD."""
    th = np.median(X, axis=1)
    sg = np.median(np.abs(X - th[:, None]), axis=1) / 0.6745
    sg = np.where(sg > 0, sg, X.std(axis=1) + 1e-12)
    for _ in range(iters):
        e = (X - th[:, None]) / sg[:, None]
        sg = sg * np.sqrt((np.clip(e, -h.k, h.k) ** 2).mean(axis=1) / h.gamma)
        e = (X - th[:, None]) / sg[:, None]
        count = (np.abs(e) < h.k).sum(axis=1)
        th = th + sg * np.clip(e, -h.k, h.k).sum(axis=1) / np.maximum(count, 1)
    return th, sg


rng = np.random.default_rng(1)
X = x[rng.integers(0, n, (100_000, n))]
with spa.Timer("Monte Carlo bootstrap (100000 resamples)", decimals=3):
    th, sg = proposal2(X)
e = (X - th[:, None]) / sg[:, None]
with np.errstate(divide="ignore", invalid="ignore"):
    Z_full = (th - h.theta) / sg * (np.abs(e) < h.k).sum(axis=1) / np.sqrt(n * h.gamma)
    Z_fixed = (th - h.theta) / sg * h.c * np.sqrt(n / h.gamma)
Z_full, Z_fixed = Z_full[np.isfinite(Z_full)], Z_fixed[np.isfinite(Z_fixed)]

z = np.linspace(-2.5, 3.0, 12)
print(f"\ncdf of Z*: {'z':>6} {'SP fixed':>9} {'MC fixed':>9} {'SP random':>10} {'MC full':>8}")
for v, F, G in zip(z, h.cdf(z), r.cdf(z)):
    print(
        f"{'':>11}{v:6.2f} {F:9.4f} {(Z_fixed <= v).mean():9.4f} {G:10.4f}"
        f" {(Z_full <= v).mean():8.4f}"
    )


def bootstrap_t(Z):
    lo, hi = np.quantile(Z, [0.025, 0.975])
    return h.theta - h.se * hi, h.theta - h.se * lo


m = spa.StudentizedMeanSaddlePointApprox(x)
intervals = {
    "bootstrap-t, saddle point": h.interval(0.95),
    "bootstrap-t, MC, count fixed": bootstrap_t(Z_fixed),
    "bootstrap-t, SP, random count": r.interval(0.95),
    "bootstrap-t, MC, full": bootstrap_t(Z_full),
    "normal": (h.theta - 1.96 * h.se, h.theta + 1.96 * h.se),
    "mean, bootstrap-t": m.interval(0.95),
}
print("\n95% confidence intervals for the location")
for name, (lo, hi) in intervals.items():
    print(f"  {name:<30} ({lo:5.3f}, {hi:5.3f})")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
grid = np.linspace(-4, 5, 91)
axes[0].hist(Z_fixed, bins=150, range=(-4, 5), density=True, color="0.8", label="MC, count fixed")
axes[0].hist(Z_full, bins=150, range=(-4, 5), density=True, histtype="step", color="0.4")
axes[0].plot(grid, h.pdf(grid), label="saddle point")
axes[0].plot(grid, r.pdf(grid), label="saddle point, random count")
axes[0].set_title("Density of the studentized proposal 2")
axes[0].set_xlabel("z")
axes[0].legend()
for Z, label, color in [(Z_fixed, "MC, count fixed", "0.6"), (Z_full, "MC, full", "0.3")]:
    Zs = np.sort(Z)
    axes[1].step(Zs, np.arange(1, len(Zs) + 1) / len(Zs), color=color, label=label)
axes[1].plot(grid, h.cdf(grid), "C0", label="saddle point")
axes[1].plot(grid, r.cdf(grid), "C1", label="saddle point, random count")
axes[1].set_xlim(-4, 5)
axes[1].set_title("Cumulative distribution function")
axes[1].set_xlabel("z")
axes[1].legend()
plt.tight_layout()
plt.show()
