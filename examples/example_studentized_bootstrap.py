#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bootstrap distribution of the studentized mean, and the bootstrap-t confidence interval for
the mean, without resampling, with ``StudentizedMeanSaddlePointApprox``.

The data are Davison and Hinkley's (1988), which Daniels and Young (1991) use in their
Table 3. The studentized mean Z* = (mean* - mean) / sd* of a resample (sd with divisor n) and
the bootstrap variance solve two estimating equations; the variance is integrated out of
their joint saddle point density. The script

- reproduces Daniels and Young's Table 3(a): the tail probability by Temme's approximation
  and the density by Laplace's method,
- compares the three backends with a Monte Carlo bootstrap,
- compares the 95% bootstrap-t interval with the Monte Carlo one and with the Student t and
  normal intervals.
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as sps

import spapprox as spa

x = np.array([9.6, 10.4, 13.0, 15.0, 16.6, 17.2, 17.3, 21.8, 24.0, 33.8])
n = len(x)
sb = spa.StudentizedMeanSaddlePointApprox(x)
print(f"mean {sb.xbar:.3f}, standard deviation (divisor n) {sb.s:.3f}")

# Daniels and Young (1991), Table 3(a): their Temme tail probabilities and Laplace densities
lam = np.array([-1.8, -1.4, -1.0, -0.6, -0.2, 0.2, 0.6, 1.0])
dy_temme = [0.9978, 0.9907, 0.9657, 0.8951, 0.6865, 0.2482, 0.0235, 0.0010]
dy_laplace = [0.0072, 0.0294, 0.1014, 0.3011, 0.8769, 1.0121, 0.1658, 0.0077]
with spa.Timer("Temme tail probabilities and Laplace densities", decimals=3):
    Q, f = 1 - sb.cdf(lam), sb.pdf(lam)
print(f"{'lambda':>7} {'Q':>8} {'DY':>8} {'f':>8} {'DY':>8}")
for row in zip(lam, Q, dy_temme, f, dy_laplace):
    print("{:7.1f} {:8.4f} {:8.4f} {:8.4f} {:8.4f}".format(*row))

# Monte Carlo bootstrap
rng = np.random.default_rng(1)
B = 200_000
X = x[rng.integers(0, n, (B, n))]
with np.errstate(divide="ignore", invalid="ignore"):
    Z = (X.mean(axis=1) - sb.xbar) / X.std(axis=1)
Z = Z[np.isfinite(Z)]

z = np.linspace(-1.6, 0.8, 9)
print(f"\ncdf of Z*: {'z':>6} {'MC':>8} {'temme':>8} {'laplace':>8} {'integrate':>9}")
F = {}
for backend in ["temme", "laplace", "integrate"]:
    with spa.Timer(f"{backend}", decimals=3):
        F[backend] = sb.cdf(z, backend=backend)
for k, v in enumerate(z):
    print(
        f"{'':>11} {v:6.2f} {(Z <= v).mean():8.4f} {F['temme'][k]:8.4f} "
        f"{F['laplace'][k]:8.4f} {F['integrate'][k]:9.4f}"
    )

# 95% confidence intervals for the mean
t = sps.t.ppf(0.975, n - 1) * sb.s / np.sqrt(n - 1)
zq = np.quantile(Z, [0.025, 0.975])
intervals = {
    "bootstrap-t, saddle point": sb.interval(0.95),
    "bootstrap-t, Monte Carlo": (sb.xbar - sb.s * zq[1], sb.xbar - sb.s * zq[0]),
    "Student t": (sb.xbar - t, sb.xbar + t),
    "normal": (sb.xbar - 1.96 * sb.s / np.sqrt(n), sb.xbar + 1.96 * sb.s / np.sqrt(n)),
}
print("\n95% confidence intervals for the mean")
for name, (lo, hi) in intervals.items():
    print(f"  {name:<26} ({lo:6.2f}, {hi:6.2f})")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
grid = np.linspace(-2, 1.2, 81)
axes[0].hist(Z, bins=160, range=(-2, 1.2), density=True, color="0.8", label="Monte Carlo")
axes[0].plot(grid, sb.pdf(grid), label="Laplace")
axes[0].plot(grid, sb.pdf(grid, backend="integrate"), "--", label="integrate")
axes[0].set_title("Density of the studentized mean")
axes[0].set_xlabel("z")
axes[0].legend()
Zs = np.sort(Z)
axes[1].step(Zs, np.arange(1, len(Zs) + 1) / len(Zs), color="0.6", label="Monte Carlo")
axes[1].plot(grid, sb.cdf(grid), label="Temme")
axes[1].set_xlim(-2, 1.2)
axes[1].set_title("Cumulative distribution function")
axes[1].set_xlabel("z")
axes[1].legend()
plt.tight_layout()
plt.show()
