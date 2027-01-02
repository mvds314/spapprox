#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bootstrap distribution of a correlation coefficient, without resampling.

A correlation is a smooth function of five means: of ``x``, ``y``, ``x^2``, ``y^2`` and ``x y``. The
joint cgf of their bootstrap versions is known, and ``SmoothFunctionSaddlePointApprox`` turns it into
the distribution of the correlation, by the tail formula of DiCiccio, Martin and Young (1994).

The data are the 15 law schools of Efron (1979): the average LSAT score and grade point average of
their students. The table reproduces the law school half of Table 1 of the paper: the first-order
formula (2), ``backend="signed_root"``, and the full formula (3), the default. The exact column
comes from listing all 77,558,760 resamples. Formula (3) is within 3% of it at every point, and its
90% percentile interval is within 0.001.

``example_von_mises_cumulants.py`` treats the same data with a cruder method, from four cumulants.

Reference: DiCiccio, Martin and Young (1994), Analytical approximations to bootstrap distribution
functions using saddlepoint methods, Statistica Sinica 4(1), 281-295.
"""

import matplotlib.pyplot as plt
import numpy as np

import spapprox as spa

plt.close("all")

lsat = [576, 635, 558, 578, 666, 580, 555, 661, 651, 605, 653, 575, 545, 572, 594]
gpa = [3.39, 3.30, 2.81, 3.03, 3.44, 3.07, 3.00, 3.43, 3.36, 3.13, 3.12, 2.74, 2.76, 2.88, 2.96]
x, y = np.array(lsat, dtype=float), np.array(gpa)
n = len(x)


def correlation(m):
    return (m[4] - m[0] * m[1]) / np.sqrt((m[2] - m[0] ** 2) * (m[3] - m[1] ** 2))


z = np.column_stack([x, y, x**2, y**2, x * y])
cgf = spa.multivariate_sample_mean(spa.multivariate_empirical(z), n)
approx = spa.SmoothFunctionSaddlePointApprox(cgf, correlation, support=(-1, 1))

# The exact bootstrap cdf, in %
w = np.array([0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99])
exact = np.array(
    [0.1980, 0.3762, 0.6982, 1.2659, 2.2472, 3.9033, 6.6291]
    + [10.9453, 26.6872, 53.0632, 68.0403, 82.6370, 95.4848, 99.8992]
)
first, full = 100 * approx.cdf(w, backend="signed_root"), 100 * approx.cdf(w)
print(f"Correlation {approx.center:.4f}. Bootstrap cdf in %:")
print(f"{'w':>5} {'(2)':>8} {'(3)':>8} {'exact':>8}")
for row in zip(w, first, full, exact):
    print("{:5.2f} {:8.3f} {:8.3f} {:8.3f}".format(*row))
print("90% percentile interval:", np.round(approx.ppf([0.05, 0.95]), 3), "exact: [0.523 0.948]")

rng = np.random.default_rng(1)
resamples = rng.multinomial(n, np.full(n, 1 / n), size=20_000) / n
simulated = correlation((resamples @ z).T)

grid = np.linspace(0.2, 0.995, 60)
fig, axs = plt.subplots(1, 2, figsize=(11, 4), facecolor="w")
ax = axs[0]
ax.hist(simulated, bins=np.linspace(0.2, 1, 80), density=True, alpha=0.3, label="20,000 resamples")
ax.plot(grid, approx.pdf(grid) / 1.10, label="saddle point")  # pdf integrates to 1.10
ax.set_xlabel("correlation")
ax.set_title("Bootstrap density")
ax.legend()
ax = axs[1]
ax.semilogy(grid, approx.cdf(grid), label="full formula (3)")
ax.semilogy(grid, approx.cdf(grid, backend="signed_root"), "--", label="first order (2)")
ax.semilogy(w, exact / 100, "k.", label="exact")
ax.set_xlabel("correlation")
ax.set_title("Bootstrap cdf")
ax.legend()
plt.tight_layout()
plt.show()
