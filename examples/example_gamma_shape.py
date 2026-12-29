#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests and confidence intervals for the shape of a gamma distribution with unknown scale, with
``GammaShapeInference``.

Left, the p-value of one small sample as a function of the shape under the null hypothesis; the
95% confidence interval is where it exceeds 0.05. Right, the coverage of that interval and of the
usual large-sample interval, the maximum likelihood estimate plus or minus 1.96 standard errors,
by simulation.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import digamma, polygamma

import spapprox as spa

plt.close("all")

x = [0.8, 1.9, 0.4, 3.1, 1.2, 0.9, 2.2, 1.5]
shape = spa.GammaShapeInference(x)
lo, hi = shape.interval(0.95)
print(f"Maximum likelihood {shape.mle:.3f}, median unbiased {shape.median_unbiased():.3f}")
print(f"95% confidence interval ({lo:.3f}, {hi:.3f})")
print(f"P-value for exponential data (shape 1): {shape.pvalue(1):.4f}")

a0 = np.geomspace(0.3, 12, 60)
pvalues = [shape.pvalue(a) for a in a0]

# Coverage: the interval holds the true shape a if R lies between two quantiles
a, num = 2.0, 100_000
sizes = [3, 5, 8, 12, 20, 40]
rng = np.random.default_rng(1)
coverage = []
# The maximum likelihood estimate solves log(a) - psi(a) = r: interpolate in a table
table = np.geomspace(1e-3, 1e6, 20_000)
table_r = np.log(table) - digamma(table)
for n in sizes:
    sample = rng.gamma(a, size=(num, n))
    r = np.log(sample.mean(axis=1)) - np.log(sample).mean(axis=1)
    approx = spa.UnivariateSaddlePointApprox(spa.gamma_log_ratio(a, n))
    r_lo, r_hi = approx.ppf([0.025, 0.975], order=2)
    mle = np.interp(-r, -table_r, table)
    se = np.sqrt(mle / (n * (mle * polygamma(1, mle) - 1)))
    coverage.append([np.mean((r >= r_lo) & (r <= r_hi)), np.mean(np.abs(mle - a) <= 1.96 * se)])
    print("n = %2d: coverage %.4f, large-sample interval %.4f" % (n, *coverage[-1]))
coverage = np.array(coverage)

fig, axs = plt.subplots(1, 2, facecolor="w", figsize=(10, 4))
axs[0].semilogx(a0, pvalues)
axs[0].axhline(0.05, color="k", lw=0.8, ls=":")
axs[0].axvspan(lo, hi, alpha=0.15, label="95% confidence interval")
axs[0].set(title="One sample of 8", xlabel="shape under the null hypothesis", ylabel="p-value")
axs[1].plot(sizes, coverage[:, 0], "o-", label="GammaShapeInference")
axs[1].plot(sizes, coverage[:, 1], "s--", label="large-sample interval")
axs[1].axhline(0.95, color="k", lw=0.8, ls=":")
axs[1].set(title="Coverage, shape 2", xlabel="sample size", ylabel="coverage")
for ax in axs:
    ax.legend()
plt.show()
