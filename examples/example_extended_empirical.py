#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Density estimation from a sample with the extended empirical saddle point approximation of
Fasiolo, Wood, Hartig and Bravington (2018), ``ExtendedEmpiricalSaddlePointApprox``.

1. A skewed sample: the empirical saddle point density has no value outside the data, the
   extended one blends into a normal there. Cross-validation picks the tuning parameter.
2. A sample with two humps, where a kernel density estimate does better.
3. Two dependent skewed variables, compared with a normal and a kernel estimate on new data.
4. What it cannot do: tail probabilities of a heavy-tailed variable beyond the data.

The score is the Kullback-Leibler divergence from the true density, estimated on new data; 0 is
perfect.
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as sps

import spapprox as spa

plt.close("all")
rng = np.random.default_rng(0)


def divergences(x, new, log_true, approx):
    """Divergence from the true density of three estimates, on the observations ``new``."""
    normal = sps.multivariate_normal(np.mean(x, axis=0), np.cov(x.T))
    estimates = {
        "extended": approx.logpdf(new),
        "kernel": np.log(sps.gaussian_kde(x.T)(new.T)),
        "normal": normal.logpdf(new),
    }
    return {name: np.mean(log_true - logf) for name, logf in estimates.items()}


def report(title, approx, scores):
    print(f"{title}: gamma = {approx.gamma:.2g}")
    print("   divergence " + ", ".join(f"{k} {v:.3f}" for k, v in scores.items()))


# 1. Exponential sample
x, new = rng.exponential(size=1000), rng.exponential(size=5000)
with spa.Timer("Cross-validation", decimals=1):
    approx = spa.ExtendedEmpiricalSaddlePointApprox(x)
report("Exponential", approx, divergences(x, new, sps.expon.logpdf(new), approx))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
v = np.linspace(-1, 10, 500)
axes[0].plot(v, sps.expon.pdf(v), "k", label="true")
axes[0].plot(v, approx.pdf(v), label="extended empirical")
axes[0].plot(v, sps.norm.pdf(v, x.mean(), x.std()), ":", label="normal")
axes[0].axvline(x.max(), color="grey", lw=0.5, label="largest observation")
axes[0].set_title("Exponential")
axes[0].legend()

# 2. Two humps
hump = [sps.norm(-2), sps.norm(2)]
x = np.where(rng.random(1000) < 0.5, -2, 2) + rng.standard_normal(1000)
new = np.where(rng.random(5000) < 0.5, -2, 2) + rng.standard_normal(5000)
approx = spa.ExtendedEmpiricalSaddlePointApprox(x)
log_true = np.log((hump[0].pdf(new) + hump[1].pdf(new)) / 2)
report("Two humps", approx, divergences(x, new, log_true, approx))
v = np.linspace(-6, 6, 500)
axes[1].plot(v, (hump[0].pdf(v) + hump[1].pdf(v)) / 2, "k", label="true")
axes[1].plot(v, approx.pdf(v), label="extended empirical")
axes[1].plot(v, sps.gaussian_kde(x)(v), "--", label="kernel")
axes[1].set_title("Two humps")
axes[1].legend()


# 3. Two dimensions: Y = 0.6 X + E, with X gamma and E exponential
def simulate(n):
    a = rng.gamma(2, size=n)
    return np.c_[a, 0.6 * a + rng.exponential(size=n)]


x, new = simulate(1000), simulate(5000)
with spa.Timer("Cross-validation, two dimensions", decimals=1):
    approx = spa.ExtendedEmpiricalSaddlePointApprox(x)
log_true = sps.gamma.logpdf(new[:, 0], 2) + sps.expon.logpdf(new[:, 1] - 0.6 * new[:, 0])
report("Two dimensions", approx, divergences(x, new, log_true, approx))
u, w = np.linspace(-1, 8, 80), np.linspace(-1, 9, 80)
grid = np.stack(np.meshgrid(u, w), axis=-1)
f = approx.pdf(grid.reshape(-1, 2)).reshape(80, 80)
axes[2].contour(u, w, f, levels=8)
axes[2].plot(*x[:300].T, "k.", ms=2)
axes[2].set_title("Two dimensions")
fig.tight_layout()

# 4. The tails are normal in the end, whatever the sample says
x = rng.standard_t(3, size=1000)
approx = spa.ExtendedEmpiricalSaddlePointApprox(x)
print(f"Student t(3), n = 1000: gamma = {approx.gamma:.2g}")
print(f"{'P(X > x)':>10} {'extended':>10} {'sample':>10}")
for p in [0.05, 0.01, 0.001, 0.0001]:
    c = sps.t.isf(p, 3)
    print(f"{p:10.4f} {approx.cdf(c, tail='upper'):10.2g} {np.mean(x > c):10.2g}")

plt.show()
