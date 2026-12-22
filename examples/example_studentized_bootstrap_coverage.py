#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Coverage of studentized bootstrap confidence intervals: a reduced version of Kuonen's (2001)
simulation study, Table 7.4 and Figure 7.4.

For samples of size n = 20 from four distributions, the script compares the actual coverage of
nominal 90% and 95% two-sided intervals for

- the mean: the saddle point bootstrap-t (``StudentizedMeanSaddlePointApprox``), the Monte
  Carlo bootstrap-t, and the Student t and normal intervals,
- Huber's proposal 2: the saddle point bootstrap-t (``StudentizedHuberSaddlePointApprox``,
  which fixes the number of observations within k scale units at its observed value), the
  Monte Carlo bootstrap-t of the same fixed-count statistic and of the full statistic, and the
  normal interval.

As in Kuonen (Section 7.2.3), the coverage follows from p-values: the interval covers the true
value theta_0 if and only if F(z_0) lies between alpha and 1 - alpha, with F the bootstrap cdf
of Z* and z_0 = (estimate - theta_0) / se. So each sample needs one cdf value, here by Temme's
approximation, about 0.05 s. The ``"integrate"`` backend, the default for the Huber class, is
more robust but takes 1-2 s per sample. For the mean Temme is accurate; for proposal 2 its
p-values differ from ``"integrate"`` by about 0.01, which lowers the coverage by 1-2 points, see
below. For the skewed
distributions theta_0 of proposal 2 is the value of its functional, found by numerical
integration; for the mean it is the expectation.

With 1000 samples per distribution (``python example_studentized_bootstrap_coverage.py 1000``,
about 17 minutes) the coverages in % at nominal 90 / 95 were, with simulation standard errors
of about 0.9 / 0.7:

    ============================  ===========  ===========  ===========  ===========
    method                        normal       t3           mixture      chi2_5
    ============================  ===========  ===========  ===========  ===========
    mean, saddle point            89.4 / 95.2  87.1 / 92.5  95.2 / 97.8  90.5 / 94.9
    mean, Monte Carlo             89.7 / 95.2  87.3 / 92.5  94.8 / 97.6  90.3 / 95.1
    mean, Student t               89.8 / 95.2  90.3 / 95.7  87.6 / 92.2  89.9 / 93.6
    mean, normal                  88.1 / 93.3  88.4 / 94.2  86.5 / 91.1  88.4 / 92.4
    proposal 2, saddle point      88.4 / 94.3  88.3 / 93.1  71.1 / 75.4  89.9 / 94.9
    proposal 2, MC, count fixed   90.3 / 95.4  90.3 / 94.2  71.5 / 75.3  90.1 / 95.4
    proposal 2, MC, full          90.5 / 95.8  91.7 / 95.1  73.1 / 79.8  91.0 / 95.5
    proposal 2, normal            85.7 / 91.0  88.1 / 93.3  66.2 / 74.5  83.8 / 89.6
    ============================  ===========  ===========  ===========  ===========

- The saddle point bootstrap-t of the mean matches the Monte Carlo bootstrap-t within 0.5
  everywhere: it replaces the resampling, with its strengths (the skewed chi2_5) and weaknesses
  (t3 undercovers, the mixture overcovers).
- For proposal 2 the saddle point covers 1-2 points less than the Monte Carlo bootstrap of the
  statistic it approximates, for normal and t3 data. That is Temme's error at the kinks of
  Huber's psi, not a cancelling noise: recomputing the p-values near the 90% limits with the
  ``"integrate"`` backend raised the coverage from 88.2 to 90.0 (normal) and from 88.4 to 89.4
  (t3), against 90.8 and 90.0 by Monte Carlo (500 samples each).
- Fixing the count within k scale units costs little: the full statistic covers 0.2-1.4 points
  more, the most for t3.
- The mixture 0.8 N(0, 1) + 0.2 N(10, 1) defeats all proposal 2 intervals at n = 20. The
  sampling distribution of the estimate is far from its limit 0.586 there (mean 1.05, 95%
  quantile 3.6, in 20000 samples): with several observations near 10, the scale estimate
  grows and the location follows. Kuonen reports about 90% for this case; his treatment of it
  as symmetric suggests a different theta_0, which we could not reconstruct.

The default ``n_samples = 200`` runs in about 3.5 minutes, with standard errors of about 2 / 1.5.
"""

import sys
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import scipy.integrate as spi
import scipy.optimize as spo
import scipy.stats as sps

import spapprox as spa

# Temme's approximation for proposal 2 warns where the exponent has several minima; that is
# part of its error, which the docstring discusses
warnings.filterwarnings("ignore", message="The exponent has several minima")

n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 200
n = 20
R = 999  # Monte Carlo bootstrap resamples per sample
levels = [0.90, 0.95]
k = 1.345
rng = np.random.default_rng(2001)

distributions = {
    "normal": (sps.norm(), lambda size: rng.normal(size=size)),
    "t3": (sps.t(3), lambda size: rng.standard_t(3, size)),
    "mixture": (
        None,
        lambda size: np.where(rng.random(size) < 0.8, rng.normal(size=size), rng.normal(10, 1, size)),
    ),
    "chi2_5": (sps.chi2(5), lambda size: rng.chisquare(5, size)),
}


mixture = {
    "pdf": lambda x: 0.8 * sps.norm.pdf(x) + 0.2 * sps.norm.pdf(x, 10),
    "cdf": lambda x: 0.8 * sps.norm.cdf(x) + 0.2 * sps.norm.cdf(x, 10),
}


def proposal2_functional(pdf, cdf, gamma):
    """theta_0 of Huber's proposal 2 at a distribution with density pdf and cdf cdf: the root of
    E psi_k((X - theta) / sigma) = 0 and E psi_k^2((X - theta) / sigma) = gamma. Outside
    theta +- k sigma, psi_k is constant, so only the middle needs a numerical integral."""

    def equations(p):
        theta, sigma = p[0], np.exp(p[1])
        a, b = theta - k * sigma, theta + k * sigma
        lower, upper = cdf(a), 1 - cdf(b)

        def middle(power):
            return spi.quad(lambda x: ((x - theta) / sigma) ** power * pdf(x), a, b)[0]

        return [middle(1) - k * lower + k * upper, middle(2) + k**2 * (lower + upper) - gamma]

    return spo.root(equations, [0.0, 0.0]).x[0]


def proposal2(X, gamma, iters=300):
    """Huber's proposal 2 for each row of X, from the median and the MAD."""
    th = np.median(X, axis=1)
    sg = np.median(np.abs(X - th[:, None]), axis=1) / sps.norm.ppf(0.75)
    sg = np.where(sg > 0, sg, X.std(axis=1) + 1e-12)
    for _ in range(iters):
        e = (X - th[:, None]) / sg[:, None]
        sg = sg * np.sqrt((np.clip(e, -k, k) ** 2).mean(axis=1) / gamma)
        e = (X - th[:, None]) / sg[:, None]
        count = (np.abs(e) < k).sum(axis=1)
        th = th + sg * np.clip(e, -k, k).sum(axis=1) / np.maximum(count, 1)
    return th, sg


def pvalues(x, theta_mean, theta_p2):
    """The p-values F(z_0) of each method for one sample."""
    out = {}
    m = spa.StudentizedMeanSaddlePointApprox(x)
    z0 = (m.xbar - theta_mean) / m.s
    out["mean, saddle point"] = m.cdf(z0)
    X = x[rng.integers(0, n, (R, n))]
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = (X.mean(axis=1) - m.xbar) / X.std(axis=1)
    out["mean, Monte Carlo"] = np.mean(Z <= z0)
    t = (m.xbar - theta_mean) / (m.s / np.sqrt(n - 1))
    out["mean, Student t"] = sps.t.cdf(t, n - 1)
    out["mean, normal"] = sps.norm.cdf(t)

    h = spa.StudentizedHuberSaddlePointApprox(x, k=k, count="fixed")
    z0 = (h.theta - theta_p2) / h.se
    out["proposal 2, saddle point"] = h.cdf(z0, backend="temme")
    th, sg = proposal2(X, h.gamma)
    with np.errstate(divide="ignore", invalid="ignore"):
        count = (np.abs((X - th[:, None]) / sg[:, None]) < k).sum(axis=1)
        Z_fixed = (th - h.theta) / sg * h.c * np.sqrt(n / h.gamma)
        Z_full = (th - h.theta) / sg * count / np.sqrt(n * h.gamma)
    out["proposal 2, MC, count fixed"] = np.mean(Z_fixed <= z0)
    out["proposal 2, MC, full"] = np.mean(Z_full <= z0)
    out["proposal 2, normal"] = sps.norm.cdf(z0)
    return out


gamma = spa.StudentizedHuberSaddlePointApprox(np.arange(5.0)).gamma
results = {}
for name, (dist, draw) in distributions.items():
    if name == "mixture":
        theta_mean = 2.0
        theta_p2 = proposal2_functional(mixture["pdf"], mixture["cdf"], gamma)
    else:
        theta_mean = dist.mean()
        theta_p2 = proposal2_functional(dist.pdf, dist.cdf, gamma)
    print(f"{name}: mean {theta_mean:.5f}, proposal 2 {theta_p2:.5f}")
    start = time.time()
    p, failed = {}, 0
    for _ in range(n_samples):
        try:
            out = pvalues(draw(n), theta_mean, theta_p2)
        except ValueError:
            # e.g. fewer than two observations within k scale units
            failed += 1
            continue
        for method, value in out.items():
            p.setdefault(method, []).append(value)
    results[name] = {method: np.array(v) for method, v in p.items()}
    print(f"  {n_samples} samples in {time.time() - start:.0f} s, {failed} failed")

print(f"\nActual coverage (%) of nominal {' / '.join(f'{lv:.0%}' for lv in levels)} intervals")
methods = list(next(iter(results.values())))
print(f"{'':30}" + "".join(f"{name:>16}" for name in results))
for method in methods:
    row = f"{method:30}"
    for name in results:
        pv = results[name][method]
        cov = [np.nanmean((pv >= (1 - lv) / 2) & (pv <= (1 + lv) / 2)) for lv in levels]
        row += f"{' / '.join(f'{100 * c:4.1f}' for c in cov):>16}"
    print(row)
se = [100 * np.sqrt(lv * (1 - lv) / n_samples) for lv in levels]
print(f"simulation standard error: {' / '.join(f'{s:.1f}' for s in se)}")

# Actual against nominal coverage over all levels, as Kuonen's Figure 7.4
fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 4), sharey=True)
nominal = np.linspace(0.5, 0.99, 50)
shown = ["mean, saddle point", "mean, Student t", "proposal 2, saddle point", "proposal 2, MC, full"]
for ax, (name, p) in zip(axes, results.items()):
    for method in shown:
        actual = [np.nanmean((p[method] >= (1 - lv) / 2) & (p[method] <= (1 + lv) / 2)) for lv in nominal]
        ax.plot(nominal, actual, label=method)
    ax.plot(nominal, nominal, "k:", lw=1)
    ax.set_title(f"{name}, n = {n}")
    ax.set_xlabel("nominal coverage")
axes[0].set_ylabel("actual coverage")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
