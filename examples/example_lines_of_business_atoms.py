#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Two lines of business with few claims: splitting off the years without claims.

The model is that of ``example_lines_of_business.py``: bivariate Poisson claim counts, with
events that hit both lines, and gamma claim sizes. But here only one or two claims are expected
per line, so a line often has no claims at all and loses exactly zero. The joint distribution
then has four parts:

- no claims in either line, a lump of probability (an atom) at the origin,
- claims in line 1 only: ``S_1`` is continuous and ``S_2 = 0``,
- claims in line 2 only,
- claims in both lines, with a joint density.

The saddle point approximation of the joint cgf assumes a density and smears the lumps out.
``spa.MultivariateMixtureSaddlePointApprox.from_compound`` approximates each part on its own,
from the cgf of the counts given that part, and mixes them.

Given the counts the losses are independent gamma variables, so the exact values are sums over
the counts.

References: Butler (2007), Saddlepoint Approximations with Applications; Kolassa and Li (2010),
Multivariate saddlepoint approximations in tail probability and conditional inference.
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as sps

import spapprox as spa

plt.close("all")

mu = np.array([0.5, 1.0, 0.7])  # common events, line 1 only, line 2 only
a, scale = np.array([2.0, 5.0]), 0.5  # gamma claim sizes with means 1 and 2.5

count = spa.bivariate_poisson(mu)
severities = [spa.gamma(a=ai, scale=scale) for ai in a]
plain = spa.BivariateSaddlePointApprox(spa.compound(count, severities))
split = spa.MultivariateMixtureSaddlePointApprox.from_compound(count, severities)

print("The parts of the distribution")
print(f"  no claims         {split.atoms[(0.0, 0.0)]:.4f}")
for p, fixed in zip(split.weights, split.fixed):
    lines = [f"line {j + 1}" for j in range(2) if j not in fixed]
    print(f"  {' and '.join(lines):<17} {p:.4f}")

# Exact values: sums over the counts
m = np.arange(40)
pmf = [sps.poisson.pmf(m, mi) for mi in mu]
n = m[:, None] + m[None, :]


def exact_joint_cdf(x1, x2):
    F = []
    for j, x in enumerate((x1, x2)):
        cdf = np.where(n > 0, sps.gamma.cdf(x, np.maximum(n, 1) * a[j], scale=scale), 1)
        F.append(cdf @ pmf[j + 1])
    return np.sum(pmf[0] * F[0] * F[1])


print("\nJoint cdf P(S_1 <= x_1, S_2 <= x_2)")
print(f"{'x_1':>5} {'x_2':>5} {'exact':>9} {'split':>9} {'plain':>9}")
for x in [(0, 0), (0, 3), (0.1, 0.1), (0.5, 0.5), (1, 2), (2, 4), (4, 8), (8, 16)]:
    smeared = plain.cdf(x=np.array(x, dtype=float)) if min(x) > 0 else np.nan
    print(f"{x[0]:5.1f} {x[1]:5.1f} {exact_joint_cdf(*x):9.5f} {split.cdf(x):9.5f} {smeared:9.5f}")

# The marginals and the total are univariate mixtures, with quantiles and expected shortfall
total = split.ldot([1, 1])
print(f"\n{'':>7} {'P(S = 0)':>9} {'VaR 99%':>9} {'ES 99%':>9}")
for name, approx in [("line 1", split[0]), ("line 2", split[1]), ("total", total)]:
    print(
        f"{name:>7} {approx.cdf(0.0):9.4f} {approx.ppf(0.99):9.3f} "
        f"{approx.expected_shortfall(0.99):9.3f}"
    )

# How much each line adds to the tail of the total: the VaR contributions E[S_j | L = VaR] and
# the ES contributions E[S_j | L >= VaR]. They add up to the VaR and the ES. Given the counts,
# line j has a share a_j n_j / (a_1 n_1 + a_2 n_2) of the total, so the exact values are sums
# over the counts too.
def exact_contributions(x):
    shares = np.stack(np.broadcast_arrays(a[0] * m[:, None], a[1] * m[None, :]), -1)
    var, es = np.zeros(2), np.zeros(2)
    f_sum, p_sum = 0.0, 0.0
    for c in m:  # common events
        k = shares + a * c  # the claims of a line: its own and the common ones
        S = k.sum(-1)
        w = pmf[0][c] * np.outer(pmf[1], pmf[2])
        w = np.where(S > 0, w, 0)
        S = np.maximum(S, 1e-300)
        f = w * sps.gamma.pdf(x, S, scale=scale)
        f_sum += f.sum()
        var += x * np.einsum("ij,ijk->k", f, k / S[..., None])
        p_sum += np.sum(w * sps.gamma.sf(x, S, scale=scale))
        es += scale * np.einsum("ij,ijk->k", w * sps.gamma.sf(x, S + 1, scale=scale), k)
    return var / f_sum, es / p_sum


print("\nContributions of the lines at the 99% VaR of the total")
v = float(total.ppf(0.99, order=2))
var_exact, es_exact = exact_contributions(v)
print(f"{'':>13} {'line 1':>8} {'line 2':>8} {'sum':>8}")
rows = [
    ("VaR exact", var_exact),
    ("VaR order 1", split.var_contributions(v)),
    ("VaR order 2", split.var_contributions(v, order=2)),
    ("ES exact", es_exact),
    ("ES order 1", split.es_contributions(v)),
    ("ES order 2", split.es_contributions(v, order=2)),
]
for name, c in rows:
    print(f"{name:>13} {c[0]:8.3f} {c[1]:8.3f} {c.sum():8.3f}")

# Line 1 given the loss of line 2, by Bayes' rule over the parts. Given that line 2 has no
# claims, the parts are the atom and "line 1 only": line 1 has no claims with probability
# exp(-1). Given a positive loss of line 2, they are "line 2 only" and "both lines".
P = np.zeros((m.size, m.size))  # P(N_1 = i, N_2 = j)
for c in m:
    P[c:, c:] += pmf[0][c] * np.outer(pmf[1][: m.size - c], pmf[2][: m.size - c])


def exact_conditional_cdf(x1, s2):
    w = P[:, 0] if s2 == 0 else P[:, 1:] @ sps.gamma.pdf(s2, m[1:] * a[1], scale=scale)
    F = np.where(m > 0, sps.gamma.cdf(x1, np.maximum(m, 1) * a[0], scale=scale), x1 >= 0)
    return (w @ F) / w.sum()


print("\nP(S_1 <= x | S_2 = s)")
print(f"{'s':>5} {'x':>5} {'exact':>9} {'approx':>9}")
for s2 in (0.0, 5.0):
    for x1 in (0.0, 1.0, 5.0):
        approx = split.conditional_cdf(x1, given={1: s2})
        print(f"{s2:5.1f} {x1:5.1f} {exact_conditional_cdf(x1, s2):9.5f} {approx:9.5f}")

# Who had claims, given the loss of line 2: the conditional weights of the parts. Line 1 has no
# claims in the parts where its loss is fixed at zero.
s2 = np.array([1.0, 5.0, 20.0, 50.0])
weights, atoms = split.conditional_weights(given={1: s2}, order=2, normalize_pdf=False)
no_claims = [k for k, f in enumerate(split.fixed) if f.get(0) == 0]
print("\nP(line 1 has no claims | S_2 = s), without the condition", round(P[0].sum(), 4))
print(f"{'s':>5} {'exact':>9} {'approx':>9}")
for v, w in zip(s2, weights[:, no_claims].sum(axis=1)):
    print(f"{v:5.1f} {exact_conditional_cdf(0.0, v):9.5f} {w:9.5f}")

# Along the diagonal: the plain approximation misses the jump at the origin
fig, ax = plt.subplots(figsize=(6, 4))
s = np.linspace(0.02, 4, 14)
diagonal = np.stack([s, 2 * s], axis=1)
ax.plot(s, [exact_joint_cdf(*x) for x in diagonal], "k", label="exact")
ax.plot(s, split.cdf(diagonal), "--", label="atoms split off")
ax.plot(s, plain.cdf(x=diagonal), ":", label="plain")
ax.plot(0, split.cdf([0, 0]), "ko", label="no claims")
ax.set_xlabel("$s$")
ax.set_ylabel("$P(S_1 \\leq s, S_2 \\leq 2s)$")
ax.set_ylim(0, 1)
ax.legend()
fig.tight_layout()
plt.show()
