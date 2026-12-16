#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aggregate losses: a compound Poisson sum with gamma claim sizes.

An insurance portfolio (or an operational-risk cell) has ``N`` claims in a year, Poisson with
mean ``mu``, and claim sizes ``Y`` that are gamma distributed. The aggregate loss
``S = Y_1 + ... + Y_N`` has the cgf ``K_S(t) = mu (exp(K_Y(t)) - 1)``, ``spa.compound_poisson``.

With few expected claims, ``S`` has an atom ``P(S = 0) = exp(-mu)``. The saddle point
approximation of ``K_S`` smears it out and is far off near zero.
``MixtureSaddlePointApprox.from_compound`` splits the atom off: it approximates ``S | N > 0``
instead and adds ``P(N = 0)`` back as a step. The Poisson-gamma (Tweedie) distribution is
also known exactly, as a Poisson mixture of gamma distributions, which gives the references.

The table compares the Value-at-Risk and the expected shortfall: with the second-order
approximation (``order=2``) the ES is within about 0.2%.

References: Gatto (2020), The stability of the probability of ruin, eq. (7), for the split at
``N = 0``; Acerbi and Tasche (2002) for the expected shortfall with atoms.
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize as spo
import scipy.stats as sps

import spapprox as spa

plt.close("all")

mu, a, scale = 1.0, 2.0, 3.0  # one claim a year on average, claims with mean 6
severity = spa.gamma(a=a, scale=scale)
n = np.arange(1, 400)
pn = sps.poisson.pmf(n, mu)


def exact_cdf(x):
    g = sps.gamma.cdf(np.asarray(x, dtype=float)[..., None], n * a, scale=scale)
    return np.exp(-mu) + np.sum(pn * g, axis=-1)


def exact_pdf(x):
    g = sps.gamma.pdf(np.asarray(x, dtype=float)[..., None], n * a, scale=scale)
    return np.sum(pn * g, axis=-1)


def exact_es(q):
    var = spo.brentq(lambda x: exact_cdf(x) - q, 1e-12, 1e4)
    upper = np.sum(pn * n * a * scale * sps.gamma.sf(var, n * a + 1, scale=scale))
    return var, upper / (1 - q)


plain = spa.UnivariateSaddlePointApprox(spa.compound_poisson(mu, severity))
split = spa.MixtureSaddlePointApprox.from_compound(spa.poisson(mu), severity)
print(f"P(S = 0) = {split.atoms[0.0]:.4f}, mean {split.mean:.2f}, variance {split.variance:.2f}")

print(f"\n{'q':>6} {'VaR':>8} {'plain':>8} {'split':>8} {'ES':>8} {'plain':>8} {'split':>8}")
for q in [0.9, 0.95, 0.99, 0.995, 0.999]:
    var, es = exact_es(q)
    print(
        f"{q:6.3f} {var:8.3f} {plain.ppf(q):8.3f} {split.ppf(q, order=2):8.3f} "
        f"{es:8.3f} {plain.expected_shortfall(q):8.3f} "
        f"{split.expected_shortfall(q, order=2):8.3f}"
    )

x = np.linspace(0.05, 45, 150)
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
ax = axs[0]
ax.plot(x, exact_cdf(x), "k", label="Exact")
ax.plot(x, plain.cdf(x=x), "--", label=r"Saddle point of $K_S$")
ax.plot(x, split.cdf(x), ":", label=r"Atom + saddle point of $S\mid N>0$")
ax.set_xlabel("x")
ax.set_title(r"cdf of the aggregate loss $S$")
ax.legend()

ax = axs[1]
ax.plot(x, exact_pdf(x), "k", label="Exact")
ax.plot(x, plain.pdf(x=x, normalize_pdf=False), "--", label=r"Saddle point of $K_S$")
ax.plot(x, split.pdf(x, normalize_pdf=False), ":", label=r"$S\mid N>0$, times $1-p_0$")
ax.set_xlabel("x")
ax.set_title("Density of the continuous part")
ax.legend()
plt.tight_layout()
plt.show()
