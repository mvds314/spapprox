#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VaR, expected shortfall and risk contributions of a credit portfolio in a two-factor Gaussian
copula model.

Kwok and Zheng (2018), Section 5.1.2: obligor ``i`` defaults when its credit variable
``Y_i = gamma_i Z_i + w_i . X`` crosses the threshold ``-Phi^{-1}(p_i)``, with systematic
factors ``X ~ N(0, Omega)``. Given ``X = x`` the defaults are independent with probabilities
``p_i(x) = Phi((Phi^{-1}(p_i) + w_i . x) / gamma_i)`` (5.35), so the loss is a mixture of
``bernoulli_portfolio`` cgfs over quadrature nodes of the factors (5.37), which
``MixtureSaddlePointApprox.from_gaussian_copula`` builds.

The portfolio: 100 obligors with exposures 1, ..., 10 and default probabilities 0.5% to 3%, in
two sectors whose factors have correlation 0.5; every third obligor also loads on the other
sector. The loss is integer valued, so the VaR is the lattice quantile (``delta=1``) and the
expected shortfall the coherent one of Acerbi and Tasche (2002), Kwok and Zheng (5.23). Its
contributions ``es_contributions(q=..., delta=1)`` split the atom at the VaR and add up to it,
which is how Huang et al. (2007) compute the expected shortfall itself.
``expected_shortfall(q, backend="Gordy", delta=1)`` gets it directly instead, from a tail
probability of the size-biased loss (Gordy, 2004).

The exact values use the same quadrature nodes: given the factors the loss distribution
follows by adding one obligor at a time. So the comparison isolates the saddle point error from
the quadrature error. The saddle point VaR equals the exact one at 95%, 99% and 99.9%, the
expected shortfall agrees to three decimals, and the contributions to it are within 0.03%.
The exact recursion, one obligor left out at a time on every node, takes most of the run time.

References: Kwok and Zheng (2018), Saddlepoint Approximation Methods in Financial Engineering,
Sections 5.1.2 and 5.2; Huang, Oosterlee and van der Weide (2007), Higher-order saddlepoint
approximations in the Vasicek portfolio credit loss model; Acerbi and Tasche (2002), On the
coherence of expected shortfall.
"""

import matplotlib.pyplot as plt
import numpy as np

import spapprox as spa

plt.close("all")

n = 100
i = np.arange(n)
exposures = (i % 10 + 1).astype(float)
pd = 0.005 + 0.025 * (i % 6) / 5
W = np.zeros((n, 2))
W[: n // 2, 0], W[n // 2 :, 1] = 0.5, 0.4
W[::3, 1 - (i[::3] >= n // 2).astype(int)] = 0.3  # every third obligor: the other sector too
omega = np.array([[1.0, 0.5], [0.5, 1.0]])

approx = spa.MixtureSaddlePointApprox.from_gaussian_copula(
    exposures, pd, W, factor_corr=omega, nodes=16
)
print(f"{len(approx.components)} quadrature nodes, mean loss {approx.mean:.3f}")

# Exact loss distribution and contribution numerators E[v_i D_i 1{L = x}] on the same nodes
size = int(exposures.sum()) + 1


def add_obligors(v, p):
    f = np.zeros(size)
    f[0] = 1
    for e, pi in zip(v.astype(int), p):
        f[e:], f[:e] = (1 - pi) * f[e:] + pi * f[:-e], (1 - pi) * f[:e]
    return f


pmf, num = np.zeros(size), np.zeros((size, n))
for w, pk in zip(approx.weights, approx.conditional_pd):
    pmf += w * add_obligors(exposures, pk)
    for j in range(n):
        e = int(exposures[j])
        rest = add_obligors(np.delete(exposures, j), np.delete(pk, j))
        num[e:, j] += w * exposures[j] * pk[j] * rest[:-e]
cdf, loss = np.cumsum(pmf), np.arange(size)

print(
    f"\n{'q':>6} {'VaR':>5} {'exact':>6} | {'ES':>8} {'Gordy':>8} {'exact':>8} |"
    " max error contributions"
)
for q in (0.95, 0.99, 0.999):
    var = float(approx.ppf(q, delta=1, order=2))
    contrib = approx.es_contributions(q=q, order=2, delta=1)
    v = int(np.searchsorted(cdf, q))
    below = cdf[v - 1]
    es_exact = ((loss * pmf)[v:].sum() - v * (q - below)) / (1 - q)
    c_exact = (num[v:].sum(axis=0) - num[v] / pmf[v] * (q - below)) / (1 - q)
    err = np.max(np.abs(contrib / c_exact - 1))
    es_gordy = float(approx.expected_shortfall(q, backend="Gordy", delta=1, order=2))
    print(
        f"{q:6.3f} {var:5.0f} {v:6d} | {contrib.sum():8.3f} {es_gordy:8.3f} {es_exact:8.3f} |"
        f" {100 * err:.2f}%"
    )

# Contributions at the 99% level per sector, summed over the obligors
q = 0.99
contrib = approx.es_contributions(q=q, order=2, delta=1)
sector = np.where(i < n // 2, "sector 1", "sector 2")
print(f"\nContributions to the {q:.0%} expected shortfall")
for s in ("sector 1", "sector 2"):
    print(f"{s}: {contrib[sector == s].sum():8.3f}")

fig, ax = plt.subplots(facecolor="w")
x = np.arange(0, 120, 2.0)
ax.semilogy(loss, 1 - cdf, label="Exact on the quadrature nodes")
ax.semilogy(x, 1 - approx.cdf(x, delta=1, order=2), "--", label="Saddle point, lattice")
ax.set_xlim(0, 120)
ax.set_ylim(1e-5, 1)
ax.set_xlabel("Loss x")
ax.set_ylabel("P(L > x)")
ax.set_title("Two-factor Gaussian copula portfolio")
ax.legend()
plt.show()
