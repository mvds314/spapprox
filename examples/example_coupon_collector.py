#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Coupon collector's problem: how many draws does it take to collect all ``n`` coupons?

Every draw gives one of ``n`` coupons, each equally likely. With ``k`` coupons still missing, a
draw gives a new one with probability ``k / n``, so the wait for it is geometric. The number of
draws is the sum of these independent waits, and its cgf is the sum of their cgfs:
``1 + sum(spa.geometric(k / n) for k in range(1, n))``. The 1 is the first draw, which always
gives a new coupon.

The exact distribution follows from the Markov chain of the number of distinct coupons. The
classical approximation is the limit of Erdos and Renyi: ``(T - n log n) / n`` converges to a
Gumbel distribution, so ``P(T <= x)`` is about ``exp(-n exp(-x / n))``. The number of draws is an
integer, so the saddle point cdf uses the continuity correction, ``delta=1``.

The tables compare the cdf, the upper tail and the quantiles.

References: Kuonen (2001), Computer-intensive statistical methods: saddlepoint approximations
with applications in bootstrap and robust inference, chapter 4; Erdos and Renyi (1961), On a
classical problem of probability theory.
"""

import matplotlib.pyplot as plt
import numpy as np

import spapprox as spa

plt.close("all")

n = 50
cgf = 1 + sum(spa.geometric(k / n) for k in range(1, n))
approx = spa.UnivariateSaddlePointApprox(cgf)
print(f"{n} coupons: mean {cgf.dK0:.2f} draws, standard deviation {np.sqrt(cgf.d2K0):.2f}")

# Exact: state[j] is the probability of j distinct coupons after x draws. The upper tail is
# summed over the incomplete states, which keeps its relative accuracy.
xmax = 1000
p_new = 1 - np.arange(n + 1) / n
state = np.eye(n + 1)[0]
exact_cdf, exact_sf = np.zeros(xmax + 1), np.ones(xmax + 1)
for i in range(1, xmax + 1):
    moved = state * p_new
    state = state - moved
    state[1:] += moved[:-1]
    exact_cdf[i], exact_sf[i] = state[-1], state[:-1].sum()
exact_pmf = np.diff(exact_cdf, prepend=0)


def gumbel_cdf(x):
    return np.exp(-n * np.exp(-x / n))


def gumbel_sf(x):
    return -np.expm1(-n * np.exp(-x / n))


x = np.array([100, 125, 150, 200, 250, 300, 400, 600, 800])
columns = {
    "P(T <= x)": (
        exact_cdf[x],
        approx.cdf(x=x, delta=1),
        approx.cdf(x=x, delta=1, order=2),
        gumbel_cdf(x),
    ),
    "P(T > x)": (
        exact_sf[x],
        approx.cdf(x=x, delta=1, tail="upper"),
        approx.cdf(x=x, delta=1, order=2, tail="upper"),
        gumbel_sf(x),
    ),
}
for name, values in columns.items():
    print(f"\n{name}\n{'x':>5} {'exact':>11} {'order 1':>11} {'order 2':>11} {'Gumbel':>11}")
    for row in zip(x, *values):
        print(f"{row[0]:5d} " + " ".join(f"{v:11.4e}" for v in row[1:]))

print("\nDraws needed to complete the collection with probability q")
print(f"{'q':>6} {'exact':>6} {'saddle':>6} {'Gumbel':>7}")
qs = np.array([0.05, 0.5, 0.9, 0.95, 0.99, 0.999])
for q, saddle in zip(qs, approx.ppf(qs, delta=1, order=2)):
    exact = np.argmax(exact_cdf >= q)
    print(f"{q:6.3f} {exact:6d} {saddle:6.0f} {-n * np.log(-np.log(q) / n):7.1f}")

x = np.arange(90, 501, 5)
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
ax = axs[0]
ax.plot(x, exact_pmf[x], "k", label="Exact")
ax.plot(x, approx.pdf(x=x, normalize_pdf=False), "--", label="Saddle point")
ax.plot(x, gumbel_cdf(x) * np.exp(-x / n), ":", label="Gumbel limit")
ax.set_xlabel("Number of draws")
ax.set_title(f"Probability of finishing at draw x, {n} coupons")
ax.legend()

ax = axs[1]
saddle_sf = approx.cdf(x=x, delta=1, order=2, tail="upper")
ax.axhline(1, color="k", label="Exact")
ax.plot(x, saddle_sf / exact_sf[x], "--", label="Saddle point, order 2")
ax.plot(x, gumbel_sf(x) / exact_sf[x], ":", label="Gumbel limit")
ax.set_xlabel("Number of draws")
ax.set_title("P(T > x) relative to the exact value")
ax.legend()
plt.tight_layout()
plt.show()
