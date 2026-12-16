#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ruin in finite time, with and without diffusion.

``psi(u, t)`` is the probability that an insurer with initial capital ``u`` is ruined before
time ``t``. ``RuinProbability.psi(u, t=t)`` approximates it as in Gatto and Baumgartner
(2016): treat the capital as a variable ``X``, so that the time of ruin ``T`` and ``X`` have a
joint cgf, and ``psi(u, t) / psi(u)`` is the conditional cdf of ``T`` given ``X = u``
(Skovgaard's approximation; ``order=2`` uses Kolassa's second-order version).

Left: exponential claims (mean 1, ``lam = 0.7``, ``c = 1``), against the exact ``psi(u, t)``
of Asmussen (1984). At ``u = 10`` the first order is within 4% and the second within 2%. At
``u = 1`` they are up to 15% and 22% off: the approximation is meant for capital of several mean claims.

Right: the same claims with ``lam = 1``, ``c = 1.1`` and a Brownian perturbation
``sigma = 0.5``, against Monte Carlo. Here the first order is up to 11% too high at ``u = 10``
and up to 26% at ``u = 3``: with diffusion, ruin is either almost immediate or very late, which a
single saddle point does not capture well.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

import spapprox as spa

plt.close("all")


def asmussen_psi(u, t, lam):
    """Exact psi(u, t), exponential claims with mean 1, premium rate 1 (Asmussen, 1984)."""
    sb = np.sqrt(lam)

    def f(th):
        f1 = lam * np.exp(2 * sb * t * np.cos(th) - (1 + lam) * t + u * (sb * np.cos(th) - 1))
        f2 = np.cos(u * sb * np.sin(th)) - np.cos(u * sb * np.sin(th) + 2 * th)
        return f1 * f2 / (1 + lam - 2 * sb * np.cos(th))

    return lam * np.exp(-(1 - lam) * u) - quad(f, 0, np.pi, limit=200)[0] / np.pi


def monte_carlo_psi(u, t, lam, c, sigma, n=100_000, seed=0):
    """Ruin before t, exact in time: Brownian bridge crossings between exponential claims."""
    rng = np.random.default_rng(seed)
    y, s = np.full(n, float(u)), np.zeros(n)
    alive, ruin = np.ones(n, bool), np.zeros(n, bool)
    while alive.any():
        i = np.flatnonzero(alive)
        tau = rng.exponential(1 / lam, i.size)
        last = s[i] + tau > t
        tau = np.where(last, t - s[i], tau)
        y1 = y[i] + c * tau + sigma * np.sqrt(tau) * rng.standard_normal(i.size)
        bridge = np.exp(-2 * y[i] * np.maximum(y1, 0) / (sigma**2 * tau))
        cross = (y1 <= 0) | (rng.random(i.size) < bridge)
        y1 = y1 - np.where(last, 0.0, rng.exponential(1.0, i.size))
        jump = ~cross & ~last & (y1 < 0)
        ruin[i[cross | jump]] = True
        alive[i[cross | jump | last]] = False
        s[i] += tau
        y[i] = y1
    return ruin.mean()


fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

ruin = spa.RuinProbability(spa.exponential(), intensity=0.7, premium=1.0)
t = np.array([1.0, 2, 5, 10, 20, 50, 100])
print("No diffusion: relative error against the exact psi(u, t)")
print(f"{'u':>4} {'t':>6} {'exact':>9} {'order 1':>9} {'order 2':>9}")
for u, color in [(1.0, "C0"), (10.0, "C1")]:
    exact = np.array([asmussen_psi(u, tt, 0.7) for tt in t])
    p1, p2 = ruin.psi(u, t=t), ruin.psi(u, t=t, order=2)
    for k in range(len(t)):
        print(
            f"{u:>4.0f} {t[k]:>6.0f} {exact[k]:>9.4g} {p1[k] / exact[k] - 1:>+9.3f}"
            f" {p2[k] / exact[k] - 1:>+9.3f}"
        )
    axes[0].plot(t, exact / ruin.psi(u), "k.-", lw=1)
    axes[0].plot(t, p1 / ruin.psi(u), "--", color=color, label=f"u = {u:.0f}, order 1")
    axes[0].plot(t, p2 / ruin.psi(u), ":", color=color, label=f"u = {u:.0f}, order 2")
axes[0].set(
    xscale="log",
    xlabel="horizon t",
    ylabel="psi(u, t) / psi(u)",
    title="No diffusion (black: exact)",
)
axes[0].legend()

ruin = spa.RuinProbability(spa.exponential(), intensity=1.0, premium=1.1, diffusion=0.5)
t = np.array([2.0, 5, 10, 30, 100])
print("\nDiffusion sigma = 0.5: against Monte Carlo (1e5 paths)")
for u, color in [(3.0, "C0"), (10.0, "C1")]:
    mc = np.array([monte_carlo_psi(u, tt, 1.0, 1.1, 0.5) for tt in t])
    p1 = ruin.psi(u, t=t)
    for k in range(len(t)):
        print(f"{u:>4.0f} {t[k]:>6.0f} {mc[k]:>9.4g} {p1[k] / mc[k] - 1:>+9.3f}")
    axes[1].plot(t, mc, "k.-", lw=1)
    axes[1].plot(t, p1, "--", color=color, label=f"u = {u:.0f}, order 1")
axes[1].set(xscale="log", xlabel="horizon t", ylabel="psi(u, t)", title="Diffusion (black: MC)")
axes[1].legend()
fig.tight_layout()
plt.show()
