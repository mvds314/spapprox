#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ruin in finite time, with and without diffusion.

``psi(u, t)`` is the probability that an insurer with initial capital ``u`` is ruined before
time ``t``. ``RuinProbability.psi(u, t=t)`` writes it, exactly, through the claim surplus at
fixed times (a generalized Seal formula), and approximates each of those distributions by a
saddle point; see ``docs/ruin_seal_plan.md``. ``backend="Skovgaard"`` is the older method of
Gatto and Baumgartner (2016), a conditional cdf of the time of ruin.

Left: exponential claims (mean 1, ``lam = 0.7``, ``c = 1``), against the exact ``psi(u, t)``
of Asmussen (1984). The second order is within 0.6% for ``u = 1`` and ``u = 10``, the first
order within 6%. The older method is up to 15% off at ``u = 1``.

Right: the same claims with ``lam = 1``, ``c = 1.1`` and a Brownian perturbation
``sigma = 0.5``, against Monte Carlo. The second order is within the simulation's error, the
first order within 2%; the older method was 26% too high at ``u = 3``.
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
t = np.array([1.0, 3, 10, 30, 100])
u = np.array([1.0, 10.0])
# one pass per distinct t: both values of u share it
p1 = ruin.psi(u[:, None], t=t[None, :])
p2 = ruin.psi(u[:, None], t=t[None, :], order=2)
old = ruin.psi(u[:, None], t=t[None, :], backend="Skovgaard")
print("No diffusion: relative error against the exact psi(u, t)")
print(f"{'u':>4} {'t':>6} {'exact':>9} {'order 1':>9} {'order 2':>9} {'Skovgaard':>10}")
for j, color in enumerate(["C0", "C1"]):
    exact = np.array([asmussen_psi(u[j], tt, 0.7) for tt in t])
    for k in range(len(t)):
        print(
            f"{u[j]:>4.0f} {t[k]:>6.0f} {exact[k]:>9.4g} {p1[j, k] / exact[k] - 1:>+9.3f}"
            f" {p2[j, k] / exact[k] - 1:>+9.3f} {old[j, k] / exact[k] - 1:>+10.3f}"
        )
    psi_u = ruin.psi(u[j])
    axes[0].plot(t, exact / psi_u, "k.-", lw=1)
    axes[0].plot(t, p2[j] / psi_u, "--", color=color, label=f"u = {u[j]:.0f}, order 2")
    axes[0].plot(t, old[j] / psi_u, ":", color=color, label=f"u = {u[j]:.0f}, Skovgaard")
axes[0].set(
    xscale="log",
    xlabel="horizon t",
    ylabel="psi(u, t) / psi(u)",
    title="No diffusion (black: exact)",
)
axes[0].legend()

ruin = spa.RuinProbability(spa.exponential(), intensity=1.0, premium=1.1, diffusion=0.5)
t = np.array([2.0, 5, 10, 30, 100])
u = np.array([3.0, 10.0])
p1 = ruin.psi(u[:, None], t=t[None, :])
p2 = ruin.psi(u[:, None], t=t[None, :], order=2)
print("\nDiffusion sigma = 0.5: against Monte Carlo (1e5 paths, standard error up to 0.0016)")
print(f"{'u':>4} {'t':>6} {'MC':>9} {'order 1':>9} {'order 2':>9}")
for j, color in enumerate(["C0", "C1"]):
    mc = np.array([monte_carlo_psi(u[j], tt, 1.0, 1.1, 0.5) for tt in t])
    for k in range(len(t)):
        print(
            f"{u[j]:>4.0f} {t[k]:>6.0f} {mc[k]:>9.4g} {p1[j, k] / mc[k] - 1:>+9.3f}"
            f" {p2[j, k] / mc[k] - 1:>+9.3f}"
        )
    axes[1].plot(t, mc, "k.-", lw=1)
    axes[1].plot(t, p1[j], "--", color=color, label=f"u = {u[j]:.0f}, order 1")
    axes[1].plot(t, p2[j], ":", color=color, label=f"u = {u[j]:.0f}, order 2")
axes[1].set(xscale="log", xlabel="horizon t", ylabel="psi(u, t)", title="Diffusion (black: MC)")
axes[1].legend()
fig.tight_layout()
plt.show()
