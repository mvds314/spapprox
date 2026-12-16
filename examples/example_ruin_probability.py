#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ruin probabilities in the Cramér-Lundberg model.

An insurer starts with capital ``u``, collects premiums at rate ``c`` and pays claims that
arrive as a Poisson process with rate ``lam``. The claims here are hyperexponential: 90% are
small (exponential, mean 1) and 10% large (exponential, mean 10). Ruin is the event that the
capital ever drops below zero; ``psi(u)`` is its probability.

By the Pollaczek-Khinchine formula, ``psi(u) = P(Z > u)`` for a geometric sum ``Z`` of
variables from the equilibrium distribution of the claims, ``spa.equilibrium``.
``spa.RuinProbability`` applies the saddle point approximation to that sum.

Hyperexponential claims are phase-type, so ``psi`` is known exactly (Asmussen and Albrecher,
2010, Corollary IX.3.1). The figure compares, on a log scale:

- the saddle point approximation, first and second order;
- the Cramér-Lundberg approximation ``C exp(-R u)``: exact as ``u`` grows, poor for small ``u``;
- the De Vylder approximation: replace the claims by exponential ones with the same first
  three moments of the claim surplus, and use the exact formula for exponential claims.

For these claims the exact ``psi`` is a sum of two exponentials, and the faster one has died
out by ``u = 50``: from there on the Cramér-Lundberg approximation is exact, but for small
``u`` it is 10% off. The saddle point approximation is accurate for every ``u``: within about 2%
at first order and about 1% at second order. Its cgf ends at the adjustment coefficient
``R``, so it decays at the right rate. De Vylder's approximation decays at a different rate,
so its relative error keeps growing with ``u``.

The second figure shows how fragile ``psi`` is to the claim distribution:
``ruin.sensitivity(u, x)`` is the derivative of ``psi(u)`` when a small probability ``eps`` of
the claims is moved to a point mass at the claim size ``x`` (Gatto, 2020). Divided by
``psi(u)`` it is the relative change per unit of ``eps``. Extra small claims (below about the
mean, 1.9) lower the ruin probability; extra large ones raise it, the more so the larger the
capital. At ``u = 100`` the derivative for ``x = 40`` is about 400 times ``psi``: moving just
0.1% of the claims to size 40 raises ``psi`` by about 40%.
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as spl

import spapprox as spa

plt.close("all")

p, scales = np.array([0.9, 0.1]), np.array([1.0, 10.0])
claims = spa.mixture([spa.exponential(scale=s) for s in scales], p)
mu = float(claims.dK0)
lam, c = 1.0, 1.2 * mu  # 20% safety loading

ruin = spa.RuinProbability(claims, intensity=lam, premium=c)
R = ruin.adjustment_coefficient
print(f"rho = {ruin.rho:.4f}, R = {R:.6f}, C = {ruin.lundberg_constant:.4f}")


def exact_psi(u):
    """Phase-type formula: psi(u) = pi_+ exp((T + t pi_+) u) 1."""
    T = np.diag(-1 / scales)
    one = np.ones(len(p))
    pi_plus = -(lam / c) * p @ np.linalg.inv(T)
    Q = T + np.outer(-T @ one, pi_plus)
    return np.array([pi_plus @ spl.expm(Q * uu) @ one for uu in u])


def de_vylder_psi(u):
    """Exponential claims matching the first three moments of the claim surplus."""
    m2, m3 = (np.sum(p * scales**k) * np.prod(np.arange(1, k + 1)) for k in (2, 3))
    mu_t = m3 / (3 * m2)
    lam_t = 9 * lam * m2**3 / (2 * m3**2)
    c_t = c - lam * mu + lam_t * mu_t
    rho_t = lam_t * mu_t / c_t
    return rho_t * np.exp(-(1 - rho_t) / mu_t * u)


u = np.r_[0, 1, 2, 5, 10, 20, np.linspace(50, 400, 8)]
exact = exact_psi(u)
approx = {
    "saddle point": ruin.psi(u),
    "saddle point, order 2": ruin.psi(u, order=2),
    "Cramér-Lundberg": ruin.lundberg(u),
    "De Vylder": de_vylder_psi(u),
}

print(f"\n{'u':>6} {'exact':>11}" + "".join(f" {k[:13]:>14}" for k in approx))
for i in range(len(u)):
    rel = "".join(f" {v[i] / exact[i] - 1:>14.2e}" for v in approx.values())
    print(f"{u[i]:>6.0f} {exact[i]:>11.4e}{rel}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].semilogy(u, exact, "k.-", label="exact")
for name, v in approx.items():
    axes[0].semilogy(u, v, "--", label=name)
    axes[1].plot(u, v / exact - 1, label=name)
axes[0].set(xlabel="initial capital u", ylabel="psi(u)", title="Ruin probability")
axes[1].set(xlabel="initial capital u", ylabel="relative error", title="Relative error")
axes[1].set_ylim(-0.3, 0.3)
axes[1].axhline(0, color="k", lw=0.5)
for ax in axes:
    ax.legend()
fig.tight_layout()

x = np.linspace(0.1, 60, 120)
print(f"\n{'x':>6}" + "".join(f" {'u = ' + str(uu):>10}" for uu in (5, 20, 100)))
rel = {uu: ruin.sensitivity(float(uu), x=x) / ruin.psi(float(uu)) for uu in (5, 20, 100)}
for i in range(0, len(x), 20):
    print(f"{x[i]:>6.1f}" + "".join(f" {rel[uu][i]:>10.2f}" for uu in rel))

fig, ax = plt.subplots(figsize=(6, 4.5))
for uu, v in rel.items():
    ax.plot(x, v, label=f"u = {uu}")
ax.axhline(0, color="k", lw=0.5)
ax.set(
    xlabel="claim size x of the extra point mass",
    ylabel="sensitivity / psi(u)",
    title="Relative sensitivity of the ruin probability",
)
ax.legend()
fig.tight_layout()
plt.show()
