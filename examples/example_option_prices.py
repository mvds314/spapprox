#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
European option prices as two tail probabilities, Rogers and Zane (1999).

With ``K`` the cgf of the log price ``X`` at expiry ``T``, a put with strike ``exp(alpha)`` costs

    exp(-r T) (exp(alpha) P(X <= alpha) - exp(K(1)) P_1(X <= alpha)),

where ``P_1`` is the distribution of ``X`` reweighted by ``exp(x)``, with cgf ``K(1 + t) - K(1)``.
That is ``cgf.tilt(1)``, so a price takes two cdfs. They share one saddle point: if ``t`` solves
``K'(t) = alpha``, then ``t - 1`` does for the tilted cgf.

The three models of the paper come from the cgf algebra, as a Brownian motion at a random time
has cgf ``K_time(K_normal(t))``, which is what ``compound`` computes:

- jump diffusion: a Brownian motion plus a compound Poisson sum of normal jumps
- gamma: a Brownian motion at a gamma distributed time (variance gamma)
- NIG: the same with an inverse Gaussian time. The paper calls it hyperbolic

The exact prices are contour integrals. The printed table reproduces the Lugannani-Rice prices of
Tables 1, 3 and 5. The error falls with the time to expiry. The second order (``order=2``) cuts it
further, by a factor of two to more than ten from a year on. Where its extra term is too large to
trust, for short expiries, ``cdf`` keeps the first order, so the two errors are the same there.

Reference: Rogers and Zane (1999), Saddlepoint approximations to option prices, The Annals of
Applied Probability 9(2), 493-503.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

import spapprox as spa

plt.close("all")

r = 0.05


def jump_diffusion(T, sigma=0.1, lam=5.0, a=-0.001, gamma=0.1):
    """The cgf of the log price, and the same function for complex arguments."""
    drift = r - sigma**2 / 2 - lam * (np.exp(a + gamma**2 / 2) - 1)
    jumps = spa.compound_poisson(lam * T, spa.norm(a, gamma))

    def K(z):
        return T * (
            drift * z + sigma**2 * z**2 / 2 + lam * (np.exp(a * z + gamma**2 * z**2 / 2) - 1)
        )

    return spa.norm(drift * T, sigma * np.sqrt(T)) + jumps, K


def gamma_time(T, sigma=0.1, beta=0.25):
    drift = r + np.log(1 - sigma**2 / 2 / beta)
    cgf = spa.compound(spa.gamma(a=T, scale=1 / beta), spa.norm(0, sigma)) + drift * T
    return cgf, lambda z: T * (drift * z - np.log(1 - sigma**2 * z**2 / 2 / beta))


def inverse_gaussian_time(T, sigma=0.25, sigma0=0.7):
    # A time with mean T and variance sigma0^2 T. The drift -sigma^2 / 2 makes K(1) = r T
    time = spa.inverse_gaussian(mu=sigma0**2 / T, scale=T**2 / sigma0**2)
    cgf = spa.compound(time, spa.norm(-(sigma**2) / 2, sigma)) + r * T

    def K(z):
        return T * (r * z + (1 - np.sqrt(1 + (sigma * sigma0) ** 2 * z * (1 - z))) / sigma0**2)

    return cgf, K


def put(cgf, alpha, T, **kwargs):
    """The price of a put with log strike ``alpha`` from two cdfs."""
    spot = spa.UnivariateSaddlePointApprox(cgf)
    share = spa.UnivariateSaddlePointApprox(cgf.tilt(1))
    t = cgf.dK_inv(alpha)
    return np.exp(-r * T) * (
        np.exp(alpha) * spot.cdf(t=t, **kwargs) - np.exp(cgf.K(1)) * share.cdf(t=t - 1, **kwargs)
    )


def put_exact(K, alpha, T, c=-1.0):
    """The price as an integral of the payoff's Laplace transform over the line ``c + iu``."""

    def integrand(u):
        z = c + 1j * u
        return (np.exp(K(z) + alpha * (1 - z)) / (z * (z - 1))).real

    # The gamma model with a short expiry decays slowly: integrate over blocks of growing width
    edges = np.append(0, 10.0 ** np.arange(1, 5))
    parts = [quad(integrand, a, b, limit=1000)[0] for a, b in zip(edges, edges[1:])]
    return np.exp(-r * T) * sum(parts) / np.pi


models = {
    "Jump diffusion": jump_diffusion,
    "Gamma time": gamma_time,
    "Inverse Gaussian time": inverse_gaussian_time,
}
alphas = np.array([-0.05, 0.0, 0.05])
Ts = [0.25, 0.5, 1, 2, 5]

fig, axs = plt.subplots(1, 3, figsize=(13, 4), facecolor="w", sharey=True)
for ax, (name, model) in zip(axs, models.items()):
    print(f"\n{name}: put prices for log strikes {alphas.tolist()}, and the error in %")
    print(f"{'T':>5} {'exact':>23} {'Lugannani-Rice':>23} {'error':>20} {'error, order 2':>20}")
    errors = []
    for T in Ts:
        cgf, K = model(T)
        exact = np.array([put_exact(K, alpha, T) for alpha in alphas])
        first = put(cgf, alphas, T, backend="LR")
        second = put(cgf, alphas, T, backend="LR", order=2)
        errors.append([100 * (first / exact - 1), 100 * (second / exact - 1)])
        prices = ["".join(f"{p:8.4f}" for p in row) for row in (exact, first)]
        percent = ["".join(f"{e:7.2f}" for e in row) for row in errors[-1]]
        print(f"{T:5}", *prices, *percent)
    errors = np.abs(errors)
    ax.loglog(Ts, errors[:, 0, 1], "o-", label="Lugannani-Rice")
    ax.loglog(Ts, errors[:, 1, 1], "s--", label="second order")
    ax.set_xticks(Ts, [str(T) for T in Ts])
    ax.minorticks_off()
    ax.set_xlabel("Years to expiry")
    ax.set_title(name)
axs[0].set_ylabel("% absolute error, strike 1")
axs[0].legend()
plt.tight_layout()
plt.show()
