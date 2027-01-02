#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Option prices in the Heston model, from a cgf that is only known as the solution of ODEs.

The variance ``v`` of the log price ``X`` is itself random (Heston, 1993):

    dX = (r - v / 2) dt + sqrt(v) dW1,
    dv = kappa (theta - v) dt + sigma sqrt(v) dW2,    corr(dW1, dW2) = rho.

The cgf of ``X`` at expiry is ``K(z) = z (X_0 + r T) + A(T) + B(T) v_0``, where

    B' = (z^2 - z) / 2 + (rho sigma z - kappa) B + sigma^2 B^2 / 2,    A' = kappa theta B,

and ``A(0) = B(0) = 0``. Differentiating these equations in ``z`` gives equations for the
derivatives of ``K``, which are solved along with them (Glasserman and Kim, 2009). Heston's model
has a closed form too, but this recipe works for any affine model, also where there is none.

``K(z)`` is finite as long as ``B`` does not explode before expiry. That gives the domain, here
found by bisection.

A call with strike ``exp(y)`` costs ``exp(-r T) (exp(K(1)) P_1(X > y) - exp(y) P(X > y))``, with
``P_1`` the distribution with cgf ``cgf.tilt(1)``, see ``example_option_prices.py``. Every value of
the cgf costs an ODE solve, so the two tails share one saddle point.

The Lugannani-Rice prices are within 0.1% of the exact ones, a contour integral over the same
ODEs, and those of second order within 0.01%.

Reference: Glasserman and Kim (2009), Saddlepoint approximations for affine jump-diffusion models,
Journal of Economic Dynamics and Control 33(1), 15-36. The parameters are those of Table 2.
"""

from math import comb

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

import spapprox as spa

plt.close("all")

S0, v0, kappa, theta, sigma, rho, r = 100.0, 0.04, 2.0, 0.04, 0.2, 0.2, 0.03


def solve(z, T, order=4, rtol=1e-8, **kwargs):
    """Solve the ODEs of ``A``, ``B`` and their derivatives in ``z`` for a vector ``z``."""
    n = order + 1
    source = [(z**2 - z) / 2, z - 0.5, np.ones_like(z), 0 * z, 0 * z][:n]

    def rhs(_, y):
        B = y.reshape(2, n, -1)[1]
        dB = []
        for k in range(n):
            square = sum(comb(k, j) * B[j] * B[k - j] for j in range(k + 1))
            dBk = source[k] + (rho * sigma * z - kappa) * B[k] + sigma**2 / 2 * square
            dB.append(dBk + k * rho * sigma * B[k - 1] if k else dBk)
        return np.concatenate([kappa * theta * B, dB]).ravel()

    y0 = np.zeros(2 * n * len(z), dtype=z.dtype)
    return solve_ivp(rhs, (0, T), y0, method="DOP853", rtol=rtol, atol=rtol / 100, **kwargs)


def derivatives(z, T, order=4):
    """``K(z)`` and its derivatives up to ``order``, one per row."""
    A, B = solve(z, T, order).y[:, -1].reshape(2, order + 1, -1)
    K = A + B * v0
    K[0] += z * (np.log(S0) + r * T)
    if order > 0:
        K[1] += np.log(S0) + r * T
    return K


def domain(T, limit=1e6):
    """
    The interval where ``B`` stays below ``limit`` until expiry, up to 0.1%. Solving the ODEs next to
    an explosion is slow, so it pays to stay a little inside.
    """

    def explodes(z):
        def event(_, y):
            return y[1] - limit

        event.terminal = True
        return solve(np.array([z]), T, order=0, rtol=1e-6, events=event).status == 1

    bounds = []
    for sign in (-1, 1):
        inside, outside = 0.5, 0.5 + sign
        while not explodes(outside):
            inside, outside = outside, 0.5 + 2 * (outside - 0.5)
        while abs(outside - inside) > 1e-3 * abs(outside):
            middle = (inside + outside) / 2
            inside, outside = (inside, middle) if explodes(middle) else (middle, outside)
        bounds.append(inside)
    return spa.Domain(g=bounds[0], l=bounds[1])


def heston_cgf(T):
    """The cgf. One solve gives all derivatives, so keep the last one."""
    last = {"z": None, "K": None}

    def part(k):
        def f(z):
            z = np.asarray(z, dtype=float)
            if last["z"] is None or not np.array_equal(last["z"], z):
                last["z"], last["K"] = z.copy(), derivatives(z.ravel(), T)
            return last["K"][k].reshape(z.shape)

        return f

    return spa.UnivariateCumulantGeneratingFunction(
        part(0), dK=part(1), d2K=part(2), d3K=part(3), d4K=part(4), domain=domain(T)
    )


def calls(cgf, y, T):
    """Calls with log strikes ``y`` from two tail probabilities, of first and second order."""
    spot = spa.UnivariateSaddlePointApprox(cgf)
    share = spa.UnivariateSaddlePointApprox(cgf.tilt(1))
    t = cgf.dK_inv(y)
    return [
        np.exp(-r * T)
        * (
            np.exp(cgf.K(1)) * share.cdf(t=t - 1, tail="upper", order=order)
            - np.exp(y) * spot.cdf(t=t, tail="upper", order=order)
        )
        for order in (1, 2)
    ]


def call_exact(y, T, c=2.0):
    """The price as an integral of the payoff's Laplace transform over the line ``c + iu``."""
    u, du = np.linspace(0, 60 / np.sqrt(theta * T) / 4, 1500, retstep=True)
    z = c + 1j * u
    K = derivatives(z, T, order=0)[0]
    values = (np.exp(K + np.multiply.outer(y, 1 - z)) / (z * (z - 1))).real
    return np.exp(-r * T) * du / np.pi * (values.sum(axis=1) - values[:, 0] / 2)


strikes = np.linspace(60, 140, 17)
y = np.log(strikes)
fig, axs = plt.subplots(1, 2, figsize=(11, 4), facecolor="w")
for T, color in [(0.25, "C0"), (1, "C1"), (2, "C2")]:
    cgf = heston_cgf(T)
    exact = call_exact(y, T)
    first, second = calls(cgf, y, T)
    print(f"\nT = {T}, the cgf is finite for {cgf.domain.g:.2f} < t < {cgf.domain.l:.2f}")
    print(f"{'strike':>7} {'exact':>10} {'first':>10} {'second':>10} {'error in %':>19}")
    for row in list(zip(strikes, exact, first, second))[::4]:
        errors = [100 * (p / row[1] - 1) for p in row[2:]]
        print("{:7.0f} {:10.5f} {:10.5f} {:10.5f} {:9.4f} {:9.4f}".format(*row, *errors))
    axs[0].plot(strikes, exact, color, label=f"exact, T = {T}")
    axs[0].plot(strikes, first, "o", color=color, ms=4)
    axs[1].plot(strikes, 100 * (first / exact - 1), "o-", color=color, ms=4, label=f"T = {T}")
    axs[1].plot(strikes, 100 * (second / exact - 1), "--", color=color)
axs[0].set_title("Call prices, dots: saddle point")
axs[0].legend()
axs[1].axhline(0, color="k", lw=0.5)
axs[1].set_title("Error in %, dashed: second order")
axs[1].legend()
for ax in axs:
    ax.set_xlabel("Strike")
plt.tight_layout()
plt.show()
