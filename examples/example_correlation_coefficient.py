#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Distribution of a sample correlation coefficient from its first four cumulants.

The correlation coefficient has no tractable cgf, but its cumulants are within reach.
``spa.truncated_cgf`` builds an approximate cgf from the first four, and the usual saddle point
approximation does the rest.

For ``n`` pairs of normal variables with correlation ``rho`` the exact density is known
(Hotelling, 1953). Here it gives both the cumulants and the exact cdf. In practice the cumulants
come from an expansion, or from a small simulation.

The same is done for Fisher's ``z = arctanh(r)``, which is nearly normal. Its four cumulants
describe it better than those of ``r`` describe ``r``, most of all for a strong correlation. For
``rho = 0`` the excess kurtosis of ``r`` is negative, so its truncated cgf is not convex and gets
damped, with a warning.

References: Easton and Ronchetti (1986), General saddlepoint approximations with applications to
L statistics; Wang (1992), General saddlepoint approximations in the bootstrap; Hotelling (1953),
New light on the correlation coefficient and its transforms.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.integrate import trapezoid
from scipy.special import gammaln, hyp2f1

import spapprox as spa

plt.close("all")

# Grid in z = arctanh(r), fine enough for the trapezoidal rule to be exact for our purpose
z = np.linspace(-9, 9, 40001)
r = np.tanh(z)


def density_z(n, rho):
    """Exact density of z = arctanh(r) on the grid, Hotelling's density of r times 1 - r^2."""
    log_f = (
        np.log(n - 2)
        + gammaln(n - 1)
        - gammaln(n - 0.5)
        - 0.5 * np.log(2 * np.pi)
        + (n - 1) / 2 * np.log(1 - rho**2)
        - (n - 2) * np.log(np.cosh(z))
        - (n - 1.5) * np.log(1 - rho * r)
    )
    return np.exp(log_f) * hyp2f1(0.5, 0.5, n - 0.5, (rho * r + 1) / 2)


def cumulants(values, density):
    """First four cumulants of a function of z, given by its values on the grid."""
    mean = trapezoid(values * density, z)
    m2, m3, m4 = (trapezoid((values - mean) ** p * density, z) for p in (2, 3, 4))
    return mean, m2, m3, m4 - 3 * m2**2


n = 10
qs = np.array([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
fig, axs = plt.subplots(1, 3, figsize=(14, 4))
for ax, rho in zip(axs, (0.0, 0.5, 0.8)):
    f = density_z(n, rho)
    cdf = np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(z))])
    k_r, k_z = cumulants(r, f), cumulants(z, f)
    approx_r = spa.UnivariateSaddlePointApprox(spa.truncated_cgf(*k_r))
    approx_z = spa.UnivariateSaddlePointApprox(spa.truncated_cgf(*k_z))

    grid = np.interp(np.linspace(0.002, 0.998, 200), cdf, z)
    zq = np.interp(qs, cdf, z)

    def columns(zz):
        rr = np.tanh(zz)
        return {
            "normal": stats.norm(k_r[0], np.sqrt(k_r[1])).cdf(rr),
            "saddle r": approx_r.cdf(x=rr),
            "saddle z": approx_z.cdf(x=zz),
        }

    print(f"\nn = {n}, rho = {rho}: P(R <= r)")
    print(f"{'r':>7} {'exact':>8} " + " ".join(f"{name:>9}" for name in columns(zq)))
    for row in zip(np.tanh(zq), qs, *columns(zq).values()):
        print(f"{row[0]:7.3f} {row[1]:8.4f} " + " ".join(f"{v:9.4f}" for v in row[2:]))

    exact = np.interp(grid, z, cdf)
    for (name, values), style in zip(columns(grid).items(), (":", "--", "-")):
        ax.plot(np.tanh(grid), values - exact, style, label=name)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("r")
    ax.set_title(f"Error of the cdf, n = {n}, rho = {rho}")
    ax.legend()
plt.tight_layout()
plt.show()
