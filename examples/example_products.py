#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Products of independent gamma and beta variables: the logarithm of a product is a sum, so its
cgf is the sum of the cgfs ``loggamma`` or ``logbeta``.

Left, the product of two gamma variables, Johnson, Kotz and Balakrishnan (1994), (17.110b),
against numerical integration. Right, Wilks' lambda of a multivariate analysis of variance with
two responses, a product of two beta variables, against its exact relation to an F variable.
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as sps
from scipy.integrate import quad

import spapprox as spa

plt.close("all")

# P(G1 G2 > y) for shapes a and b
a, b = 1.5, 3
approx = spa.UnivariateSaddlePointApprox(spa.loggamma(a) + spa.loggamma(b))
y = np.geomspace(1, 400, 40)


def upper_tail(y):
    def integrand(u):
        return sps.gamma.pdf(u, a) * sps.gamma.sf(y / u, b)

    # epsabs=0: the tail is far smaller than the default absolute tolerance
    return quad(integrand, 0, np.inf, epsabs=0, limit=500)[0]


exact = np.array([upper_tail(yy) for yy in y])
tail = approx.cdf(np.log(y), tail="upper")
print("Product of two gammas, largest relative error:", np.abs(tail / exact - 1).max())

# P(Lambda <= x) with n error and m hypothesis degrees of freedom
n, m = 10, 3
wilks = spa.logbeta(n / 2, m / 2) + spa.logbeta((n - 1) / 2, m / 2)
x = np.linspace(0.02, 0.98, 40)
p_exact = sps.f.sf((1 / np.sqrt(x) - 1) * (n - 1) / m, 2 * m, 2 * (n - 1))
p = spa.UnivariateSaddlePointApprox(wilks).cdf(np.log(x))
print("Wilks' lambda, largest absolute error:", np.abs(p - p_exact).max())

fig, axs = plt.subplots(1, 2, facecolor="w", figsize=(10, 4))
axs[0].loglog(y, exact, label="exact")
axs[0].loglog(y, tail, "--", label="saddle point approximation")
axs[0].set(title="Product of two gammas", xlabel="y", ylabel="P(product > y)")
axs[1].plot(x, p_exact, label="exact")
axs[1].plot(x, p, "--", label="saddle point approximation")
axs[1].set(title="Wilks' lambda, two responses", xlabel="x", ylabel="P(lambda <= x)")
for ax in axs:
    ax.legend()
plt.show()
