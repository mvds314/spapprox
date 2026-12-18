#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Student's t, the noncentral and the doubly noncentral t by the marginal saddle point
approximation of Daniels and Young (1991), Broda and Paolella (2011), Section 32.4.3,
Examples 2 and 3.

``T = X_1 / sqrt(X_2 / k)`` with ``X_1 ~ N(nu, 1)`` and ``X_2 ~ chi2(k, lam)`` has no moment
generating function, but ``X = (X_1, X_2)`` has one, and ``X = g(Y)`` with
``g(y) = (y_1 y_2, k y_2^2)`` and ``Y_1 = T``. ``MarginalSaddlePointApprox`` approximates the
marginal density and distribution function of ``Y_1`` from the cgf of ``X`` and ``g``.

- Central t (Example 2): the density is ``(k / (y^2 + k))^((k+1)/2) / sqrt(2 pi)``, (32.31),
  exact after normalizing.
- Noncentral t (Example 3, ``lam = 0``): against ``scipy.stats.nct``.
- Doubly noncentral t: against numerical integration over the denominator. Broda and Paolella
  give the saddle point in closed form, (32.36)-(32.37); ``tests/test_marginal.py`` checks the
  general solver against it. Their printed cubic reads "n" for the degrees of freedom ``k`` in
  places.

The table shows the relative error of the normalized density and the absolute error of the
cdf: below 0.5% and 1e-3.

References: Daniels and Young (1991), Saddlepoint approximation for the studentized mean, with
an application to the bootstrap; Broda and Paolella (2011), Saddlepoint approximations: a review
and some new applications, Section 32.4.3; DiCiccio and Martin (1991).
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as sps
from scipy.integrate import quad

import spapprox as spa


def t_approx(k, nu=0.0, lam=0.0):
    x2 = spa.chi2(k) if lam == 0 else spa.noncentral_chi2(k, lam)
    X = spa.MultivariateCumulantGeneratingFunction.from_univariate(spa.norm(loc=nu), x2)
    return spa.MarginalSaddlePointApprox(
        X,
        g=lambda y: np.array([y[0] * y[1], k * y[1] ** 2]),
        g_inv=lambda x: np.array([x[0] / np.sqrt(x[1] / k), np.sqrt(x[1] / k)]),
        dg=lambda y: np.array([[y[1], y[0]], [0.0, 2 * k * y[1]]]),
        d2g=lambda y: np.array([0.0, 2 * k]),
    )


def doubly_noncentral(y, k, nu, lam):
    x2 = sps.ncx2(k, lam)
    f = quad(lambda s: np.sqrt(s / k) * sps.norm.pdf(y * np.sqrt(s / k) - nu) * x2.pdf(s), 0, 300)
    F = quad(lambda s: sps.norm.cdf(y * np.sqrt(s / k) - nu) * x2.pdf(s), 0, 300)
    return f[0], F[0]


y = np.linspace(-4, 8, 49)
cases = {
    "t(5)": (5, 0.0, 0.0),
    "t'(5, 1)": (5, 1.0, 0.0),
    "t''(6, 1, 2)": (6, 1.0, 2.0),
}
fig, ax = plt.subplots(facecolor="w")
print(f"{'':>14} {'max rel err pdf':>16} {'max abs err cdf':>16}")
for name, (k, nu, lam) in cases.items():
    approx = t_approx(k, nu, lam)
    f, F = approx.pdf(y, normalize_pdf=True), approx.cdf(y)
    if lam == 0:
        ref = sps.nct(k, nu) if nu else sps.t(k)
        fe, Fe = ref.pdf(y), ref.cdf(y)
    else:
        fe, Fe = np.array([doubly_noncentral(v, k, nu, lam) for v in y]).T
    print(f"{name:>14} {np.max(np.abs(f / fe - 1)):16.2e} {np.max(np.abs(F - Fe)):16.2e}")
    ax.plot(y, fe, label=f"{name} exact")
    ax.plot(y, f, "--", label=f"{name} saddle point")
ax.set_xlabel("y")
ax.set_ylabel("density")
ax.set_title("Marginal saddle point approximation of t distributions")
ax.legend()
plt.show()
