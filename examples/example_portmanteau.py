#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Portmanteau tests for autocorrelation: Box-Pierce, Ljung-Box and a weighted version.

With ``r_k`` the autocorrelation at lag ``k`` of the residuals of a time series model, the
Ljung-Box statistic is

    Q = n (n + 2) sum_{k=1}^m r_k^2 / (n - k),

and Box-Pierce's is ``n sum_k r_k^2``. For large ``n``, ``sqrt(n) (r_1, ..., r_m)`` is normal with
mean zero and some covariance matrix ``R``, so ``Q`` is a quadratic form in normal variables: a
sum of independent ``chi2(1)`` variables with the eigenvalues of ``R`` as weights.

For white noise ``R = I`` and ``Q`` is ``chi2(m)``. For the residuals of a fitted AR(1) model
with coefficient ``phi``, Box and Pierce (1970) give

    R = I - (1 - phi^2) v v^T,    v = (1, phi, ..., phi^(m-1)),

with eigenvalues one (``m - 1`` times) and ``phi^(2m)``. The usual test drops the last one and
uses ``chi2(m - 1)``. That is fine if ``phi^(2m)`` is small, but with few lags and a ``phi``
close to one it is not, and the test rejects a correct model too often. The saddle point
approximation of the weighted sum corrects this.

The weighted statistic of Fisher and Gallagher (2012) puts more weight on the short lags,

    Q_w = n (n + 2) sum_{k=1}^m w_k r_k^2 / (n - k),    w_k = (m - k + 1) / m,

and has the eigenvalues of ``W^(1/2) R W^(1/2)``. It has no chi-squared limit even for white
noise. They approximate it by a gamma distribution, for which we take the one with the same mean
and variance.

The first table compares p-values with exact ones for the limit distribution (Imhof's method).
The second table simulates how often each test at the 5% level rejects a correct AR(1) model,
with ``phi`` in the weights replaced by its estimate, as in practice.

References: Box and Pierce (1970), Distribution of residual autocorrelations in
autoregressive-integrated moving average time series models. Ljung and Box (1978), On a measure
of lack of fit in time series models. Fisher and Gallagher (2012), New weighted portmanteau
statistics for time series goodness of fit testing.
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as spsig
import scipy.stats as sps

import spapprox as spa

plt.close("all")


def limit_weights(phi, m, lag_weights=None):
    """The weights of the chi2(1) variables in the limit of the statistic, for the residuals of
    an AR(1) model with coefficient phi."""
    v = phi ** np.arange(m)
    R = np.eye(m) - (1 - phi**2) * np.outer(v, v)
    s = np.ones(m) if lag_weights is None else np.sqrt(lag_weights)
    return np.linalg.eigvalsh(s[:, None] * R * s)


def saddle_point_sf(q, weights):
    """P(sum_i weights_i chi2_1 > q)."""
    approx = spa.UnivariateSaddlePointApprox(spa.weighted_chi2(weights))
    return approx.cdf(x=q, tail="upper", order=2)


def gamma_sf(q, weights):
    """The same by a gamma distribution with the same mean and variance."""
    mean, var = weights.sum(), 2 * np.sum(weights**2)
    return sps.gamma.sf(q, a=mean**2 / var, scale=var / mean)


# The limit distributions, at the critical values of chi2(m - 1)
print("Ljung-Box, AR(1) residuals: tail probability at the critical value of chi2(m - 1)")
print(f"{'phi':>5} {'m':>3} {'level':>7} {'exact':>9} {'saddle pt':>9}")
for phi, m in [(0.5, 2), (0.9, 2), (0.9, 5), (0.9, 20)]:
    for level in (0.05, 0.001):
        q, w = sps.chi2.isf(level, m - 1), limit_weights(phi, m)
        exact = spa.imhof_sf(q, w, tol=1e-9)
        print(f"{phi:5.1f} {m:3d} {level:7.3f} {exact:9.6f} {saddle_point_sf(q, w):9.6f}")

m, phi = 10, 0.9
lag_weights = (m - np.arange(m)) / m
w = limit_weights(phi, m, lag_weights)
qs = np.linspace(1, 30, 60)
exact = spa.imhof_sf(qs, w, tol=1e-10)
print(f"\nWeighted statistic, phi = {phi}, m = {m}")
print(f"{'q':>5} {'exact':>10} {'saddle pt':>10} {'gamma':>10}")
for q in (5.0, 10.0, 15.0, 20.0, 25.0):
    row = spa.imhof_sf(q, w, tol=1e-10), saddle_point_sf(q, w), gamma_sf(q, w)
    print(f"{q:5.1f} " + " ".join(f"{p:10.2e}" for p in row))

# How often the tests reject a correct AR(1) model
rng = np.random.default_rng(0)
n, n_sim = 500, 5000


def simulate(phi, m):
    """Estimates of phi by least squares, and the Ljung-Box terms of each lag."""
    burn = 200
    z = spsig.lfilter([1], [1, -phi], rng.standard_normal((n_sim, n + 1 + burn)), axis=1)
    z = z[:, burn:]
    phi_hat = np.sum(z[:, 1:] * z[:, :-1], axis=1) / np.sum(z[:, :-1] ** 2, axis=1)
    e = z[:, 1:] - phi_hat[:, None] * z[:, :-1]
    r = np.stack([np.sum(e[:, k:] * e[:, : n - k], axis=1) for k in range(1, m + 1)], axis=1)
    r = r / np.sum(e**2, axis=1, keepdims=True)
    return phi_hat, n * (n + 2) * r**2 / (n - np.arange(1, m + 1))


def rejection_rate(phi_hat, q, m, lag_weights=None, level=0.05):
    """The share of samples with a saddle point p-value below the level. The critical value is
    smooth in phi, so it is interpolated from a grid of estimates."""
    grid = np.linspace(phi_hat.min(), min(phi_hat.max(), 0.999), 9)
    crit = [
        spa.UnivariateSaddlePointApprox(spa.weighted_chi2(limit_weights(p, m, lag_weights))).ppf(
            level, tail="upper", order=2
        )
        for p in grid
    ]
    return np.mean(q > np.interp(phi_hat, grid, crit))


print(f"\nRejection rate of a correct AR(1) model at the 5% level, n = {n}, {n_sim} samples")
print(f"{'phi':>5} {'m':>3} {'chi2(m-1)':>10} {'saddle pt':>10} {'weighted':>10}")
for phi in (0.5, 0.9):
    for m in (2, 5, 20):
        phi_hat, terms = simulate(phi, m)
        q = terms.sum(axis=1)
        lw = (m - np.arange(m)) / m
        rates = (
            np.mean(q > sps.chi2.isf(0.05, m - 1)),
            rejection_rate(phi_hat, q, m),
            rejection_rate(phi_hat, terms @ lw, m, lw),
        )
        print(f"{phi:5.1f} {m:3d} " + " ".join(f"{r:10.4f}" for r in rates))

fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), facecolor="w")
ax = axs[0]
phis = np.linspace(0.05, 0.98, 25)
for m in (2, 3, 5, 10):
    crit = sps.chi2.isf(0.05, m - 1)
    ax.plot(phis, [saddle_point_sf(crit, limit_weights(p, m)) for p in phis], label=f"m = {m}")
ax.axhline(0.05, color="k", lw=0.8, ls=":")
ax.set_xlabel(r"AR(1) coefficient $\phi$")
ax.set_ylabel("Actual level")
ax.set_title(r"Ljung-Box with $\chi^2_{m-1}$ at the 5% level")
ax.legend()
ax = axs[1]
ax.semilogy(qs, exact, "k", label="Exact (Imhof)")
ax.semilogy(qs, saddle_point_sf(qs, w), "o", ms=3, label="Saddle point")
ax.semilogy(qs, gamma_sf(qs, w), "--", label="Gamma, two moments")
ax.set_xlabel("q")
ax.set_ylabel(r"$P(Q_w > q)$")
ax.set_title(r"Weighted statistic, $m = 10$, $\phi = 0.9$")
ax.legend()
fig.tight_layout()
plt.show()
