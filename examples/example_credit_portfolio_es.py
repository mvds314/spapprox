#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VaR and expected shortfall of a credit portfolio in the Vasicek one-factor model.

Kwok and Zheng (2018), Section 5.2.3, Table 5.1: 100 obligors with default probability
``p = 0.01``, exposures 1, 4, 9, 16 and 25 (twenty each) and asset correlation ``rho = 0.5``.
Obligor ``i`` defaults when ``sqrt(rho) Z + sqrt(1 - rho) e_i`` falls below ``Phi^{-1}(p)``, with
a common factor ``Z`` and independent ``e_i``, all standard normal. Kwok and Zheng call this
Example 4 of Huang et al. (2007), but that example, taken from Glasserman (2006), has factor
loading 0.5, i.e. asset correlation 0.25: its Table 3 expected shortfall contributions match
0.25, not 0.5. This script follows Kwok and Zheng.

The unconditional loss has a large atom at zero (no defaults), and the saddle point
approximation of its unconditional cgf fails. Given ``Z = z`` the defaults are independent,
with probability ``p(z) = Phi((Phi^{-1}(p) - sqrt(rho) z) / sqrt(1 - rho))``, so the loss is a
sum of scaled binomials. Following Huang et al. (2007), the tail probability and the tail
expectation are approximated given ``z`` and averaged over ``Z`` by Gauss-Hermite quadrature:
``P(L > x) = E_Z[P(L > x | Z)]`` and ``E[L 1{L > x}] = E_Z[E[L 1{L > x} | Z]]``.

Per node, the code sweeps the saddle point ``t`` rather than solving for it at each ``x``: it
evaluates ``cdf(t=t)`` and ``partial_expectation(t=t, tail="upper")`` and interpolates onto a
common loss grid. Given ``z`` the loss is a lattice variable with an atom at zero, and the
continuous formulas fail far below its conditional mean, but those losses lie far below the
VaR levels of interest.

The exact loss distribution is computed on the same quadrature nodes: given ``z`` the loss
has integer values, and its probability function follows by adding one obligor at a time (the
recursion behind the binomial expansion method of Huang et al., Appendix A). The loss is
integer valued, so the VaR and ES depend on their exact definitions, while the saddle point
approximation treats the loss as continuous. The exact columns give ``E[L | L >= VaR]`` and the
coherent discrete ES of Kwok and Zheng (2018), (5.23),
``(E[L 1{L >= VaR}] + VaR (q - P(L < VaR))) / (1 - q)``. They differ by 0.5-4%, and the saddle
point ES lies between them at all three levels, 0.1% above ``E[L | L >= VaR]`` at 99%. So does
Kwok and Zheng's, except at 99%, where it is 0.6% below both.

References: Kwok and Zheng (2018), Saddlepoint Approximation Methods in Financial Engineering,
Section 5.2; Huang, Oosterlee and van der Weide (2007), Higher-order saddlepoint
approximations in the Vasicek portfolio credit loss model; Glasserman (2006), Measuring
marginal risk contributions in credit portfolios; Martin (2006), The saddlepoint method and
portfolio optionalities.
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as sps

import spapprox as spa

plt.close("all")

exposures = np.array([1, 4, 9, 16, 25.0])
n_each, p, rho = 20, 0.01, 0.5

# Gauss-Hermite nodes and weights for the standard normal factor
z, wz = np.polynomial.hermite_e.hermegauss(128)
wz = wz / wz.sum()
keep = wz > 1e-16
z, wz = z[keep], wz[keep]
pz = sps.norm.cdf((sps.norm.ppf(p) - np.sqrt(rho) * z) / np.sqrt(1 - rho))

# Saddle point sweep, the same for every node, and the common loss grid
t = np.concatenate([-np.geomspace(5, 1e-4, 150), np.geomspace(1e-4, 2, 300)])
x_grid = np.linspace(0, exposures.sum() * n_each, 11001)
sf = np.zeros_like(x_grid)
tail = {"Martin": np.zeros_like(x_grid), "BW": np.zeros_like(x_grid)}
pmf = np.zeros(int(exposures.sum()) * n_each + 1)  # exact loss distribution
for pj, wj in zip(pz, wz):
    f = np.zeros_like(pmf)
    f[0] = 1
    for e in np.repeat(exposures.astype(int), n_each):  # add one obligor at a time
        f[e:], f[:e] = (1 - pj) * f[e:] + pj * f[:-e], (1 - pj) * f[:e]
    pmf += wj * f
    cgf = sum(e * spa.binomial(n=n_each, p=pj) for e in exposures[1:])
    cgf = cgf + exposures[0] * spa.binomial(n=n_each, p=pj)
    approx = spa.UnivariateSaddlePointApprox(cgf)
    x = cgf.dK(t)
    sf_j = 1 - np.asarray(approx.cdf(t=t))
    pe_j = {b: np.asarray(approx.partial_expectation(t=t, tail="upper", backend=b)) for b in tail}
    ok = np.isfinite(x) & np.isfinite(sf_j) & np.isfinite(pe_j["Martin"]) & np.isfinite(pe_j["BW"])
    sf += wj * np.interp(x_grid, x[ok], sf_j[ok], left=1, right=0)
    for b in tail:
        tail[b] += wj * np.interp(x_grid, x[ok], pe_j[b][ok], left=cgf.dK0, right=0)

loss = np.arange(pmf.size)
cdf = np.cumsum(pmf)


def exact_var_es(q):
    """Exact VaR, E[L | L >= VaR] and the coherent ES (5.23) of Kwok and Zheng (2018)."""
    var = np.searchsorted(cdf, q)
    upper = (loss * pmf)[var:].sum()
    return var, upper / pmf[var:].sum(), (upper + var * (q - cdf[var - 1])) / (1 - q)


# Kwok and Zheng (2018), Table 5.1: VaR (saddle point), ES (5.22a), ES (Monte Carlo)
kwok = {
    0.99: (194.47, 311.77, 312.34),
    0.95: (60.430, 145.44, 145.75),
    0.9: (27.948, 93.277, 93.316),
}
above = x_grid >= 5  # the cdf is monotone there
print(
    f"{'q':>5} {'VaR':>8} {'ES':>8} {'ES BW':>8} {'exact':>6} {'ES >=':>8} {'(5.23)':>8}"
    f" | {'Kwok VaR':>8} {'ES':>8} {'ES MC':>8}"
)
for q, (kv, kes, kmc) in kwok.items():
    var = np.interp(-(1 - q), -sf[above], x_grid[above])
    es = {b: np.interp(var, x_grid, tail[b]) / (1 - q) for b in tail}
    v_ex, es_ge, es_at = exact_var_es(q)
    print(
        f"{q:5.2f} {var:8.2f} {es['Martin']:8.2f} {es['BW']:8.2f} {v_ex:6d}"
        f" {es_ge:8.2f} {es_at:8.2f}"
        f" | {kv:8.2f} {kes:8.2f} {kmc:8.2f}"
    )

fig, ax = plt.subplots(facecolor="w")
ax.semilogy(loss, 1 - cdf, label="Exact")
ax.semilogy(x_grid[above], sf[above], "--", label="Saddle point, conditional on Z")
ax.set_xlim(0, 600)
ax.set_ylim(1e-4, 1)
ax.set_xlabel("Loss")
ax.set_ylabel("P(L > x)")
ax.set_title("Vasicek credit portfolio loss")
ax.legend()
plt.show()
