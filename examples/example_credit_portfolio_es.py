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
coherent discrete ES of Acerbi and Tasche (2002), Kwok and Zheng (2018), (5.23),
``(E[L 1{L >= VaR}] - VaR (q - P(L < VaR))) / (1 - q)``. They differ by 0.1-2.4%, and the
saddle point ES is within 0.2% of the coherent one at all three levels. Kwok and Zheng's is
0.7% below it at 99%, 0.4% at 95% and 0.1% at 90%.

The second table is Kwok and Zheng's Table 5.2, Example 2 of Huang et al. (2007): 100 obligors
with exposures 1, 2, ..., 100, default probability 0.1 and asset correlation 0.2. There the
expected shortfall is Gordy's, (5.33): ``E[L 1{L > x} | Z] = mu(Z) P(L~ > x | Z)``, with ``L~``
the size-biased loss of ``spa.size_biased`` and ``mu(Z)`` the conditional mean, so the tail
expectation is a tail probability too. The VaR is (5.32), as above. The saddle point VaR and ES
are within 0.01% of the exact values. Kwok and Zheng's are up to 0.2% lower, and so is their
Monte Carlo column, so their simulation seems not to match the stated model exactly.

The last table gives the VaR and ES contributions of one obligor per exposure class at the 99%
VaR, with ``MixtureSaddlePointApprox.var_contributions`` and ``es_contributions``: the loss is a
mixture over the factor nodes, and numerator and density are averaged over the factor (Huang
et al., 2007). The VaR contributions are within 1% of the exact ones, the lattice ES
contributions within 0.01%. At the 95% VaR the exact VaR contributions jump by a factor two
from one loss value to the next, as few obligors default there; the saddle point gives their
smooth trend.

References: Kwok and Zheng (2018), Saddlepoint Approximation Methods in Financial Engineering,
Section 5.2; Acerbi and Tasche (2002), On the coherence of expected shortfall; Gordy (2004),
Saddlepoint approximation, in CreditRisk+ in the Banking Industry; Huang, Oosterlee and van der Weide (2007), Higher-order saddlepoint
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
    return var, upper / pmf[var:].sum(), (upper - var * (q - cdf[var - 1])) / (1 - q)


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



def bernoulli_sum(v, p):
    """The cgf of sum_i v_i B_i, with independent B_i ~ Bernoulli(p), with four derivatives."""
    logit = np.log(p) - np.log1p(-p)

    def cumulant(t, k):  # sum_i v_i^k kappa_k(B_i) under the tilt t
        w = 1 / (1 + np.exp(-(np.multiply.outer(np.asarray(t, dtype=float), v) + logit)))
        kappa = [w, w * (1 - w), w * (1 - w) * (1 - 2 * w), w * (1 - w) * (1 - 6 * w * (1 - w))]
        return (kappa[k - 1] * v**k).sum(-1)

    return spa.UnivariateCumulantGeneratingFunction(
        lambda t: np.logaddexp(np.log1p(-p), np.log(p) + np.multiply.outer(t, v)).sum(-1),
        dK=lambda t: cumulant(t, 1),
        d2K=lambda t: cumulant(t, 2),
        d3K=lambda t: cumulant(t, 3),
        d4K=lambda t: cumulant(t, 4),
    )


def gordy_var_es(v, p, rho, levels, nodes=64):
    """VaR (5.32) and Gordy's ES (5.33) in the Vasicek model, averaged over the factor."""
    z, wz = np.polynomial.hermite_e.hermegauss(nodes)
    wz = wz / wz.sum()
    pz = sps.norm.cdf((sps.norm.ppf(p) - np.sqrt(rho) * z) / np.sqrt(1 - rho))
    grid = np.linspace(0, v.sum(), 20001)
    sf, tail = np.zeros_like(grid), np.zeros_like(grid)
    t = np.concatenate([-np.geomspace(2, 1e-5, 200), np.geomspace(1e-5, 1, 400)])
    for pj, wj in zip(pz[wz > 1e-16], wz[wz > 1e-16]):
        cgf = bernoulli_sum(v, pj)
        # P(L > x | z) and E[L 1{L > x} | z] = mu(z) P(L~ > x | z), on the grid
        for out, c, factor in ((sf, cgf, 1.0), (tail, spa.size_biased(cgf), cgf.dK0)):
            x = np.asarray(c.dK(t))
            with np.errstate(all="ignore"):
                s = 1 - np.asarray(spa.UnivariateSaddlePointApprox(c).cdf(t=t))
            ok = np.isfinite(x) & np.isfinite(s)
            out += wj * factor * np.interp(grid, x[ok], s[ok], left=1, right=0)
    var = np.array([np.interp(-(1 - q), -sf, grid) for q in levels])
    return var, np.interp(var, grid, tail) / (1 - np.asarray(levels))


def exact_tables(v, p, rho, levels, nodes=128):
    """Exact lattice VaR and coherent ES (5.23), adding one obligor at a time per node."""
    z, wz = np.polynomial.hermite_e.hermegauss(nodes)
    wz = wz / wz.sum()
    pz = sps.norm.cdf((sps.norm.ppf(p) - np.sqrt(rho) * z) / np.sqrt(1 - rho))
    pmf = np.zeros(int(v.sum()) + 1)
    for pj, wj in zip(pz, wz):
        f = np.zeros_like(pmf)
        f[0] = 1
        for e in v.astype(int):
            f[e:], f[:e] = (1 - pj) * f[e:] + pj * f[:-e], (1 - pj) * f[:e]
        pmf += wj * f
    c, loss = np.cumsum(pmf), np.arange(pmf.size)
    var = np.searchsorted(c, levels)
    es = [((loss * pmf)[k:].sum() - k * (q - c[k - 1])) / (1 - q) for k, q in zip(var, levels)]
    return var, np.array(es)


# Kwok and Zheng (2018), Table 5.2: VaR (5.32), VaR MC, ES (5.33), ES MC
kwok52 = {
    0.99: (2080.75, 2079.96, 2427.47, 2427.55),
    0.95: (1428.64, 1428.51, 1826.93, 1827.26),
    0.9: (1126.03, 1125.88, 1543.95, 1544.08),
}
levels = list(kwok52)
v52 = np.arange(1, 101.0)
var52, es52 = gordy_var_es(v52, 0.1, 0.2, levels)
var_ex, es_ex = exact_tables(v52, 0.1, 0.2, levels)
print("\nTable 5.2: exposures 1, ..., 100, p = 0.1, rho = 0.2")
print(
    f"{'q':>5} {'VaR':>8} {'ES':>8} {'exact':>6} {'(5.23)':>8}"
    f" | {'Kwok VaR':>8} {'VaR MC':>8} {'ES':>8} {'ES MC':>8}"
)
for i, (q, (kv, kvmc, kes, kesmc)) in enumerate(kwok52.items()):
    print(
        f"{q:5.2f} {var52[i]:8.2f} {es52[i]:8.2f} {var_ex[i]:6d} {es_ex[i]:8.2f}"
        f" | {kv:8.2f} {kvmc:8.2f} {kes:8.2f} {kesmc:8.2f}"
    )



def bernoulli_tilted_mean(v, p):
    """Tilted means v_i P~(B_i = 1) of the obligor losses of bernoulli_sum, three derivatives."""
    logit = np.log(p) - np.log1p(-p)

    def derivative(k):
        def g(s):
            w = 1 / (1 + np.exp(-(np.multiply.outer(np.asarray(s, dtype=float), v) + logit)))
            kappa = [w, w * (1 - w), w * (1 - w) * (1 - 2 * w), w * (1 - w) * (1 - 6 * w * (1 - w))]
            return kappa[k] * v ** (k + 1)

        return g

    return [derivative(k) for k in range(4)]


# VaR and ES contributions of the Table 5.1 portfolio, one obligor per exposure class: the loss
# as a mixture over the factor nodes, numerators and densities averaged over the factor
v51 = np.repeat(exposures, n_each)
mix = spa.MixtureSaddlePointApprox([bernoulli_sum(v51, pj) for pj in pz], wz)
tms = [bernoulli_tilted_mean(v51, pj) for pj in pz]
classes = np.arange(0, v51.size, n_each)
num = np.zeros((pmf.size, classes.size))  # exact E[X_i 1{L = x}], adding one obligor at a time
for pj, wj in zip(pz, wz):
    for c, i in enumerate(classes):
        f = np.zeros(pmf.size)
        f[0] = 1
        for e in np.delete(v51, i).astype(int):
            f[e:], f[:e] = (1 - pj) * f[e:] + pj * f[:-e], (1 - pj) * f[:e]
        e = int(v51[i])
        num[e:, c] += wj * v51[i] * pj * f[:-e]
x99 = int(np.searchsorted(cdf, 0.99))
rows = {
    "VaR contribution, saddle point": mix.var_contributions(x99, tms, order=2)[classes],
    "VaR contribution, exact": num[x99] / pmf[x99],
    "ES contribution, saddle point": mix.es_contributions(x99, tms, order=2, delta=1)[classes],
    "ES contribution, exact": num[x99:].sum(axis=0) / pmf[x99:].sum(),
}
print(f"\nTable 5.1 portfolio, contributions of one obligor at the 99% VaR {x99}")
print(f"{'exposure':>32}" + "".join(f"{e:>9.0f}" for e in exposures))
for name, row in rows.items():
    print(f"{name:>32}" + "".join(f"{r:9.4f}" for r in row))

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
