#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Loss distribution, VaR and expected shortfall of a CreditRisk+ portfolio.

In CreditRisk+ obligor ``i`` defaults with Poisson intensity
``p_i (w_i0 + sum_m w_im X_m)``, given independent gamma sector factors ``X_m`` with mean 1 and
variance ``sigma_m^2``, and loses its exposure ``v_i`` on each default. The loss is a sum of
independent compound sums, a compound Poisson idiosyncratic part and a compound negative
binomial per sector, and ``spa.creditrisk_plus`` builds its cgf that way. With integer exposures
the loss is a lattice variable with span 1.

The portfolio here has 200 obligors in two sectors, with exposures 1 to 20 and default
probabilities from 0.2% to 3%. The exact loss distribution follows from the probability
generating function (Kwok and Zheng (2018), (5.8)) on the unit circle and an inverse FFT, which
is cleaner than Panjer's recursion, as that becomes unstable far in the tail.

The script prints the VaR and the expected shortfall at three levels. VaR is the lattice
quantile, the smallest loss ``v`` with ``P(L <= v) >= q``. The exact ES is the coherent one of
Acerbi and Tasche (2002), Kwok and Zheng (2018), (5.23),
``(E[L 1{L >= v}] - v (q - P(L < v))) / (1 - q)``. The saddle point ES comes five ways: the
continuous formulas of Martin (2006) and Butler and Wood (2004), Martin's at second order, and
Gordy's (2004) with the lattice correction, at first and second order. Gordy's writes
``E[L 1{L >= v}]`` as ``mu P(L~ >= v)``, with ``L~`` the size-biased loss
(``spa.size_biased``), so the coherent ES needs only lattice tail probabilities.

The first-order VaR is one unit low at 95% and 99%: there the exact tail probability at the
VaR is only 1.2-1.4% above ``1 - q``, and the saddle point tail is about 2% low. The
second-order VaR is exact at both. Butler and Wood's ES and Martin's at second order are within
0.3% of the exact one, Gordy's lattice ES within 1.4% (0.8% at second order), and Martin's
first-order ES is 2.6-4% high. Gordy's form is the one that carries over to a lattice VaR, and
to the conditional Vasicek model of ``example_credit_portfolio_es.py``.

The last part allocates the risk to the obligors: the VaR contributions ``E[L_i | L = v]`` and
the ES contributions ``E[L_i | L >= v]`` at the 99% VaR ``v``, from the tilted means of
``spa.creditrisk_plus_tilted_mean`` (Gordy (2002), Kim and Kim (2015)). The exact ones come
from the same FFT, with ``v_i p_i z^{v_i} (w_i0 + sum_m w_im c_m(z))`` times the pgf. The
contributions add up to ``v`` and to ``E[L | L >= v]`` of the same approximation. Order 2 cuts
the largest error over the obligors about tenfold, to 1.8% (VaR) and 1.2% (ES);
``backend="Gordy"`` (not shown, about 35 ms per obligor) beats order 1 but not order 2.

Finally, correlated sectors: with ``background_var`` the sector factors share a common gamma
factor with mean 1 and that variance (a compound gamma model, see ``spa.creditrisk_plus``), so
every pair of sectors has that covariance. The table shows how the second-order lattice VaR
and the coherent ES (the sum of the contributions of ``es_contributions(q=..., delta=1)``) grow
with it.

References: Credit Suisse First Boston (1997), CreditRisk+; Gordy (2002), Saddlepoint
approximation of CreditRisk+; Gordy (2004), Saddlepoint approximation, in CreditRisk+ in the
Banking Industry; Kwok and Zheng (2018), Saddlepoint Approximation Methods in Financial
Engineering, Sections 5.1.1 and 5.2.
"""

import matplotlib.pyplot as plt
import numpy as np

import spapprox as spa

plt.close("all")

n = 200
i = np.arange(n)
exposures = 1 + (7 * i) % 20
pd = 0.002 + 0.028 * ((3 * i) % 11) / 10
loadings = np.column_stack([0.6 * (i < 120), 0.7 * (i >= 80)])  # obligors 80-119 in both
loadings[(i >= 80) & (i < 120)] = [0.4, 0.4]
sector_var = np.array([1.2, 0.6])


def creditrisk_plus_pmf(size=2**14):
    """Exact loss distribution on 0, ..., size - 1 from the pgf and an inverse FFT."""
    z = np.exp(-2j * np.pi * np.arange(size) / size)
    zv = z[:, None] ** exposures[None, :]
    w0 = 1 - loadings.sum(1)
    logF = zv @ (w0 * pd) - w0 @ pd
    for m, s2 in enumerate(sector_var):
        mu = loadings[:, m] @ pd
        Q = s2 * mu / (1 + s2 * mu)
        logF = logF + (np.log1p(-Q) - np.log(1 - Q * (zv @ (loadings[:, m] * pd)) / mu)) / s2
    return np.fft.ifft(np.exp(logF)).real


pmf = creditrisk_plus_pmf()
cdf = np.cumsum(pmf)
loss = np.arange(pmf.size)

cgf = spa.creditrisk_plus(exposures, pd, loadings, sector_var)
approx = spa.UnivariateSaddlePointApprox(cgf)
print(f"Mean loss {float(cgf.dK0):.3f} (exact {loss @ pmf:.3f})")

levels = [0.95, 0.99, 0.999]
print(
    f"{'q':>6} {'VaR':>5} {'o2':>5} {'exact':>5} | {'ES':>7} {'Martin':>7} {'BW':>7} {'order 2':>7}"
    f" {'Gordy':>7} {'G. o2':>7}"
)
for q in levels:
    v = np.searchsorted(cdf, q)
    es = ((loss * pmf)[v:].sum() - v * (q - cdf[v - 1])) / (1 - q)
    sp = [
        approx.expected_shortfall(q, backend="Martin"),
        approx.expected_shortfall(q, backend="BW"),
        approx.expected_shortfall(q, order=2),
        approx.expected_shortfall(q, backend="Gordy", delta=1),
        approx.expected_shortfall(q, backend="Gordy", delta=1, order=2),
    ]
    print(
        f"{q:6.3f} {approx.ppf(q, delta=1):5.0f} {approx.ppf(q, delta=1, order=2):5.0f}"
        f" {v:5d} | {es:7.2f} "
        + " ".join(f"{e:7.2f}" for e in sp)
    )

x = np.arange(0, 400, 4)
with np.errstate(all="ignore"):
    sf = 1 - np.asarray(approx.cdf(x=x, delta=1))
    sf2 = 1 - np.asarray(approx.cdf(x=x, delta=1, order=2))



def creditrisk_plus_contributions(size=2**14):
    """Exact E[L_i 1{L = l}], shape (size, n), from the FFT of the tilted-mean numerator."""
    z = np.exp(-2j * np.pi * np.arange(size) / size)
    zv = z[:, None] ** exposures[None, :]
    w0 = 1 - loadings.sum(1)
    logF = zv @ (w0 * pd) - w0 @ pd
    S = np.broadcast_to(w0, zv.shape).astype(complex)
    for m, s2 in enumerate(sector_var):
        mu = loadings[:, m] @ pd
        Q = s2 * mu / (1 + s2 * mu)
        Pm = zv @ (loadings[:, m] * pd) / mu
        logF = logF + (np.log1p(-Q) - np.log(1 - Q * Pm)) / s2
        S = S + (Q / (s2 * mu) / (1 - Q * Pm))[:, None] * loadings[:, m]
    G = (exposures * pd) * zv * S * np.exp(logF)[:, None]
    return np.fft.ifft(G, axis=0).real


num = creditrisk_plus_contributions()
v99 = int(np.searchsorted(cdf, 0.99))
exact_var = num[v99] / pmf[v99]
exact_es = num[v99:].sum(axis=0) / pmf[v99:].sum()
tm = spa.creditrisk_plus_tilted_mean(exposures, pd, loadings, sector_var)
var_c = {o: approx.var_contributions(x=v99, tilted_mean=tm, order=o) for o in (1, 2)}
es_c = {o: approx.es_contributions(x=v99, tilted_mean=tm, order=o, delta=1) for o in (1, 2)}
print(f"\nContributions at the 99% VaR {v99}: largest relative error over the obligors")
print(f"{'':>6} {'VaR':>7} {'ES':>7}   sum of ES contributions (exact {exact_es.sum():.2f})")
for o in (1, 2):
    e1 = np.max(np.abs(var_c[o] / exact_var - 1))
    e2 = np.max(np.abs(es_c[o] / exact_es - 1))
    print(f"order {o} {e1:7.1%} {e2:7.1%}   {es_c[o].sum():.2f}")

print("\nCorrelated sectors: a common background factor with variance s0")
print(f"{'s0':>5} {'VaR 99%':>8} {'ES 99%':>8}")
for s0 in (0.0, 0.25, 0.5):
    args = (exposures, pd, loadings, sector_var)
    bg = spa.UnivariateSaddlePointApprox(spa.creditrisk_plus(*args, background_var=s0))
    tm_bg = spa.creditrisk_plus_tilted_mean(*args, background_var=s0)
    var99 = bg.ppf(0.99, delta=1, order=2)
    es99 = bg.es_contributions(q=0.99, tilted_mean=tm_bg, order=2, delta=1).sum()
    print(f"{s0:5.2f} {var99:8.0f} {es99:8.2f}")

fig, ax = plt.subplots(facecolor="w")
ax.plot(exact_es, es_c[1], "x", label="order 1")
ax.plot(exact_es, es_c[2], "+", label="order 2")
lim = [0, 1.05 * exact_es.max()]
ax.plot(lim, lim, "k", lw=0.5)
ax.set_xlabel(r"exact $E[L_i \mid L \geq \mathrm{VaR}_{0.99}]$")
ax.set_ylabel("saddle point")
ax.set_title("Expected shortfall contributions, 200 obligors")
ax.legend()

fig, ax = plt.subplots(facecolor="w")
ax.semilogy(loss, 1 - cdf, label="Exact (FFT)")
ax.semilogy(x, sf, "--", label="Saddle point, lattice")
ax.semilogy(x, sf2, ":", label="Saddle point, lattice, order 2")
ax.set_xlim(0, 400)
ax.set_ylim(1e-6, 1)
ax.set_xlabel("Loss")
ax.set_ylabel("P(L > x)")
ax.set_title("CreditRisk+ portfolio loss")
ax.legend()
plt.show()
