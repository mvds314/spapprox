#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Partial expectation and expected shortfall of a quadratic portfolio with one risk factor.

Broda and Paolella (2011), Section 32.6: a short position in slightly in-the-money European
calls close to expiry, with a single standard normal risk factor ``S``, has the delta-gamma
loss ``Q = S + S^2``. A single risk factor is the worst case for the saddle point
approximation, whose accuracy improves with the number of factors.

The expected shortfall ``ES_q = E[Q | Q > VaR_q]`` needs the partial expectation
``E[Q 1{Q > x}]``. ``partial_expectation`` gives the first-order approximation of Martin (2006)
and the Butler and Wood (2004) version, ``backend="BW"``; ``expected_shortfall`` combines either
with the VaR from ``ppf``. Here ``Q`` is a shifted noncentral chi-square, so everything is also
known exactly. As in the paper, Butler-Wood is far more accurate than Martin's first-order
formula: its ES is within 1%, Martin's within about 10%.

The left panel reproduces the relative error of Fig. 32.3 (right), the right panel the ES of
Fig. 32.4 (right).

References: Broda and Paolella (2011), Saddlepoint approximations: a review and some new
applications, Sections 32.3 and 32.6; Martin (2006), The saddlepoint method and portfolio
optionalities; Butler and Wood (2004), Saddlepoint approximation for moment generating
functions of truncated random variables.
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize as spo
import scipy.stats as sps

import spapprox as spa

plt.close("all")

loss = spa.quadratic_form(np.array([[1.0]]), b=[1.0])  # Q = S^2 + S
approx = spa.UnivariateSaddlePointApprox(loss)


def exact_cdf(x):
    d = np.sqrt(1 + 4 * x)
    return sps.norm.cdf((-1 + d) / 2) - sps.norm.cdf((-1 - d) / 2)


def exact_partial_expectation(x):
    """E[Q 1{Q <= x}]: integrate (s + s^2) phi(s) between the roots of s^2 + s = x."""
    d = np.sqrt(1 + 4 * np.asanyarray(x, dtype=float))

    def antiderivative(s):
        return sps.norm.cdf(s) - (1 + s) * sps.norm.pdf(s)

    return antiderivative((-1 + d) / 2) - antiderivative((-1 - d) / 2)


mean = loss.mean  # E[Q] = 1
x = np.linspace(0.05, 10, 200)
exact = exact_partial_expectation(x)

print(f"{'q':>6} {'VaR':>8} {'ES exact':>9} {'Martin':>8} {'BW':>8}")
qs = np.array([0.9, 0.95, 0.99, 0.995, 0.999])
es_exact = []
for q in qs:
    var = spo.brentq(lambda v: exact_cdf(v) - q, -0.25, 100)
    es_exact.append((mean - exact_partial_expectation(var)) / (1 - q))
es_martin = approx.expected_shortfall(qs, backend="Martin")
es_bw = approx.expected_shortfall(qs, backend="BW")
for row in zip(qs, approx.ppf(qs), es_exact, es_martin, es_bw):
    print("{:6.3f} {:8.3f} {:9.3f} {:8.3f} {:8.3f}".format(*row))

fig, axs = plt.subplots(1, 2, figsize=(11, 4), facecolor="w")
ax = axs[0]
for backend, label in [("Martin", "Martin (32.19)"), ("BW", "Butler-Wood (32.20)")]:
    pe = approx.partial_expectation(x=x, backend=backend)
    ax.plot(x, 100 * (pe - exact) / (mean - exact), label=label)
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("x")
ax.set_ylabel("% relative error")
ax.set_title(r"Partial expectation $E[Q 1_{Q\leq x}]$")
ax.legend()

ax = axs[1]
qs = np.linspace(0.9, 0.999, 40)
es_exact = []
for q in qs:
    var = spo.brentq(lambda v: exact_cdf(v) - q, -0.25, 100)
    es_exact.append((mean - exact_partial_expectation(var)) / (1 - q))
ax.plot(qs, es_exact, "k", label="Exact")
ax.plot(qs, approx.expected_shortfall(qs, backend="Martin"), "--", label="Martin")
ax.plot(qs, approx.expected_shortfall(qs, backend="BW"), ":", label="Butler-Wood")
ax.set_xlabel("q")
ax.set_ylabel(r"ES$_q$")
ax.set_title("Expected shortfall")
ax.legend()
plt.tight_layout()
plt.show()
