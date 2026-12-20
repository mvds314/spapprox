#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Two lines of business with common claims: joint losses and risk contributions.

An insurer has two lines. Some events hit only one line, others (a storm, say) cause a claim in
both. The numbers of claims ``(N_1, N_2)`` are bivariate Poisson, ``N_j = M_0 + M_j`` with
``M_0`` the number of common events, and the claim sizes are independent gamma variables. The
losses ``S_j``, the sums of the ``N_j`` claims in line ``j``, have the joint cgf
``K_N(K_{Y_1}(t_1), K_{Y_2}(t_2))``, ``spa.compound`` with a multivariate count.

From that one cgf follow

- the joint cdf ``P(S_1 <= x_1, S_2 <= x_2)``, with the bivariate approximation,
- the VaR and expected shortfall of the total ``S_1 + S_2``, with ``cgf.ldot([1, 1])``,
- and the contribution of each line to both.

Given the counts the losses are independent gamma variables. With equal scales, the total is
gamma too, and ``S_1`` is a beta distributed share of it. So the exact values are sums over the
counts. The probability of a year without claims in a line is at most about 6e-6 here, so the atoms at
zero do not matter.

References: Martin, Thompson and Browne (2001), VAR: who contributes and how much?; Tasche
(2008), Capital allocation to business units and sub-portfolios: the Euler principle.
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize as spo
import scipy.stats as sps

import spapprox as spa

plt.close("all")

mu = np.array([4.0, 12.0, 8.0])  # common events, line 1 only, line 2 only
a, scale = np.array([2.0, 5.0]), 0.5  # gamma claim sizes with means 1 and 2.5

count = spa.bivariate_poisson(mu)
cgf = spa.compound(count, [spa.gamma(a=ai, scale=scale) for ai in a])
approx = spa.BivariateSaddlePointApprox(cgf)
total = spa.UnivariateSaddlePointApprox(cgf.ldot(np.ones(2)))
print(f"Means {cgf.dK0.round(3)}, correlation {cgf.cor[0, 1]:.3f}")

# Exact values: sums over the counts
m = np.arange(60)
pmf = [sps.poisson.pmf(m, mi) for mi in mu]
m0, m1, m2 = np.meshgrid(m, m, m, indexing="ij")
p = np.einsum("i,j,k->ijk", *pmf)
keep = (p > 1e-16) & (m0 + m1 + m2 > 0)
p = p[keep]
A = np.array([(m0 + m1)[keep] * a[0], (m0 + m2)[keep] * a[1]])  # gamma shapes of S_1 and S_2
A_tot = A.sum(axis=0)


def exact_joint_cdf(x1, x2):
    shape = m[:, None] + m[None, :]
    F = []
    for j, x in enumerate((x1, x2)):
        cdf = np.where(shape > 0, sps.gamma.cdf(x, np.maximum(shape, 1) * a[j], scale=scale), 1)
        F.append(cdf @ pmf[j + 1])
    return np.sum(pmf[0] * F[0] * F[1])


def exact_sf(x):
    return np.sum(p * sps.gamma.sf(x, A_tot, scale=scale))


def exact_var(q):
    return spo.brentq(lambda x: exact_sf(x) - (1 - q), 1e-3, 1e3)


def exact_var_contributions(x):
    """E[S_j | S_1 + S_2 = x]"""
    f = p * sps.gamma.pdf(x, A_tot, scale=scale)
    return x * (A / A_tot) @ f / f.sum()


def exact_es_contributions(x):
    """E[S_j | S_1 + S_2 >= x]"""
    return (A * scale) @ (p * sps.gamma.sf(x, A_tot + 1, scale=scale)) / exact_sf(x)


print("\nJoint cdf P(S_1 <= x_1, S_2 <= x_2), x_j at z standard deviations from the mean")
print(f"{'z_1':>5} {'z_2':>5} {'exact':>9} {'KL':>9} {'product':>9}")
sd = np.sqrt(cgf.variance)
for z in [(-1.5, -1.5), (-1, 1), (0.5, 0.5), (1, 1), (2, 2)]:
    x = cgf.dK0 + sd * np.array(z)
    product = approx[0].cdf(x=x[0]) * approx[1].cdf(x=x[1])  # as if independent
    print(
        f"{z[0]:5.1f} {z[1]:5.1f} {exact_joint_cdf(*x):9.5f} "
        f"{approx.cdf(x=x, backend='KL'):9.5f} {product:9.5f}"
    )

print("\nThe total loss, and the contributions of the two lines")
print(
    f"{'q':>6} {'':>7} {'VaR':>8} {'line 1':>8} {'line 2':>8} {'ES':>8} {'line 1':>8} {'line 2':>8}"
)
qs = np.array([0.9, 0.95, 0.99, 0.995, 0.999])
for q in qs:
    x = exact_var(q)
    vc, ec = exact_var_contributions(x), exact_es_contributions(x)
    print(f"{q:6.3f} {'exact':>7} {x:8.3f} {vc[0]:8.3f} {vc[1]:8.3f} ", end="")
    print(f"{ec.sum():8.3f} {ec[0]:8.3f} {ec[1]:8.3f}")
    x = float(total.ppf(q))
    vc = approx.var_contributions(x=x, order=2)
    ec = approx.es_contributions(x=x, order=2)
    print(f"{'':6} {'saddle':>7} {x:8.3f} {vc[0]:8.3f} {vc[1]:8.3f} ", end="")
    print(f"{ec.sum():8.3f} {ec[0]:8.3f} {ec[1]:8.3f}")

# Joint density, and the share of line 2 in the VaR
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
ax = axs[0]
s1 = np.linspace(2, cgf.dK0[0] + 3.5 * sd[0], 22)
s2 = np.linspace(5, cgf.dK0[1] + 3.5 * sd[1], 22)
grid = np.array([[x1, x2] for x2 in s2 for x1 in s1])
dens = np.asarray(approx.pdf(x=grid, normalize_pdf=False)).reshape(len(s2), len(s1))
ax.contour(s1, s2, dens, levels=8)
ax.plot(*cgf.dK0, "k+", label="mean")
ax.set_xlabel("$S_1$")
ax.set_ylabel("$S_2$")
ax.set_title("Joint density of the two line losses")
ax.legend()

ax = axs[1]
x = np.linspace(total.cgf.dK0, exact_var(0.9999), 25)
ax.plot(x, [exact_var_contributions(xi)[1] / xi for xi in x], "k", label="exact")
ax.plot(x, approx.var_contributions(x=x, order=2)[:, 1] / x, "--", label="saddle point, order 2")
ax.set_xlabel("$x$")
ax.set_ylabel("$E[S_2 | S_1 + S_2 = x] / x$")
ax.set_title("Share of line 2 in a total loss of $x$")
ax.legend()
fig.tight_layout()
plt.show()
