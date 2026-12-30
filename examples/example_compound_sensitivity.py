"""
How fragile is the tail of a yearly loss to claims that the model leaves out?

The yearly loss is a compound sum S = Y_1 + ... + Y_N, with N ~ Poisson(2) claims of size
Y ~ gamma(2). Suppose a small fraction eps of the claims has size x instead. Then P(S > s) changes by
about eps * tau(s), with tau the derivative that Gatto (2018), The stability of the aggregate loss
distribution, Risks 6(3), 91, calls the stability of S. ``spa.compound_sensitivity`` computes it from
two tail probabilities.

The figure is his Figure 1, for x = 1, 2, 5 and 10, with exact values from a sum over N. (He states the
rate 3 for the claims, but his numbers are those for rate 1, as used here.)
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as sps

import spapprox as spa

lam, a = 2.0, 2.0
count, severity = spa.poisson(lam), spa.gamma(a=a)
n = np.arange(80)


def tail(s, extra=0):
    """P(Y_1 + ... + Y_{N + extra} > s) exactly, the sum over the values of N."""
    shape = a * (n + extra)
    sf = np.where(shape > 0, sps.gamma.sf(s, np.maximum(shape, 1e-300)), float(s < 0))
    return np.sum(sps.poisson.pmf(n, lam) * sf)


def exact_sensitivity(s, x):
    """For a Poisson count the sum of the other claims has the distribution of S itself."""
    return lam * (tail(s - x) - tail(s, extra=1))


s0 = 14.75
print(f"P(S > {s0}) = {tail(s0):.4f}\n")
print(f"{'x':>4} {'exact':>9} {'order 1':>9} {'order 2':>9}")
for x in [1.0, 2.0, 5.0, 10.0]:
    first, second = (
        spa.compound_sensitivity(count, severity, s0, x=x, order=order) for order in (1, 2)
    )
    print(f"{x:4.0f} {exact_sensitivity(s0, x):9.4f} {first:9.4f} {second:9.4f}")

eps = 1e-3
change = eps * spa.compound_sensitivity(count, severity, s0, x=10.0, order=2)
print(f"\nOne claim in 1000 of size 10 raises P(S > {s0}) by {change / tail(s0):.1%}")

s = np.linspace(0.5, 25, 99)
fig, ax = plt.subplots()
ax.plot(s, [tail(v) for v in s], "k--", label="P(S > s)")
for x in [1.0, 2.0, 5.0, 10.0]:
    line = ax.plot(
        s, spa.compound_sensitivity(count, severity, s, x=x, order=2), label=f"x = {x:g}"
    )
    ax.plot(s[::4], [exact_sensitivity(v, x) for v in s[::4]], ".", color=line[0].get_color())
ax.set_xlabel("s")
ax.set_title("Sensitivity of the tail to claims of size x (dots: exact)")
ax.legend()
plt.show()
