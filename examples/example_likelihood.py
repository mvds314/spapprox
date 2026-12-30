"""
Fit a model to data by maximum likelihood with the saddle point density, then compute its tail.

The yearly loss of an insurer is a compound Poisson sum S = Y_1 + ... + Y_N, with N ~ Poisson(lam)
claims of size Y ~ gamma(a, scale). We see the yearly totals only, not the number of claims. The
density of S is an infinite sum, but its cgf is one line. So the saddle point density replaces the
likelihood: a year without claims has probability exp(-lam), and the other years the density of S
given N > 0, times 1 - exp(-lam).

The shape a = 2 is taken as known, as the totals hardly identify it next to lam and scale. Here the
exact likelihood can be computed too, by summing over N, for comparison.

The idea of a likelihood from a cgf with parameters is that of the R package saddlepoint, Oketch,
Fewster and Goodman (2026), A general framework for computation and estimation using the
saddlepoint approximation, arXiv:2607.17464.
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize as spo
import scipy.stats as sps
from scipy.special import logsumexp

import spapprox as spa

a, lam_true, scale_true = 2.0, 3.0, 1.5
rng = np.random.default_rng(1)
counts = rng.poisson(lam_true, size=200)
data = np.array([rng.gamma(a * n, scale_true) if n > 0 else 0.0 for n in counts])
losses, zeros = data[data > 0], np.sum(data == 0)


def nll_saddlepoint(theta, order):
    """Minus the saddle point log-likelihood, as a function of the logs of lam and scale."""
    lam, scale = np.exp(theta)
    cgf = spa.compound_poisson(lam, spa.gamma(a=a, scale=scale), given_positive=True)
    approx = spa.UnivariateSaddlePointApprox(cgf)
    logf = approx.logpdf(losses, normalize_pdf=False, order=order)
    return zeros * lam - len(losses) * np.log(-np.expm1(-lam)) - np.sum(logf)


def nll_exact(theta):
    lam, scale = np.exp(theta)
    n = np.arange(1, 60)[:, None]
    logf = logsumexp(sps.poisson(lam).logpmf(n) + sps.gamma(a * n, scale=scale).logpdf(losses), 0)
    return zeros * lam - np.sum(logf)


def fit(nll):
    """The estimates, and their standard errors from the numerical Hessian of ``nll``."""
    start = np.log([2.0, data.mean() / (2.0 * a)])
    res = spo.minimize(nll, start, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-9})
    h, e = 1e-3, np.eye(2)
    hessian = [
        [
            sum(
                si * sj * nll(res.x + h * (si * e[i] + sj * e[j]))
                for si in (1, -1)
                for sj in (1, -1)
            )
            / (4 * h**2)
            for j in range(2)
        ]
        for i in range(2)
    ]
    # Standard errors on the log scale are relative errors
    return np.exp(res.x), np.exp(res.x) * np.sqrt(np.diag(np.linalg.inv(hessian)))


print(f"{len(data)} years, {zeros} without claims; true lam {lam_true}, scale {scale_true}\n")
print(f"{'':>20} {'lam':>8} {'(se)':>8} {'scale':>8} {'(se)':>8}")
fits = {
    "exact": fit(nll_exact),
    "saddle point": fit(lambda theta: nll_saddlepoint(theta, order=1)),
    "saddle point order 2": fit(lambda theta: nll_saddlepoint(theta, order=2)),
}
for name, (est, se) in fits.items():
    print(f"{name:>20} {est[0]:8.4f} {se[0]:8.4f} {est[1]:8.4f} {se[1]:8.4f}")

# The same cgf gives the tail of the fitted model
lam, scale = fits["saddle point order 2"][0]
model = spa.MixtureSaddlePointApprox.from_compound(spa.poisson(lam), spa.gamma(a=a, scale=scale))
print(f"\n{'q':>6} {'VaR':>8} {'ES':>8}")
for q in [0.9, 0.99, 0.999]:
    print(f"{q:6.3f} {model.ppf(q, order=2):8.2f} {model.expected_shortfall(q, order=2):8.2f}")

lams = np.linspace(0.75, 1.3, 40) * fits["exact"][0][0]
log_scale = np.log(fits["exact"][0][1])
fig, ax = plt.subplots()
for label, nll, style in [
    ("Exact", nll_exact, "k"),
    ("Saddle point", lambda theta: nll_saddlepoint(theta, 1), "--"),
    ("Saddle point, order 2", lambda theta: nll_saddlepoint(theta, 2), ":"),
]:
    values = -np.array([nll([np.log(v), log_scale]) for v in lams])
    ax.plot(lams, values - values.max(), style, label=label)
ax.set_xlabel(r"$\lambda$")
ax.set_ylabel("Log-likelihood minus its maximum")
ax.set_title("Log-likelihood of the claim rate, at the fitted scale")
ax.legend()
plt.show()
