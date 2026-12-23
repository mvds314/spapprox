#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproduces the printed numbers of Kuonen (2001), "Computer-intensive statistical methods:
saddlepoint approximations with applications in bootstrap and robust inference", EPFL thesis
2449. The thesis uses the Barndorff-Nielsen form of the cdf, ``backend="BN"``.

1. Test for no effect (Section 3.5.1, Table 3.5): does the catch score in the Great Barrier Reef
   data depend on the bottom depth? The p-value P(T > t) of the pseudo-likelihood ratio test is
   the tail probability of a quadratic form, see ``example_test_no_effect.py``. The exact
   p-values and the relative errors of both approximations match the thesis, which prints the
   errors of the saddle point approximation without their sign.
2. Power of that test (Tables 3.6 and 3.7). The thesis reports a power of about 0.95 for every
   error standard deviation eta, even 0.0001. That is one minus the level of the test: the
   fraction of samples without an effect which the test does not reject. The power goes from
   about 0.06 at eta = 4 to 1 at eta = 0.25.
3. Test for linearity (Section 3.5.2, Table 3.8): is the catch score linear in the longitude?
   The residuals e have covariance V = L L^T, so P(e^T U e > 0) follows from the eigenvalues of
   L^T U L. Pearson's approximation needs traces of U V only, and matches the thesis. The exact
   and saddle point columns of the thesis do not match, but with L U L^T instead they do, within
   1e-5: the Cholesky factor was transposed. The correct p-values are smaller, by a
   factor of almost 8 at h = 0.2, which strengthens the verdict of the thesis (not linear).
4. Coupon collector's problem (Chapter 4, Tables 4.3 to 4.5), see
   ``example_coupon_collector.py``. The saddle point values match, also for 92,378 coupons. The
   exact 97.5% quantiles of Table 4.5 are too high; they are quantiles at 97.51%.
5. Huber's estimates of location for skewed distributions (Table 7.3), by numerical integration
   instead of a sample of 10^6 draws.
6. Coverage of studentized bootstrap confidence intervals (Table 7.4), for the mean and Huber's
   proposal 2. The script takes the number of samples per row as an argument; the default of 50
   only shows that it runs. With 1000 samples (about 20 minutes), coverage in % at nominal
   90 / 95, with standard errors 0.9 / 0.7 in both studies:

     ===========  ===========  ===========  ===========  ===========
     data, n      mean         thesis       proposal 2   thesis
     ===========  ===========  ===========  ===========  ===========
     normal, 20   89.2 / 95.0  89.7 / 94.5  90.0 / 95.9  90.5 / 95.7
     normal, 40   90.1 / 93.9  91.2 / 95.1  88.8 / 95.0  89.6 / 95.3
     t3, 10       86.3 / 92.0  86.5 / 93.5  87.5 / 92.6  90.9 / 94.7
     t3, 15       87.2 / 92.4  85.6 / 92.9  86.2 / 92.5  89.3 / 94.9
     t5, 20       87.8 / 93.0  87.8 / 93.5  89.6 / 95.2  91.4 / 95.6
     t5, 40       87.6 / 94.2  90.4 / 94.8  88.5 / 93.7  89.9 / 94.4
     mixture, 20  95.3 / 98.3  83.6 / 91.6  67.7 / 74.1  89.9 / 96.2
     mixture, 40  93.6 / 97.3  86.0 / 92.2  75.2 / 79.0  89.4 / 94.5
     ===========  ===========  ===========  ===========  ===========

   The mean agrees for the normal and t distributions. Proposal 2 is lower for t3, by about
   twice the standard error of the difference. The mixture 0.8 N(0, 1) + 0.2 N(10, 1) does not
   agree, for either statistic.

Tables 3.2 to 3.4 (18 quadratic forms) are in ``tests/test_quadratic_form.py`` and partly in
``example_quadratic_form.py``. Chapters 5 and 6 only have figures; see
``example_bootstrap_outlier.py``, ``example_studentized_bootstrap.py`` and
``example_studentized_huber.py``. ``docs/kuonen2001_reproduction.md`` lists all differences.

Data: Poiner et al. (1997), The effects of prawn trawling in the far northern section of the
Great Barrier Reef, CSIRO; Bowman and Azzalini (1997), Applied smoothing techniques for data
analysis. Obtained from OzDASL, http://www.statsci.org/data/oz/reef.html. Both subsamples are from the closed zone: 1993, with known depth, for the depth, and 1992 for the
longitude.
"""

import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import scipy.integrate as spi
import scipy.optimize as spo
import scipy.stats as sps
from scipy.special import gammaln

import spapprox as spa

plt.close("all")
n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 50

# fmt: off
depth = np.array([
    11, 9, 6, 21, 19, 17, 6, 24, 18, 20, 23, 29, 27, 27, 34, 32, 33, 36, 33, 32, 26, 29, 31,
    33, 33, 42, 18, 18, 40, 18, 27, 36, 42, 32, 28, 26, 28, 31, 37, 23, 31, 35,
])
score_1993 = np.array([
    1.54921, 1.43321, 1.47654, 1.79877, 1.69361, 0.1443, 2.02831, 1.31032, 1.31033, 1.62,
    1.82646, 1.83026, 1.44237, 0.98929, 1.50541, 1.41495, 0.99294, 0.78779, 1.61349, 1.40901,
    1.85408, 1.50759, 1.36588, 1.79746, 0.89268, -0.30103, -0.30103, 0.65952, 0.76462, 0.67362,
    -0.30103, 0.46765, -0.30103, -0.02823, -0.30103, 1.15337, -0.30103, -0.30103, 0.59093,
    0.83288, -0.30103, -0.30103,
])
longitude = np.array([
    142.88, 142.89, 142.91, 142.93, 142.97, 142.98, 142.98, 143, 143.02, 143.02, 143.02,
    143.05, 143.06, 143.06, 143.1, 143.1, 143.11, 143.13, 143.14, 143.15, 143.18, 143.18,
    143.21, 143.21, 143.25, 143.27, 143.35, 143.41, 143.42, 143.52, 143.56, 143.59, 143.64,
    143.64, 143.66, 143.71, 143.78, 143.79, 143.82, 143.87, 143.89, 143.93,
])
score_1992 = np.array([
    0.18235, 2.05702, 0.90181, 1.45626, 1.93157, 1.75211, 1.68343, 1.95323, 0.86164, 1.44659,
    1.44434, 1.4406, 1.74185, 0.88506, 1.042, 1.67624, 1.7286, 1.37675, 1.52753, 0.89995,
    1.36306, 1.83052, 1.53996, 1.85491, 1.49429, 1.58437, -0.06402, 0.44825, -0.13984, 0.2669,
    0.11688, -0.30103, -0.30103, -0.30103, 0.2574, -0.30103, -0.30103, -0.28204, -0.30103,
    0.01814, -0.30103, -0.30103,
])
# fmt: on


def smoother(x, h):
    """Local linear smoothing matrix S with a normal kernel: the fit at x is S @ y."""
    d = x - x[:, None]
    w = np.exp(-((d / h) ** 2) / 2)
    a0, a1, a2 = ((w * d**r).sum(axis=1, keepdims=True) for r in range(3))
    return w * (a2 - a1 * d) / (a0 * a2 - a1**2)


def residual_maker(*columns):
    """V = I - P, with P the projection on the columns."""
    Q = np.linalg.qr(np.column_stack(columns))[0]
    return np.eye(len(Q)) - Q @ Q.T


def rss_matrix(x, h):
    """C, with y^T C y the residual sum of squares of the smooth fit."""
    R = np.eye(len(x)) - smoother(x, h)
    return R.T @ R


def tail(M):
    """P(eps^T M eps > 0), exact, by the saddle point and by Pearson's three moments."""
    lam = np.linalg.eigvalsh(M)
    lam = lam[np.abs(lam) > 1e-10 * np.abs(lam).max()]
    approx = spa.UnivariateSaddlePointApprox(spa.weighted_chi2(lam))
    k1, k2, k3 = (c * np.sum(lam**r) for r, c in ((1, 1), (2, 2), (3, 8)))
    a, df = abs(k3) / (4 * k2), 8 * k2**3 / k3**2
    return (
        spa.imhof_sf(0.0, lam, tol=1e-9),
        float(approx.cdf(x=0, tail="upper", backend="BN")),
        sps.chi2.sf(df - k1 / a, df),
    )


# --- 1. Table 3.5: test for no effect ----------------------------------------------------------
# h: exact p-value, relative error (%) of Pearson's and of the saddle point approximation
table_3_5 = {
    3: (0.0604, 5.433, 0.028), 5: (0.0633, 7.737, 0.135), 7: (0.0516, 7.545, 0.019),
    9: (0.0407, 6.765, 0.738), 11: (0.0334, 5.890, 1.192), 13: (0.0289, 4.867, 1.288),
    15: (0.0258, 4.164, 0.240), 17: (0.0234, 3.460, 1.431),
}  # fmt: skip
n = len(depth)
V0 = residual_maker(np.ones(n))
print("Table 3.5: p-value of no effect of depth; relative errors in %")
print(f"{'':3} {'exact':^15} {'Pearson, error':^15} {'saddle, error':^15}")
print(f"{'h':>3}" + 3 * f" {'here':>7} {'thesis':>7}")
for h, (p, err_pearson, err_saddle) in table_3_5.items():
    C = rss_matrix(depth, h)
    t = score_1993 @ V0 @ score_1993 / (score_1993 @ C @ score_1993) - 1
    exact, saddle, pearson = tail(V0 @ (np.eye(n) - (1 + t) * C) @ V0)
    print(
        f"{h:3d} {exact:7.4f} {p:7.4f} {100 * (pearson / exact - 1):7.3f} {err_pearson:7.3f}"
        f" {100 * (saddle / exact - 1):7.3f} {err_saddle:7.3f}"
    )

# --- 2. Tables 3.6 and 3.7: the power of the test ----------------------------------------------
h = 5
table_3_6 = {4: 0.956, 2: 0.934, 1: 0.940, 0.5: 0.934, 0.25: 0.948, 0.1: 0.950, 0.0001: 0.944}
C = rss_matrix(depth, h)
fit = smoother(depth, h) @ score_1993
critical = spo.brentq(
    lambda t: tail(V0 @ (np.eye(n) - (1 + t) * C) @ V0)[1] - 0.05, 0.01, 10, xtol=1e-6
)
eps = np.random.default_rng(0).standard_normal((5000, n))


def rejected(Y):
    """Fraction of the rows of Y for which the test rejects at the 5% level."""
    T = np.sum((Y @ V0) * Y, axis=1) / np.sum((Y @ C) * Y, axis=1) - 1
    return np.mean(T > critical)


print(f"\nTable 3.6, h = {h}: power of the test at 5%; {1 - rejected(eps):.3f} of the samples")
print("without an effect are not rejected")
print(f"{'eta':>7} {'power':>6} {'thesis':>7}")
for eta, power in table_3_6.items():
    print(f"{eta:7g} {rejected(fit + eta * eps):6.3f} {power:7.3f}")


# --- 3. Table 3.8: test for linearity ----------------------------------------------------------
def cholesky(V, tol=1e-9):
    """Lower triangular L with L L^T = V, for a singular V: a zero pivot gives a zero column."""
    L = np.zeros_like(V)
    for j in range(len(V)):
        pivot = V[j, j] - L[j] @ L[j]
        if pivot > tol:
            L[j:, j] = (V[j:, j] - L[j:] @ L[j]) / np.sqrt(pivot)
    return L


# h: exact, Pearson, saddle point
table_3_8 = {
    0.02: (0.11289, 0.11838, 0.11288), 0.04: (0.00905, 0.01756, 0.00905),
    0.06: (0.00351, 0.00633, 0.00351), 0.08: (0.00305, 0.00374, 0.00305),
    0.10: (0.00427, 0.00284, 0.00427), 0.12: (0.00612, 0.00225, 0.00613),
    0.14: (0.00824, 0.00178, 0.00826), 0.16: (0.01096, 0.00144, 0.01099),
    0.18: (0.01474, 0.00119, 0.01476), 0.20: (0.02006, 0.00102, 0.02006),
}  # fmt: skip
n = len(longitude)
V1 = residual_maker(np.ones(n), longitude - longitude.mean())
L = cholesky(V1)
trace = []
print("\nTable 3.8: p-value of linearity in the longitude")
print(f"{'':4} {'Pearson':^15} | {'correct, L^T U L':^15} | {'L U L^T':^15} | {'thesis':^15}")
print(f"{'h':>4} {'here':>7} {'thesis':>7}" + 3 * f" | {'exact':>7} {'saddle':>7}")
for h, (p, p_pearson, p_saddle) in table_3_8.items():
    C = rss_matrix(longitude, h)
    t = score_1992 @ V1 @ score_1992 / (score_1992 @ C @ score_1992) - 1
    U = np.eye(n) - (1 + t) * C
    exact, saddle, pearson = tail(L.T @ U @ L)
    exact_t, saddle_t, _ = tail(L @ U @ L.T)
    trace.append((h, exact, saddle, exact_t, p))
    print(
        f"{h:4.2f} {pearson:7.5f} {p_pearson:7.5f} | {exact:7.5f} {saddle:7.5f}"
        f" | {exact_t:7.5f} {saddle_t:7.5f} | {p:7.5f} {p_saddle:7.5f}"
    )


# --- 4. Chapter 4: coupon collector's problem --------------------------------------------------
def coupon_cgf(n):
    """The cgf of 1 + sum(spa.geometric(k / n) for k in range(1, n)), with vectorized sums: n is
    large here. exp(-t) - q is written as p + expm1(-t), as t is of order 1 / n."""
    p = np.arange(1, n + 1) / n
    q = 1 - p

    def z(t):
        return q / (p + np.expm1(-np.asarray(t, dtype=float)[..., None]))

    return spa.UnivariateCumulantGeneratingFunction(
        K=lambda t: -np.log1p(np.expm1(-np.asarray(t, dtype=float)[..., None]) / p).sum(axis=-1),
        dK=lambda t: n + z(t).sum(axis=-1),
        d2K=lambda t: (z(t) * (1 + z(t))).sum(axis=-1),
        d3K=lambda t: (z(t) * (1 + z(t)) * (1 + 2 * z(t))).sum(axis=-1),
        domain=spa.Domain(l=-np.log1p(-1 / n)),
    )


def coupon_exact(n, w):
    """P(W <= w) by inclusion and exclusion, for w of at least about n log n."""
    i = np.arange(1, min(n, 200))
    log_terms = gammaln(n + 1) - gammaln(i + 1) - gammaln(n - i + 1) + w * np.log1p(-i / n)
    return 1 + np.sum((-1.0) ** i * np.exp(log_terms))


def quantile(cdf, alpha, lo, hi):
    """The smallest integer w in (lo, hi] with cdf(w) >= alpha."""
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if cdf(mid) >= alpha else (mid, hi)
    return hi


def coupon_saddle(n):
    approx = spa.UnivariateSaddlePointApprox(coupon_cgf(n))
    return lambda w: float(approx.cdf(x=w + 0.5, backend="BN"))


print("\nChapter 4: P(W <= 1900) with 365 coupons")
print(f"  saddle point {coupon_saddle(365)(1900):.7f} (thesis 0.1338624), ", end="")
print(f"exact {coupon_exact(365, 1900):.4f} (0.1323)")

print("\nTable 4.3: 10 coupons")
table_4_3 = {
    "10-19": (0.1732, 0.1754), "20-29": (0.4216, 0.4237), "30-39": (0.2483, 0.2458),
    "40-49": (0.1004, 0.0989), "50-59": (0.0366, 0.0363), ">= 60": (0.0199, 0.0200),
}  # fmt: skip
saddle = coupon_saddle(10)
w = [19, 29, 39, 49, 59]
rows = [np.diff([0, *(f(v) for v in w), 1]) for f in (lambda v: coupon_exact(10, v), saddle)]
print(
    f"{'':6} {'exact':^15} {'saddle point':^15}\n{'draws':6}" + 2 * f" {'here':>7} {'thesis':>7}"
)
for (name, ref), exact, sp in zip(table_4_3.items(), *rows):
    print(f"{name:6} {exact:7.4f} {ref[0]:7.4f} {sp:7.4f} {ref[1]:7.4f}")

print("\nTables 4.4 and 4.5: resamples needed for the exact bootstrap distribution")
# n: {alpha: (exact, saddle point)}
table_4_4 = {
    1716: {0.9: (16638, 16612), 0.95: (17873, 17856), 0.975: (19093, 19078), 0.99: (20669, 20676)},
    6435: {0.9: (70909, 70811), 0.95: (75540, 75476), 0.975: (80106, 80059), 0.99: (86028, 86054)},
    24310: {
        0.9: (300199, 299830), 0.95: (317698, 317459),
        0.975: (334983, 334770), 0.99: (357321, 357420),
    },
    92378: {
        0.9: (1264096, 1262691), 0.95: (1330592, 1329679),
        0.975: (1396194, 1395467), 0.99: (1481162, 1481536),
    },
}  # fmt: skip
print(f"{'':6} {'':6} {'exact':^17} {'saddle point':^17}")
print(f"{'n':>6} {'alpha':>6}" + 2 * f" {'here':>8} {'thesis':>8}")
for n, ref in table_4_4.items():
    saddle = coupon_saddle(n)
    lo, hi = int(n * np.log(n)), int(n * (np.log(n) + 10))
    for alpha, (exact, sp) in ref.items():
        print(
            f"{n:6d} {alpha:6.3f} {quantile(lambda v: coupon_exact(n, v), alpha, lo, hi):8d}"
            f" {exact:8d} {quantile(saddle, alpha, lo, hi):8d} {sp:8d}"
        )

# --- 5. Table 7.3: Huber's estimates at a distribution -----------------------------------------
k = 1.345
gamma = sps.chi2.cdf(k**2, 3) + k**2 * sps.chi2.sf(k**2, 1)  # E psi_k(X)^2, X ~ N(0, 1): 0.71


def functionals(cdf, pdf, lo):
    """Huber's location with scale 1, with the MAD as the scale, and proposal 2, for a density
    on (lo, inf)."""

    def e_psi(theta, sigma, r):
        """E psi_k((X - theta) / sigma)^r"""
        a, b = theta - k * sigma, theta + k * sigma
        middle = spi.quad(lambda x: ((x - theta) / sigma) ** r * pdf(x), max(a, lo), b)[0]
        return middle + k**r * (1 - cdf(b) + (-1) ** r * cdf(a))

    median = spo.brentq(lambda x: cdf(x) - 0.5, 0, 50)
    mad = spo.brentq(lambda u: cdf(median + u) - cdf(median - u) - 0.5, 1e-6, 50)
    mad = mad / sps.norm.ppf(0.75)
    fixed = [spo.brentq(lambda th: e_psi(th, s, 1), 0, 10) for s in (1, mad)]
    prop2 = spo.root(
        lambda v: [e_psi(v[0], np.exp(v[1]), 1), e_psi(v[0], np.exp(v[1]), 2) - gamma],
        [median, np.log(mad)],
    ).x[0]
    return *fixed, prop2


def folded(dist):
    return lambda x: np.where(x > 0, 2 * dist.cdf(x) - 1, 0.0), lambda x: 2 * dist.pdf(x)


table_7_3 = {
    "chi2_5": ((sps.chi2(5).cdf, sps.chi2(5).pdf), (4.40066, 4.66068, 4.66507)),
    "folded t7": (folded(sps.t(7)), (0.85309, 0.80164, 0.80028)),
    "folded normal": (folded(sps.norm), (0.78570, 0.74423, 0.74099)),
}
print("\nTable 7.3: Huber's location at a skewed distribution")
print(f"{'':14} {'scale 1':^15} {'MAD':^15} {'proposal 2':^15}")
print(f"{'':14}" + 3 * f" {'here':>7} {'thesis':>7}")
for name, ((cdf, pdf), ref) in table_7_3.items():
    print(
        f"{name:14}"
        + "".join(f" {a:7.5f} {b:7.5f}" for a, b in zip(functionals(cdf, pdf, 0), ref))
    )

# --- 6. Table 7.4: coverage of bootstrap-t intervals ------------------------------------------
warnings.filterwarnings("ignore", message="The exponent has several minima")


def mixture_sample(rng, n):
    return np.where(rng.random(n) < 0.8, rng.normal(size=n), rng.normal(10, 1, n))


def mixture_cdf(x):
    return 0.8 * sps.norm.cdf(x) + 0.2 * sps.norm.cdf(x, 10)


def mixture_pdf(x):
    return 0.8 * sps.norm.pdf(x) + 0.2 * sps.norm.pdf(x, 10)


# The thesis calls the mixture symmetric, which it is not; the true values are the mean and the
# functional of proposal 2
mixture = (mixture_sample, 2.0, functionals(mixture_cdf, mixture_pdf, -np.inf)[2])
normal = (lambda rng, n: rng.normal(size=n), 0, 0)
t3 = (lambda rng, n: rng.standard_t(3, n), 0, 0)
t5 = (lambda rng, n: rng.standard_t(5, n), 0, 0)
# (name, n): (sampler, true mean, true proposal 2), mean at 90 / 95%, proposal 2 at 90 / 95%
table_7_4 = {
    ("normal", 20): (normal, (89.7, 94.5), (90.5, 95.7)),
    ("normal", 40): (normal, (91.2, 95.1), (89.6, 95.3)),
    ("t3", 10): (t3, (86.5, 93.5), (90.9, 94.7)),
    ("t3", 15): (t3, (85.6, 92.9), (89.3, 94.9)),
    ("t5", 20): (t5, (87.8, 93.5), (91.4, 95.6)),
    ("t5", 40): (t5, (90.4, 94.8), (89.9, 94.4)),
    ("mixture", 20): (mixture, (83.6, 91.6), (89.9, 96.2)),
    ("mixture", 40): (mixture, (86.0, 92.2), (89.4, 94.5)),
}


def coverage(p):
    """Coverage in % of the 90% and 95% intervals from the p-values F(z_0), (7.2.7)."""
    p = np.asarray(p)
    p = p[np.isfinite(p)]
    return [100 * np.mean((p >= a) & (p <= 1 - a)) for a in (0.05, 0.025)]


rng = np.random.default_rng(2001)
se = [100 * np.sqrt(c * (1 - c) / n_samples) for c in (0.9, 0.95)]
print(f"\nTable 7.4: coverage in % at nominal 90 / 95, {n_samples} samples per row, standard")
print(f"errors {se[0]:.1f} / {se[1]:.1f} (thesis: 1000 samples, 0.9 / 0.7)")
print(f"{'':12} {'mean':^27} {'proposal 2':^27}")
print(f"{'':12}" + 2 * f" {'here':^13} {'thesis':^13}")
for (name, n), ((draw, mean, prop2), *ref) in table_7_4.items():
    p_mean, p_prop2 = [], []
    for _ in range(n_samples):
        x = draw(rng, n)
        sb = spa.StudentizedMeanSaddlePointApprox(x)
        p_mean.append(sb.cdf((sb.xbar - mean) / sb.s))
        # As the thesis: the number of observations within k scale units fixed, and Temme's cdf
        try:
            hb = spa.StudentizedHuberSaddlePointApprox(x, k=k, count="fixed")
            p_prop2.append(hb.cdf((hb.theta - prop2) / hb.se, backend="temme"))
        except ValueError:  # fewer than two observations within k scale units
            p_prop2.append(np.nan)
    print(f"{name:8} {n:3d}", end="")
    for p, r in zip((p_mean, p_prop2), ref):
        ours = coverage(p)
        print(f" {ours[0]:5.1f} / {ours[1]:5.1f} {r[0]:5.1f} / {r[1]:5.1f}", end="")
    print()

# --- The significance traces, Figures 3.2 and 3.5 -----------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), facecolor="w")
hs = np.linspace(2.5, 20, 36)
n = len(depth)
p = []
for h in hs:
    C = rss_matrix(depth, h)
    t = score_1993 @ V0 @ score_1993 / (score_1993 @ C @ score_1993) - 1
    p.append(tail(V0 @ (np.eye(n) - (1 + t) * C) @ V0))
exact, saddle, pearson = np.array(p).T
ax = axs[0]
ax.plot(hs, exact, "k", label="Exact (Imhof)")
ax.plot(hs, saddle, "--", label="Saddle point")
ax.plot(hs, pearson, ":", label="Pearson, three moments")
ax.axhline(0.05, color="k", lw=0.5)
ax.set_title("No effect of depth (Figure 3.2)")
ax = axs[1]
hs, exact, saddle, exact_t, thesis = np.array(trace).T
ax.plot(hs, exact, "k", label="Exact (Imhof)")
ax.plot(hs, saddle, "--", label="Saddle point")
ax.plot(hs, exact_t, color="0.6", label=r"Exact, with $LUL^T$")
ax.plot(hs, thesis, "x", color="0.4", label="Thesis")
ax.set_yscale("log")
ax.set_title("Linear in the longitude (Figure 3.5)")
for ax in axs:
    ax.set_xlabel("Smoothing parameter h")
    ax.set_ylabel("p-value")
    ax.legend()
fig.tight_layout()
plt.show()
