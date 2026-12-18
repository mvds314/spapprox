#!/usr/bin/env python3
"""
Speed and robustness of spapprox against saddlepoint-expansions (Broda and Kan), see
``docs/saddlepoint_expansions_comparison.md`` for the results and their reading.

saddlepoint-expansions is not a dependency of spapprox; install it to run this script:

    pip install saddlepoint-expansions==0.3.0
    python -u benchmarks/compare_saddlepoint_expansions.py

It takes about 25 minutes, nearly all of it in the multivariate cases with numerical
derivatives. It compares tail probabilities against exact values (scipy, or one-dimensional integrals),
for

1. univariate gamma and noncentral chi-square variables, deep into both tails, where the
   saddle point approaches the bound of the domain of the cgf (right tail) or runs off to
   minus infinity (left tail);
2. the upper orthant probability of a bivariate common component model, from weak to strong
   dependence;
3. the conditional tail probability in the same model.

spapprox is run twice: with the exact derivatives of its factories, and with ``K`` alone,
so that the derivatives are numerical (numdifftools, the default). saddlepoint-expansions
always differentiates ``K`` by Taylor-mode automatic differentiation.
"""

import time
import warnings

import numpy as np
import scipy.stats as sps
from scipy.integrate import quad

import saddlepoint_expansions as se
import spapprox as spa

warnings.simplefilter("ignore")


ERRORS = {}


def timed(f):
    """``(value, seconds)``; the value is NaN if ``f`` raises, and the error is recorded. A
    NaN result ("fail" in the tables) is not an error."""
    t0 = time.perf_counter()
    try:
        y = f()
    except Exception as e:
        key = f"{type(e).__name__}: {e}"[:120]
        ERRORS[key] = ERRORS.get(key, 0) + 1
        y = np.nan
    return y, time.perf_counter() - t0


def rel(a, b):
    a = np.asarray(a, dtype=float)
    return np.where(np.isfinite(a), np.abs(a / b - 1), np.nan)


def fmt(e):
    return "   fail" if not np.isfinite(e) else f"{e:7.1e}"


# 1. Univariate tails


def univariate_cases():
    """(name, analytic spapprox cgf, K-only spapprox cgf, their cgf, scipy distribution)."""
    a, df, nc = 3.0, 5.0, 10.0
    return [
        (
            "gamma(3)",
            spa.gamma(a=a),
            spa.UnivariateCumulantGeneratingFunction(
                lambda t: -a * np.log(1 - t), domain=spa.Domain(l=1)
            ),
            se.gamma_cgf(a),
            sps.gamma(a),
        ),
        (
            "ncx2(5, 10)",
            spa.noncentral_chi2(df=df, nc=nc),
            spa.UnivariateCumulantGeneratingFunction(
                lambda t: -df / 2 * np.log(1 - 2 * t) + nc * t / (1 - 2 * t),
                domain=spa.Domain(l=0.5),
            ),
            se.ncx2_cgf(df, nc),
            sps.ncx2(df, nc),
        ),
    ]


def ours_tail(cgf, x, lower, order):
    """Our tail probability at one point: the cdf, or one minus it."""
    F = float(spa.UnivariateSaddlePointApprox(cgf).cdf(x=x, order=order))
    return F if lower else 1 - F


def theirs_tail(K, x, lower, order):
    return float(se.tailprob(K, x, order=order, lower=lower)["F"][order - 1])


def univariate_accuracy():
    print("1. Univariate tail probabilities: relative error against scipy")
    print("   ours: LR order 1 / order 2 (exact derivatives), order 1 / 2 (numerical, K only)")
    print("   theirs: orders 1 / 2 of their tail expansion")
    head = f"{'':>13} {'tail':>5} {'P':>7} {'x':>8} | {'o1':>7} {'o2':>7} {'num o1':>7}"
    print(head + f" {'num o2':>7} | {'o1':>7} {'o2':>7}")
    for name, exact_cgf, num_cgf, K, dist in univariate_cases():
        for lower, probs in ((True, (1e-2, 1e-4, 1e-8, 1e-12)), (False, (1e-2, 1e-4, 1e-8))):
            for p in probs:
                x = float(dist.ppf(p) if lower else dist.isf(p))
                errs = [
                    rel(timed(lambda c=c, o=o: ours_tail(c, x, lower, o))[0], p)
                    for c in (exact_cgf, num_cgf)
                    for o in (1, 2)
                ]
                errs += [rel(timed(lambda o=o: theirs_tail(K, x, lower, o))[0], p) for o in (1, 2)]
                row = f"{name:>13} {'lower' if lower else 'upper':>5} {p:7.0e} {x:8.3g} |"
                row += " ".join(fmt(e) for e in errs[:4]) + " | "
                print(row + " ".join(fmt(e) for e in errs[4:]))
        # Beyond 1e-16 one minus the cdf is lost to rounding; theirs computes P(X >= x)
        for p in (1e-20, 1e-40):
            x = float(dist.isf(p))
            ours = timed(lambda: ours_tail(exact_cgf, x, False, 2))[0]
            theirs = timed(lambda: theirs_tail(K, x, False, 2))[0]
            print(
                f"{name:>13} upper {p:7.0e} {x:8.3g} | ours o2 1 - cdf = {ours:.1e}, "
                f"theirs o2 rel. error {fmt(rel(theirs, p))}"
            )
    print()


def univariate_speed(n=100):
    print(f"1b. Univariate speed: cdf at {n} points between the 0.1% and 99.9% quantiles")
    print(f"{'':>13} | {'ours x':>8} {'ours x 1x1':>10} {'ours t':>8} {'ours fit':>8}", end="")
    print(f" {'num x':>8} | {'theirs':>8}   (seconds)")
    for name, exact_cgf, num_cgf, K, dist in univariate_cases():
        xs = dist.ppf(np.linspace(1e-3, 1 - 1e-3, n))
        approx = spa.UnivariateSaddlePointApprox(exact_cgf)
        ref = dist.cdf(xs)
        times, errs = [], []
        # x given: vectorized root finding; one point per call; t given; fitted saddle points
        y, s = timed(lambda: spa.UnivariateSaddlePointApprox(exact_cgf).cdf(x=xs))
        times.append(s), errs.append(np.nanmax(rel(y, ref)))
        y, s = timed(lambda: [approx.cdf(x=x) for x in xs])
        times.append(s), errs.append(np.nanmax(rel(y, ref)))
        ts = approx.cgf.dK_inv(xs)
        y, s = timed(lambda: approx.cdf(t=ts))
        times.append(s), errs.append(np.nanmax(rel(y, ref)))

        def fitted():
            a = spa.UnivariateSaddlePointApprox(exact_cgf)
            a.fit_saddle_point_eqn()
            return a.cdf(x=xs)

        y, s = timed(fitted)
        times.append(s), errs.append(np.nanmax(rel(y, ref)))
        y, s = timed(lambda: spa.UnivariateSaddlePointApprox(num_cgf).cdf(x=xs))
        times.append(s), errs.append(np.nanmax(rel(y, ref)))
        y, s = timed(lambda: [theirs_tail(K, x, True, 1) for x in xs])
        times.append(s), errs.append(np.nanmax(rel(y, ref)))
        print(f"{name:>13} | " + " ".join(f"{t:8.3f}" for t in times[:5]) + f" | {times[5]:8.3f}")
        print(f"{'max rel err':>13} | " + " ".join(fmt(e)[-8:].rjust(8) for e in errs[:5]), end="")
        print(f" | {fmt(errs[5]):>8}")
    print()


# 2. and 3. Bivariate common component model: Q_j = X_j + X_0, X_i ~ chi2(m_i)


def common_component(m):
    """Exact-derivative and K-only spapprox cgfs, and theirs, of (Q_1, Q_2)."""
    exact = spa.MultivariateCumulantGeneratingFunction.from_univariate(
        *[spa.chi2(df=mi) for mi in m]
    ).ldot([[1.0, 0, 1], [0, 1, 1]])

    def K(t):
        t = np.asarray(t, dtype=float)
        t1, t2 = t[..., 0], t[..., 1]
        return -(m[0] * np.log(1 - 2 * t1) + m[1] * np.log(1 - 2 * t2)) / 2 - m[2] / 2 * np.log(
            1 - 2 * (t1 + t2)
        )

    dom = spa.Domain(dim=2, B=np.array([[1.0, 0], [0, 1], [1, 1]]), b=np.full(3, 0.5))
    num = spa.MultivariateCumulantGeneratingFunction(K, dim=2, domain=dom)
    return exact, num, se.common_component_cgf(list(m))


def exact_orthant(m, x):
    """P(Q_1 >= x_1, Q_2 >= x_2), integrating over X_0."""
    f0 = sps.chi2(m[2]).pdf
    S1, S2 = sps.chi2(m[0]).sf, sps.chi2(m[1]).sf

    def g(z):
        return f0(z) * S1(x[0] - z) * S2(x[1] - z)

    lo = min(x)
    a = quad(g, 0, lo, limit=200, epsabs=0, epsrel=1e-12)[0]
    b = quad(g, lo, max(x), limit=200, epsabs=0, epsrel=1e-12)[0]
    return a + b + sps.chi2(m[2]).sf(max(x))


def exact_conditional(m, x1, x2):
    """P(Q_1 >= x_1 | Q_2 = x_2)."""
    f0, f2, S1 = sps.chi2(m[2]).pdf, sps.chi2(m[1]).pdf, sps.chi2(m[0]).sf
    opts = {"limit": 200, "epsabs": 0, "epsrel": 1e-12}
    num = quad(lambda z: f0(z) * f2(x2 - z) * S1(x1 - z), 0, x2, **opts)[0]
    den = quad(lambda z: f0(z) * f2(x2 - z), 0, x2, **opts)[0]
    return num / den


def corr(m):
    return m[2] / np.sqrt((m[0] + m[2]) * (m[1] + m[2]))


MODELS = [(4.0, 4.0, 1.0), (4.0, 4.0, 16.0), (2.0, 2.0, 38.0)]


def orthant():
    print("2. Upper orthant P(Q1 >= x, Q2 >= x): relative error against the exact integral")
    print("   ours: KL (Kolassa and Li) and Kolassa, exact derivatives and numerical (K only)")
    print("   theirs: their orthant expansion, orders 1 and 2. Seconds per point in brackets")
    print(f"{'rho':>5} {'P':>8} {'x':>6} | {'KL':>14} {'Kolassa':>14} {'KL num':>14}", end="")
    print(f" | {'o1':>14} {'o2':>14}")
    for m in MODELS:
        marg = sps.chi2(m[0] + m[2])
        for pm in (1e-1, 1e-3, 1e-6):
            x = float(marg.isf(pm))
            p = exact_orthant(m, (x, x))
            exact_cgf, num_cgf, K = common_component(m)
            cells = []
            for cgf, backend in ((exact_cgf, "KL"), (exact_cgf, "Kolassa"), (num_cgf, "KL")):
                approx = spa.BivariateSaddlePointApprox(cgf)
                y, s = timed(
                    lambda a=approx, b=backend: float(
                        a.cdf(x=np.array([x, x]), tail="upper", backend=b)
                    )
                )
                cells.append(f"{fmt(rel(y, p))} ({s:5.2f})")
            for o in (1, 2):
                y, s = timed(lambda o=o: float(se.tailprob(K, [x, x], order=o)["F"][o - 1]))
                cells.append(f"{fmt(rel(y, p))} ({s:5.2f})")
            print(f"{corr(m):5.2f} {p:8.1e} {x:6.1f} | " + " ".join(cells[:3]), end="")
            print(" | " + " ".join(cells[3:]))
    print()


def conditional():
    print("3. Conditional P(Q1 >= x1 | Q2 = x2): relative error against the exact integral")
    print("   ours: one minus conditional_cdf (Skovgaard), exact derivatives and numerical")
    print("   theirs: conditional_tailprob, orders 1 and 2. Seconds per point in brackets")
    print(f"{'rho':>5} {'x2':>6} {'P':>8} {'x1':>6} | {'ours':>14} {'ours num':>14}", end="")
    print(f" | {'o1':>14} {'o2':>14}")
    for m in MODELS:
        marg = sps.chi2(m[1] + m[2])
        for q2 in (0.5, 1e-4):
            x2 = float(marg.isf(q2))
            exact_cgf, num_cgf, K = common_component(m)
            for pc in (1e-1, 1e-3, 1e-6):
                # x1 with conditional tail pc, by bisection on the exact value
                lo, hi = 0.0, 400.0
                for _ in range(60):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if exact_conditional(m, mid, x2) > pc else (lo, mid)
                x1 = (lo + hi) / 2
                p = exact_conditional(m, x1, x2)
                cells = []
                for cgf in (exact_cgf, num_cgf):
                    approx = spa.MultivariateSaddlePointApprox(cgf)
                    y, s = timed(
                        lambda a=approx: 1 - float(a.conditional_cdf(x1, given={1: x2}))
                    )
                    cells.append(f"{fmt(rel(y, p))} ({s:5.2f})")
                for o in (1, 2):
                    y, s = timed(
                        lambda o=o: float(
                            se.conditional_tailprob(K, [x1, x2], 0, order=o)["F"][o - 1]
                        )
                    )
                    cells.append(f"{fmt(rel(y, p))} ({s:5.2f})")
                print(f"{corr(m):5.2f} {x2:6.1f} {p:8.1e} {x1:6.1f} | " + " ".join(cells[:2]), end="")
                print(" | " + " ".join(cells[2:]))
    print()


if __name__ == "__main__":
    from importlib.metadata import version

    print(f"saddlepoint-expansions {version('saddlepoint-expansions')}\n")
    univariate_accuracy()
    univariate_speed()
    orthant()
    conditional()
    print("Errors (count):")
    for e, n in ERRORS.items():
        print(f"  {n:3d}  {e}")
