"""Printed numbers of Kuonen (2001), EPFL thesis 2449, Table 3.5 and Chapter 4. The other tables
are in examples/example_Kuonen2001.py, the quadratic forms in test_quadratic_form.py. See
docs/kuonen2001_reproduction.md."""

import numpy as np
import pytest

import spapprox as spa

# Bottom depth and catch score, closed zone, 1993: Poiner et al. (1997), from OzDASL,
# http://www.statsci.org/data/oz/reef.html
# fmt: off
DEPTH = np.array([
    11, 9, 6, 21, 19, 17, 6, 24, 18, 20, 23, 29, 27, 27, 34, 32, 33, 36, 33, 32, 26, 29, 31,
    33, 33, 42, 18, 18, 40, 18, 27, 36, 42, 32, 28, 26, 28, 31, 37, 23, 31, 35,
])
SCORE = np.array([
    1.54921, 1.43321, 1.47654, 1.79877, 1.69361, 0.1443, 2.02831, 1.31032, 1.31033, 1.62,
    1.82646, 1.83026, 1.44237, 0.98929, 1.50541, 1.41495, 0.99294, 0.78779, 1.61349, 1.40901,
    1.85408, 1.50759, 1.36588, 1.79746, 0.89268, -0.30103, -0.30103, 0.65952, 0.76462, 0.67362,
    -0.30103, 0.46765, -0.30103, -0.02823, -0.30103, 1.15337, -0.30103, -0.30103, 0.59093,
    0.83288, -0.30103, -0.30103,
])
# fmt: on


# h, exact p-value, relative error (%) of the saddle point, printed without its sign
@pytest.mark.parametrize(
    "h, p, err",
    [
        (3, 0.0604, 0.028),
        (5, 0.0633, 0.135),
        (7, 0.0516, 0.019),
        (9, 0.0407, 0.738),
        (11, 0.0334, 1.192),
        (13, 0.0289, 1.288),
        (15, 0.0258, 0.240),
        (17, 0.0234, 1.431),
    ],
)
def test_no_effect_table_3_5(h, p, err):
    n = len(DEPTH)
    d = DEPTH - DEPTH[:, None]
    w = np.exp(-((d / h) ** 2) / 2)
    a0, a1, a2 = ((w * d**r).sum(axis=1, keepdims=True) for r in range(3))
    R = np.eye(n) - w * (a2 - a1 * d) / (a0 * a2 - a1**2)
    C, V = R.T @ R, np.eye(n) - 1 / n
    t = SCORE @ V @ SCORE / (SCORE @ C @ SCORE) - 1
    U = V @ (np.eye(n) - (1 + t) * C) @ V
    lam = np.linalg.eigvalsh(U)
    exact = spa.imhof_sf(0.0, lam[np.abs(lam) > 1e-10 * np.abs(lam).max()], tol=1e-9)
    approx = spa.UnivariateSaddlePointApprox(spa.quadratic_form(U))
    # Davies' method has accuracy 1e-4 in the thesis
    assert exact == pytest.approx(p, abs=1e-4)
    rel = 100 * (approx.cdf(x=0, tail="upper", backend="BN") / exact - 1)
    assert abs(rel) == pytest.approx(err, abs=5e-3)


def test_coupon_collector():
    # P(W <= 1900) with 365 coupons is printed as 0.1338624; Table 4.3 has 10 coupons
    approx = spa.UnivariateSaddlePointApprox(1 + sum(spa.geometric(k / 10) for k in range(1, 10)))
    cdf = approx.cdf(x=np.array([19, 29, 39, 49, 59]) + 0.5, backend="BN")
    ref = [0.1754, 0.4237, 0.2458, 0.0989, 0.0363, 0.0200]
    assert np.allclose(np.diff([0, *cdf, 1]), ref, rtol=0, atol=1.1e-4)
