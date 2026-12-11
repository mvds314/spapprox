"""
Reference data for quadratic forms in normal variables: Kuonen (2001, Tables 3.2-3.4), and
Imhof's (1961) exact method to compute the distribution.

Kuonen (2001) - Computer-intensive statistical methods: saddlepoint approximations with
applications in bootstrap and robust inference, EPFL thesis 2449, Chapter 3 (= Kuonen 1999,
Biometrika 86, 929-935).
"""

import numpy as np


def F(n):
    """Kuonen's F_n: tridiagonal, diagonal (1, 2, ..., 2, 1), off-diagonal -1."""
    A = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    A[0, 0] = A[-1, -1] = 1
    return A


def S(n):
    """Kuonen's S_n: banded, 7 on the diagonal, 2 on the first and 1 on the second band."""
    return 7 * np.eye(n) + 2 * (np.eye(n, k=1) + np.eye(n, k=-1)) + np.eye(n, k=2) + np.eye(n, k=-2)


def D(n):
    """Kuonen's D_n: 10 on the diagonal, -1 on the off-diagonals and in the last row and column."""
    A = 10 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    A[-1, :-1] = A[:-1, -1] = -1
    return A


# Each form: (weights, df, nc) of a weighted sum of noncentral chi2 variables, and rows
# (q, P(Q > q) by Davies' method, Kuonen's relative error (%) of the saddle point approximation).
# Q9-Q18 are x^T A x with x ~ N(0, I), so the weights are the eigenvalues of A.
def _eig(A):
    return np.linalg.eigvalsh(A), 1, 0


KUONEN_FORMS = {
    "Q1": (([0.6, 0.3, 0.1], 1, 0), [
        (0.01, 0.99804, -0.0028), (0.1, 0.94579, -0.0915), (0.7, 0.50644, -1.3575),
        (1.4, 0.23445, -0.5923), (2, 0.12397, -1.8681), (2.8, 0.05469, -0.5205)]),
    "Q2": (([0.6, 0.3, 0.1], 2, 0), [
        (0.2, 0.99356, -0.0072), (1, 0.76039, -0.2445), (2.1, 0.37177, -0.6872),
        (3, 0.18697, -0.7273), (4.5, 0.05561, -0.1369), (6, 0.01612, 0.7094)]),
    "Q3": (([0.6, 0.3, 0.1], [6, 4, 2], 0), [
        (1, 0.99732, 0.0010), (2, 0.95056, -0.0096), (3, 0.81562, -0.0314),
        (6, 0.28154, -0.0548), (8, 0.10051, 0.0080), (10, 0.03112, 0.1319)]),
    "Q4": (([0.6, 0.3, 0.1], [2, 4, 6], 0), [
        (0.5, 0.99829, 0.0001), (1, 0.96664, -0.0258), (2, 0.72331, -0.2742),
        (4, 0.21154, -1.2604), (7, 0.01986, -0.6259), (8, 0.00872, -0.0419)]),
    "Q5": (([30, 1], [1, 10], 0), [
        (5, 0.98461, -0.0576), (15, 0.70813, -2.8621), (25, 0.48918, -1.0212),
        (50, 0.25007, 0.1553), (75, 0.14181, 0.1861), (100, 0.08366, 0.2657)]),
    "Q6": (([30, 1], [1, 20], 0), [
        (10, 0.99508, -0.0098), (25, 0.71362, -1.3132), (40, 0.42675, -0.9419),
        (75, 0.17789, 0.9676), (100, 0.10357, 1.1522), (125, 0.06192, 1.0701)]),
    "Q7": (([-0.6, 0.3, 0.1], [2, 4, 6], 0), [
        (-4, 0.99002, -0.0262), (-2, 0.94714, -0.1305), (-1, 0.87836, -0.3127),
        (1, 0.40199, 3.1172), (2, 0.14065, 3.6625), (4, 0.00979, 1.8132)]),
    "Q8": (([0.6, 0.3, 0.1], [1, 2, 1], [0.1, 0.2, 0.2]), [
        (0.01, 0.99983, 0.0038), (0.1, 0.98834, 0.0006), (0.4, 0.86944, 0.3374),
        (0.7, 0.71109, 1.1808), (3.2, 0.07751, 1.3629), (4, 0.03751, 24.9562)]),
    "Q9": (_eig(F(5)), [
        (0.1, 0.99945, 0.0004), (0.5, 0.98811, -0.0171), (5, 0.59487, -0.5186),
        (15, 0.12843, -1.6413), (25, 0.02692, -1.8041), (50, 0.00061, 1.5783)]),
    "Q10": (_eig(-F(5)), [
        (-25, 0.97308, 0.0499), (-15, 0.87157, 0.2418), (-10, 0.71949, 0.4482),
        (-5, 0.40513, 0.7615), (-1, 0.04101, 1.3391), (-0.5, 0.01189, 1.4228)]),
    "Q11": (_eig(S(7)), [
        (1.5, 0.99998, -0.0022), (15, 0.94309, -0.0231), (25, 0.80876, -0.1226),
        (50, 0.40241, -0.7777), (100, 0.05669, -2.3044), (200, 0.00071, 2.8844)]),
    "Q12": (_eig(-S(7)), [
        (-200, 0.99932, -0.0021), (-100, 0.94331, 0.1385), (-50, 0.59759, 0.5229),
        (-25, 0.19124, 0.5186), (-15, 0.05691, 0.3833), (-5, 0.00226, -0.7139)]),
    "Q13": (_eig(S(15)), [
        (15, 0.99993, -0.0009), (35, 0.98913, -0.0010), (55, 0.91428, -0.0258),
        (80, 0.69765, -0.1200), (100, 0.48937, -0.2407), (200, 0.02778, -0.7076)]),
    "Q14": (_eig(-S(15)), [
        (-300, 0.99924, 0.0022), (-200, 0.97222, 0.0259), (-150, 0.86284, 0.0951),
        (-100, 0.51063, 0.2311), (-50, 0.05801, 0.2815), (-20, 0.00045, 2.0988)]),
    "Q15": (_eig(D(5)), [
        (1, 0.99988, 0.0032), (15, 0.91098, -0.0039), (30, 0.69616, 0.0003),
        (100, 0.07701, -0.0539), (130, 0.02482, -0.0752), (200, 0.00152, -0.803)]),
    "Q16": (_eig(-D(5)), [
        (-300, 0.99998, -0.0003), (-200, 0.99848, 0.0012), (-100, 0.92299, 0.0045),
        (-30, 0.30390, -0.0007), (-10, 0.03852, 0.1021), (-1, 0.00020, -15.8028)]),
    "Q17": (_eig(D(10)), [
        (10, 0.99983, -0.0013), (50, 0.88761, -0.0002), (75, 0.67286, -0.0023),
        (125, 0.25378, -0.0263), (150, 0.13450, -0.0497), (200, 0.03134, -0.1196)]),
    "Q18": (_eig(-D(10)), [
        (-300, 0.99891, -0.0001), (-200, 0.96866, 0.0039), (-150, 0.86550, 0.0077),
        (-50, 0.11239, 0.0020), (-30, 0.01958, 0.0708), (-10, 0.00017, 0.0078)]),
}


def imhof_sf(q, weights, df=1, nc=0, tol=1e-7):
    r"""
    Exact :math:`P(Q>q)` for :math:`Q=\sum_i\lambda_i\chi^2(h_i,\delta_i)`, Imhof (1961, eq. 3.2):

    .. math::
        P(Q>q) = \frac{1}{2} + \frac{1}{\pi}\int_0^\infty\frac{\sin\theta(u)}{u\rho(u)}\,du,

    with :math:`\theta(u)=\frac{1}{2}\sum_i[h_i\arctan(\lambda_iu)+\delta_i\lambda_iu/
    (1+\lambda_i^2u^2)]-qu/2` and :math:`\rho(u)=\prod_i(1+\lambda_i^2u^2)^{h_i/4}
    \exp\{\frac{1}{2}\sum_i\delta_i\lambda_i^2u^2/(1+\lambda_i^2u^2)\}`.

    The integral is truncated at :math:`U` where Imhof's bound on the remainder,
    :math:`2/(\pi kU^k\prod_i|\lambda_i|^{h_i/2})` with :math:`k=\sum_ih_i/2`, is below
    ``tol``, and evaluated by Gauss-Legendre quadrature on intervals shorter than half a period
    of :math:`\sin\theta`.
    """
    lam = np.atleast_1d(np.asarray(weights, dtype=float))
    h, d = (np.broadcast_to(np.asarray(v, dtype=float), lam.shape) for v in (df, nc))
    keep = np.abs(lam) > 1e-12 * np.max(np.abs(lam))  # rounding-level eigenvalues are zero
    lam, h, d = lam[keep], h[keep], d[keep]
    k = np.sum(h) / 2
    log_U = (np.log(2 / (np.pi * k * tol)) - np.sum(h / 2 * np.log(np.abs(lam)))) / k
    U = np.exp(log_U)
    # theta'(u) is at most (sum h |lam| + sum d |lam|) / 2 + |q| / 2
    width = 2 * np.pi / (np.sum((h + d) * np.abs(lam)) + abs(q))
    n_int = int(np.ceil(U / width))
    if n_int > 5_000_000:
        raise ValueError("Too many oscillations: raise tol")
    x, w = np.polynomial.legendre.leggauss(16)
    total = 0.0
    for lo in range(0, n_int, 100_000):  # in batches to bound memory
        a = (np.arange(lo, min(lo + 100_000, n_int)) * width)[:, None]
        u = (a + width * (x + 1) / 2).ravel()[:, None]
        lu2 = (lam * u) ** 2
        th = 0.5 * np.sum(h * np.arctan(lam * u) + d * lam * u / (1 + lu2), axis=1) - q * u[:, 0] / 2
        log_rho = np.sum(h / 4 * np.log1p(lu2) + d * lu2 / (2 * (1 + lu2)), axis=1)
        f = np.sin(th) / u[:, 0] * np.exp(-log_rho)
        total += np.sum(f.reshape(-1, len(x)) * w) * width / 2
    return 0.5 + total / np.pi
