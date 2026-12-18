"""
Imhof's (1961) exact distribution function of a weighted sum of noncentral chi-squared
variables, the canonical form of a quadratic form in normal variables. A reference for the
saddle point approximations of :func:`~spapprox.weighted_chi2` and
:func:`~spapprox.quadratic_form`.
"""

import numpy as np
from scipy.integrate import quad

from .util import PandasWrapper


def imhof_sf(q, weights, df=1, nc=0, tol=1e-7):
    r"""
    Exact :math:`P(Q>q)` for :math:`Q=\sum_i\lambda_i\chi^2(h_i,\delta_i)` with independent
    terms, by Imhof's (1961, eq. 3.2) inversion of the characteristic function:

    .. math::
        P(Q>q) = \frac{1}{2} + \frac{1}{\pi}\int_0^\infty\frac{\sin\theta(u)}{u\rho(u)}\,du,

    with :math:`\theta(u)=\frac{1}{2}\sum_i[h_i\arctan(\lambda_iu)+\delta_i\lambda_iu/
    (1+\lambda_i^2u^2)]-qu/2` and :math:`\rho(u)=\prod_i(1+\lambda_i^2u^2)^{h_i/4}
    \exp\{\frac{1}{2}\sum_i\delta_i\lambda_i^2u^2/(1+\lambda_i^2u^2)\}`.

    The integral is truncated at :math:`U` where Imhof's bound on the remainder,
    :math:`2/(\pi kU^k\prod_i|\lambda_i|^{h_i/2})` with :math:`k=\sum_ih_i/2`, is below
    ``tol``, and evaluated by Gauss-Legendre quadrature on intervals shorter than half a period
    of :math:`\sin\theta`. The absolute error is about ``tol``; far in the tails, where the
    probability is below ``tol``, use the saddle point approximation instead. For a quadratic
    form :math:`X^\top AX` with :math:`X\sim N(\mu,\Sigma)`, the weights are the eigenvalues
    of :math:`\Sigma^{1/2}A\Sigma^{1/2}`, see :func:`~spapprox.quadratic_form`.

    Parameters
    ----------
    q : array_like
        Points at which to evaluate.
    weights : array_like
        The weights :math:`\lambda_i`, of either sign, not all zero.
    df : float or array_like, optional
        Degrees of freedom :math:`h_i`, broadcast against ``weights``. Default 1.
    nc : float or array_like, optional
        Noncentralities :math:`\delta_i`, broadcast against ``weights``. Default 0.
    tol : float, optional
        Bound on the truncation error. Default 1e-7.

    Returns
    -------
    float or array_like
        :math:`P(Q>q)`; :math:`P(Q\le q)` is one minus it.

    Examples
    --------
    >>> import spapprox as spa
    >>> round(spa.imhof_sf(3.841459, [1.0]), 6)  # chi2(1) at its 95% quantile
    0.05
    >>> round(spa.imhof_sf(0.0, [1.0, -1.0]), 6)  # symmetric about zero
    0.5

    References
    ----------
    [1] Imhof (1961) - Computing the distribution of quadratic forms in normal variables.
        Biometrika 48.
    """
    wrapper = PandasWrapper(q)
    qa = np.asarray(q, dtype=float)
    lam = np.atleast_1d(np.asarray(weights, dtype=float))
    if lam.size == 0 or not np.any(lam != 0):
        raise ValueError("weights should not all be zero")
    y = np.array([_imhof_sf_scalar(float(v), lam, df, nc, tol) for v in qa.reshape(-1)])
    y = y.reshape(qa.shape)
    return float(y) if y.ndim == 0 else wrapper.wrap(y)


def _imhof_sf_scalar(q, weights, df=1, nc=0, tol=1e-7):
    """:func:`imhof_sf` at a scalar ``q``."""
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
    if n_int > 200_000:
        return _imhof_sf_fourier(q, lam, h, d)
    x, w = np.polynomial.legendre.leggauss(16)
    total = 0.0
    for lo in range(0, n_int, 100_000):  # in batches to bound memory
        a = (np.arange(lo, min(lo + 100_000, n_int)) * width)[:, None]
        u = (a + width * (x + 1) / 2).ravel()[:, None]
        lu2 = (lam * u) ** 2
        th = (
            0.5 * np.sum(h * np.arctan(lam * u) + d * lam * u / (1 + lu2), axis=1)
            - q * u[:, 0] / 2
        )
        log_rho = np.sum(h / 4 * np.log1p(lu2) + d * lu2 / (2 * (1 + lu2)), axis=1)
        f = np.sin(th) / u[:, 0] * np.exp(-log_rho)
        total += np.sum(f.reshape(-1, len(x)) * w) * width / 2
    return 0.5 + total / np.pi


def _imhof_sf_fourier(q, lam, h, d):
    r"""
    :func:`imhof_sf` when the truncation point is far out, e.g. for few degrees of freedom,
    where the integrand decays like :math:`u^{-1-k}`. With
    :math:`\theta(u)=\theta_0(u)-qu/2`, :math:`\sin\theta=\sin\theta_0\cos(qu/2)-
    \cos\theta_0\sin(qu/2)`, and the integral beyond a few periods is a Fourier integral of
    the smooth :math:`\sin\theta_0/(u\rho)` and :math:`\cos\theta_0/(u\rho)`, which
    QUADPACK's QAWF evaluates on the infinite range.
    """

    def parts(u):
        lu2 = (lam * u) ** 2
        th0 = 0.5 * np.sum(h * np.arctan(lam * u) + d * lam * u / (1 + lu2))
        log_rho = np.sum(h / 4 * np.log1p(lu2) + d * lu2 / (2 * (1 + lu2)))
        return th0, np.exp(-log_rho) / u

    def f(u):
        th0, a = parts(u)
        return np.sin(th0 - q * u / 2) * a

    omega = abs(q) / 2
    A = 2 * np.pi / max(omega, 1e-300) if omega > 0 else 1.0
    A = min(A, 1e3)
    head = quad(f, 0, A, limit=500)[0]
    if omega == 0:
        tail = quad(f, A, np.inf, limit=500)[0]
    else:
        s = np.sign(q)
        tail_c = quad(
            lambda u: np.sin(parts(u)[0]) * parts(u)[1], A, np.inf, weight="cos", wvar=omega
        )[0]
        tail_s = quad(
            lambda u: np.cos(parts(u)[0]) * parts(u)[1], A, np.inf, weight="sin", wvar=omega
        )[0]
        tail = tail_c - s * tail_s
    return 0.5 + (head + tail) / np.pi
