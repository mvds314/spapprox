r"""
Normal orthant probabilities, their derivatives, and the multivariate tail
approximation of Kolassa (2003) that is built on them.

The orthant probabilities are evaluated in log-space with relative accuracy, also
far in the tails. That matters, as Kolassa's approximation multiplies them by
:math:`\exp(\hat\tau^T\Sigma\hat\tau/2)`, which can be huge. The quasi-Monte Carlo
method of :func:`scipy.stats.multivariate_normal.cdf` only controls the absolute
error, which is useless there.

References
----------
[1] Genz (1992) - Numerical computation of multivariate normal probabilities

[2] Kolassa (2003) - Multivariate saddlepoint tail probability approximations
"""

import itertools
import math

import numpy as np
import scipy.stats as sps
from scipy.special import logsumexp

# Total number of quadrature nodes allowed for a single orthant probability.
_max_nodes = 200_000
# Gauss-Legendre nodes per dimension, by the number of integration dimensions d-1.
_nodes_per_dim = {1: 32, 2: 24, 3: 20}
# The integration interval of every variable is truncated where the integrand has
# dropped by a factor of exp(-_cut) relative to its value at the lower limit.
_cut = 50.0


def _gauss_legendre(m):
    g, w = np.polynomial.legendre.leggauss(m)
    return (g + 1) / 2, np.log(w / 2)


def _mvn_logtail(b, S):
    r"""
    The logarithm of the orthant probability :math:`P(\mathbf{Z}\geq\mathbf{b})` with
    :math:`\mathbf{Z}\sim N(0, S)`, in any dimension.

    With the Cholesky factorization :math:`S=LL^T` and :math:`\mathbf{Z}=L\mathbf{Y}`,
    the probability is separated in the variables (see [1]):

    .. math::
        P(\mathbf{Z}\geq\mathbf{b}) = \int_{a_1}^\infty\phi(y_1)\cdots
        \int_{a_{d-1}(y_{1:d-2})}^\infty\phi(y_{d-1})
        \bar\Phi\left(a_d(y_{1:d-1})\right)dy_{d-1}\cdots dy_1,\quad
        a_i = \frac{b_i - \sum_{k<i} L_{ik}y_k}{L_{ii}}.

    The innermost integral is in closed form, and the other ones are evaluated by a
    tensor product of Gauss-Legendre rules, in log-space. The integral over
    :math:`y_i` is truncated to :math:`[a_i, a_i+s_i]`, where :math:`s_i` solves
    :math:`a_is_i+s_i^2/2 = c`, i.e., where :math:`\phi(y_i)` has dropped by a factor
    :math:`e^{-c}` relative to its value at :math:`a_i`. The integrands are analytic
    on these intervals, so the rules converge exponentially fast. The variables are
    ordered by decreasing :math:`b_i/\sqrt{S_{ii}}`.

    The truncation is accurate if the probability mass is concentrated near the
    corner :math:`\mathbf{b}`, i.e., if :math:`S^{-1}\mathbf{b}\geq 0`, which is the
    case for all orthant probabilities in Kolassa's approximation. Then, the result
    has a relative error close to machine precision for :math:`d\leq 4`. For larger
    :math:`d`, the number of nodes per dimension is reduced to keep the total below
    ``_max_nodes``, at the expense of accuracy.
    """
    b = np.asarray(b, dtype=float)
    d = len(b)
    if d == 0:
        return 0.0
    S = np.asarray(S, dtype=float).reshape(d, d)
    if d == 1:
        return sps.norm.logsf(b[0] / np.sqrt(S[0, 0]))
    order = np.argsort(-b / np.sqrt(np.diag(S)), kind="stable")
    b, S = b[order], S[np.ix_(order, order)]
    L = np.linalg.cholesky(S)
    m = _nodes_per_dim.get(d - 1, max(4, int(_max_nodes ** (1 / (d - 1)))))
    g, lgw = _gauss_legendre(m)
    y = np.zeros((1, 0))
    acc = np.zeros(1)
    for i in range(d - 1):
        a = (b[i] - y @ L[i, :i]) / L[i, i]
        s = -a + np.sqrt(a**2 + 2 * _cut)
        yi = a[:, None] + s[:, None] * g[None, :]
        acc = (acc[:, None] + np.log(s)[:, None] + lgw[None, :] + sps.norm.logpdf(yi)).ravel()
        y = np.hstack([np.repeat(y, m, axis=0), yi.reshape(-1, 1)])
    a = (b[-1] - y @ L[-1, :-1]) / L[-1, -1]
    return logsumexp(acc + sps.norm.logsf(a))


def _mvn_tail_derivatives(b, S, multisets, logscale=0.0):
    r"""
    Partial derivatives of the orthant probability
    :math:`T(\mathbf{b})=P(\mathbf{Z}\geq\mathbf{b})`, :math:`\mathbf{Z}\sim N(0, S)`,
    with respect to :math:`\mathbf{b}`, multiplied by :math:`e^{c}` with :math:`c` the
    ``logscale``.

    Every element of ``multisets`` is a tuple of indices; the empty tuple denotes
    :math:`T` itself. The result is a dict mapping the sorted tuples to the scaled
    derivatives. The scale is applied in log-space, so that it may be large while
    :math:`T` is tiny.

    Differentiating with respect to :math:`b_j` conditions on :math:`Z_j=b_j`
    (Kolassa (2003) eq. (8)):

    .. math::
        \partial_j T(\mathbf{b}) = -\phi(b_j; S_{jj})\,
        T_{-j}\left(\mathbf{b}_{-j} - \boldsymbol\beta b_j\right),\quad
        \boldsymbol\beta = S_{-j,j}/S_{jj},

    where :math:`T_{-j}` is the orthant probability of the conditional distribution,
    with covariance :math:`S_{-j,-j}-S_{-j,j}S_{j,-j}/S_{jj}`. Higher derivatives
    follow by the product and chain rules, and recursively applying the above to
    :math:`T_{-j}`. Repeated indices differentiate the density :math:`\phi` and,
    through the argument :math:`\mathbf{b}_{-j}-\boldsymbol\beta b_j`, the
    conditional probability. Derivatives up to order 3 are supported.
    """
    b = np.asarray(b, dtype=float)
    S = np.asarray(S, dtype=float)
    logtails, derivs = {}, {}

    def deriv(labels, y, Sc, R, ls):
        # exp(ls) times the derivative R of the orthant probability of the variables
        # with the original indices `labels`, at y, with covariance Sc
        key = (labels, R)
        if key in derivs:
            return derivs[key]
        if not R:
            if labels not in logtails:
                logtails[labels] = _mvn_logtail(y, Sc)
            val = np.exp(ls + logtails[labels])
        else:
            j, rest = R[0], R[1:]
            m = rest.count(j)
            keep = [k for k in range(len(y)) if k != j]
            pos = {k: p for p, k in enumerate(keep)}
            others = [pos[k] for k in rest if k != j]
            s = Sc[j, j]
            beta = Sc[keep, j] / s
            Sn = Sc[np.ix_(keep, keep)] - np.outer(Sc[keep, j], Sc[j, keep]) / s
            yn = y[keep] - beta * y[j]
            lsn = ls + sps.norm.logpdf(y[j], scale=np.sqrt(s))
            labels_n = tuple(labels[k] for k in keep)
            # Derivatives of the normal density, divided by the density itself
            poly = [1.0, -y[j] / s, y[j] ** 2 / s**2 - 1 / s]
            val = 0.0
            for i in range(m + 1):
                n = m - i
                sub = 0.0
                for ps in itertools.product(range(len(keep)), repeat=n):
                    coef = (-1) ** n * np.prod(beta[list(ps)])
                    Rn = tuple(sorted(others + list(ps)))
                    sub += coef * deriv(labels_n, yn, Sn, Rn, lsn)
                val -= math.comb(m, i) * poly[i] * sub
        derivs[key] = val
        return val

    labels = tuple(range(len(b)))
    out = {}
    for R in multisets:
        R = tuple(sorted(R))
        if len(R) > 3:
            raise ValueError("Only derivatives up to order 3 are supported")
        out[R] = deriv(labels, b, S, R, logscale)
    return out


def _multiplicity(R):
    """Number of distinct permutations of the index tuple ``R``."""
    counts = [R.count(k) for k in set(R)]
    return math.factorial(len(R)) // math.prod(math.factorial(c) for c in counts)


def _lattice_factors(tau, delta):
    r"""
    The factor :math:`\tau/\rho(\tau)` and the coefficient
    :math:`a(\tau)=1/\tau-\rho'(\tau)/\rho(\tau)=1/\tau-(\delta/2)\coth(\tau\delta/2)` of
    Kolassa (2003) eq. (13), with :math:`\rho(\tau)=2\sinh(\tau\delta/2)/\delta` for a
    lattice with span :math:`\delta`. For :math:`\delta=0`, a continuous variable, they are 1
    and 0. Series expansions are used for small :math:`\tau\delta`.
    """
    z = np.asarray(tau, dtype=float) * np.asarray(delta, dtype=float) / 2
    small = np.abs(z) < 1e-3
    zs = np.where(small, 1.0, z)
    fac = np.where(small, 1 - z**2 / 6 + 7 * z**4 / 360, zs / np.sinh(zs))
    # a = (delta / 2) (1/z - coth(z)), with 1/z - coth(z) = -z/3 + z^3/45 - ...
    g = np.where(small, -z / 3 + z**3 / 45, 1 / zs - 1 / np.tanh(zs))
    return fac, np.asarray(delta, dtype=float) / 2 * g


def _kolassa_orthant(K, k2, k3, tau, tx, delta=None):
    r"""
    Kolassa (2003) eq. (5): the approximation of :math:`P(\mathbf{X}\geq\mathbf{x})`
    for a random vector with cumulant generating function :math:`K`, when all
    components of the saddlepoint :math:`\hat\tau` are non-negative.

    With :math:`\Sigma=K''(\hat\tau)` and :math:`\mathbf{b}=\Sigma\hat\tau`, expanding
    :math:`K` around :math:`\hat\tau` up to third order in the inversion integral
    gives

    .. math::
        P(\mathbf{X}\geq\mathbf{x}) \approx \exp\left(K(\hat\tau) - \hat\tau\cdot\mathbf{x}
            + \tfrac12\hat\tau^T\Sigma\hat\tau\right)
        \left[T - \frac16 \sum_{j,k,l} K'''_{jkl}(\hat\tau)
            (\partial_j+\hat\tau_j)(\partial_k+\hat\tau_k)(\partial_l+\hat\tau_l)T\right],

    where :math:`T(\mathbf{b})=P(\mathbf{Z}\geq\mathbf{b})` with
    :math:`\mathbf{Z}\sim N(0,\Sigma)`, and the derivatives are with respect to
    :math:`\mathbf{b}`. In terms of Kolassa's integrals,
    :math:`I(\Sigma, s, 0, \mathbf{b}, \hat\tau)=T`, and a factor
    :math:`\tau_l-\hat\tau_l` in the integrand corresponds to applying
    :math:`-\partial_l-\hat\tau_l` to :math:`T`. The approximation is exact for the
    normal distribution, and is not singular when components of :math:`\hat\tau` are
    zero.

    For components on lattices with spans :math:`\delta_j`, evaluated at the continuity
    corrected point, eq. (13) of Kolassa (2003) replaces :math:`1/\tau_j` in the inversion
    integrand by :math:`1/\rho_j(\tau_j)`, with
    :math:`\rho_j(\tau)=2\sinh(\tau\delta_j/2)/\delta_j`. Expanding
    :math:`\tau_j/\rho_j(\tau_j)` to first order around :math:`\hat\tau_j` multiplies the
    approximation by :math:`\prod_j\hat\tau_j/\rho_j(\hat\tau_j)` and adds
    :math:`-\sum_j a_j(\partial_j+\hat\tau_j)T` within the brackets, with
    :math:`a_j=1/\hat\tau_j-(\delta_j/2)\coth(\hat\tau_j\delta_j/2)`, see
    :func:`_lattice_factors`. A continuous component has :math:`\delta_j=0`, factor 1 and
    :math:`a_j=0`, so that components may be mixed.

    Parameters
    ----------
    K : float
        :math:`K(\hat\tau)`.
    k2 : array_like
        :math:`K''(\hat\tau)`.
    k3 : array_like
        :math:`K'''(\hat\tau)`.
    tau : array_like
        The saddlepoint :math:`\hat\tau\geq 0`.
    tx : float
        :math:`\hat\tau\cdot\mathbf{x}`.
    delta : array_like, optional
        Lattice spans, 0 for continuous components. ``None`` means all continuous.
    """
    tau = np.asarray(tau, dtype=float)
    d = len(tau)
    k2 = np.asarray(k2, dtype=float).reshape(d, d)
    k3 = np.asarray(k3, dtype=float).reshape(d, d, d)
    b = k2 @ tau
    logscale = K - tx + tau @ b / 2
    # Expand (d + tau)^3 contracted with the symmetric k3
    M = np.einsum("jkl,j->kl", k3, tau)
    v = M @ tau
    k0 = v @ tau
    ms = [()]
    for order in (1, 2, 3):
        ms += list(itertools.combinations_with_replacement(range(d), order))
    D = _mvn_tail_derivatives(b, k2, ms, logscale=logscale)
    cubic = k0 * D[()]
    for R in ms[1:]:
        mult = _multiplicity(R)
        if len(R) == 1:
            cubic += 3 * v[R[0]] * D[R]
        elif len(R) == 2:
            cubic += 3 * mult * M[R] * D[R]
        else:
            cubic += mult * k3[R] * D[R]
    if delta is None or not np.any(delta):
        return D[()] - cubic / 6
    fac, a = _lattice_factors(tau, delta)
    linear = sum(a[j] * (D[(j,)] + tau[j] * D[()]) for j in range(d))
    return np.prod(fac) * (D[()] - linear - cubic / 6)


def _lattice_ratios(tau, delta):
    r"""
    For the lattice amplitude :math:`g(s)=s/\rho(s)` of Kolassa (2003) eq. (13), with
    :math:`\rho(s)=2\sinh(s\delta/2)/\delta`, per component: :math:`\log g(\hat\tau)` and the
    normalized Taylor coefficients :math:`b_k=g^{(k)}(\hat\tau)/(k!\,g(\hat\tau))`,
    :math:`k=1,2,3`, shape ``(d, 3)``. With :math:`z=\hat\tau\delta/2` and
    :math:`f(z)=z/\sinh z`, :math:`g^{(k)}/g=(\delta/2)^kf^{(k)}/f`, where
    :math:`f'/f=1/z-\coth z`, :math:`f''/f=\coth^2z+\operatorname{csch}^2z-2\coth z/z` and
    :math:`f'''/f=3(\coth^2z+\operatorname{csch}^2z)/z-\coth z(\coth^2z
    +5\operatorname{csch}^2z)`, with series for small :math:`z`. A continuous component,
    :math:`\delta=0`, has :math:`\log g=0` and :math:`b=0`.
    """
    tau = np.asarray(tau, dtype=float)
    delta = np.asarray(delta, dtype=float)
    z = tau * delta / 2
    small = z < 0.1
    zs = np.where(small, 1.0, z)
    with np.errstate(over="ignore"):
        ct = 1 / np.tanh(zs)
        c2 = 1 / np.sinh(zs) ** 2
    w = z * z
    # Series for z < 0.1 (truncation error below 1e-12 relative); the closed forms cancel
    # there, as 1/z^k
    r1 = np.where(
        small,
        z * np.polyval([-2 / 93555, 1 / 4725, -2 / 945, 1 / 45, -1 / 3], w),
        1 / zs - ct,
    )
    r2 = np.where(
        small,
        np.polyval([11056 / 212837625, -8 / 18711, 16 / 4725, -8 / 315, 8 / 45, -1 / 3], w),
        ct**2 + c2 - 2 * ct / zs,
    )
    r3 = np.where(
        small,
        z * np.polyval([177874 / 212837625, -289 / 51975, 158 / 4725, -53 / 315, 7 / 15], w),
        3 * (ct**2 + c2) / zs - ct * (ct**2 + 5 * c2),
    )
    # log f = -log(sinh(z) / z); for large z, log sinh z = z + log1p(-exp(-2z)) - log 2
    zm = np.minimum(zs, 20.0)
    log_f = np.where(
        small,
        w * np.polyval([-1 / 467775, 1 / 37800, -1 / 2835, 1 / 180, -1 / 6], w),
        np.where(
            zs < 20,
            -np.log1p((np.sinh(zm) - zm) / zm),
            np.log(zs) - zs - np.log1p(-np.exp(-2 * zs)) + math.log(2),
        ),
    )
    h = delta / 2
    b = np.stack([h * r1, h**2 * r2 / 2, h**3 * r3 / 6], axis=-1)
    return log_f, b


def _poly_mul(p1, p2, max_degree):
    """The product of two polynomials ``{exponents: coefficient}``, truncated in degree."""
    out = {}
    for n1, c1 in p1.items():
        for n2, c2 in p2.items():
            n = tuple(i + j for i, j in zip(n1, n2))
            if sum(n) <= max_degree:
                out[n] = out.get(n, 0.0) + c1 * c2
    return out


def _lattice_series(b, T, degree):
    r"""
    The polynomial :math:`\prod_j\big(1+\sum_kb_{jk}v_j^k\big)`, :math:`\mathbf v=T\mathbf u`,
    in :math:`\mathbf u` up to ``degree``, as ``{exponents: coefficient}``: the lattice
    amplitude :math:`g(\hat\tau+T\mathbf u)/g(\hat\tau)` in whitened coordinates, see
    :func:`_orthant_expansion`.
    """
    d = T.shape[0]
    zero = (0,) * d
    unit = [tuple(int(i == j) for i in range(d)) for j in range(d)]
    out = {zero: 1.0}
    for j in range(d):
        if not np.any(b[j]):
            continue
        v = {unit[i]: T[j, i] for i in range(d) if T[j, i] != 0}
        factor, power = {zero: 1.0}, {zero: 1.0}
        for k in range(1, degree + 1):
            power = _poly_mul(power, v, degree)
            for n, c in power.items():
                factor[n] = factor.get(n, 0.0) + b[j, k - 1] * c
        out = _poly_mul(out, factor, degree)
    return out


def _orthant_expansion(K, tensors, tau, tx, order=2, nodes=96, delta=None):
    r"""
    The saddlepoint expansion of order ``order`` of :math:`P(\mathbf{X}\geq\mathbf{x})` of
    Broda and Kan, Theorem 1, for a saddlepoint :math:`\hat\tau\geq0` in one or two (or
    three) dimensions. Order 1 is Kolassa (2003), :func:`_kolassa_orthant`; order 2 has
    relative error :math:`O(n^{-2})`.

    With :math:`S=K''(\hat\tau)=LL^\top` and :math:`T=L^{-\top}`, the whitened tilted
    variable has the cumulant generating function
    :math:`\tfrac12|u|^2+\theta(u)`, with :math:`\theta=\sum_{k\geq3}\theta_k` and
    :math:`\theta_k(u)=K^{(k)}(\hat\tau)[Tu,\ldots,Tu]/k!`. Expand
    :math:`e^{\theta}=1+\sum_{r\geq1}\theta^r/r!`, whose coefficient of the monomial
    :math:`u^{\mathbf n}` in the :math:`r`-th power we call :math:`a_r[\mathbf n]`. Then

    .. math::
        P(\mathbf{X}\geq\mathbf{x}) \approx \frac{e^{K(\hat\tau)-\hat\tau\cdot\mathbf x}}
        {(2\pi)^{d/2}\sqrt{\det S}}\Big[J(\mathbf 0) + \sum_{m=1}^{2M-1}\sum_{r=1}^{m}
        \sum_{|\mathbf n|=m+2r} a_r[\mathbf n]\,J(\mathbf n)\Big],

    .. math::
        J(\mathbf n) = \int_{\mathbf w\geq0}\prod_j\mathrm{He}_{n_j}\big((L^{-1}\mathbf w)_j
        \big)\,e^{-\hat\tau\cdot\mathbf w-\mathbf w^\top S^{-1}\mathbf w/2}\,d\mathbf w,

    with the probabilists' Hermite polynomials. This is their orthant integral
    :math:`I(\mathbf n)` with :math:`\mathbf z=S\hat\tau+\mathbf w`: the factor
    :math:`e^{\hat\tau^\top S\hat\tau/2}` of the prefactor cancels against the normal
    density at :math:`S\hat\tau`, so nothing overflows far in the tail. :math:`J` is
    computed by tensor Gauss-Legendre quadrature on :math:`[0, W_j]`, with :math:`W_j` where
    either :math:`e^{-\hat\tau_jw_j}` or :math:`e^{-\lambda_{\min}|\mathbf w|^2/2}` has
    fallen below :math:`e^{-50}`; both bound the integrand.

    Order :math:`M` needs the derivatives of :math:`K` up to order :math:`2M+1`.

    For components on lattices with spans :math:`\delta_j`, at the continuity corrected
    point, the inversion integrand gains the factor
    :math:`g(\mathbf s)=\prod_js_j/\rho_j(s_j)`, with
    :math:`\rho_j(s)=2\sinh(s\delta_j/2)/\delta_j`, Kolassa (2003) eq. (13). It has no pole,
    so it enters as one more series: :math:`g(\hat\tau)` multiplies the prefactor and
    :math:`e^\theta` becomes :math:`e^\theta g(\hat\tau+T\mathbf u)/g(\hat\tau)`, see
    :func:`_lattice_series`. Its terms of degree :math:`q` are of order :math:`n^{-q/2}`, as
    is :math:`\theta_{q+2}`, so a product of :math:`r` factors of :math:`\theta` of total
    degree :math:`k` times a lattice term of degree :math:`q` belongs to :math:`m=k-2r+q`.
    At order 1 this is eq. (13), :func:`_kolassa_orthant` with ``delta``. The second-order
    lattice terms are derived here, not taken from the literature; the tests check them
    against exact lattice probabilities.

    Parameters
    ----------
    K : float
        :math:`K(\hat\tau)`.
    tensors : list of array_like
        The derivative tensors :math:`K''(\hat\tau), K'''(\hat\tau), \ldots`, up to order
        :math:`2M+1`.
    tau : array_like
        The saddlepoint, all components non-negative.
    tx : float
        :math:`\hat\tau\cdot\mathbf{x}`.
    order : int, optional
        The order :math:`M`, 1 or 2.
    nodes : int, optional
        Gauss-Legendre nodes per dimension.
    delta : array_like, optional
        Lattice spans, 0 for continuous components. ``None`` means all continuous.

    References
    ----------
    [1] Broda, Kan - Uniform saddlepoint expansions for multivariate tail probabilities,
        Theorem 1. See also their package saddlepoint-expansions (MIT license).

    [2] Kolassa (2003) - Multivariate saddlepoint tail probability approximations
    """
    tau = np.asarray(tau, dtype=float)
    d = len(tau)
    if d > 3:
        raise NotImplementedError("order 2 is implemented in up to three dimensions")
    S = np.asarray(tensors[0], dtype=float).reshape(d, d)
    p = 2 * order - 1
    if len(tensors) < p + 1:
        raise ValueError(f"order {order} needs the derivatives of K up to order {p + 2}")
    L = np.linalg.cholesky(S)
    Linv = np.linalg.inv(L)
    T = Linv.T
    # theta: the whitened Taylor coefficients of degree 3..p+2, as {exponents: coefficient}
    theta = {}
    for k in range(3, p + 3):
        Tk = np.asarray(tensors[k - 2], dtype=float).reshape((d,) * k)
        for _ in range(k):  # contract every index with T
            Tk = np.tensordot(Tk, T, axes=([0], [0]))
        for n in _exponents(d, k):
            idx = sum(([j] * nj for j, nj in enumerate(n)), [])
            theta[n] = Tk[tuple(idx)] / np.prod([math.factorial(nj) for nj in n])
    # a_r = theta^r / r!, truncated at degree 3p
    a = {1: theta}
    for r in range(2, p + 1):
        prod = {}
        for n1, c1 in theta.items():
            for n2, c2 in a[r - 1].items():
                n = tuple(i + j for i, j in zip(n1, n2))
                if sum(n) <= 3 * p:
                    prod[n] = prod.get(n, 0.0) + c1 * c2 / r
        a[r] = prod
    # The coefficients: products a_r of theta times lattice terms, of order m <= p
    log_lattice, lattice = 0.0, {(0,) * d: 1.0}
    if delta is not None and np.any(delta):
        log_f, b = _lattice_ratios(tau, np.broadcast_to(np.asarray(delta, float), tau.shape))
        log_lattice, lattice = float(np.sum(log_f)), _lattice_series(b, T, p)
    a[0] = {(0,) * d: 1.0}
    coef = {}
    for r in range(p + 1):
        for n1, c1 in a[r].items():
            for n2, c2 in lattice.items():
                if sum(n1) - 2 * r + sum(n2) <= p:
                    n = tuple(i + j for i, j in zip(n1, n2))
                    coef[n] = coef.get(n, 0.0) + c1 * c2
    # The orthant integrals J(n), |n| <= 3p
    Q = np.linalg.inv(S)
    lam = max(np.linalg.eigvalsh(Q).min(), 1e-300)
    with np.errstate(divide="ignore"):
        W = np.minimum(np.where(tau > 0, 50 / tau, np.inf), np.sqrt(100 / lam))
    g, wg = np.polynomial.legendre.leggauss(nodes)
    grids = [(g + 1) / 2 * Wj for Wj in W]
    weights = [wg / 2 * Wj for Wj in W]
    w = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, d)
    weight = np.prod(np.stack(np.meshgrid(*weights, indexing="ij"), axis=-1), axis=-1)
    weight = weight.reshape(-1) * np.exp(-w @ tau - np.einsum("ni,ij,nj->n", w, Q, w) / 2)
    V = w @ Linv.T
    H = [_hermite(V[:, j], 3 * p) for j in range(d)]

    def J(n):
        return np.sum(weight * np.prod([H[j][nj] for j, nj in enumerate(n)], axis=0))

    total = sum(c * J(n) for n, c in coef.items())
    log_prefactor = K - tx - d / 2 * math.log(2 * math.pi) - np.log(np.diag(L)).sum()
    log_prefactor += log_lattice
    return math.exp(log_prefactor) * total


def _exponents(d, k):
    """All exponent tuples of length ``d`` with sum ``k``."""
    if d == 1:
        return [(k,)]
    return [(i,) + rest for i in range(k + 1) for rest in _exponents(d - 1, k - i)]


def _hermite(v, n):
    """The probabilists' Hermite polynomials He_0..He_n at ``v``."""
    H = [np.ones_like(v), v]
    for m in range(2, n + 1):
        H.append(v * H[m - 1] - (m - 1) * H[m - 2])
    return H[: n + 1]
