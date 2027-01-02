r"""
Distribution of a smooth scalar function of a random vector, such as the bootstrap distribution
of a correlation coefficient, which is a function of five means.
"""

import warnings
from itertools import combinations
from typing import NamedTuple

import numpy as np
import scipy.optimize as spo
from scipy.stats import norm

from ..cgf_base import MultivariateCumulantGeneratingFunction
from ..util import PandasWrapper

_BACKENDS = ("LR", "BN", "signed_root")
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(24)


class _Solution(NamedTuple):
    """A constrained maximum at ``w``, in the standardized coordinates."""

    w: float
    s: np.ndarray
    lam: float
    slope: float  # |a|, how fast the statistic moves per tilted standard deviation
    r: float
    q: float
    volume: float  # |a| sqrt(det B_T)
    soft: float = np.inf  # the smallest eigenvalue of B_T, 0 where the maximum disappears
    capped: float = 1.0  # the volume with the eigenvalues of B_T bounded from below


def _joint_tail(b1, b2, rho):
    """``P(Z1 > b1, Z2 > b2)`` for standard normals of correlation ``rho``, which can be -1 or 1."""
    b1, b2 = np.clip([max(b1, b2), min(b1, b2)], -38, 38)
    rho = np.clip(rho, -1 + 1e-12, 1 - 1e-12)
    c = np.sqrt((1 - rho) * (1 + rho))
    # Condition on Z1. The panels follow the step of the conditional probability
    edges = np.array([b1, b1 + 2, b1 + 5, b1 + 10])
    if abs(rho) > 0.1:
        edges = np.r_[edges, (b2 + c * np.array([-8, -3, 0, 3, 8])) / rho]
    edges = np.unique(np.clip(edges, b1, b1 + 10))
    half = np.diff(edges)[:, None] / 2
    z = edges[:-1, None] + half * (1 + _NODES)
    return float(np.sum(half * _WEIGHTS * norm.pdf(z) * norm.cdf((rho * z - b2) / c)))


class _KnownMaximum(ArithmeticError):
    """The search came close to a maximum that was found before."""


class _FoldIntegral:
    r"""
    The tail probability of ``W`` at ``w``, as an integral over
    :math:`Y=c^Ty`, with ``y`` the standardized ``X``. For ``c`` the direction between two
    constrained maxima, the integral goes over both of them and what is between them, so it does
    not matter whether there are two maxima, or one and a shoulder.

    Given :math:`Y`, the tail of ``W`` is that of Lugannani and Rice with a second constraint: with
    :math:`d=Sc`, :math:`d_0=S_0c` at the maximum for ``Y`` only, :math:`a_\perp` the part of ``a``
    orthogonal to ``d``, and :math:`B_T` on the space orthogonal to both, :math:`r_c^2=r^2-r_Y^2` and
    :math:`q_c=-\lambda|a_\perp||d|\sqrt{\det B_T}/|d_0|`.
    """

    step = 0.25

    def __init__(self, approx, c):
        self.approx, self.c = approx, c / np.linalg.norm(c)
        self.row = approx._to_t @ self.c  # Y = row @ (X - E[X])
        self.marginal = {}
        total = 0.0
        for side in (-1, 1):
            j, eta = 0 if side > 0 else -1, 0.0
            while abs(j) < 200:
                one = self._marginal(j * self.step, eta)
                if one is None:
                    break
                self.marginal[j], eta = one[1:], one[0]
                total += self.step * np.exp(-one[1] / 2) / one[2]
                if one[1] > 100:
                    break
                j += side
        self.total = total

    def _marginal(self, y, eta):
        """The multiplier, ``r_Y^2`` and ``|d_0|`` at ``y``."""
        a = self.approx
        for _ in range(60):
            tilt = a._tilt(eta * self.c)
            if tilt is None:
                return None
            x, S, _ = tilt
            size = np.linalg.norm(S @ self.c)
            gap = y - self.row @ x
            if abs(gap) < 1e-10:
                return eta, a._deviance(eta * self.c, x), size
            eta += np.clip(gap / size**2, -1, 1)
        return None

    def _residual(self, w, y, s, lam, nu):
        a = self.approx
        now = a._residual(w, s, lam)
        if now is None:
            return None
        size, res, gap, grad, x, E, S, Sinv = now
        d, gap_y = S @ self.c, self.row @ (x - a._mean) - y
        res = res + nu * d
        size = max(np.linalg.norm(res), abs(gap) / np.linalg.norm(grad), abs(gap_y))
        return size, np.r_[res, gap, gap_y], grad, d, x, E, S, Sinv

    def _solve(self, w, y, p, H=None):
        """The maximum with both constraints from the start ``p``, which holds ``s`` and the two
        multipliers: the solution, its derivative to ``y``, ``r^2``, the volume of the density and
        the Hessian of ``g``. None if there is no maximum. Newton's method uses the Hessian ``H`` of
        a solution nearby as long as that goes well, as it takes most of the time."""
        k = len(p) - 2

        def inverse(now, H):
            _, _, grad, d, _, _, S, _ = now
            B = np.eye(k) + p[k] * S @ H @ S
            A = np.column_stack([grad, d])
            return B, np.linalg.inv(np.block([[B, A], [A.T, np.zeros((2, 2))]]))

        def hessian(now):
            _, _, _, _, x, E, _, Sinv = now
            return Sinv @ self.approx._hessian(x, E) @ Sinv

        now, fresh = self._residual(w, y, p[:k], *p[k:]), False
        for _ in range(12):
            if now is None:
                return None
            if now[0] < 1e-6:
                break
            if H is None:
                H, fresh = hessian(now), True
            if not np.all(np.isfinite(H)):
                return None
            move, scale = -inverse(now, H)[1] @ now[1], 1.0
            move[:k] = now[-1] @ move[:k]
            while scale > 1e-3:
                new = self._residual(w, y, (p + scale * move)[:k], *(p + scale * move)[k:])
                if new is not None and new[0] < (1 - 0.1 * scale if fresh else 0.3) * now[0]:
                    break
                scale = scale / 2 if fresh and now[0] > 1e-4 else 0.0
            else:
                if not fresh:
                    H = None
                    continue
                if now[0] < 1e-4:  # rounding errors of the numerical derivatives
                    break
                return None
            p, now = p + scale * move, new
            if fresh:
                H, fresh = (None, False) if scale < 1 else (H, False)
        else:
            return None
        H = hessian(now)
        if not np.all(np.isfinite(H)):
            return None
        B, M = inverse(now, H)
        _, _, grad, d, x, _, _, Sinv = now
        Q = np.linalg.qr(np.column_stack([d, grad]), mode="complete")[0]
        val = np.linalg.eigvalsh(Q[:, 2:].T @ B @ Q[:, 2:])
        volume = abs(Q[:, 1] @ grad) * np.linalg.norm(d) * np.sqrt(np.prod(val))
        if np.any(val <= 1e-8) or not volume > 0:
            return None
        slope = np.r_[Sinv @ M[:k, -1], M[k:, -1]]
        return p, slope, self.approx._deviance(p[:k], x - self.approx._mean), volume, H

    def _walk(self, w, y, now, to, halvings=4):
        """The maximum at ``to`` from the one at ``y``."""
        for part in 0.5 ** np.arange(halvings + 1):
            at = y + part * (to - y)
            new = self._solve(w, at, now[0] + (at - y) * now[1], now[4])
            if new is not None:
                return new if part == 1 else self._walk(w, at, new, to, halvings - 1)
        return None

    def _next(self, w, piece, i, side):
        """The maximum at the point ``i + side`` of the grid from those before it, by the cubic
        through the last two if there are two."""
        y, h, now, last = (i + side) * self.step, side * self.step, piece[i], piece.get(i - side)
        if last is not None:
            start = 5 * last[0] + 2 * h * last[1] - 4 * now[0] + 4 * h * now[1]
            new = self._solve(w, y, start, 2 * now[4] - last[4])
            # Not at another maximum
            if new is not None and np.allclose(new[0], start, rtol=0.2, atol=0.2):
                return new
        return self._walk(w, i * self.step, now, y)

    def __call__(self, w, maxima, upper):
        """The tail probability, or None if the integral is not complete."""
        h, pieces = self.step, []
        depth = min(m.r**2 for m in maxima) + 14
        for m in maxima:
            y = self.row @ self.approx._tilt(m.s)[0]
            now = self._solve(w, y, np.r_[m.s, m.lam, 0.0])
            j = int(round(y / h))
            first = None if now is None else self._walk(w, y, now, j * h)
            if first is None or j not in self.marginal:
                continue
            if any(np.allclose(q[j][0], first[0], rtol=1e-4, atol=1e-4) for q in pieces if j in q):
                continue  # on a piece that is done
            piece = {j: first}
            for side in (-1, 1):
                i = j
                while i + side in self.marginal and self.marginal[i][0] < depth:
                    new = self._next(w, piece, i, side)
                    if new is None:
                        break
                    i += side
                    piece[i] = new
            pieces.append(piece)
        js = np.array(sorted(set().union(*pieces)))
        if len(js) < 5 or js[-1] - js[0] + 1 > len(js):
            return None
        # Different pieces with the same Y are taken as independent events. Often they join, and
        # then they are the same from there on
        log_rest, known = np.zeros(len(js)), [[] for _ in js]
        for piece in pieces:
            own = np.array(sorted(piece))
            values = self._conditional(own, [piece[j] for j in own], upper)
            if values is None:
                continue
            for j, value in zip(own, values):
                at, s = j - js[0], piece[j][0]
                if not any(np.allclose(s, other, rtol=1e-3, atol=1e-3) for other in known[at]):
                    known[at].append(s)
                    log_rest[at] += np.log1p(-value)
        p = -np.expm1(log_rest)
        if not all(known) or not np.all(np.isfinite(p)):
            return None
        r2y, d0 = np.array([self.marginal[j] for j in js]).T
        f = h * np.exp(-r2y / 2) / d0 / self.total * p
        # Beyond its ends the surface g = w does not exist, and nothing of weight may be there
        if not max(f[0], f[-1]) < 1e-2 * np.max(f) or not np.sum(f) > 0:
            return None
        return float(np.sum(f))

    def _conditional(self, js, rows, upper):
        """The tail probabilities of ``W`` given ``Y = js * step``."""
        r2y, d0 = np.array([self.marginal[j] for j in js]).T
        lam, r2, volume = np.array([[row[0][-2], row[2], row[3]] for row in rows]).T
        r = -np.sign(lam) * np.sqrt(np.maximum(r2 - r2y, 0.0))
        volume = volume / d0
        q = -lam * volume
        correction, close = 1 / q - 1 / r, np.abs(r) < 0.03
        far = np.flatnonzero(~close)
        if len(far) < 4:
            return None
        for i in np.flatnonzero(close):  # 0/0, so from the four nearest others
            near = far[np.argsort(np.abs(far - i), kind="stable")[:4]]
            correction[i] = np.linalg.solve(np.vander(near - float(i)), correction[near])[-1]
        sign = 1 if upper else -1
        p = norm.sf(sign * r) + sign * norm.pdf(r) * correction
        star = norm.sf(sign * (r + np.log(q / r) / r))
        return np.where(
            (p >= 0) & (p <= 1), p, np.where(np.isfinite(star), star, np.clip(p, 0, 1))
        )


class SmoothFunctionSaddlePointApprox:
    r"""
    Saddle point approximation of the distribution of :math:`W=g(X)`, for a smooth scalar
    function :math:`g` of a random vector :math:`X` of any dimension with a known joint
    cumulant generating function :math:`K`; DiCiccio, Martin and Young (1994).

    :math:`W` itself need not have a moment generating function. The leading case is the
    bootstrap: with :math:`X` a vector of resampled means, :math:`W` can be a variance, a
    regression slope or a correlation, and no resampling is needed.

    For each :math:`w`, the most likely point :math:`x` with :math:`g(x)=w` solves, with a
    multiplier :math:`\lambda`,

    .. math::
        \hat t + \lambda\nabla g(x) = 0, \qquad K'(\hat t) = x, \qquad g(x) = w.

    Write :math:`S=K''(\hat t)^{1/2}`, :math:`a=S\nabla g(x)`,
    :math:`B=I+\lambda S\nabla^2g(x)S`, and :math:`B_T` for the restriction of :math:`B` to
    the space orthogonal to :math:`a`. Then

    .. math::
        P(W\leq w) \approx \Phi(r) + \phi(r)\Big(\frac1r-\frac1q\Big), \qquad
        q = -\lambda|a|\sqrt{\det B_T},

    with :math:`r=\operatorname{sgn}(w-g(K'(0)))\sqrt{2(\langle\hat t,x\rangle-K(\hat t))}`.
    This is (3) of [1], written without the determinants that cancel. For linear :math:`g` it
    is the formula of Lugannani and Rice. It does not change under an increasing transformation
    of :math:`g`.

    The equations are solved by continuation, outwards from :math:`g(K'(0))`, where
    :math:`\hat t=0`. All steps and tolerances follow the spread of :math:`W`, and the result
    does not depend on the points asked for before. Close to the centre, where the formula is
    0/0, its correction term is interpolated.

    **Where there is no solution the result is NaN**: beyond the values that :math:`g(X)` can
    take, and where the path of solutions ends and no other maximum is known to go on at.

    **Several maxima**: the formula assumes one most likely point per :math:`w`, and the path
    from the centre follows one. With outliers in small samples, or a complicated :math:`g` of
    many means, there can be others about as likely. The class searches for them from several
    starting points, and combines their tail probabilities :math:`P_j`. Each is taken as that of
    a half-space :math:`\{u_j^Tz>b_j\}` for a standard normal :math:`z`, with
    :math:`\Phi(-b_j)=P_j` and :math:`u_j` the direction of :math:`\hat t_j`. What the
    half-spaces share is counted once, and a maximum beyond which :math:`g` turns back towards
    its central value is taken off. The density is that of the same combination.

    **Folds**: where a maximum disappears, its :math:`\det B_T` goes to zero and its tail
    probability to infinity. Around such a point the cdf is instead an integral over the direction
    between the two maxima, of the tail probability given the position along it. It is mixed
    gradually with the formula above further away, and the density there is the slope of the
    cdf. ``backend="signed_root"`` does not use it. Where the integral fails, the eigenvalues of
    :math:`B_T` are taken to be at least 0.25, and there is a ``RuntimeWarning``: the result is only
    a rough one. The search can miss a maximum: when in doubt, compare a few points with a
    simulation.

    For the correlation of Efron's 15 law schools, the cdf is within 3% of the exact
    bootstrap distribution, down to probabilities of 0.002, and within 0.011 everywhere, see
    ``examples/example_bootstrap_correlation.py``. Samples with heavy tails need to be larger:
    for a lognormal, 50 observations or more.

    Parameters
    ----------
    cgf : MultivariateCumulantGeneratingFunction
        The cgf :math:`K` of :math:`X`, with a nonsingular covariance matrix. For bootstrap
        means, ``multivariate_sample_mean(multivariate_empirical(z), n)``.
    g : callable
        The function :math:`g`, mapping an array of shape ``(dim,)`` to a number.
    dg : callable, optional
        The gradient of :math:`g`, of shape ``(dim,)``. By default, central differences.
    d2g : callable, optional
        The Hessian of :math:`g`, of shape ``(dim, dim)``. By default, central differences.
    support : tuple of float, optional
        Known bounds of :math:`W`, e.g., ``(-1, 1)`` for a correlation. The cdf is 0 up to the
        lower and 1 from the upper bound on. Default the real line.
    starts : int, optional
        The largest number of starting points of the search for other maxima, at each step of the
        path. Default 10. The search, and the integrals at folds, take much longer than the path
        itself: for a correlation 3 to 25 seconds, for 14 means one or two minutes. They are kept, so
        only the first points asked for are slow. Exact ``dg`` and ``d2g`` help. 0 turns it off.

    Attributes
    ----------
    center : float
        :math:`g(K'(0))`, for the bootstrap the value of the statistic in the sample.
    std : float
        The standard deviation of :math:`W` by the delta method.

    Examples
    --------
    The bootstrap distribution of a variance, a function of two means:

    >>> import numpy as np
    >>> import spapprox as spa
    >>> x = np.array([1.2, 0.3, 2.5, 1.9, 0.8, 3.1, 1.4, 2.2])
    >>> z = np.column_stack([x, x**2])
    >>> cgf = spa.multivariate_sample_mean(spa.multivariate_empirical(z), len(x))
    >>> approx = spa.SmoothFunctionSaddlePointApprox(cgf, lambda m: m[1] - m[0] ** 2)
    >>> round(approx.center, 6), round(float(np.var(x)), 6)
    (0.749375, 0.749375)
    >>> approx.cdf([0.4, 0.7, 1.0]).round(3).tolist()
    [0.17, 0.596, 0.9]

    References
    ----------
    [1] DiCiccio, Martin, Young (1994) - Analytical approximations to bootstrap distribution
        functions using saddlepoint methods. Statistica Sinica 4(1).

    [2] DiCiccio, Martin (1991) - Approximations of marginal tail probabilities for a class of
        smooth functions with applications to Bayesian and conditional inference. Biometrika.
    """

    # The widest step of the continuation, in tilted standard deviations of W, and the smallest
    # fraction of it before the path is taken to end
    _max_step, _min_fraction, _max_nodes = 0.35, 1e-4, 400
    # Within this many standard deviations of the centre the correction term is interpolated
    _window = 0.05
    # With several maxima, the eigenvalues of B_T are at least this, with a warning if it
    # applies to one with more than this share of the tail probability
    _min_eigenvalue, _share_tol = 0.25, 0.1
    # The rays of the search for other maxima: how many, and the lengths of the saddle point along them
    _num_rays, _radii = 200, np.arange(0.5, 10.1, 0.5)
    # Up to this |r| the other maxima are followed both ways, and the steps of r between searches
    _depth, _search_step = 3.0, 0.5
    # The integral over a fold: used in full up to 1 in r away from it, not at all from 2 on, and
    # calculated at points this far apart
    _fold_step = 0.5

    def __init__(self, cgf, g, dg=None, d2g=None, support=(-np.inf, np.inf), starts=10):
        if not isinstance(cgf, MultivariateCumulantGeneratingFunction):
            raise TypeError("cgf should be a MultivariateCumulantGeneratingFunction")
        lower, upper = (float(b) for b in support)
        if not lower < upper:
            raise ValueError("support should be an interval (lower, upper)")
        if int(starts) != starts or starts < 0:
            raise ValueError("starts should be a nonnegative integer")
        self.starts = int(starts)
        self.cgf, self.g, self.dg, self.d2g, self.support = cgf, g, dg, d2g, (lower, upper)
        k = cgf.dim
        self._mean = np.asarray(cgf.dK0, dtype=float).reshape(k)
        # The cgf of X - E[X], without the rounding errors of subtracting <t, E[X]>
        self._loc = np.asarray(cgf.loc_vect, dtype=float).reshape(k) - self._mean
        cov = np.asarray(cgf.d2K0, dtype=float).reshape(k, k)
        sd = np.sqrt(np.diag(cov))
        if not (np.all(np.isfinite(cov)) and np.all(sd > 0)):
            raise ValueError("The covariance matrix of cgf is singular or not finite")
        val, vec = np.linalg.eigh(cov / np.outer(sd, sd))
        if val[0] < 1e-13:
            raise ValueError(
                "The covariance matrix of cgf is singular: leave out the components that are "
                "linear in the others"
            )
        # X = mean + from_y @ y and t = to_t @ s, with y and s of identity covariance
        self._from_y = sd[:, None] * vec * np.sqrt(val)
        self._to_t = vec / np.sqrt(val) / sd[:, None]

        self.center, self.std = 0.0, 1.0  # for the unstandardized derivatives
        self.center = self._g(self._mean)
        if not np.isfinite(self.center):
            raise ValueError("g(K'(0)) should be finite")
        a = self._gradient(self._mean, self._from_y)
        size = np.linalg.norm(a)
        curvature = np.linalg.norm(self._hessian(self._mean, self._from_y))
        # The noise of the numerical gradient is some 1e-13 of g
        if not size > 1e-8 * curvature + 1e-12 * abs(self.center):
            raise ValueError("The gradient of g at the mean K'(0) is zero or not finite")
        self.std = float(size)
        self._axis = a / size
        start = _Solution(0.0, np.zeros(k), 0.0, 1.0, 0.0, 0.0, 1.0)
        self._nodes = {-1: [start], 1: [start]}
        self._fraction = {-1: 1.0, 1: 1.0}
        self._correction_cache = {}
        self._rays_cache = None
        self._others_cache = {}
        # Where the path goes on at another maximum, and where it ends for good
        self._switches = {-1: set(), 1: set()}
        self._ended = {-1: False, 1: False}
        self._folds_cache = {}
        self._near_cache = None, []  # of the last point only

    # ------------------------------------------------------------------------------------
    # The standardized statistic (g - center) / std and its derivatives along the columns of E
    # ------------------------------------------------------------------------------------

    def _g(self, x):
        return (float(self.g(x)) - self.center) / self.std

    def _gradient(self, x, E):
        if self.dg is not None:
            return E.T @ np.asarray(self.dg(x), dtype=float).reshape(len(x)) / self.std
        h = 2e-3
        f = np.array([[self._g(x + j * h * e) for j in (-2, -1, 1, 2)] for e in E.T])
        return f @ np.array([1, -8, 8, -1]) / (12 * h)

    def _hessian(self, x, E):
        k = len(x)
        if self.d2g is not None:
            return E.T @ np.asarray(self.d2g(x), dtype=float).reshape(k, k) @ E / self.std
        if self.dg is not None:
            h = 2e-3
            c = np.array([1, -8, 8, -1]) / (12 * h)
            H = np.array(
                [
                    sum(cj * self._gradient(x + j * h * e, E) for j, cj in zip((-2, -1, 1, 2), c))
                    for e in E.T
                ]
            )
            return (H + H.T) / 2
        h, g0 = 1e-2, self._g(x)

        def second(e):
            f = [self._g(x + j * h * e) for j in (-2, -1, 1, 2)]
            return (-f[0] + 16 * f[1] - 30 * g0 + 16 * f[2] - f[3]) / (12 * h**2)

        H = np.diag([second(e) for e in E.T])
        for i, j in combinations(range(k), 2):
            H[i, j] = H[j, i] = (second(E[:, i] + E[:, j]) - H[i, i] - H[j, j]) / 2
        return H

    # ------------------------------------------------------------------------------------
    # The constrained maximum
    # ------------------------------------------------------------------------------------

    def _tilt(self, s):
        """The point ``x - E[X]`` of the saddle point ``s``, the symmetric root ``S`` of the
        covariance matrix there and its inverse, all but the first standardized; None outside
        the domain."""
        k, t = len(s), self._to_t @ s
        x = np.asarray(self.cgf.dK(t, loc=self._loc), dtype=float).reshape(k)
        C = self._to_t.T @ np.asarray(self.cgf.d2K(t), dtype=float).reshape(k, k) @ self._to_t
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(C))):
            return None
        val, vec = np.linalg.eigh(C)
        if not val[0] > 1e-14 * val[-1]:
            return None
        root = np.sqrt(val)
        return x, vec * root @ vec.T, vec / root @ vec.T

    def _deviance(self, s, x):
        """``r^2`` at the saddle point ``s`` with ``x = X - E[X]``."""
        t = self._to_t @ s
        return 2 * (t @ x - float(np.squeeze(self.cgf.K(t, loc=self._loc))))

    def _residual(self, w, s, lam):
        """The equations, in tilted standard deviations, and what the next Newton step needs."""
        tilt = self._tilt(s)
        if tilt is None:
            return None
        x, S, Sinv = tilt
        E, x = self._from_y @ S, self._mean + x
        a = self._gradient(x, E)
        gap = self._g(x) - w
        size = np.linalg.norm(a)
        if not (np.isfinite(gap) and np.isfinite(size) and size > 0):
            return None
        res = S @ s + lam * a
        return max(np.linalg.norm(res), abs(gap) / size), res, gap, a, x, E, S, Sinv

    @staticmethod
    def _bordered(B, a, res, gap):
        M = np.block([[B, a[:, None]], [a[None, :], np.zeros((1, 1))]])
        try:
            step = np.linalg.solve(M, -np.r_[res, gap])
        except np.linalg.LinAlgError:
            return None
        return step if np.all(np.isfinite(step)) else None

    def _newton(self, w, s, lam, max_iter=40, either_sign=False):
        """Newton's method with step halving for the constrained maximum at ``w``."""
        now = self._residual(w, s, lam)
        for _ in range(max_iter):
            if now is None:
                return None
            size, res, gap, a, x, E, S, Sinv = now
            B = np.eye(len(s)) + lam * self._hessian(x, E)
            if not np.all(np.isfinite(B)):
                return None
            if size < 1e-11:
                return self._solution(w, s, lam, a, B, either_sign)
            step = self._bordered(B, a, res, gap)
            if step is None:
                return None
            ds, scale = Sinv @ step[:-1], 1.0
            while scale > 1e-3:
                new = self._residual(w, s + scale * ds, lam + scale * step[-1])
                if new is not None and new[0] < (1 - 0.1 * scale) * size:
                    break
                # So close, only rounding errors keep a Newton step from helping
                scale = scale / 2 if size > 1e-8 else 0.0
            else:
                # Rounding errors of g and its numerical derivatives stop the decrease
                return self._solution(w, s, lam, a, B, either_sign) if size < 1e-6 else None
            s, lam, now = s + scale * ds, lam + scale * step[-1], new
        return None

    def _solution(self, w, s, lam, a, B, either_sign=False):
        """The parts of the formulas; None if this is no constrained maximum. On the path from the
        centre, g moves away from the centre where the density falls; a second maximum can also
        have the other sign of ``lam``."""
        slope = float(np.linalg.norm(a))
        T = np.linalg.qr(a[:, None], mode="complete")[0][:, 1:]
        val = np.linalg.eigvalsh(T.T @ B @ T)
        if np.any(val <= 1e-10) or (lam * w > 0 and not either_sign):
            return None
        t = self._to_t @ s
        x = np.asarray(self.cgf.dK(t, loc=self._loc), dtype=float).reshape(len(s))
        r2 = self._deviance(s, x)
        if not np.isfinite(r2):
            return None
        volume = slope * float(np.sqrt(np.prod(val)))
        r = float((1 if w >= 0 else -1) * np.sqrt(max(r2, 0.0)))
        soft = float(np.min(val, initial=np.inf))
        capped = slope * float(np.sqrt(np.prod(np.maximum(val, self._min_eigenvalue))))
        return _Solution(w, s, lam, slope, r, -lam * volume, volume, soft, capped)

    def _move(self, start, w, either_sign=False):
        """The solution at ``w`` from the one at ``start``, along the tangent of the path. None
        if Newton's method fails or ends up much further away than the tangent predicts, i.e.,
        at another solution."""
        now = self._residual(start.w, start.s, start.lam)
        if now is None:
            return None
        _, res, _, a, x, E, S, Sinv = now
        B = np.eye(len(res)) + start.lam * self._hessian(x, E)
        if not np.all(np.isfinite(B)):
            return None
        step = self._bordered(B, a, 0 * res, start.w - w)
        if step is None:
            return None
        sol = self._newton(
            w, start.s + Sinv @ step[:-1], start.lam + step[-1], either_sign=either_sign
        )
        if sol is None:
            return None
        moved = np.linalg.norm(S @ (sol.s - start.s))
        return sol if moved <= 5 * np.linalg.norm(step[:-1]) + 1e-6 else None

    def _solve(self, w):
        """The solution at the standardized ``w``, or None. The nodes of the path do not depend
        on ``w``, so neither does the result depend on earlier calls."""
        side = 1 if w >= 0 else -1
        nodes = self._nodes[side]
        while side * (w - nodes[-1].w) > 0:
            if not self._extend(side):
                return None
        i = next(i for i in reversed(range(len(nodes))) if side * (w - nodes[i].w) >= 0)
        if nodes[i].w == w:
            return nodes[i]
        sol = self._move(nodes[i], w)
        if sol is None and i + 1 in self._switches[side]:
            return self._move(nodes[i + 1], w)
        return sol

    def _extend(self, side, switch=True):
        """Add a node to the path; False where the path ends. With ``switch``, a path that ends goes
        on at the likeliest of the other maxima."""
        nodes = self._nodes[side]
        while self._fraction[side] >= self._min_fraction and len(nodes) < self._max_nodes:
            last = nodes[-1]
            step = self._fraction[side] * self._max_step * last.slope
            with np.errstate(all="ignore"):
                sol = self._move(last, last.w + side * step) if step > 0 else None
            if sol is not None:
                nodes.append(sol)
                self._fraction[side] = min(1.5 * self._fraction[side], 1.0)
                return True
            self._fraction[side] /= 4
        if not switch or not self.starts or self._ended[side] or len(nodes) >= self._max_nodes:
            return False
        last = nodes[-1]
        with np.errstate(all="ignore"):
            # Here one was lost, so search again
            others = [o for o in self._others(last) + self._search(last) if o.lam * side < 0]
            for o in sorted(others, key=lambda o: abs(o.r)):
                for part in (1, 0.25, 0.05):
                    sol = self._move(o, last.w + side * part * self._max_step * o.slope)
                    if sol is not None:
                        self._switches[side].add(len(nodes))
                        nodes.append(sol)
                        self._fraction[side] = 1.0
                        return True
        self._ended[side] = True
        return False

    # ------------------------------------------------------------------------------------
    # Other constrained maxima
    # ------------------------------------------------------------------------------------

    def _rays(self):
        """Random directions of the saddle point, the standardized ``g`` along each of them and
        the signed root of the likelihood ratio there, of shape (rays, radii); NaN where ``g`` or
        the cgf is not defined. The seed is fixed, so results can be repeated."""
        if self._rays_cache is None:
            k = len(self._mean)
            u = np.random.default_rng(0).standard_normal((self._num_rays // 2, k))
            u = np.concatenate([np.eye(k), u])
            u = np.concatenate([u, -u]) / np.tile(np.linalg.norm(u, axis=1), 2)[:, None]
            s = (u[:, None, :] * self._radii[:, None]).reshape(-1, k)
            t = s @ self._to_t.T
            x = np.asarray(self.cgf.dK(t, loc=self._loc), dtype=float).reshape(-1, k)
            r2 = 2 * (np.sum(t * x, axis=1) - np.asarray(self.cgf.K(t, loc=self._loc)))
            values = np.full(len(s), np.nan)
            for i in np.flatnonzero(np.isfinite(r2) & np.all(np.isfinite(x), axis=1)):
                try:
                    values[i] = self._g(self._mean + x[i])
                except (ArithmeticError, ValueError):
                    pass  # g is not defined everywhere
            shape = len(u), len(self._radii)
            r = np.sqrt(np.maximum(r2, 0))
            # All rays start at the centre
            values, r = (np.c_[np.zeros(len(u)), v.reshape(shape)] for v in (values, r))
            self._rays_cache = u, values, r
        return self._rays_cache

    def _starting_points(self, w):
        """Points where a ray crosses ``g = w``, the likeliest first, and not close together."""
        u, values, r = self._rays()
        gap = values - w
        i, j = np.nonzero(gap[:, :-1] * gap[:, 1:] <= 0)
        if not len(i):
            return []
        change = gap[i, j] - gap[i, j + 1]
        part = np.divide(gap[i, j], change, out=np.zeros(len(i)), where=change != 0)
        radii = np.r_[0.0, self._radii]
        s = u[i] * (radii[j] + part * (radii[j + 1] - radii[j]))[:, None]
        s = s[np.argsort(r[i, j] + part * (r[i, j + 1] - r[i, j]), kind="stable")]
        out = []
        while len(s) and len(out) < self.starts:
            out.append(s[0])
            s = s[np.linalg.norm(s - s[0], axis=1) > 0.5 * np.linalg.norm(s[0]) + 1e-6]
        return out

    def _climb(self, w, s, is_new):
        """The point and multiplier of the constrained maximum at ``w`` uphill from ``s``, to a few
        digits, or None. Most searches end at the same maximum, so they stop close to one that
        is not new, and the gradient of ``g`` is only of second order."""
        known, h = {}, 2e-3

        def gradient(x):
            if self.dg is not None:
                return self._gradient(x, self._from_y)
            steps = h * self._from_y.T
            return np.array([self._g(x + e) - self._g(x - e) for e in steps]) / (2 * h)

        def parts(s):
            key = s.tobytes()
            if key not in known:
                if not is_new(s):
                    raise _KnownMaximum
                t = self._to_t @ s
                x = np.asarray(self.cgf.dK(t, loc=self._loc), dtype=float).reshape(len(s))
                C = np.asarray(self.cgf.d2K(t), dtype=float).reshape(len(s), len(s))
                C = self._to_t.T @ C @ self._to_t
                rate = t @ x - float(np.squeeze(self.cgf.K(t, loc=self._loc)))
                x = self._mean + x
                known[key] = rate, C, self._g(x) - w, gradient(x)
            return known[key]

        res = spo.minimize(
            lambda s: (parts(s)[0], parts(s)[1] @ s),
            s,
            jac=True,
            method="SLSQP",
            constraints={
                "type": "eq",
                "fun": lambda s: parts(s)[2],
                "jac": lambda s: parts(s)[1] @ parts(s)[3],
            },
            options={"maxiter": 30, "ftol": 1e-6},
        )
        # It can circle around the maximum up to the last iteration: Newton's method decides
        if not np.all(np.isfinite(res.x)):
            return None
        a = parts(res.x)[3]
        return res.x, -(res.x @ a) / (a @ a)

    @staticmethod
    def _is_new(s, found):
        return all(np.linalg.norm(s - o.s) > 1e-2 * (1 + np.linalg.norm(o.s)) for o in found)

    def _others(self, node):
        """The constrained maxima at the same ``w`` as a node of the path, other than the node.

        The search can miss one at one node and find it at the next. So each is followed along the
        path: both ways and through the centre where ``|r|`` is at most ``_depth``, outwards
        beyond. This always takes the same nodes, whatever was asked for before."""
        if not self._others_cache:
            line = []
            for side in (-1, 1):
                nodes, i = self._nodes[side], 0
                while abs(nodes[i].r) < self._depth and (
                    i + 1 < len(nodes) or self._extend(side, switch=False)
                ):
                    i += 1
                line = nodes[i:0:-1] if side < 0 else line + nodes[: i + 1]
            # Search in steps of r, and at both ends
            found, last, n = [], -np.inf, len(line)
            for i, node_i in enumerate(line):
                here = node_i.r - last >= self._search_step or i == n - 1
                found.append([node_i, *(self._search(node_i) if here else [])])
                last = node_i.r if here else last
            steps = [(i - 1, i) for i in range(1, n)] + [(i + 1, i) for i in range(n - 2, -1, -1)]
            for i, j in steps:
                self._follow(found[i], found[j])
            self._others_cache = {f[0].w: f[1:] for f in found}
        before, side = None, 1 if node.w >= 0 else -1
        for i, n in enumerate(self._nodes[side]):
            if n.w not in self._others_cache:
                # As above, where r passes a multiple of the step
                switched = i in self._switches[side]
                here = abs(n.r) // self._search_step > abs(before.r) // self._search_step
                here = here or switched
                found = [n, *(self._search(n) if here else [])]
                self._follow([before, *self._others_cache[before.w]], found)
                if switched:
                    self._add(self._move(before, n.w, either_sign=True), found)
                self._others_cache[n.w] = found[1:]
            if n.w == node.w:
                return self._others_cache[n.w]
            before = n

    def _follow(self, start, found):
        """Add the other maxima at the node ``start[0]`` to those at the node ``found[0]``."""
        for o in start[1:]:
            self._add(self._move(o, found[0].w, either_sign=True), found)

    def _add(self, sol, found):
        if sol is not None and self._is_new(sol.s, found):
            found.append(sol)

    def _search(self, node):
        """The other maxima found by climbing from the starting points."""
        found = [node]
        for s in self._starting_points(node.w):
            try:
                top = self._climb(node.w, s, lambda s: self._is_new(s, found))
                if top is not None:
                    self._add(self._newton(node.w, *top, either_sign=True), found)
            except (ArithmeticError, ValueError, np.linalg.LinAlgError):
                continue
        return found[1:]

    def _around(self, w):
        """The nodes of the path on both sides of ``w``, or the nodes up to it at its end."""
        nodes = self._nodes[1 if w >= 0 else -1]
        i = next((i for i, n in enumerate(nodes) if abs(n.w) >= abs(w)), len(nodes))
        return nodes[max(i - 1, 0) : i + 1]

    def _others_at(self, sol):
        """The maxima other than ``sol`` at the same ``w``, from those at the nodes around it. So
        they do not depend on earlier calls."""
        if not self.starts:
            return []
        found = [sol]
        for node in self._around(sol.w):
            for o in self._others(node):
                same = node.w == sol.w
                self._add(o if same else self._move(o, sol.w, either_sign=True), found)
        return found[1:]

    def _parts(self, sol, others, backend):
        """The half-spaces that stand for the maxima, the one of the path first: whether they add
        to the tail on the side of ``sol.w``, their tail probability, its normal quantile and
        their direction."""
        side = 1 if sol.w >= 0 else -1
        if sol.soft < self._min_eigenvalue:
            own = self._tail(sol, backend)
        else:
            own = self._single(sol, backend, side > 0)
        size = np.linalg.norm(sol.s)
        out = [(True, own, norm.isf(own), sol.s / size if size > 0 else side * self._axis)]
        # Those that add come first
        for o in sorted(others, key=lambda o: (o.lam * side > 0, abs(o.r))):
            p = self._tail(o, backend)
            out.append((o.lam * side < 0, p, norm.isf(p), o.s / np.linalg.norm(o.s)))
        return out

    def _tail(self, sol, backend):
        """The tail probability beyond one of several maxima."""
        r, q = abs(sol.r), abs(sol.lam) * sol.capped
        if backend == "signed_root" or not r > 0:
            return norm.sf(r)
        if backend == "LR":
            p = norm.sf(r) + norm.pdf(r) * (1 / q - 1 / r)
            if 0 < p < 1:
                return p
        return norm.sf(r + np.log(q / r) / r)

    def _combined_tail(self, sol, others, backend):
        """The tail probability on the side of ``sol.w``, over all maxima."""
        total, added = 0.0, []
        for adds, p, b, u in self._parts(sol, others, backend):
            shared = max((_joint_tail(b, c, u @ v) for c, v in added), default=0.0)
            total += p - shared if adds else -shared
            if adds:
                added.append((b, u))
        return min(max(total, 0.0), 1.0)

    def _combined_pdf(self, sol, others):
        """The density of ``W`` in standardized units: that of each maximum, times the share of
        its boundary that is also the boundary of the combination."""
        parts = self._parts(sol, others, "LR")
        own = sol if sol.soft >= self._min_eigenvalue else sol._replace(volume=sol.capped)
        side = 1 if sol.w >= 0 else -1
        ordered = sorted(others, key=lambda o: (o.lam * side > 0, abs(o.r)))
        densities = [norm.pdf(own.r) / own.volume] + [norm.pdf(o.r) / o.capped for o in ordered]

        def beyond(i, j):  # given that the vector is on the boundary of i
            rho = np.clip(parts[i][3] @ parts[j][3], -1 + 1e-12, 1 - 1e-12)
            return norm.cdf((rho * parts[i][2] - parts[j][2]) / np.sqrt((1 - rho) * (1 + rho)))

        total = 0.0
        for i, f in enumerate(densities):
            if parts[i][0]:
                # Outside all the others
                share = min((1 - beyond(i, j) for j in range(len(parts)) if j != i), default=1)
            else:
                share = max(beyond(i, j) for j in range(len(parts)) if parts[j][0])
            total += f * share
        return total

    # ------------------------------------------------------------------------------------
    # Folds, where one of the maxima disappears
    # ------------------------------------------------------------------------------------

    def _places(self, side):
        """The place of each node along the path: the sum of the changes of ``r``, as ``r`` itself
        jumps where the path switches to another maximum."""
        nodes = self._nodes[side]
        steps = [
            0.0 if i + 1 in self._switches[side] else abs(b.r - a.r)
            for i, (a, b) in enumerate(zip(nodes[:-1], nodes[1:]))
        ]
        return side * np.cumsum([0.0, *steps])

    def _reach(self, side, place):
        """Extend the path to the place, if it goes that far."""
        while abs(self._places(side)[-1]) < place and self._extend(side):
            pass

    def _lost(self, here, there):
        """The direction between a maximum that matters at the node ``here``, but is gone at
        ``there``, and the likeliest of those that stay; None if there is none."""
        start, end = [here, *self._others(here)], [there, *self._others(there)]
        p = np.array([self._tail(o, "LR") for o in start])
        matters = p > self._share_tol * p.sum()
        if np.sum(matters) <= len(end):
            return None
        stays = []
        for o in start:
            new = self._move(o, there.w, either_sign=True)
            stays.append(new is not None and not self._is_new(new.s, end))
        gone = [o for o, s, m in zip(start, stays, matters) if m and not s]
        kept = [o for o, s in zip(start, stays) if s]
        if not gone or not kept:
            return None
        points = [self._tilt(min(v, key=lambda o: abs(o.r)).s)[0] for v in (gone, kept)]
        return self._to_t.T @ (points[0] - points[1])

    def _fold(self, side, i):
        """The integral for the fold between the nodes ``i`` and ``i + 1``, the points at which it is
        calculated, and a place for its values; None if there is no fold."""
        if (side, i) not in self._folds_cache:
            a, b = self._nodes[side][i : i + 2]
            c, fold = self._lost(a, b), None
            c = self._lost(b, a) if c is None else c
            if c is not None and np.linalg.norm(c) > 0:
                middle = np.mean(self._places(side)[i : i + 2])
                for other in (-1, 1):
                    self._reach(other, max(other * middle, 0) + 2.5)
                line = self._nodes[-1][:0:-1] + self._nodes[1]
                places = np.r_[self._places(-1)[:0:-1], self._places(1)]
                grid = middle + self._fold_step * np.arange(-5, 6)
                grid = grid[(grid >= places[0]) & (grid <= places[-1])]
                # Strictly increasing, whatever the number of nodes
                places = places + 1e-12 * (np.arange(len(places)) - len(self._nodes[-1]) + 1)
                fold = _FoldIntegral(self, c), np.interp(grid, places, [n.w for n in line]), {}
            self._folds_cache[side, i] = fold
        return self._folds_cache[side, i]

    def _fold_values(self, fold, w):
        """A weight, and the normal quantile of the cdf and the log density at ``w``, by a smooth
        curve through the integrals at the points around it. The density is that of the curve. Next
        to a point where the integral fails the weight goes to 0."""
        integral, grid, known = fold

        def value(i):
            """The quantile at a point of the grid, or None."""
            if not 0 <= i < len(grid):
                return None
            if i not in known:
                sol, known[i] = self._solve(grid[i]), None
                if sol is not None:
                    out = integral(sol.w, [sol, *self._others_at(sol)], sol.w >= 0)
                    if out is not None and 0 < out < 1:
                        known[i] = norm.isf(out) if sol.w >= 0 else norm.ppf(out)
            return known[i]

        i = int(np.clip(np.searchsorted(grid, w), 1, max(len(grid) - 1, 1)))
        if len(grid) < 2 or not grid[0] <= w <= grid[-1]:
            return 0.0, np.zeros(2)
        before, after = value(i - 1) is not None, value(i) is not None
        part = (w - grid[i - 1]) / (grid[i] - grid[i - 1])
        weight = 1.0 if before and after else 1 - part if before else part if after else 0.0
        use = [i - 1] * before + [i] * after
        # A parabola with the point before these and one with the point after them, mixed so that
        # the slope is continuous
        curves = [[j, *use] for j, near in ((i - 2, before), (i + 1, after)) if near]
        curves = [c for c in curves if value(c[0]) is not None] or [use]
        if weight == 0 or len(curves[0]) < 2:
            return 0.0, np.zeros(2)
        width = grid[i] - grid[i - 1]
        fits = [
            np.linalg.solve(np.vander((grid[c] - w) / width), np.array([known[j] for j in c]))
            for c in curves
        ]
        z, slope = np.array([[c[-1], c[-2] / width] for c in fits]).T
        if len(curves) == 2:
            slope = (1 - part) * slope[0] + part * slope[1] + (z[1] - z[0]) / width
            z = (1 - part) * z[0] + part * z[1]
        else:
            z, slope = z[0], slope[0]
        return weight, np.array([z, norm.logpdf(z) + np.log(max(slope, 1e-300))])

    def _near_folds(self, w):
        """The folds near ``w``, as pairs of a weight and the values of :meth:`_fold_values`."""
        if not self.starts:
            return []
        if self._near_cache[0] == w:
            return self._near_cache[1]
        side = 1 if w >= 0 else -1

        def place():
            w_nodes = [abs(n.w) for n in self._nodes[side]]
            return side * np.interp(abs(w), w_nodes, np.abs(self._places(side)))

        self._reach(side, abs(place()) + 2)
        self._others(self._nodes[side][0])  # so that the path near the centre is there
        at, out = place(), []
        for s in (-1, 1):
            places = self._places(s)
            for i in range(len(places) - 1):
                lower, upper = sorted(places[i : i + 2])
                weight = 2 - max(lower - at, at - upper, 0.0)
                if weight > 0:
                    fold = self._fold(s, i)
                    if fold is not None:
                        share, values = self._fold_values(fold, w)
                        if share > 0:
                            out.append((min(weight, 1.0) * share, values))
        self._near_cache = w, out
        return out

    def _blend(self, w, value, which):
        """Blend ``value`` at ``w``, a normal quantile (``which=0``) or a log density (1), with the
        integrals for the folds near it."""
        folds = [(u, v[which]) for u, v in self._near_folds(w)]
        if not folds:
            return value
        weight, values = np.array(folds).T
        if not np.isfinite(value):
            return value
        top = np.max(weight)
        return (1 - top) * value + top * (weight @ values) / np.sum(weight)

    def _is_rough(self, w, backend):
        """Whether the result is rough at ``w``: a maximum that matters disappears between the nodes
        around it, or is about to at one of them, and there is no integral to replace it."""
        others = [self._others(n) for n in self._around(w)]
        rough = False
        for node, here in zip(self._around(w), others):
            if here:
                p = np.array([self._tail(o, "LR") for o in (node, *here)])
                soft = np.array([o.soft for o in (node, *here)])
                matters = p > self._share_tol * p.sum()
                rough = rough or np.any((soft < self._min_eigenvalue) & matters)
                rough = rough or np.sum(matters) > 1 + min(len(o) for o in others)
        if not rough or backend == "signed_root":
            return bool(rough)
        return not any(u == 1 for u, _ in self._near_folds(w))

    def _warn(self, w, backend, stacklevel):
        """Warn for the standardized points ``w`` where the result is rough."""
        if not self.starts:
            return
        with np.errstate(all="ignore"):
            bad = [v for v in w if self._is_rough(v, backend)]
        if bad:
            bad = [self.center + self.std * v for v in bad]
            where = f"w = {bad[0]:.6g}"
            if len(bad) > 1:
                where = f"{len(bad)} points between w = {min(bad):.6g} and {max(bad):.6g}"
            warnings.warn(
                f"The result is rough at {where}: one of several constrained maxima "
                "disappears near there. Compare with a simulation.",
                RuntimeWarning,
                stacklevel=stacklevel,
            )

    # ------------------------------------------------------------------------------------
    # Distribution function, density and quantiles
    # ------------------------------------------------------------------------------------

    @staticmethod
    def _correction(sol, backend):
        if backend == "LR":
            return 1 / sol.r - 1 / sol.q if sol.r != 0 and sol.q != 0 else np.nan
        ratio = sol.q / sol.r if sol.r != 0 else np.nan
        return np.log(ratio) / sol.r if ratio > 0 else np.nan

    def _central_correction(self, w, backend):
        """The correction term close to the centre, where it is a difference of large numbers:
        the cubic through four points around it."""
        if backend not in self._correction_cache:
            h = self._window * np.array([-2.0, -1.0, 1.0, 2.0])
            sols = [self._solve(v) for v in h]
            values = [np.nan if sol is None else self._correction(sol, backend) for sol in sols]
            self._correction_cache[backend] = np.linalg.solve(np.vander(h), values)
        return np.polyval(self._correction_cache[backend], w)

    def _single(self, sol, backend, upper):
        """The cdf, or the upper tail, from the maximum on the path only."""
        sign, r, w = -1 if upper else 1, sol.r, sol.w
        if backend == "signed_root":
            return norm.cdf(sign * r)

        def correction(backend):
            if abs(w) < self._window:
                return self._central_correction(w, backend)
            return self._correction(sol, backend)

        if backend == "LR":
            p = norm.cdf(sign * r) + sign * norm.pdf(r) * correction("LR")
            if not (p < 0 or p > 1):
                return p
        return norm.cdf(sign * (r + correction("BN")))

    def _cdf_at(self, w, backend, upper):
        """The cdf, or the upper tail, at one standardized ``w``."""
        if not np.isfinite(w):
            return np.nan
        with np.errstate(all="ignore"):
            sol = self._solve(w)
            if sol is None:
                return np.nan
            others = self._others_at(sol)
            p = self._combined_tail(sol, others, backend) if others else None
            upside = w >= 0
            if backend != "signed_root" and self._near_folds(w):
                if p is None:
                    p = self._single(sol, backend, upside)
                z = self._blend(w, norm.isf(p) if upside else norm.ppf(p), 0)
                return norm.sf(z) if upper else norm.cdf(z)
            if p is None:
                return self._single(sol, backend, upper)
        return p if upper == upside else 1 - p

    @staticmethod
    def _check(backend, tail):
        if backend not in _BACKENDS:
            raise ValueError(f"backend should be one of {_BACKENDS}, got {backend!r}")
        if tail not in ("lower", "upper"):
            raise ValueError(f"tail should be 'lower' or 'upper', got {tail!r}")

    def _evaluate(self, w, f, below, above, fillna, backend):
        """``f`` at the standardized points, with the values outside the support given."""
        wrapper = PandasWrapper(w)
        wa = np.asarray(w, dtype=float)
        out, inside = np.empty(wa.shape), []
        for idx, v in np.ndenumerate(wa):
            if v <= self.support[0]:
                out[idx] = below
            elif v >= self.support[1]:
                out[idx] = above
            else:
                v = (v - self.center) / self.std
                out[idx] = f(v)
                if not np.isnan(out[idx]):
                    inside.append(v)
        self._warn(inside, backend, 4)
        out = np.where(np.isnan(out), fillna, out)
        return float(out) if out.ndim == 0 else wrapper.wrap(out)

    def cdf(self, w, tail="lower", backend="LR", fillna=np.nan):
        r"""
        Distribution function :math:`P(W\leq w)`, or the upper tail :math:`P(W>w)`.

        Parameters
        ----------
        w : array_like
            Points at which to evaluate.
        tail : {"lower", "upper"}, optional
            ``"upper"`` computes :math:`P(W>w)` directly, which keeps the digits of a small
            probability.
        backend : {"LR", "BN", "signed_root"}, optional
            ``"LR"`` (default) is the full formula, in the form of Lugannani and Rice. Where
            it leaves :math:`[0, 1]`, ``"BN"`` replaces it: Barndorff-Nielsen's
            :math:`\Phi(r+\log(q/r)/r)`. ``"signed_root"`` is the first-order
            :math:`\Phi(r)`, formula (2) of [1], which needs no Hessian at the solution but is
            off by 0.06 for the law school correlation.
        fillna : float, optional
            Value returned where there is no solution. Default is NaN.

        Returns
        -------
        float or array_like
            The probabilities, of the same shape and type as ``w``.
        """
        self._check(backend, tail)
        upper = tail == "upper"
        return self._evaluate(
            w,
            lambda v: self._cdf_at(v, backend, upper),
            float(upper),
            float(not upper),
            fillna,
            backend,
        )

    def pdf(self, w, fillna=np.nan):
        r"""
        Density of :math:`W` by Laplace's method,
        :math:`\phi(r)/(|a|\sqrt{\det B_T})`. It is not normalized: for the law school
        correlation it integrates to 1.10. With several maxima, see the class.

        Parameters
        ----------
        w : array_like
            Points at which to evaluate.
        fillna : float, optional
            Value returned where there is no solution. Default is NaN.

        Returns
        -------
        float or array_like
            The density, of the same shape and type as ``w``.
        """

        def f(v):
            with np.errstate(all="ignore"):
                sol = self._solve(v) if np.isfinite(v) else None
                if sol is None:
                    return np.nan
                others = self._others_at(sol)
                f = self._combined_pdf(sol, others) if others else norm.pdf(sol.r) / sol.volume
                if self._near_folds(v):
                    f = np.exp(self._blend(v, np.log(f), 1))
            return f / self.std

        return self._evaluate(w, f, 0.0, 0.0, fillna, "LR")

    def ppf(self, q, tail="lower", backend="LR", fillna=np.nan):
        r"""
        Quantiles: the :math:`w` with ``cdf(w, tail, backend)`` equal to ``q``. With
        ``q=[0.05, 0.95]`` they form the 90% percentile interval of the bootstrap.

        Parameters
        ----------
        q : array_like
            Probabilities in :math:`(0, 1)`.
        tail : {"lower", "upper"}, optional
            With ``"upper"``, ``q`` is the probability above the quantile.
        backend : {"LR", "BN", "signed_root"}, optional
            See :meth:`cdf`.
        fillna : float, optional
            Value returned where the path of solutions ends before the quantile. Default is NaN.

        Returns
        -------
        float or array_like
            The quantiles, of the same shape and type as ``q``.
        """
        self._check(backend, tail)
        wrapper = PandasWrapper(q)
        qa = np.asarray(q, dtype=float)
        if not np.all((qa > 0) & (qa < 1)):
            raise ValueError("q must lie in (0, 1)")
        out = np.empty(qa.shape)
        for idx, v in np.ndenumerate(qa):
            out[idx] = self._ppf_at(v, backend, tail == "upper")
        self._warn(out[~np.isnan(out)], backend, 3)
        out = self.center + self.std * out
        out = np.where(np.isnan(out), fillna, out)
        return float(out) if out.ndim == 0 else wrapper.wrap(out)

    def _ppf_at(self, q, backend, upper):
        sign = -1 if upper else 1

        def f(w):  # increasing
            p = self._cdf_at(w, backend, upper)
            return sign * (np.log(max(p, np.finfo(float).tiny)) - np.log(q))

        f0 = f(0.0)
        if f0 == 0 or np.isnan(f0):
            return f0
        side = 1 if f0 < 0 else -1
        nodes, i, a = self._nodes[side], 1, 0.0
        while i < len(nodes) or self._extend(side):
            b = nodes[i].w
            if side * f(b) >= 0:
                return spo.brentq(f, *sorted((a, b)), xtol=1e-13)
            a, i = b, i + 1
        return np.nan
