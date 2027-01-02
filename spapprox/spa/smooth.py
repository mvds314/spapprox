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
    take, and where the path of solutions ends in a fold.

    **Several maxima**: the formula assumes one most likely point per :math:`w`, and the path
    from the centre follows one. With outliers in small samples, or a complicated :math:`g` of
    many means, there can be others about as likely. The class searches for them from several
    starting points, and combines their tail probabilities :math:`P_j`. Each is taken as that of
    a half-space :math:`\{u_j^Tz>b_j\}` for a standard normal :math:`z`, with
    :math:`\Phi(-b_j)=P_j` and :math:`u_j` the direction of :math:`\hat t_j`. What the
    half-spaces share is counted once, and a maximum beyond which :math:`g` turns back towards
    its central value is taken off. The density is that of the same combination.

    Just before a maximum disappears in a fold, its :math:`\det B_T` goes to zero and its tail
    probability to infinity. So with several maxima the eigenvalues of :math:`B_T` are taken to be
    at least 0.25. Where that matters, or where a maximum that matters has just disappeared,
    there is a ``RuntimeWarning``, and the result is only a rough one. The search can miss a maximum: when in doubt, compare a few points with a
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
        path. Default 10. The search takes a few times as long as the path itself, but its
        result is kept, so only the first points asked for are slower. 0 turns it off.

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
    [0.18, 0.596, 0.9]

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
    _min_eigenvalue, _share_tol = 0.25, 0.05
    # The rays of the search for other maxima: how many, and the lengths of the saddle point along them
    _num_rays, _radii = 200, np.arange(0.5, 10.1, 0.5)
    # Up to this |r| the other maxima are followed both ways, and the steps of r between searches
    _depth, _search_step = 3.0, 0.5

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
        r2 = 2 * (t @ x - float(np.squeeze(self.cgf.K(t, loc=self._loc))))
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
        before = next(n for n in reversed(nodes) if side * (w - n.w) >= 0)
        return before if before.w == w else self._move(before, w)

    def _extend(self, side):
        """Add a node to the path; False where the path ends."""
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
                while abs(nodes[i].r) < self._depth and (i + 1 < len(nodes) or self._extend(side)):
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
        before = None
        for n in self._nodes[1 if node.w >= 0 else -1]:
            if n.w not in self._others_cache:
                # As above, where r passes a multiple of the step
                here = abs(n.r) // self._search_step > abs(before.r) // self._search_step
                found = [n, *(self._search(n) if here else [])]
                self._follow([before, *self._others_cache[before.w]], found)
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

    def _is_rough(self, w):
        """Whether a maximum that matters disappears between the nodes around ``w``, or is about
        to at one of them."""
        others = [self._others(n) for n in self._around(w)]
        for node, here in zip(self._around(w), others):
            if here:
                p = np.array([self._tail(o, "LR") for o in (node, *here)])
                soft = np.array([o.soft for o in (node, *here)])
                matters = p > self._share_tol * p.sum()
                if np.any((soft < self._min_eigenvalue) & matters):
                    return True
                if np.sum(matters[1:]) > min(len(o) for o in others):
                    return True
        return False

    def _warn(self, w, stacklevel):
        """Warn for the standardized points ``w`` where the result is rough."""
        if not self.starts:
            return
        with np.errstate(all="ignore"):
            bad = [v for v in w if self._is_rough(v)]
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
            if not others:
                return self._single(sol, backend, upper)
            p = self._combined_tail(sol, others, backend)
        return p if upper == (w >= 0) else 1 - p

    @staticmethod
    def _check(backend, tail):
        if backend not in _BACKENDS:
            raise ValueError(f"backend should be one of {_BACKENDS}, got {backend!r}")
        if tail not in ("lower", "upper"):
            raise ValueError(f"tail should be 'lower' or 'upper', got {tail!r}")

    def _evaluate(self, w, f, below, above, fillna):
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
        self._warn(inside, 4)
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
            w, lambda v: self._cdf_at(v, backend, upper), float(upper), float(not upper), fillna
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
                if others:
                    return self._combined_pdf(sol, others) / self.std
            return norm.pdf(sol.r) / sol.volume / self.std

        return self._evaluate(w, f, 0.0, 0.0, fillna)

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
        self._warn(out[~np.isnan(out)], 3)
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
