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


class _Solution(NamedTuple):
    """A constrained maximum at ``w``, in the standardized coordinates."""

    w: float
    s: np.ndarray
    lam: float
    slope: float  # |a|, how fast the statistic moves per tilted standard deviation
    r: float
    q: float
    volume: float  # |a| sqrt(det B_T)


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

    **A second maximum**: the formula assumes one most likely point per :math:`w`, and follows
    the one that starts at the centre. Where there is a second one about as likely, the result
    is wrong. This happens with outliers in small samples, and with a complicated :math:`g` of
    many means. The class searches for a second one from several starting points, and gives a
    ``RuntimeWarning`` if its tail probability is over 5% of that of the first. It does not
    change the result. The search can miss one: when in doubt, compare a few points with a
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
        The largest number of starting points of the search for a second maximum, at each step
        of the path. Default 10. The search takes a few times as long as the path itself, but
        its result is kept, so only the first points asked for are slower. 0 turns it off.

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
    # A second maximum counts from this fraction of the tail probability of the first
    _weight_tol = 0.05
    # The rays of the search for it: how many, and the lengths of the saddle point along them
    _num_rays, _radii = 200, np.arange(0.5, 10.1, 0.5)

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
        start = _Solution(0.0, np.zeros(k), 0.0, 1.0, 0.0, 0.0, 1.0)
        self._nodes = {-1: [start], 1: [start]}
        self._fraction = {-1: 1.0, 1: 1.0}
        self._correction_cache = {}
        self._rays_cache = None
        self._weight_cache = {}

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
        return _Solution(w, s, lam, slope, r, -lam * volume, volume)

    def _move(self, start, w):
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
        sol = self._newton(w, start.s + Sinv @ step[:-1], start.lam + step[-1])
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
    # The search for a second constrained maximum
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
            options={"maxiter": 50, "ftol": 1e-6},
        )
        if not (res.success and np.all(np.isfinite(res.x))):
            return None
        a = parts(res.x)[3]
        return res.x, -(res.x @ a) / (a @ a)

    def _others(self, node):
        """The constrained maxima at the same ``w`` as ``node``, other than ``node``."""
        found = [node]

        def is_new(s):
            return all(np.linalg.norm(s - o.s) > 1e-2 * (1 + np.linalg.norm(o.s)) for o in found)

        for s in self._starting_points(node.w):
            try:
                top = self._climb(node.w, s, is_new)
                if top is None:
                    continue
                sol = self._newton(node.w, *top, either_sign=True)
            except (ArithmeticError, ValueError, np.linalg.LinAlgError):
                continue
            if sol is not None and is_new(sol.s):
                found.append(sol)
        return found[1:]

    def _weight(self, node):
        """The tail probability beyond the other maxima at a node of the path, as a fraction of
        that beyond the node itself."""
        if node.w not in self._weight_cache:
            total = 0.0
            for o in self._others(node):
                r, q = abs(o.r), abs(o.q)
                total += norm.sf(r + np.log(q / r) / r) if r > 0 and q > 0 else 0.5
            own = self._cdf_at(node.w, "LR", node.w >= 0) if total > 0 else 1.0
            own = own if own > 0 else norm.sf(abs(node.r))
            self._weight_cache[node.w] = total / max(own, np.finfo(float).tiny)
        return self._weight_cache[node.w]

    def _warn(self, w, stacklevel):
        """Warn if there is a second maximum at one of the standardized points ``w``. The search
        is at the nodes of the path on both sides of each point, and is kept."""
        if not self.starts:
            return
        bad, weight = [], 0.0
        for v in w:
            nodes = self._nodes[1 if v >= 0 else -1]
            i = next((i for i, n in enumerate(nodes) if abs(n.w) >= abs(v)), None)
            if i is None:
                continue  # No solution, the result is NaN
            with np.errstate(all="ignore"):
                here = max(self._weight(n) for n in nodes[max(i - 1, 0) : i + 1])
            if here > self._weight_tol:
                bad.append(self.center + self.std * v)
                weight = max(weight, here)
        if bad:
            where = f"w = {bad[0]:.6g}"
            if len(bad) > 1:
                where = f"{len(bad)} points between w = {min(bad):.6g} and {max(bad):.6g}"
            warnings.warn(
                f"There is a second constrained maximum at {where}, which the result leaves "
                f"out. Its tail probability is up to {weight:.2g} times that of the first. "
                "Compare with a simulation.",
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

    def _cdf_at(self, w, backend, upper):
        """The cdf, or the upper tail, at one standardized ``w``."""
        if not np.isfinite(w):
            return np.nan
        with np.errstate(all="ignore"):
            sol = self._solve(w)
        if sol is None:
            return np.nan
        sign, r = -1 if upper else 1, sol.r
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
        correlation it integrates to 1.10.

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
            return np.nan if sol is None else norm.pdf(sol.r) / sol.volume / self.std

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
