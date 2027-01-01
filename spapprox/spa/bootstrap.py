"""
Saddle point approximations of the root of an estimating equation, e.g., a bootstrapped or
jackknifed M-estimator, and of the bootstrap distribution of studentized statistics.

The Monte Carlo conditional bootstrap is in :mod:`spapprox.bootstrap`.
"""

import operator
import warnings

import numpy as np
import scipy.optimize as spo
import scipy.stats as sps
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline

from ..cgfs import (
    MultivariateCumulantGeneratingFunction,
    UnivariateCumulantGeneratingFunction,
    poisson,
)
from ..util import PandasWrapper
from .base import _outlier_counts, _outlier_indices, _solve_increasing
from .multivariate import BivariateSaddlePointApprox
from .univariate import UnivariateSaddlePointApprox


def _upper_quantile(S, q, x0, step, xtol):
    """
    Solve ``S(x) = q`` for an upper tail ``S``, on the log scale, so that a small ``q`` keeps its
    relative accuracy. The bracket is searched from ``x0``, see :func:`_solve_increasing`.
    """
    tiny = np.finfo(float).tiny

    def f(x):  # increasing; NaN where S is
        return np.log(q) - np.log(np.maximum(S(x), tiny))

    return _solve_increasing(f, 0.0, x0, step, xtol=xtol)


def _warn_flat_score(stacklevel):
    """Warn that a numerical derivative of the score, and so the density, is exactly zero."""
    warnings.warn(
        "The numerical derivative of the estimating equation in tau is exactly zero, and so is the "
        "density. Probably psi has jumps, such as sign(x - tau) for the median: then the density "
        "is wrong, as it needs a psi that is continuous in tau",
        RuntimeWarning,
        stacklevel=stacklevel + 1,
    )


def _has_jump(score, lo, hi, cells=32, halvings=25, candidates=4):
    """
    Whether one of the values of the vector ``score(tau)`` jumps for ``tau`` between ``lo`` and
    ``hi``. The largest changes between the points of a grid, compared with the typical change of
    the same value, are followed while the cell is halved: the change of a continuous function
    vanishes, a jump stays. So a score that is continuous but steep does not count, nor does a
    pole, where the change grows. False if ``score`` fails somewhere.
    """
    try:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            grid = np.linspace(lo, hi, cells + 1)
            z = np.array([np.ravel(score(t)) for t in grid], dtype=float)
            change = np.diff(z, axis=0)
            typical = np.median(change, axis=0)
            excess = np.abs(change - typical)
            excess = np.where(np.isfinite(excess), excess, 0.0)
            cell = np.argmax(excess, axis=0)
            largest = np.max(excess, axis=0)
            for i in np.argsort(-largest)[:candidates]:
                k = cell[i]
                a, b, za, zb, slope = grid[k], grid[k + 1], z[k, i], z[k + 1, i], typical[i]
                start = max(abs(zb - za), largest[i])
                if not start > 1e-9 * np.max(np.abs(z[:, i])):
                    continue
                for _ in range(halvings):
                    c, slope = (a + b) / 2, slope / 2
                    zc = float(np.ravel(score(c))[i])
                    if abs(zc - za - slope) > abs(zb - zc - slope):
                        b, zb = c, zc
                    else:
                        a, za = c, zc
                if 1e-3 * start < abs(zb - za) < 3 * start:
                    return True
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        pass
    return False


def _warn_jumping_score(stacklevel):
    """Warn that the score jumps, which its numerical derivative does not see."""
    warnings.warn(
        "psi has jumps in tau, which its numerical derivative does not see, so the density is wrong, "
        "also if it is normalized. The density needs a psi that is continuous in tau",
        RuntimeWarning,
        stacklevel=stacklevel + 1,
    )


class EstimatingEquationSaddlePointApprox:
    r"""
    Saddle point approximation of the distribution of the root :math:`\hat\tau` of an
    estimating equation :math:`S(\tau)=0`, where :math:`S(\tau)` is a random function of the
    scalar parameter :math:`\tau`, possibly conditional on a second statistic :math:`T_1=t_1`.

    If :math:`S` is decreasing in :math:`\tau`, then :math:`\hat\tau\leq\tau` if and only if
    :math:`S(\tau)\leq 0`, so that, see [1] and [2] Section 4,

    .. math::
        P(\hat\tau\leq\tau) = P(S(\tau)\leq 0 \mid T_1=t_1),

    which is approximated, for each :math:`\tau`, with the Lugannani-Rice approximation of
    :math:`S(\tau)`, or with the Skovgaard (1987) double saddle point approximation if there
    is conditioning. If :math:`S` is increasing, the survival function is used instead.

    The density follows from the density of :math:`S(\tau)` at zero, times the tilted
    expectation of the Jacobian, see [3] and [4],

    .. math::
        f(\tau) \approx \left|\mathbb{E}_{\hat s}\left[\partial_\tau S(\tau)\right]\right|
        f_{S(\tau)\mid T_1}(0\mid t_1),\qquad
        \mathbb{E}_{\hat s}\left[\partial_\tau S(\tau)\right]
        = \frac{\partial_\tau K(\hat s;\tau)}{\hat s_S},

    where :math:`K(\cdot;\tau)` is the cgf of :math:`S(\tau)`, or of :math:`(T_1,S(\tau))`,
    :math:`\hat s` its saddle point at :math:`S=0` (and :math:`T_1=t_1`), and :math:`\hat s_S`
    the component of :math:`\hat s` belonging to :math:`S`.

    The most common case is a weighted estimating equation
    :math:`S(\tau)=\sum_i\psi(x_i;\tau)W_i` with i.i.d. random weights :math:`W_i`, see
    :meth:`from_resampling`. Then the choice of the weights and of the conditioning gives the
    resampling scheme, see [2]:

    =========================  =====================  ======================
    Resampling scheme          Weights :math:`W_i`    Conditioning
    =========================  =====================  ======================
    multinomial bootstrap      Poisson(1)             :math:`\sum W_i = n`
    Dirichlet bootstrap        exponential(1)         :math:`\sum W_i = n`
    delete-:math:`m` jackknife Bernoulli(1/2)         :math:`\sum W_i = n-m`
    =========================  =====================  ======================

    The sample mean is the special case :math:`\psi(x;\tau)=x-\tau`.

    The density needs an :math:`S(\tau)` that is continuous in :math:`\tau`, as its derivative
    does not see jumps. For a score with jumps, such as :math:`\text{sign}(x-\tau)` for the median,
    :meth:`pdf` is wrong: zero where the score is constant between the jumps. There is a
    ``RuntimeWarning`` then, and if a jump is found within ``bracket``, or else within four
    standard deviations of ``tau``.
    :meth:`cdf` uses no derivative in :math:`\tau`.

    Parameters
    ----------
    cgf : callable
        Function of :math:`\tau` returning the cgf of :math:`S(\tau)`, a
        :class:`UnivariateCumulantGeneratingFunction`, or, if ``given`` is supplied, the
        bivariate cgf of :math:`(T_1, S(\tau))`, in that order.
    given : float, optional
        The value :math:`t_1` of the conditioning statistic :math:`T_1`.
    decreasing : bool, optional
        Whether :math:`S(\tau)` is decreasing in :math:`\tau`. Default is ``True``.
    bracket : tuple of float, optional
        Interval of :math:`\tau` containing (almost all of) the distribution. Needed for
        :meth:`ppf`, :meth:`mean` and :meth:`var`.
    delta : float, optional
        Span of the lattice of :math:`S(\tau)`, given :math:`T_1=t_1`, for a discrete
        :math:`S(\tau)`, e.g., a mean of integer data under the multinomial bootstrap or the
        jackknife. Then the lattice-corrected cdf is used, see
        :meth:`UnivariateSaddlePointApprox.cdf` and
        :meth:`MultivariateSaddlePointApprox.conditional_cdf`: for decreasing :math:`S`,
        :math:`P(S(\tau)\leq s^-)` with :math:`s^-` the largest lattice point
        :math:`\leq 0`, for increasing :math:`S`, :math:`1-P(S(\tau)\leq s^{--})` with
        :math:`s^{--}` the largest lattice point :math:`<0`. Default is ``None``: continuous.
    lattice_point : callable, optional
        Function of :math:`\tau` returning a point of the lattice of :math:`S(\tau)`.
        Required with ``delta``; set by :meth:`from_resampling`.

    Notes
    -----
    See ``examples/example_bootstrap_multinomial.py``,
    ``examples/example_bootstrap_dirichlet.py``, ``examples/example_bootstrap_lattice.py``,
    ``examples/example_bootstrap_robust_estimator.py`` and
    ``examples/example_jackknife_estimating_equation.py``.

    References
    ----------
    [1] Daniels (1983) - Saddlepoint approximations for estimating equations
    [2] Booth and Butler (1990) - Randomization distributions and saddlepoint
        approximations in generalized linear models
    [3] Spady (1991) - Saddlepoint approximations for regression models
    [4] Davison and Hinkley (1997) - Bootstrap methods and their application, Section 9.5
    """

    def __init__(
        self, cgf, given=None, decreasing=True, bracket=None, delta=None, lattice_point=None
    ):
        if not callable(cgf):
            raise TypeError("cgf must be a callable returning a cgf for each tau")
        if bracket is not None:
            bracket = (float(bracket[0]), float(bracket[1]))
            if not bracket[0] < bracket[1]:
                raise ValueError("bracket must be an increasing pair")
        if delta is not None:
            if not delta > 0:
                raise ValueError("delta must be positive")
            if not callable(lattice_point):
                raise ValueError("delta requires a callable lattice_point")
        self.cgf = cgf
        self.given = None if given is None else float(given)
        self.decreasing = bool(decreasing)
        self.bracket = bracket
        self.delta = None if delta is None else float(delta)
        self.lattice_point = lattice_point

    @classmethod
    def from_resampling(cls, psi, x, weights, given=None, **kwargs):
        r"""
        Approximation for the weighted estimating equation
        :math:`S(\tau)=\sum_i\psi(x_i;\tau)W_i` with i.i.d. weights :math:`W_i`, optionally
        conditional on :math:`\sum_i W_i=` ``given``.

        The cgf of :math:`(\sum_i W_i, S(\tau))` is built from the existing algebra:
        the weights are stacked with
        :meth:`MultivariateCumulantGeneratingFunction.from_univariate`, and mapped with
        :meth:`MultivariateCumulantGeneratingFunction.ldot`.

        Parameters
        ----------
        psi : callable
            ``psi(x, tau)`` returns the vector :math:`(\psi(x_i;\tau))_i` of length
            ``len(x)``.
        x : array_like
            The observations, one per row.
        weights : UnivariateCumulantGeneratingFunction
            The cgf of the weights, e.g., ``poisson(1)``, ``exponential()`` or
            ``binomial(1, 0.5)``.
        given : float, optional
            The value of :math:`\sum_i W_i` to condition on.
        **kwargs :
            Passed on to the constructor. With ``delta``, the weights must be integer valued
            and all :math:`\psi(x_i;\tau)` equal modulo ``delta`` (and multiples of ``delta``
            without ``given``), e.g., :math:`\psi(x;\tau)=x-\tau` with integer data and
            ``delta=1``. Then ``lattice_point`` defaults to ``given`` times
            :math:`\psi(x_1;\tau)`.
        """
        if not isinstance(weights, UnivariateCumulantGeneratingFunction):
            raise TypeError("weights must be a UnivariateCumulantGeneratingFunction")
        x = np.asanyarray(x, dtype=float)
        n = len(x)
        W = MultivariateCumulantGeneratingFunction.from_univariate(*[weights] * n)

        def cgf(tau):
            z = np.asarray(psi(x, tau), dtype=float)
            if z.shape != (n,):
                raise ValueError(f"psi must return a vector of length {n}")
            return W.ldot(z if given is None else np.vstack([np.ones(n), z]))

        if kwargs.get("delta") is not None and kwargs.get("lattice_point") is None:
            kwargs["lattice_point"] = lambda tau: (
                (0.0 if given is None else given) * float(np.asarray(psi(x, tau), dtype=float)[0])
            )
        approx = cls(cgf, given=given, **kwargs)
        approx._psi = lambda tau: psi(x, tau)
        return approx

    def _score(self, tau):
        """
        What is searched for jumps: the scores of the observations, or without these the mean and
        the variance of :math:`S(\\tau)`.
        """
        if hasattr(self, "_psi"):
            return self._psi(tau)
        c = self.cgf(tau)
        return np.array([np.ravel(c.dK0)[-1], np.ravel(c.d2K0)[-1]])

    def _check_jumps(self, taus):
        """Warn if the score jumps around ``taus``. A range that was searched is not searched again."""
        taus = taus[np.isfinite(taus)]
        if taus.size == 0:
            return
        lo, hi = np.min(taus), np.max(taus)
        if self.bracket is not None:
            lo, hi = min(lo, self.bracket[0]), max(hi, self.bracket[1])
        done = getattr(self, "_jumps_cache", None)
        if done is None or lo < done[0] or hi > done[1]:
            a, b = lo, hi
            if self.bracket is None:
                mid = float(np.median(taus))
                h = 1e-4 * max(1.0, abs(mid))
                with np.errstate(all="ignore"):
                    mean = [np.ravel(self.cgf(mid + d).dK0)[-1] for d in (-h, h)]
                    sd = np.sqrt(np.ravel(self.cgf(mid).d2K0)[-1])
                    width = 4 * sd * 2 * h / abs(mean[1] - mean[0])
                if not np.isfinite(width):
                    width = max(1.0, abs(mid))
                a, b = lo - width, hi + width
            done = self._jumps_cache = (lo, hi, _has_jump(self._score, a, b))
        if done[2]:
            _warn_jumping_score(stacklevel=3)

    def _spa(self, c):
        if self.given is None:
            if not isinstance(c, UnivariateCumulantGeneratingFunction):
                raise TypeError("Without given, cgf(tau) must be univariate")
            return UnivariateSaddlePointApprox(c)
        if not (isinstance(c, MultivariateCumulantGeneratingFunction) and c.dim == 2):
            raise TypeError("With given, cgf(tau) must be bivariate: (T_1, S(tau))")
        return BivariateSaddlePointApprox(c)

    def _cdf_at(self, tau, tail="lower", **solver_kwargs):
        if not np.isfinite(tau):
            return np.nan
        spa = self._spa(self.cgf(tau))
        if self.delta is None:
            x, kw = 0.0, {}
        else:
            # Largest lattice point <= 0 (decreasing), or < 0 (increasing), with a tolerance
            r, tol = float(self.lattice_point(tau)), 1e-9
            k = (
                np.floor(-r / self.delta + tol)
                if self.decreasing
                else np.ceil(-r / self.delta - tol) - 1
            )
            x, kw = r + k * self.delta, {"delta": self.delta}
        # For an increasing S, the estimator is above tau where S(tau) is below zero
        kw["tail"] = tail if self.decreasing else {"lower": "upper", "upper": "lower"}[tail]
        if self.given is None:
            return spa.cdf(x=x, **kw, **solver_kwargs)
        return spa.conditional_cdf(x=x, given=[self.given], i=1, **kw, **solver_kwargs)

    def cdf(self, tau, fillna=np.nan, interpolate=False, tail="lower", **solver_kwargs):
        r"""
        Saddle point approximation of :math:`P(\hat\tau\leq\tau)`, or of the upper tail
        :math:`P(\hat\tau>\tau)`.

        Parameters
        ----------
        tau : array_like
            Values of the parameter.
        fillna : float, optional
            The value to replace NaNs with.
        interpolate : bool, optional
            If ``True``, values within the tabulated range, see :meth:`fit_cdf`, are
            interpolated linearly from the table, which is much faster but less accurate;
            values outside it are evaluated directly. The table is fitted first if needed.
            For a lattice (``delta``), interpolation smooths out the steps of the cdf.
            Default is ``False``.
        tail : {"lower", "upper"}, optional
            ``"lower"`` (default) for :math:`P(\hat\tau\leq\tau)`, ``"upper"`` for
            :math:`P(\hat\tau>\tau)`, computed without subtracting from one, so that a small
            p-value keeps its relative accuracy. With ``interpolate``, it is one minus the
            interpolated cdf.
        """
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be either 'lower' or 'upper'")
        wrapper = PandasWrapper(tau)
        tau = np.asarray(tau, dtype=float)
        flat = tau.ravel()
        y = np.full(flat.shape, np.nan)
        inside = np.zeros(flat.shape, dtype=bool)
        if interpolate:
            grid, F = self._fitted()
            inside = (flat >= grid[0]) & (flat <= grid[-1])
            y[inside] = np.interp(flat[inside], grid, F if tail == "lower" else 1 - F)
        y[~inside] = [self._cdf_at(t, tail=tail, **solver_kwargs) for t in flat[~inside]]
        y = y.reshape(tau.shape)
        y = np.where(np.isnan(y), fillna, y)
        return y.tolist() if y.ndim == 0 else wrapper.wrap(y)

    def _tilted_jacobian(self, tau, c, s):
        r"""
        :math:`\mathbb{E}_{s}[\partial_\tau S(\tau)]=\partial_\tau K(s;\tau)/s_S`, by central
        differences in :math:`\tau`. The ratio is a smooth function of :math:`s_S`, and close
        to :math:`s_S=0` it is interpolated linearly to avoid the cancellation.
        """
        s = np.atleast_1d(np.asarray(s, dtype=float))
        h = 1e-4 * max(1.0, abs(tau))
        cp, cm = self.cgf(tau + h), self.cgf(tau - h)

        def arg(sS):
            ss = s.copy()
            ss[-1] = sS
            return ss if self.given is not None else ss[0]

        def g(sS):
            # At the boundary of the support s escapes to +-inf and K may overflow: the
            # result is then non-finite, which _pdf_at turns into NaN
            with np.errstate(over="ignore", invalid="ignore"):
                return (cp.K(arg(sS)) - cm.K(arg(sS))) / (2 * h * sS)

        eps = 1e-3 / np.sqrt(np.atleast_2d(c.d2K(arg(s[-1])))[-1, -1])
        if abs(s[-1]) > eps:
            return g(s[-1])
        gm, gp = g(-eps), g(eps)
        return gm + (s[-1] + eps) / (2 * eps) * (gp - gm)

    def _pdf_at(self, tau, **solver_kwargs):
        if not np.isfinite(tau):
            return np.nan
        c = self.cgf(tau)
        spa = self._spa(c)
        if self.given is None:
            s = c.dK_inv(0.0, **solver_kwargs)
            density = spa.pdf(t=s, normalize_pdf=False)
        else:
            s = c.dK_inv(np.array([self.given, 0.0]), **solver_kwargs)
            density = spa.conditional_pdf(
                0.0, given=[self.given], i=1, normalize_pdf=False, **solver_kwargs
            )
        jacobian = self._tilted_jacobian(tau, c, s)
        if jacobian == 0 and density > 0:
            _warn_flat_score(stacklevel=3)
        retval = abs(jacobian) * density
        return retval if np.isfinite(retval) else np.nan

    def pdf(self, tau, normalize_pdf=True, fillna=np.nan, **solver_kwargs):
        r"""
        Saddle point approximation of the density of :math:`\hat\tau`.

        Parameters
        ----------
        tau : array_like
            Values of the parameter.
        normalize_pdf : bool, optional
            Whether to normalize the density to integrate to one over ``bracket``, with the
            trapezoidal rule on ``_pdf_normalization_num`` points. Default is ``True``, which
            requires a ``bracket``.
        fillna : float, optional
            The value to replace NaNs with.
        """
        wrapper = PandasWrapper(tau)
        tau = np.asarray(tau, dtype=float)
        if self.delta is not None:
            raise ValueError("For a lattice, the estimator is discrete: use cdf instead of pdf")
        self._check_jumps(tau.ravel())
        y = np.array([self._pdf_at(t, **solver_kwargs) for t in tau.ravel()]).reshape(tau.shape)
        if normalize_pdf:
            y = y / self._pdf_normalization
        y = np.where(np.isnan(y), fillna, y)
        return y.tolist() if y.ndim == 0 else wrapper.wrap(y)

    _pdf_normalization_num = 101

    @property
    def _pdf_normalization(self):
        if not hasattr(self, "_pdf_normalization_cache"):
            if self.bracket is None:
                raise ValueError("Normalizing the pdf requires a bracket, or normalize_pdf=False")
            tau = np.linspace(*self.bracket, self._pdf_normalization_num)
            y = np.array([self._pdf_at(t) for t in tau])
            self._pdf_normalization_cache = trapezoid(np.nan_to_num(y), tau)
        return self._pdf_normalization_cache

    def clear_cache(self):
        """
        Clear the tabulated cdf and the pdf normalization.
        """
        for attr in [k for k in vars(self) if k.endswith("_cache")]:
            delattr(self, attr)

    def fit_cdf(self, bracket=None, num=100):
        r"""
        Tabulate the cdf on ``num`` equidistant points of ``bracket``, to speed up
        :meth:`ppf`, :meth:`mean` and :meth:`var`. Where the approximation is not defined,
        typically close to the boundary of the support, the cdf is set to 0 to the left and
        to 1 to the right of the defined values. The result is made monotone, outward from the
        median.
        """
        bracket = self.bracket if bracket is None else bracket
        if bracket is None:
            raise ValueError("Supply a bracket of tau values")
        tau = np.linspace(float(bracket[0]), float(bracket[1]), num)
        F = np.asarray(self.cdf(tau), dtype=float)
        ok = np.isfinite(F)
        if ok.sum() < 2:
            raise ValueError("The cdf could not be evaluated on the bracket")
        F = np.clip(np.interp(tau, tau[ok], F[ok], left=0.0, right=1.0), 0.0, 1.0)
        # Make monotone outward from the median, which discards spurious values close to the
        # boundary of the support, where the saddle point diverges
        k = np.argmin(np.abs(F - 0.5))
        F[: k + 1] = np.minimum.accumulate(F[: k + 1][::-1])[::-1]
        F[k:] = np.maximum.accumulate(F[k:])
        self._cdf_tau_cache, self._cdf_cache = tau, F
        return self

    def _fitted(self):
        if not hasattr(self, "_cdf_cache"):
            self.fit_cdf()
        return self._cdf_tau_cache, self._cdf_cache

    def ppf(self, q, fillna=np.nan, interpolate=False):
        r"""
        Inverse of :meth:`cdf`. The tabulated cdf, see :meth:`fit_cdf`, is interpolated, and
        the result refined with Brent's method.

        Parameters
        ----------
        q : array_like
            Probabilities.
        fillna : float, optional
            The value to replace NaNs with.
        interpolate : bool, optional
            If ``True``, skip the refinement and return the linear interpolation of the
            tabulated cdf, which needs no further saddle point evaluations: much faster, but
            accurate only up to the resolution of the table. Default is ``False``.
        """
        wrapper = PandasWrapper(q)
        q = np.asarray(q, dtype=float)
        if np.any((q < 0) | (q > 1)):
            raise ValueError("q must lie in [0, 1]")
        tau, F = self._fitted()
        y = np.empty(q.size)
        for k, qq in enumerate(q.ravel()):
            j = np.clip(np.searchsorted(F, qq), 1, len(tau) - 1)
            a, b = tau[j - 1], tau[j]
            if interpolate:
                fa = fb = np.nan
            else:
                fa, fb = self._cdf_at(a) - qq, self._cdf_at(b) - qq
            if np.isfinite(fa) and np.isfinite(fb) and fa * fb < 0:
                y[k] = spo.brentq(lambda t: self._cdf_at(t) - qq, a, b, xtol=1e-8)
            elif F[j] > F[j - 1]:
                y[k] = a + (qq - F[j - 1]) / (F[j] - F[j - 1]) * (b - a)
            else:
                y[k] = np.nan
        y = np.where(np.isnan(y), fillna, y).reshape(q.shape)
        return y.tolist() if y.ndim == 0 else wrapper.wrap(y)

    def _moment(self, k):
        # E tau^k = b^k - int_a^b k tau^(k-1) F(tau) dtau, with F(a) = 0 and F(b) = 1
        tau, F = self._fitted()
        return tau[-1] ** k - trapezoid(k * tau ** (k - 1) * F, tau)

    def mean(self):
        r"""
        Mean of :math:`\hat\tau`, from the tabulated cdf, see :meth:`fit_cdf`.
        """
        return self._moment(1)

    def var(self):
        r"""
        Variance of :math:`\hat\tau`, from the tabulated cdf, see :meth:`fit_cdf`.
        """
        return self._moment(2) - self._moment(1) ** 2


class MultivariateEstimatingEquationSaddlePointApprox:
    r"""
    Saddle point approximation of the density of the root :math:`\hat\tau\in\mathbb{R}^p` of a
    weighted estimating equation

    .. math::
        S(\tau)=\sum_{i=1}^n\psi(x_i;\tau)W_i=0,

    with :math:`\psi(x_i;\tau)\in\mathbb{R}^p` and i.i.d. random weights :math:`W_i`, possibly
    conditional on :math:`T=\sum_i W_i=t`. This is the vector version of
    :class:`EstimatingEquationSaddlePointApprox`, see there for the resampling schemes that
    follow from the choice of the weights.

    The density is, see [1], [2] and [3] Section 9.5.2,

    .. math::
        f(\tau) \approx \left|\det\mathbb{E}_{\hat s}\left[\frac{\partial S(\tau)}
        {\partial\tau^T}\right]\right| f_{S(\tau)\mid T}(0\mid t),

    where the expectation is under the exponential tilt :math:`\hat s` at which the mean of
    :math:`(T,S(\tau))` is :math:`(t,0)`. With :math:`a_i=\hat s_T+\hat s_S^T\psi(x_i;\tau)`
    and :math:`K_W` the cumulant generating function of the weights, the tilted weights are
    independent with means :math:`K_W'(a_i)`, so that

    .. math::
        \mathbb{E}_{\hat s}\left[\frac{\partial S(\tau)}{\partial\tau^T}\right]
        = \sum_i K_W'(a_i)\frac{\partial\psi(x_i;\tau)}{\partial\tau^T}.

    The density of :math:`S(\tau)` at zero, given :math:`T=t`, is the ratio of the saddle point
    densities of :math:`(T,S(\tau))` at :math:`(t, 0)`, whose cumulant generating function is
    :math:`K(s;\tau)=\sum_i K_W(s_T+s_S^T\psi(x_i;\tau))`, and of :math:`T`, whose cumulant
    generating function is :math:`nK_W`. Without conditioning, :math:`s_T` is dropped and the
    density of :math:`S(\tau)` at zero is used. The saddle point equations are solved by damped
    Newton iterations, with the analytic derivatives of :math:`K_W`.

    For :math:`p=1` this reproduces the density of :class:`EstimatingEquationSaddlePointApprox`.
    That class uses that the tilted Jacobian equals :math:`\partial_\tau K(\hat s;\tau)/\hat s_S`,
    which has no matrix analogue. Therefore, this class requires the weighted structure.

    Parameters
    ----------
    psi : callable
        ``psi(x, tau)`` returns the array :math:`(\psi(x_i;\tau))_i` of shape ``(n, p)``.
    x : array_like
        The observations, one per row.
    weights : UnivariateCumulantGeneratingFunction
        The cgf of the weights, e.g., ``poisson(1)`` or ``exponential()``.
    given : float, optional
        The value of :math:`\sum_i W_i` to condition on.
    dpsi : callable, optional
        ``dpsi(x, tau)`` returns the derivatives :math:`\partial\psi(x_i;\tau)/\partial\tau^T`
        as an array of shape ``(n, p, p)``. By default, central differences of ``psi``, which
        must then be continuous in ``tau``: the differences do not see its jumps. For a score
        with jumps, such as ``sign(x - tau)`` for the median, the density is zero or wrong. There
        is a ``RuntimeWarning`` where the derivative of a component of the estimating equation is
        exactly zero, and if a jump is found within ``bracket``, or else within four standard
        deviations of the estimate. Kinks, as in Huber's score, are fine.
    bracket : sequence of pairs, optional
        For each component of :math:`\tau`, an interval containing (almost all of) the
        distribution. Needed for the normalization and :meth:`fit_pdf`.
    tau_hat : array_like, optional
        The observed estimate, the root of :math:`\sum_i\psi(x_i;\tau)=0`, or a starting value
        for it. By default, the search starts at the middle of ``bracket``, or at zero.
    vectorized : bool, optional
        Whether ``psi`` and ``dpsi`` also accept an array ``tau`` of shape ``(m, p)`` and then
        return arrays of shape ``(m, n, p)`` and ``(m, n, p, p)``. Not required, but it makes
        ``backend="integrate"`` faster. Default is ``False``.

    Notes
    -----
    The marginal distributions come in four flavours, selected by ``backend``:

    - ``"grid"`` (default): integrate the density tabulated by :meth:`fit_pdf` over the other
      components. Reliable, but it takes ``num**p`` saddle points.
    - ``"laplace"``: Laplace's method for the integral over the other components [4], [5],
      about twenty saddle points per value of :math:`\tau_j`. Write the density as
      :math:`|\det J|\exp(\log P-E)`, see :meth:`_terms`. For fixed :math:`\tau_j`, the other
      components :math:`\tau_{-j}` minimize the exponent :math:`E`, and

      .. math::
          f_j(\tau_j)\approx|\det J|\exp(\log P-E)\,(2\pi)^{(p-1)/2}
          \det\left(\frac{\partial^2E}{\partial\tau_{-j}\partial\tau_{-j}^T}\right)^{-1/2}

      at the minimum. As the exponent and the minimum do not depend on the parametrization of
      the other components, neither does this approximation. The density is normalized on
      the grid of :meth:`_marginal_grid`.
    - ``"integrate"``: integrates the density over the other component numerically, around its
      maximum, see :meth:`_integrated_at`; only for :math:`p=2`. It does not assume that the
      exponent is quadratic in the other component, nor that :math:`\psi` is smooth. Daniels
      and Young [4] call it the safest method. It solves the saddle points in batches, so that
      the whole distribution takes about a second.
    - ``"temme"`` (cdf and ppf only): Temme's approximation of the integral of the Laplace
      density [4], [6], a Lugannani-Rice formula :math:`\Phi(w)+\phi(w)(1/w-1/u)` with
      :math:`w=\operatorname{sgn}(\tau_j-\hat\tau_j)\sqrt{2E}` and

      .. math::
          u=\frac{\partial E/\partial\tau_j}{|\det J|\exp(\log P)\,(2\pi)^{p/2}
          \det\left(\partial^2E/\partial\tau_{-j}\partial\tau_{-j}^T\right)^{-1/2}}.

      It needs no grid. For :math:`p=1` it is the Lugannani-Rice formula of
      :class:`EstimatingEquationSaddlePointApprox`.

    Laplace's method assumes that the exponent has one minimum in :math:`\tau_{-j}`. Daniels
    and Young [4] show this can fail, e.g. for the standard deviation of a mixture. The
    minimization starts from the nearest point computed before and from the observed estimate,
    and warns if the two disagree; use ``backend="integrate"`` or ``"grid"`` then. The check
    is not exhaustive: the support of :math:`\tau_{-j}` may fall apart into pieces that no
    start reaches, e.g. for the variance of a bootstrap resample from two clusters, where the
    studentized mean is near :math:`\pm` a constant. Only ``"grid"`` sees all pieces. Even with
    one minimum, the exponent may be far from quadratic in :math:`\tau_{-j}`, e.g. if the
    data contain an outlier; then the Laplace density wobbles, and ``"integrate"`` is smoother.
    Temme's approximation, which does not normalize, was the most accurate of the three in
    the tails, compared with Monte Carlo bootstraps of the studentized mean.

    See ``examples/example_bootstrap_regression.py`` and
    :class:`StudentizedMeanSaddlePointApprox`.

    References
    ----------
    [1] Skovgaard (1990) - On the density of minimum contrast estimators
    [2] Strawderman, Casella and Wells (1996) - Practical small-sample asymptotics for
        regression problems
    [3] Davison and Hinkley (1997) - Bootstrap methods and their application
    [4] Daniels and Young (1991) - Saddlepoint approximation for the studentized mean, with an
        application to the bootstrap
    [5] Kuonen (2001) - Computer-intensive statistical methods: saddlepoint approximations
        with applications in bootstrap and robust inference, PhD thesis, Section 6.2
    [6] DiCiccio, Field and Fraser (1990) - Approximations of marginal tail probabilities and
        inference for scalar parameters
    """

    def __init__(
        self,
        psi,
        x,
        weights,
        given=None,
        dpsi=None,
        bracket=None,
        tau_hat=None,
        vectorized=False,
    ):
        if not isinstance(weights, UnivariateCumulantGeneratingFunction):
            raise TypeError("weights must be a UnivariateCumulantGeneratingFunction")
        if not callable(psi):
            raise TypeError("psi must be callable")
        self._tau_hat_start = None if tau_hat is None else np.asarray(tau_hat, dtype=float)
        self.psi = psi
        self.dpsi = dpsi
        self.vectorized = bool(vectorized)
        self.x = np.asanyarray(x, dtype=float)
        self.n = len(self.x)
        self.weights = weights
        self.given = None if given is None else float(given)
        self.bracket = None
        if bracket is not None:
            bracket = np.asarray(bracket, dtype=float)
            if (
                bracket.ndim != 2
                or bracket.shape[1] != 2
                or np.any(bracket[:, 0] >= bracket[:, 1])
            ):
                raise ValueError("bracket must be a sequence of increasing (lo, hi) pairs")
            self.bracket = bracket

    def _psi(self, tau):
        z = np.asarray(self.psi(self.x, tau), dtype=float)
        if z.shape != (self.n, len(tau)):
            raise ValueError(f"psi must return an array of shape ({self.n}, {len(tau)})")
        return z

    def _dpsi(self, tau):
        p = len(tau)
        if self.dpsi is not None:
            d = np.asarray(self.dpsi(self.x, tau), dtype=float)
            if d.shape != (self.n, p, p):
                raise ValueError(f"dpsi must return an array of shape ({self.n}, {p}, {p})")
            return d
        d = np.empty((self.n, p, p))
        for j in range(p):
            h = 1e-5 * max(1.0, abs(tau[j]))
            e = np.zeros(p)
            e[j] = h
            d[:, :, j] = (self._psi(tau + e) - self._psi(tau - e)) / (2 * h)
        return d

    def _check_jacobian(self, J):
        """
        Warn if a row of the Jacobian, or of one in a stack, is exactly zero: the equation does
        not react to ``tau``. Only for a numerical derivative; a given ``dpsi`` is trusted.
        """
        if self.dpsi is None and np.any(np.all(J == 0, axis=-1)):
            _warn_flat_score(stacklevel=3)

    def _check_jumps(self, tau):
        """
        Warn if the score jumps in a component of :math:`\\tau`, the others fixed at ``tau``: within
        ``bracket``, or else within four standard deviations by the sandwich formula. Searched
        once; only for a numerical derivative.
        """
        if self.dpsi is not None:
            return
        if not hasattr(self, "_jumps_cache"):
            tau = np.array(tau, dtype=float)
            p = len(tau)
            self._jumps_cache = False
            if not np.all(np.isfinite(tau)):
                del self._jumps_cache
                return
            if self.bracket is not None:
                lo, hi = np.minimum(self.bracket[:, 0], tau), np.maximum(self.bracket[:, 1], tau)
            else:
                with np.errstate(all="ignore"):
                    z, J = self._psi(tau), np.sum(self._dpsi(tau), axis=0)
                    influence = z @ np.linalg.pinv(J).T if np.all(np.isfinite(J)) else z
                    width = 4 * np.sqrt(np.sum(influence**2, axis=0))
                width = np.where(np.isfinite(width) & (width > 0), width, np.maximum(1, abs(tau)))
                lo, hi = tau - width, tau + width
            for j in range(p):

                def score(t, j=j):
                    return self._psi(np.where(np.arange(p) == j, t, tau))

                if _has_jump(score, lo[j], hi[j]):
                    self._jumps_cache = True
                    break
        if self._jumps_cache:
            _warn_jumping_score(stacklevel=3)

    def _psi_batch(self, taus):
        """``psi`` and ``dpsi`` at each row of ``taus``, shapes ``(m, n, p)``, ``(m, n, p, p)``."""
        m, p = taus.shape
        if not self.vectorized:
            return (
                np.stack([self._psi(tau) for tau in taus]),
                np.stack([self._dpsi(tau) for tau in taus]),
            )
        z = np.asarray(self.psi(self.x, taus), dtype=float)
        if z.shape != (m, self.n, p):
            raise ValueError(f"A vectorized psi must return an array of shape ({m}, {self.n}, {p})")
        if self.dpsi is not None:
            d = np.asarray(self.dpsi(self.x, taus), dtype=float)
            if d.shape != (m, self.n, p, p):
                raise ValueError(
                    f"A vectorized dpsi must return an array of shape ({m}, {self.n}, {p}, {p})"
                )
            return z, d
        d = np.empty((m, self.n, p, p))
        for j in range(p):
            h = np.zeros((m, p))
            h[:, j] = 1e-5 * np.maximum(1.0, np.abs(taus[:, j]))
            up, down = self.psi(self.x, taus + h), self.psi(self.x, taus - h)
            d[..., j] = (np.asarray(up) - np.asarray(down)) / (2 * h[:, j, None, None])
        return z, d

    def _design(self, z):
        """The vectors :math:`(1,\\psi_i)`, or :math:`\\psi_i` without conditioning, and the
        target of the saddle point equation."""
        if self.given is None:
            return z, np.zeros(z.shape[1])
        A = np.hstack([np.ones((self.n, 1)), z])
        target = np.zeros(A.shape[1])
        target[0] = self.given
        return A, target

    def _start(self, dim):
        s = np.zeros(dim)
        if self.given is not None:
            s[0] = self._marginal_saddle
        return s

    @property
    def _marginal_saddle(self):
        """Saddle point of :math:`T=\\sum_i W_i` at ``given``."""
        if not hasattr(self, "_marginal_saddle_cache"):
            self._marginal_saddle_cache = float(self.weights.dK_inv(self.given / self.n))
        return self._marginal_saddle_cache

    @property
    def _weight_fns(self):
        r"""
        :math:`K_W`, :math:`K_W'` and :math:`K_W''` as plain functions of arrays. They skip the
        conversions of the cgf's public methods, which dominate the cost of the many small
        evaluations here, but still mask arguments outside the domain.
        """
        if not hasattr(self, "_weight_fns_cache"):
            Kw = self.weights
            raw = (Kw._K, Kw._dK, Kw._d2K)
            if any(f is None for f in raw):
                self._weight_fns_cache = (Kw.K, Kw.dK, Kw.d2K)
            else:
                loc, scale, domain = Kw.loc, Kw.scale, Kw.domain
                if domain.A is None and domain.B is None:
                    # Scalar bounds only: check them directly, without the conversions
                    bounds = [
                        (op, float(np.ravel(b)[0]))
                        for op, b in [
                            (np.less, domain.l),
                            (np.greater, domain.g),
                            (np.less_equal, domain.le),
                            (np.greater_equal, domain.ge),
                        ]
                        if b is not None and not np.isnan(np.ravel(b)[0])
                    ]

                    def in_domain(st):
                        cond = ~np.isnan(st)
                        for op, b in bounds:
                            cond &= op(st, b)
                        return cond

                else:
                    in_domain = domain.is_in_domain

                def wrap(f, transform):
                    def g(a):
                        st = scale * a
                        cond = in_domain(st)
                        return np.where(cond, transform(f(np.where(cond, st, 0)), a), np.nan)

                    return g

                # K_W(a) = K_Z(scale a) + loc a, K_W' = scale K_Z' + loc, K_W'' = scale^2 K_Z''
                self._weight_fns_cache = (
                    wrap(raw[0], lambda v, a: v + loc * a),
                    wrap(raw[1], lambda v, a: scale * v + loc),
                    wrap(raw[2], lambda v, a: scale**2 * v),
                )
        return self._weight_fns_cache

    @property
    def _marginal_terms(self):
        """The exponent and the log prefactor of the density of :math:`T` at ``given``."""
        if not hasattr(self, "_marginal_terms_cache"):
            Kw, u = self.weights, self._marginal_saddle
            self._marginal_terms_cache = (
                float(self.n * Kw.K(u) - u * self.given),
                float(np.log(2 * np.pi * self.n * Kw.d2K(u)) / 2),
            )
        return self._marginal_terms_cache

    def _solve(self, A, target, s, max_iter=100):
        r"""
        Minimize :math:`\sum_i K_W(A_i s)-s\cdot\text{target}` by Newton iterations with
        backtracking, starting from ``s``. Returns NaN if there is no minimum, i.e., if the
        target is not in the interior of the convex hull of the support, and also once the
        objective has decreased so much that the density underflows.
        """
        K, dK, d2K = self._weight_fns

        def objective(s):
            return np.sum(K(A @ s)) - s @ target

        obj = objective(s)
        if not np.isfinite(obj):
            return np.full_like(s, np.nan)
        floor = obj - 750
        last_decrement = np.inf
        for _ in range(max_iter):
            a = A @ s
            g = A.T @ dK(a) - target
            H = (A * d2K(a)[:, None]).T @ A
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            decrement = g @ step
            if not np.isfinite(decrement):
                break
            if decrement < 1e-20:
                return s
            if decrement < 1e-10:
                # Close to the minimum, the decrease is below the resolution of the objective,
                # so backtracking can shrink the step to nothing; take full Newton steps,
                # until roundoff stops the decrement from decreasing
                if decrement >= last_decrement:
                    return s
                last_decrement = decrement
                s = s - step
                obj = objective(s)
                if not np.isfinite(obj):
                    break
                continue
            lam = 1.0
            for _ in range(50):
                s_new = s - lam * step
                obj_new = objective(s_new)
                if np.isfinite(obj_new) and obj_new <= obj - 1e-4 * lam * decrement:
                    break
                lam /= 2
            else:
                break
            s, obj = s_new, obj_new
            if obj < floor:
                break
        return np.full_like(s, np.nan)

    def _solve_batch(self, A, target, s, floor, max_iter=100):
        r"""
        :meth:`_solve` for a batch of designs ``A`` of shape ``(m, n, d)`` and starting values
        ``s`` of shape ``(m, d)``. Rows become NaN if they have no minimum, or one below
        ``floor``. Where the objective is not finite at ``s``, :meth:`_start` replaces it.
        """
        K, dK, d2K = self._weight_fns

        def objective(A, s):
            return np.sum(K((A @ s[..., None])[..., 0]), axis=1) - s @ target

        s, out = s.copy(), np.full_like(s, np.nan)
        obj = objective(A, s)
        bad = ~np.isfinite(obj)
        if bad.any():
            s[bad] = self._start(s.shape[1])
            obj[bad] = objective(A[bad], s[bad])
        todo = np.arange(len(s))  # the original indices of the rows still iterated
        for _ in range(max_iter):
            keep = np.isfinite(obj) & (obj >= floor)
            if not keep.all():
                A, s, obj, todo = (v[keep] for v in (A, s, obj, todo))
            if not len(todo):
                break
            a = (A @ s[..., None])[..., 0]
            g = (dK(a)[:, None, :] @ A)[:, 0] - target
            H = (A * d2K(a)[..., None]).transpose(0, 2, 1) @ A
            sign, logdet = np.linalg.slogdet(H)
            regular = (sign > 0) & np.isfinite(logdet)
            H[~regular] = np.eye(H.shape[1])
            step = np.linalg.solve(H, g[..., None])[..., 0]
            decrement = np.sum(g * step, axis=1)
            regular &= np.isfinite(decrement)
            # Close to the minimum, the decrease is below the resolution of the objective: take
            # full Newton steps, as in _solve
            search = regular & (decrement >= 1e-10)
            lam = np.ones(len(s))
            s_new = s - step
            obj_new = objective(A, s_new)
            for _ in range(50):
                search &= ~(obj_new <= obj - 1e-4 * lam * decrement)
                if not search.any():
                    break
                lam[search] /= 2
                s_new[search] = s[search] - lam[search, None] * step[search]
                obj_new[search] = objective(A[search], s_new[search])
            s, obj = s_new, obj_new
            obj[~regular | search] = np.nan
            # Newton converges quadratically, so the step just taken squares this decrement
            done = regular & (decrement < 1e-12) & np.isfinite(obj)
            out[todo[done]] = s[done]
            obj[done] = np.nan
        return out

    def _pdf_batch(self, taus, s, max_exponent=750.0):
        r"""
        :meth:`_pdf_at` for each row of ``taus``, the exponents and the saddle points, with the
        iterations started at the rows of ``s``. The density is zero where the saddle point does
        not exist, or where the exponent exceeds ``max_exponent``: the objective bounds it from
        below, so the iterations stop as soon as that is certain.
        """
        with np.errstate(all="ignore"):
            z, d = self._psi_batch(taus)
            A, target = z, np.zeros(z.shape[2])
            if self.given is not None:
                A = np.concatenate([np.ones(z.shape[:2] + (1,)), z], axis=2)
                target = np.append(self.given, target)
            exponent_T, logP_T = (0.0, 0.0) if self.given is None else self._marginal_terms
            s = self._solve_batch(A, target, s, floor=exponent_T - max_exponent)
            K, dK, d2K = self._weight_fns
            a = (A @ s[..., None])[..., 0]
            H = (A * d2K(a)[..., None]).transpose(0, 2, 1) @ A
            sign, logdet = np.linalg.slogdet(H)
            exponent = exponent_T - (np.sum(K(a), axis=1) - s @ target)
            logP = logP_T - (s.shape[1] * np.log(2 * np.pi) + logdet) / 2
            J = np.einsum("mi,mijk->mjk", dK(a), d)
            f = np.abs(np.linalg.det(J)) * np.exp(logP - exponent)
        ok = (sign > 0) & np.isfinite(f)
        self._check_jacobian(J[ok])
        if np.any(ok):
            self._check_jumps(np.median(taus[ok], axis=0))
        return np.where(ok, f, 0.0), exponent, s

    def _terms(self, tau):
        r"""
        The pieces of the density at ``tau``: the exponent :math:`E(\tau)\geq 0`, the log of the
        prefactor :math:`P(\tau)` without the Jacobian, the tilted Jacobian :math:`J(\tau)`, and
        the gradient :math:`\nabla E(\tau)=-J(\tau)^T\hat s_S`, so that the density is
        :math:`|\det J|\exp(\log P-E)`. Returns ``None`` where the saddle point does not exist.

        The exponent is minus the log of the saddle point density of :math:`S(\tau)` at zero,
        given :math:`T=t`, without its prefactor. It is zero at the observed estimate, where
        :math:`\hat s_S=0`. By the envelope theorem, its derivative in :math:`\tau_k` is
        :math:`-\sum_i K_W'(a_i)\hat s_S^T\partial\psi(x_i;\tau)/\partial\tau_k`.
        """
        tau = np.asarray(tau, dtype=float)
        if not np.all(np.isfinite(tau)):
            return None
        # Off the support, the solver overflows on its way to giving up
        with np.errstate(all="ignore"):
            z = self._psi(tau)
            A, target = self._design(z)
            s = getattr(self, "_last_s", None)
            if s is None or len(s) != A.shape[1]:
                s = self._start(A.shape[1])
            s = self._solve(A, target, s)
            if np.isnan(s).any() and hasattr(self, "_last_s"):
                s = self._solve(A, target, self._start(A.shape[1]))
            if np.isnan(s).any():
                return None
            self._last_s = s
            K, dK, d2K = self._weight_fns
            a = A @ s
            H = (A * d2K(a)[:, None]).T @ A
            sign, logdet = np.linalg.slogdet(H)
            if sign <= 0:
                return None
            exponent = -(np.sum(K(a)) - s @ target)
            logP = -(len(s) * np.log(2 * np.pi) + logdet) / 2
            if self.given is not None:
                exponent_T, logP_T = self._marginal_terms
                exponent += exponent_T
                logP += logP_T
            J = np.einsum("i,ijk->jk", dK(a), self._dpsi(tau))
        self._check_jacobian(J)
        self._check_jumps(tau)
        s_S = s if self.given is None else s[1:]
        # Roundoff can make the exponent slightly negative at the observed estimate
        return max(float(exponent), 0.0), float(logP), J, -J.T @ s_S

    def _pdf_at(self, tau):
        terms = self._terms(tau)
        if terms is None:
            return np.nan
        exponent, logP, J, _ = terms
        return abs(np.linalg.det(J)) * np.exp(logP - exponent)

    @property
    def tau_hat(self):
        r"""The observed estimate: the root of :math:`\sum_i\psi(x_i;\tau)=0`."""
        if not hasattr(self, "_tau_hat_cache"):
            if self._tau_hat_start is not None:
                x0 = self._tau_hat_start
            elif self.bracket is not None:
                x0 = self.bracket.mean(axis=1)
            else:
                raise ValueError("Supply tau_hat or a bracket")
            with np.errstate(all="ignore"):
                res = spo.root(lambda t: self._psi(t).mean(axis=0), x0)
            if not res.success:
                raise ValueError(f"Could not find the observed estimate: {res.message}")
            self._tau_hat_cache = res.x
        return self._tau_hat_cache

    def _gradient_jacobian(self, tau, idx, h):
        """Central differences of the gradient of the exponent, rows and columns ``idx``."""
        H = np.empty((len(idx), len(idx)))
        for col, k in enumerate(idx):
            e = np.zeros(len(tau))
            e[k] = h[k]
            up, down = self._terms(tau + e), self._terms(tau - e)
            if up is None or down is None:
                return None
            H[:, col] = (up[3][idx] - down[3][idx]) / (2 * h[k])
        return (H + H.T) / 2

    @property
    def _tau_hessian(self):
        """The Hessian of the exponent at the observed estimate."""
        if not hasattr(self, "_tau_hessian_cache"):
            tau = self.tau_hat
            p = len(tau)
            H = self._gradient_jacobian(tau, np.arange(p), 1e-5 * np.maximum(1.0, np.abs(tau)))
            if H is None:
                raise ValueError("The density is not defined around the observed estimate")
            self._tau_hessian_cache = H
        return self._tau_hessian_cache

    @property
    def _tau_scale(self):
        """Standard deviations of the normal approximation at the observed estimate."""
        if not hasattr(self, "_tau_scale_cache"):
            self._tau_scale_cache = np.sqrt(np.diag(np.linalg.inv(self._tau_hessian)))
        return self._tau_scale_cache

    def _ridge_slope(self, j):
        r"""
        For :math:`p=2`, the slope in :math:`\tau_j` of the value of the other component at which
        the density is largest, in the normal approximation at the observed estimate.
        """
        H = self._tau_hessian
        slope = -H[1 - j, j] / H[1 - j, 1 - j]
        return float(slope) if np.isfinite(slope) else 0.0

    def _minimize_exponent(self, j, tau_j, start):
        r"""
        Minimize the exponent over :math:`\tau_{-j}` with :math:`\tau_j` fixed, by
        :meth:`_newton_exponent`. With one other component, falls back to Brent's method if
        Newton fails, e.g. at a kink of a piecewise smooth :math:`\psi` such as Huber's.
        Returns ``(tau, terms, H)``, or ``None`` if it fails.
        """
        res = self._newton_exponent(j, tau_j, start)
        if res is None and len(start) == 2:
            res = self._brent_exponent(j, tau_j, start)
        return res

    def _brent_exponent(self, j, tau_j, start, width=0.1, secant=0.02):
        r"""
        Minimize the exponent over the other component of a two-dimensional :math:`\tau` by
        Brent's method, which needs no derivatives. The curvature ``H`` is a central
        difference of the gradient over ``secant`` standard deviations: at a kink, the
        gradient jumps, and a narrow difference would be meaningless.
        """
        k = 1 - j
        tau = np.array(start, dtype=float)
        tau[j] = tau_j

        def at(b):
            t = tau.copy()
            t[k] = b
            return t

        def E(b):
            terms = self._terms(at(b))
            return 1e300 if terms is None else terms[0]

        b0, w = tau[k], width * self._tau_scale[k]
        try:
            with np.errstate(all="ignore"):
                bracket = spo.bracket(E, b0 - w, b0 + w)[:3]
            b = spo.minimize_scalar(E, bracket=bracket, method="brent", tol=1e-10).x
        except (RuntimeError, ValueError):
            return None
        terms = self._terms(at(b))
        h = secant * self._tau_scale[k]
        up, down = self._terms(at(b + h)), self._terms(at(b - h))
        if terms is None or up is None or down is None:
            return None
        H = np.array([[(up[3][k] - down[3][k]) / (2 * h)]])
        return (at(b), terms, H) if H[0, 0] > 0 else None

    def _newton_exponent(self, j, tau_j, start, max_iter=50):
        r"""
        Minimize the exponent over :math:`\tau_{-j}` with :math:`\tau_j` fixed, by Newton
        iterations with backtracking and the Hessian from central differences of the analytic
        gradient. Returns ``(tau, terms, H)``, or ``None`` if it fails.
        """
        tau = np.array(start, dtype=float)
        tau[j] = tau_j
        idx = np.array([k for k in range(len(tau)) if k != j], dtype=int)
        h = 1e-4 * self._tau_scale
        terms = self._terms(tau)
        if terms is None:
            return None
        for _ in range(max_iter):
            H = self._gradient_jacobian(tau, idx, h)
            if H is None:
                return None
            g = terms[3][idx]
            try:
                step = np.linalg.solve(H, g)
                decrement = g @ step
            except np.linalg.LinAlgError:
                decrement = -1.0
            if not decrement > 0:
                # Not convex here: a scaled gradient step
                step = g * self._tau_scale[idx] ** 2
                decrement = g @ step
            if decrement < 1e-12:
                # Converged: one more full Newton step makes the gradient, which Temme's
                # approximation needs, accurate to roundoff
                new_tau = tau.copy()
                new_tau[idx] -= step
                new_terms = self._terms(new_tau)
                if new_terms is not None and new_terms[0] <= terms[0] + 1e-12:
                    tau, terms = new_tau, new_terms
                return tau, terms, H
            lam = 1.0
            for _ in range(40):
                new_tau = tau.copy()
                new_tau[idx] -= lam * step
                new_terms = self._terms(new_tau)
                if new_terms is not None and new_terms[0] <= terms[0] - 1e-4 * lam * decrement:
                    break
                lam /= 2
            else:
                # No more progress: converged up to roundoff, if the Hessian is positive
                return (tau, terms, H) if decrement < 1e-8 else None
            tau, terms = new_tau, new_terms
        return None

    def _profile(self, j, tau_j, max_step=0.5):
        r"""
        The minimum of the exponent over :math:`\tau_{-j}` at ``tau_j``. Starts from the nearest
        minimum found before, the observed estimate at first, and moves to ``tau_j`` in steps of
        at most ``max_step`` standard deviations: a start far away may lie outside the support.
        Also starts from the observed estimate directly, if that is inside the support, and
        warns if the two end in different minima.
        """
        j = operator.index(j)
        known = self.__dict__.setdefault("_profile_cache", {}).setdefault(j, {})
        if tau_j in known:
            return known[tau_j]
        tau_hat = self.tau_hat
        keys = np.array([tau_hat[j]] + [k for k, v in known.items() if v is not None])
        nearest = keys[np.argmin(np.abs(keys - tau_j))]
        start = tau_hat if nearest == tau_hat[j] else known[nearest][0]
        num = max(1, int(np.ceil(abs(tau_j - nearest) / (max_step * self._tau_scale[j]))))
        res = None
        for t in np.linspace(nearest, tau_j, num + 1)[1:]:
            res = self._minimize_exponent(j, t, start)
            if res is None:
                break
            start = res[0]
        if res is not None and num > 1:
            direct = self._minimize_exponent(j, tau_j, tau_hat)
            several = (
                direct is not None and np.max(np.abs(res[0] - direct[0]) / self._tau_scale) > 1e-3
            )
            if several:
                warnings.warn(
                    f"The exponent has several minima at tau[{j}] = {tau_j}, so Laplace's method "
                    'is unreliable there; use backend="integrate" or "grid"',
                    RuntimeWarning,
                    stacklevel=4,
                )
            if several and direct[1][0] < res[1][0]:
                res = direct
        if res is not None and res[2].size and np.linalg.eigvalsh(res[2]).min() <= 0:
            res = None
        known[tau_j] = res
        return res

    def _laplace_at(self, j, tau_j):
        """Unnormalized Laplace marginal density, and Temme's ``(w, u)``."""
        res = self._profile(j, tau_j)
        if res is None:
            return np.nan, np.nan, np.nan
        _, (E, logP, J, g), H = res
        p = J.shape[0]
        detJ = abs(np.linalg.det(J))
        logdetH = np.linalg.slogdet(H)[1] if H.size else 0.0
        f = detJ * np.exp(logP - E + ((p - 1) * np.log(2 * np.pi) - logdetH) / 2)
        w = np.sign(tau_j - self.tau_hat[j]) * np.sqrt(2 * E)
        u = g[j] / (detJ * np.exp(logP + (p * np.log(2 * np.pi) - logdetH) / 2))
        return f, w, u

    @staticmethod
    def _sweep(fun, center, h, lo=-np.inf, hi=np.inf, growth=0.05, rtol=1e-10, max_steps=400):
        r"""
        Evaluate the positive function ``fun`` from ``center`` outwards, in steps of ``h``, or
        ``growth`` times the distance to ``center`` if that is larger: the steps grow in the
        tails, where the function is smooth on a larger scale. Stops in each direction when the
        value falls below ``rtol`` times the value at ``center``, is not positive, or leaves
        ``[lo, hi]``. Returns the sorted points and values, or ``None``.
        """
        pts, vals = [center], [fun(center)]
        if not (np.isfinite(vals[0]) and vals[0] > 0):
            return None
        for direction in (1, -1):
            t = center
            for _ in range(max_steps):
                t += direction * max(h, growth * abs(t - center))
                if not lo <= t <= hi:
                    break
                f = fun(t)
                if not np.isfinite(f) or f <= 0:
                    break
                pts.append(t)
                vals.append(f)
                if f < rtol * vals[0]:
                    break
        order = np.argsort(pts)
        return np.asarray(pts)[order], np.asarray(vals)[order]

    @staticmethod
    def _row_offsets(num=400, growth=0.05):
        """Increasing offsets from zero in steps of one, or ``growth`` times the offset if that
        is larger, as in :meth:`_sweep`."""
        u = [0.0]
        while len(u) < num:
            u.append(u[-1] + max(1.0, growth * u[-1]))
        return np.array(u)

    def _integrate_row(self, j, tau_j, center, h, start, exponent=0.0, rtol=1e-10, chunk=48):
        r"""
        Integrate the joint density over the other component of a two-dimensional :math:`\tau`
        at ``tau_j``, outwards from ``center`` in steps of ``h`` that grow in the tails, until
        the density drops below ``rtol`` times its maximum. ``start(b)`` gives the starting
        values of the saddle points. If the density turns out to be narrow compared with ``h``,
        or its maximum to lie far from ``center``, or ``center`` outside the support, it starts
        again with a better step and center.

        ``exponent`` is about that at the maximum; the density is taken to be zero where the
        exponent is more than 100 larger.

        Returns ``(integral, center, h, b, s, exponent)`` with the maximum, a tenth of the
        standard deviation, the points, their saddle points and the exponent at the maximum, or
        ``None`` if the density is zero.
        """
        k = 1 - j
        lo, hi = (-np.inf, np.inf) if self.bracket is None else self.bracket[k]
        u = self._row_offsets()
        for _ in range(10):
            parts, top, sides, outside = [], 0.0, [1, -1], None
            for first in range(0, len(u), chunk):
                # Both sides in one batch, the center only once
                b = [center + side * h * u[max(first, side < 0) : first + chunk] for side in sides]
                b = [v[(v > lo) & (v < hi)] for v in b]
                flat = np.concatenate(b)
                if not len(flat):
                    break
                taus = np.empty((len(flat), 2))
                taus[:, j], taus[:, k] = tau_j, flat
                f, E, s = self._pdf_batch(taus, start(flat), exponent + 100)
                if first == 0 and flat[0] == center and not f[0] > 0 and np.any(f > 0):
                    outside = float(flat[np.argmax(f)])
                    break
                split, more = len(b[0]), []
                for side, sl in zip(sides, (slice(0, split), slice(split, None))):
                    fs = f[sl]
                    # Only up to the edge of the support
                    end = len(fs) if np.all(fs > 0) else int(np.argmin(fs > 0))
                    parts.append((flat[sl][:end], fs[:end], E[sl][:end], s[sl][:end]))
                    top = max(top, fs[:end].max(initial=0.0))
                    if end and end == len(fs) and fs[-1] >= rtol * top:
                        more.append(side)
                sides = more
                if not sides:
                    break
            if outside is not None:
                # The center lies outside the support: start again from the largest value
                center = outside
                continue
            if not parts:
                return None
            b, f, E, s = (np.concatenate(v) for v in zip(*parts))
            if len(b) < 4:
                return None
            order = np.argsort(b)
            b, f, E, s = b[order], f[order], E[order], s[order]
            mass = np.gradient(b) * f
            mass /= mass.sum()
            sd = np.sqrt(mass @ (b - mass @ b) ** 2)
            top = np.argmax(f)
            mode = b[top]
            # The steps are constant up to 1 / growth = 20 steps from the center
            if h <= sd / 5 and abs(mode - center) <= 15 * h:
                break
            center, h = mode, min(h / 2, sd / 10) if h > sd / 5 else h
        if not parts:
            return None
        spline = CubicSpline(b, f).antiderivative()
        return float(spline(b[-1]) - spline(b[0])), mode, sd / 10, b, s, E[top]

    def _integrated_at(self, j, tau_j, max_step=0.5):
        r"""
        Unnormalized marginal density of :math:`\tau_j`, by integrating the joint density over
        the other component numerically, see :meth:`_integrate_row`. Only for :math:`p=2`.

        Continues from the nearest value of :math:`\tau_j` computed before, the observed estimate
        at first, in steps of at most ``max_step`` standard deviations, or 5% of the distance to
        the observed estimate: that row gives the center, the step and the starting values. The
        center moves along with :math:`\tau_j`, by the slope between the last two rows, as the
        density can be a narrow ridge: the studentized mean and the variance of a resample are
        almost perfectly correlated given how often it holds an outlier. If that finds nothing,
        the center stays. Kinks in :math:`\psi` do no harm, as no local derivatives of the
        density enter the integral.
        """
        tau_hat = self.tau_hat
        if len(tau_hat) != 2:
            raise NotImplementedError('backend="integrate" needs p = 2; use "laplace" or "grid"')
        rows = self.__dict__.setdefault("_rows_cache", {}).setdefault(j, {})
        if not rows:
            dim = 2 if self.given is None else 3
            row = self._integrate_row(
                j,
                tau_hat[j],
                tau_hat[1 - j],
                self._tau_scale[1 - j] / 10,
                lambda b: np.tile(self._start(dim), (len(b), 1)),
            )
            rows[tau_hat[j]] = None if row is None else (*row, self._ridge_slope(j))
        if tau_j not in rows:
            keys = np.array([t for t, row in rows.items() if row is not None])
            if not len(keys) or not np.isfinite(tau_j):
                return np.nan
            t = keys[np.argmin(np.abs(keys - tau_j))]
            row = rows[t]
            while t != tau_j and row is not None:
                step = max(max_step * self._tau_scale[j], 0.05 * abs(t - tau_hat[j]))
                # Not a last step that only roundoff separates from tau_j
                near = abs(tau_j - t) <= step * (1 + 1e-9)
                t_old, t = t, tau_j if near else t + np.sign(tau_j - t) * step
                _, center, h, b, s, E, slope = row
                dt, row = t - t_old, None
                for move in dict.fromkeys((slope * dt, 0.0)):

                    def start(b_new, b=b + move, s=s):
                        return np.stack([np.interp(b_new, b, v) for v in s.T], axis=1)

                    row = self._integrate_row(j, t, center + move, h, start, E)
                    if row is not None:
                        # Over a tiny step, the rounding of the maximum dominates the slope
                        if abs(dt) >= 0.1 * self._tau_scale[j]:
                            slope = (row[1] - center) / dt
                        row = (*row, slope)
                        break
                rows[t] = row
            rows[tau_j] = row
        return np.nan if rows[tau_j] is None else rows[tau_j][0]

    def _marginal_grid(self, j, backend, step=0.25):
        r"""
        The unnormalized marginal density of :math:`\tau_j` by ``backend`` (``"laplace"`` or
        ``"integrate"``) on a :meth:`_sweep` from the observed estimate, in steps of ``step``
        standard deviations, within ``bracket`` if given. Returns the grid, the density, the
        normalization constant and the normalized cdf as a function, the latter two from a
        cubic spline.
        """
        j = operator.index(j)
        cache = self.__dict__.setdefault("_marginal_grid_cache", {})
        if (j, backend) not in cache:
            if backend == "laplace":
                fun = lambda t: self._laplace_at(j, t)[0]  # noqa: E731
            else:
                fun = lambda t: self._integrated_at(j, t)  # noqa: E731
            lo, hi = (-np.inf, np.inf) if self.bracket is None else self.bracket[j]
            swept = self._sweep(fun, self.tau_hat[j], step * self._tau_scale[j], lo, hi)
            if swept is None or len(swept[0]) < 4:
                raise ValueError(f"The marginal density of tau[{j}] could not be evaluated")
            ax, f = swept
            spline = CubicSpline(ax, f).antiderivative()
            lower, total = spline(ax[0]), spline(ax[-1]) - spline(ax[0])
            cache[j, backend] = (ax, f, float(total), lambda t: (spline(t) - lower) / total)
        return cache[j, backend]

    def _upper_nodes(self, j, tau_j, backend, rtol=1e-10, max_steps=400):
        r"""
        The points of :meth:`_marginal_grid` and the logarithm of the density there, continued
        to the right until the density falls below ``rtol`` times its value at the first point
        beyond ``tau_j``. Where the density or the ``bracket`` ends, the last steps are halved
        towards that end.
        """
        ax, f, _, _ = self._marginal_grid(j, backend)
        cache = self.__dict__.setdefault("_upper_nodes_cache", {})
        if (j, backend) not in cache:
            cache[j, backend] = (list(ax), list(np.log(f)), [0])
        pts, logf, halvings = cache[j, backend]
        fun = self._integrated_at if backend == "integrate" else self._laplace_density_at
        hi = np.inf if self.bracket is None else self.bracket[j][1]
        center, h = self.tau_hat[j], 0.25 * self._tau_scale[j]
        for _ in range(max_steps):
            i = np.searchsorted(pts, tau_j)
            if i < len(pts) and logf[-1] < logf[i] + np.log(rtol):
                break
            t = pts[-1] + max(h, 0.05 * abs(pts[-1] - center)) / 2 ** halvings[0]
            if halvings[0] > 12:
                break
            f = fun(j, t) if t < hi else 0.0
            if np.isfinite(f) and f > 0:
                pts.append(t)
                logf.append(np.log(f))
            else:
                halvings[0] += 1
        return np.array(pts), np.array(logf)

    def _laplace_density_at(self, j, tau_j):
        """Unnormalized Laplace marginal density at a scalar."""
        return self._laplace_at(j, tau_j)[0]

    def _marginal_tail(self, j, tau_j, backend, tail="lower"):
        r"""
        The normalized cdf of :meth:`_marginal_grid` at the array ``tau_j``, or the upper tail.

        Right of the observed estimate, the upper tail is not the complement but the integral
        of the density from ``tau_j`` on, over the points of :meth:`_upper_nodes`: between them
        the logarithm of the density is a cubic spline, as the density itself can fall by
        orders of magnitude from one point to the next. So small tails keep their relative
        accuracy, also beyond the end of the grid.
        """
        ax, _, total, F = self._marginal_grid(j, backend)
        t = np.asarray(tau_j, dtype=float)
        y = np.clip(F(np.clip(t, ax[0], ax[-1])), 0.0, 1.0)
        if tail == "lower":
            return y
        y = np.array(1 - y)
        right = np.isfinite(t) & (t > self.tau_hat[j])
        if right.any():
            v = t[right]
            pts, logf = self._upper_nodes(j, v.max(), backend)
            spline = CubicSpline(pts, logf)
            nodes, weights = np.polynomial.legendre.leggauss(20)

            def integral(a, b):
                half = (b - a) / 2
                x = a[:, None] + half[:, None] * (1 + nodes)
                return half * (np.exp(spline(x)) @ weights)

            # From the right, so that the small masses are added first
            above = np.append(np.cumsum(integral(pts[:-1], pts[1:])[::-1])[::-1], 0.0)
            v = np.minimum(v, pts[-1])
            i = np.searchsorted(pts, v)
            y[right] = np.minimum((integral(v, pts[i]) + above[i]) / total, 1.0)
        return y

    def _laplace_temme_cdf(self, j, tau_j, tail="lower"):
        """Temme's approximation of the cdf of :math:`\\tau_j`, or of its upper tail, at a
        scalar."""
        center, scale = self.tau_hat[j], self._tau_scale[j]
        if abs(tau_j - center) < 1e-2 * scale:
            # w and u vanish at the observed estimate: interpolate linearly across it
            a, b = center - 1e-2 * scale, center + 1e-2 * scale
            Fa, Fb = self._laplace_temme_cdf(j, a, tail), self._laplace_temme_cdf(j, b, tail)
            return Fa + (Fb - Fa) * (tau_j - a) / (b - a)
        _, w, u = self._laplace_at(j, tau_j)
        if not np.isfinite(u) or u == 0:
            return np.nan
        sign = 1 if tail == "lower" else -1
        return sps.norm.cdf(sign * w) + sign * sps.norm.pdf(w) * (1 / w - 1 / u)

    @staticmethod
    def _check_backend(backend, allowed):
        if backend not in allowed:
            raise ValueError(f"backend must be one of {allowed}, got {backend!r}")

    def pdf(self, tau, normalize_pdf=True, fillna=np.nan):
        r"""
        Saddle point approximation of the density of :math:`\hat\tau`.

        Parameters
        ----------
        tau : array_like
            Values of the parameter, of shape ``(..., p)``.
        normalize_pdf : bool, optional
            Whether to normalize the density to integrate to one over ``bracket``, with the
            trapezoidal rule on the grid of :meth:`fit_pdf`. Default is ``True``, which
            requires a ``bracket``.
        fillna : float, optional
            The value to replace NaNs with.

        Returns
        -------
        float or array_like
            The approximate density, of shape ``tau.shape[:-1]``.
        """
        tau = np.asarray(tau, dtype=float)
        if tau.ndim == 0:
            raise ValueError("tau must have shape (..., p)")
        pts = tau.reshape(-1, tau.shape[-1])
        y = np.array([self._pdf_at(t) for t in pts]).reshape(tau.shape[:-1])
        if normalize_pdf:
            y = y / self._pdf_normalization
        y = np.where(np.isnan(y), fillna, y)
        return float(y) if y.ndim == 0 else y

    def fit_pdf(self, bracket=None, num=41):
        r"""
        Tabulate the unnormalized density on a tensor grid of ``num`` equidistant points per
        component of ``bracket``, i.e., on ``num**p`` points. The table is used for the
        normalization of :meth:`pdf`, and for :meth:`marginal_pdf`, :meth:`marginal_cdf`,
        :meth:`marginal_ppf`, :meth:`mean` and :meth:`cov`. Where the approximation is not
        defined, typically outside the support, the density is set to zero.
        """
        bracket = self.bracket if bracket is None else np.asarray(bracket, dtype=float)
        if bracket is None:
            raise ValueError("Supply a bracket of tau values")
        axes = [np.linspace(lo, hi, num) for lo, hi in bracket]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        f = np.nan_to_num(self.pdf(grid, normalize_pdf=False))
        total = f
        for ax in reversed(axes):
            total = trapezoid(total, ax, axis=-1)
        if not total > 0:
            raise ValueError("The density could not be evaluated on the bracket")
        self._grid_axes_cache, self._grid_pdf_cache = axes, f
        self._pdf_normalization_cache = float(total)
        return self

    def _fitted(self):
        if not hasattr(self, "_grid_pdf_cache"):
            if self.bracket is None:
                raise ValueError("Normalizing the pdf requires a bracket, or normalize_pdf=False")
            self.fit_pdf()
        return self._grid_axes_cache, self._grid_pdf_cache / self._pdf_normalization_cache

    @property
    def _pdf_normalization(self):
        if not hasattr(self, "_pdf_normalization_cache"):
            self._fitted()
        return self._pdf_normalization_cache

    def _marginal(self, j):
        axes, f = self._fitted()
        j = operator.index(j) % len(axes)
        for k in reversed(range(len(axes))):
            if k != j:
                f = trapezoid(f, axes[k], axis=k)
        return axes[j], f

    def _component(self, j):
        p = len(self.tau_hat)
        j = operator.index(j)
        if not -p <= j < p:
            raise IndexError(f"Component {j} out of range for dimension {p}")
        return j % p

    def marginal_pdf(self, j, tau_j, backend="grid", normalize_pdf=True):
        r"""
        Density of the component :math:`\hat\tau_j`.

        Parameters
        ----------
        j : int
            The component.
        tau_j : array_like
            Values of the component.
        backend : {"grid", "laplace", "integrate"}, optional
            ``"grid"`` (default) integrates the density tabulated by :meth:`fit_pdf` over the
            other components, and interpolates linearly. ``"laplace"`` uses Laplace's method,
            and ``"integrate"`` integrates numerically around the same point; see the notes
            of the class.
        normalize_pdf : bool, optional
            Whether to normalize the ``"laplace"`` or ``"integrate"`` density, on the grid of
            :meth:`_marginal_grid`. Default is ``True``. The grid density is always normalized.

        Returns
        -------
        float or array_like
            The density, zero where the approximation is not defined.
        """
        self._check_backend(backend, ("grid", "laplace", "integrate"))
        if backend == "grid":
            ax, f = self._marginal(j)
            return np.interp(tau_j, ax, f, left=0.0, right=0.0)
        j = self._component(j)
        t = np.asarray(tau_j, dtype=float)
        if backend == "laplace":
            fun = lambda v: self._laplace_at(j, v)[0]  # noqa: E731
        else:
            fun = lambda v: self._integrated_at(j, v)  # noqa: E731
        y = np.nan_to_num(np.array([fun(float(v)) for v in t.ravel()]).reshape(t.shape))
        if normalize_pdf:
            y = y / self._marginal_grid(j, backend)[2]
        return float(y) if y.ndim == 0 else y

    def marginal_cdf(self, j, tau_j, backend="grid", tail="lower"):
        r"""
        Cumulative distribution function of the component :math:`\hat\tau_j`, or its upper
        tail.

        Parameters
        ----------
        j : int
            The component.
        tau_j : array_like
            Values of the component.
        backend : {"grid", "laplace", "integrate", "temme"}, optional
            ``"grid"`` (default) integrates the grid density of :meth:`marginal_pdf` with the
            trapezoidal rule. ``"laplace"`` and ``"integrate"`` integrate the density of
            :meth:`marginal_pdf` by the same backend, with a cubic spline on the grid of
            :meth:`_marginal_grid`. ``"temme"`` is Temme's approximation, which needs no grid;
            see the notes of the class.
        tail : {"lower", "upper"}, optional
            ``"lower"`` (default) for :math:`P(\hat\tau_j\le\tau_j)`, ``"upper"`` for
            :math:`P(\hat\tau_j>\tau_j)`, computed directly: ``1 - marginal_cdf`` loses all
            digits once the tail is of the order of the rounding error, about ``1e-16``.
            ``"laplace"`` and ``"integrate"`` continue their grid as far as the tail needs.
            Beyond the ``bracket`` all but ``"temme"``, which does not use it, are zero.

        Returns
        -------
        float or array_like
        """
        self._check_backend(backend, ("grid", "laplace", "integrate", "temme"))
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be either 'lower' or 'upper'")
        if backend == "grid":
            ax, f = self._marginal(j)
            if tail == "upper":
                masses = (f[1:] + f[:-1]) / 2 * np.diff(ax)
                F = np.append(np.cumsum(masses[::-1])[::-1], 0.0)
                return np.interp(tau_j, ax, F / F[0], left=1.0, right=0.0)
            F = np.concatenate([[0.0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(ax))])
            return np.interp(tau_j, ax, F / F[-1], left=0.0, right=1.0)
        j = self._component(j)
        t = np.asarray(tau_j, dtype=float)
        if backend != "temme":
            y = self._marginal_tail(j, t, backend, tail)
        else:
            y = np.array([self._laplace_temme_cdf(j, float(v), tail) for v in t.ravel()])
            y = y.reshape(t.shape)
            # Outside the support of the approximation
            above = t > self.tau_hat[j]
            y = np.where(np.isnan(y), (above if tail == "lower" else ~above).astype(float), y)
        return float(y) if y.ndim == 0 else y

    def marginal_ppf(self, j, q, backend="grid", tail="lower"):
        r"""
        Inverse of :meth:`marginal_cdf`, with the same ``backend``.

        Parameters
        ----------
        j : int
            The component.
        q : array_like
            Probabilities.
        backend : {"grid", "laplace", "integrate", "temme"}, optional
            As in :meth:`marginal_cdf`.
        tail : {"lower", "upper"}, optional
            ``"lower"`` (default) for the point with :math:`P(\hat\tau_j\le\tau_j)=q`,
            ``"upper"`` for that with :math:`P(\hat\tau_j>\tau_j)=q`, solved on the log scale, so
            that ``q`` can be far below the rounding error of ``1 - q``.

        Returns
        -------
        float or array_like
        """
        self._check_backend(backend, ("grid", "laplace", "integrate", "temme"))
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be either 'lower' or 'upper'")
        q = np.asarray(q, dtype=float)
        if np.any((q < 0) | (q > 1)):
            raise ValueError("q must lie in [0, 1]")
        if backend == "grid":
            ax, _ = self._marginal(j)
            F = self.marginal_cdf(j, ax, tail=tail)
            if tail == "upper":  # decreasing: interpolate from the right
                ax, F = ax[::-1], F[::-1]
            # Restrict to the strictly increasing part, so that the inverse is well defined
            keep = np.concatenate([[True], np.diff(F) > 0])
            return np.interp(q, F[keep], ax[keep])
        j = self._component(j)
        if backend != "temme":
            ax, _, _, F = self._marginal_grid(j, backend)
            lo, hi = ax[0], ax[-1]
        else:
            F = lambda t: self._laplace_temme_cdf(j, t)  # noqa: E731
            lo = hi = None
        if tail == "upper":
            y = [self._invert_upper(j, qq, backend, lo, hi) for qq in q.ravel()]
        else:
            y = [self._invert(F, qq, j, lo, hi) for qq in q.ravel()]
        y = np.array(y).reshape(q.shape)
        return float(y) if y.ndim == 0 else y

    def _invert_upper(self, j, q, backend, lo=None, hi=None):
        """The point with upper tail ``q``; for 0 and 1 the ends ``hi`` and ``lo`` of the grid."""
        if q in (0.0, 1.0):
            ends = (-np.inf, np.inf) if lo is None else (lo, hi)
            return ends[int(q == 0)]
        if backend == "temme":
            S = lambda t: self._laplace_temme_cdf(j, t, "upper")  # noqa: E731
        else:
            S = lambda t: float(self._marginal_tail(j, t, backend, "upper"))  # noqa: E731
        scale = self._tau_scale[j]
        return _upper_quantile(S, q, self.tau_hat[j], scale, 1e-10 * scale)

    def _invert(self, F, q, j, lo=None, hi=None):
        """Solve ``F(t) = q`` for a cdf ``F`` of component ``j``, on ``[lo, hi]`` if given, else
        on a bracket that grows from the observed estimate."""
        if q in (0.0, 1.0):
            return {0.0: -np.inf, 1.0: np.inf}[q] if lo is None else (lo if q == 0 else hi)
        center, scale = self.tau_hat[j], self._tau_scale[j]
        if lo is None:
            width = scale
            lo, hi = center - width, center + width
            for _ in range(60):
                Flo, Fhi = F(lo), F(hi)
                if not (np.isfinite(Flo) and np.isfinite(Fhi)):
                    return np.nan
                if Flo <= q <= Fhi:
                    break
                width *= 2
                if Flo > q:
                    lo = center - width
                if Fhi < q:
                    hi = center + width
            else:
                return np.nan
        return spo.brentq(lambda t: F(t) - q, lo, hi, xtol=1e-10 * scale)

    def mean(self):
        r"""
        Mean of :math:`\hat\tau`, from the tabulated density, see :meth:`fit_pdf`.
        """
        return np.array([trapezoid(ax * f, ax) for ax, f in map(self._marginal, range(self.p))])

    def cov(self):
        r"""
        Covariance matrix of :math:`\hat\tau`, from the tabulated density, see :meth:`fit_pdf`.
        """
        axes, f = self._fitted()
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        mu = self.mean()
        d = grid - mu
        integrand = d[..., :, None] * d[..., None, :] * f[..., None, None]
        for k in reversed(range(len(axes))):
            integrand = trapezoid(integrand, axes[k], axis=k)
        return integrand

    @property
    def p(self):
        """Dimension of :math:`\\tau`, known once the density is tabulated or a bracket given."""
        if hasattr(self, "_grid_axes_cache"):
            return len(self._grid_axes_cache)
        if self.bracket is not None:
            return len(self.bracket)
        raise ValueError("Unknown dimension: supply a bracket or call fit_pdf")

    def clear_cache(self):
        """
        Clear the tabulated density and the cached saddle points.
        """
        for attr in [k for k in vars(self) if k.endswith("_cache")]:
            delattr(self, attr)
        if hasattr(self, "_last_s"):
            del self._last_s


def _weighted_sum(values, r, axis=2):
    """The sum of ``values`` over its axis ``-axis`` of outliers with weights ``r``, keeping
    that axis."""
    w = np.reshape(r, (-1,) + (1,) * (axis - 1))
    return np.sum(w * values, axis=-axis, keepdims=True)


def _component_outliers(component):
    """The outlying values and their resample counts that a component fixes, empty without
    outliers."""
    return getattr(component, "_outliers", (np.empty(0), np.empty(0)))


class _StudentizedSaddlePointApprox:
    r"""
    Shared interface of the studentized bootstrap approximations: the distribution of
    :math:`Z^*` is the marginal of the first component of ``self.approx``, a
    :class:`MultivariateEstimatingEquationSaddlePointApprox`, or a mixture of such marginals,
    see :attr:`_parts`, and the bootstrap-t interval is
    :math:`[\hat\theta-\text{se}\,z^*_{1-\alpha/2},\hat\theta-\text{se}\,z^*_{\alpha/2}]`
    with ``estimate`` :math:`\hat\theta` and ``se`` as set by the subclass.

    With outliers, there is one component for each vector :math:`r` of their resample counts.
    Given :math:`r`, with :math:`s=\sum_jr_j`, the frequencies of the other points add up to
    :math:`n-s`, so that the estimating equation :math:`\sum_if_i^*\psi(x_i;\tau)=0` becomes

    .. math::
        \sum_{i\notin J}f_i^*\Big\{\psi(x_i;\tau)
        +\frac{1}{n-s}\sum_{j\in J}r_j\psi(x_j;\tau)\Big\}=0,
        \qquad\sum_{i\notin J}f_i^*=n-s,

    again a weighted estimating equation, see ``docs/outlier_studentized_plan.md``.
    """

    _backends = ("temme", "laplace", "integrate")
    _pdf_backend = "laplace"
    _cdf_backend = "temme"

    def _set_outliers(self, outlier, tail_tol):
        """Check ``outlier`` and ``tail_tol``, and list the resample counts of the outliers."""
        if not 0 <= tail_tol < 1:
            raise ValueError("tail_tol must lie in [0, 1)")
        self.outlier, self.tail_tol = None, float(tail_tol)
        if outlier is None:
            return
        self.outlier = _outlier_indices(outlier, self.n)
        self._rest = np.delete(self.approx.x, self.outlier)
        if len(np.unique(self._rest)) < 3:
            raise ValueError("The points other than the outliers must hold three distinct values")
        self._values, copies = np.unique(self.approx.x[self.outlier], return_counts=True)
        counts, p = _outlier_counts(self.n, copies, tail_tol)
        # Resamples of outliers only: the scale is zero or does not vary
        keep = counts.sum(axis=1) < self.n
        self._counts, self._counts_pmf = counts[keep], p[keep] / p[keep].sum()

    def _outlier_component(self, r):
        r"""
        The approximation given the resample counts ``r`` of the outlying values. Its observed
        estimate is that of the sample in which the values have the weights ``r`` and the other
        points equal weights, their expected frequencies.
        """
        m = self.n - int(r.sum())
        psi, dpsi, values, rest = self._psi, self._dpsi, self._values, self._rest
        x = np.append(rest, values)
        component = MultivariateEstimatingEquationSaddlePointApprox(
            lambda x, tau: psi(x, tau) + _weighted_sum(psi(values, tau), r) / m,
            rest,
            self.approx.weights,
            given=m,
            dpsi=lambda x, tau: dpsi(x, tau) + _weighted_sum(dpsi(values, tau), r, 3) / m,
            bracket=self.approx.bracket,
            vectorized=True,
        )
        component._outliers = (values, r)
        component._tau_hat_cache = self._weighted_estimate(
            x, np.append(np.full(len(rest), m / len(rest)), r)
        )
        return component

    def _split(self, component):
        """The parts of a component, with probabilities that add up to one."""
        return [(component, 1.0)]

    @property
    def _parts(self):
        """The approximations whose marginals make up the mixture, and their probabilities, or
        ``None`` if the distribution is the marginal of ``self.approx``."""
        if self.outlier is None:
            return None
        if not hasattr(self, "_parts_cache"):
            parts, lost = [], 0.0
            for r, p in zip(self._counts, self._counts_pmf):
                try:
                    component = self._outlier_component(r)
                    split = self._split(component)
                    for part, _ in split:
                        part._marginal_grid(0, "integrate")
                except (ValueError, RuntimeError, np.linalg.LinAlgError):
                    lost += p
                else:
                    parts += [(part, p * w) for part, w in split]
            if not parts:
                raise ValueError("The density could not be evaluated for any outlier count")
            if lost > max(1e-3, self.tail_tol):
                warnings.warn(
                    "The density could not be evaluated for outlier counts of total "
                    f"probability {lost:.2g}, which are left out"
                )
            self._parts_cache = [(part, w / (1 - lost)) for part, w in parts]
        return self._parts_cache

    def _check_parts_backend(self, backend):
        if backend not in (None, "integrate"):
            raise ValueError('With outlier, the only backend is "integrate"')

    def pdf(self, z, backend=None):
        r"""
        Density of :math:`Z^*`.

        Parameters
        ----------
        z : array_like
        backend : {"laplace", "integrate"}, optional
            See :meth:`MultivariateEstimatingEquationSaddlePointApprox.marginal_pdf`. The
            default depends on the class; with ``outlier`` it is ``"integrate"``, the only one.
        """
        if self._parts is None:
            backend = self._pdf_backend if backend is None else backend
            self.approx._check_backend(backend, ("laplace", "integrate"))
            return self.approx.marginal_pdf(0, z, backend=backend)
        self._check_parts_backend(backend)
        t = np.asarray(z, dtype=float)
        y = 0.0
        for part, w in self._parts:
            # The spline that the cdf integrates, so that the two agree
            ax, f, mass, _ = part._marginal_grid(0, "integrate")
            inside = (t >= ax[0]) & (t <= ax[-1])
            f = np.where(inside, CubicSpline(ax, f)(np.clip(t, ax[0], ax[-1])), 0.0)
            y = y + w / mass * f
        y = np.maximum(y, 0.0)
        return float(y) if np.ndim(y) == 0 else y

    def cdf(self, z, backend=None, tail="lower"):
        r"""
        Cumulative distribution function of :math:`Z^*`, or its upper tail.

        Parameters
        ----------
        z : array_like
        backend : {"temme", "laplace", "integrate"}, optional
            See :meth:`MultivariateEstimatingEquationSaddlePointApprox.marginal_cdf`. The
            default depends on the class; with ``outlier`` it is ``"integrate"``, the only one.
        tail : {"lower", "upper"}, optional
            ``"lower"`` (default) for :math:`P(Z^*\le z)`, ``"upper"`` for :math:`P(Z^*>z)`,
            computed directly, so that a small p-value keeps its relative accuracy.
        """
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be either 'lower' or 'upper'")
        if self._parts is None:
            backend = self._cdf_backend if backend is None else backend
            self.approx._check_backend(backend, self._backends)
            return self.approx.marginal_cdf(0, z, backend=backend, tail=tail)
        self._check_parts_backend(backend)
        t = np.asarray(z, dtype=float)
        y = 0.0
        for part, w in self._parts:
            y = y + w * part._marginal_tail(0, t, "integrate", tail)
        y = np.clip(y, 0.0, 1.0)
        return float(y) if np.ndim(y) == 0 else y

    def ppf(self, q, backend=None, tail="lower"):
        r"""
        Quantiles of :math:`Z^*`, the inverse of :meth:`cdf`, with the same ``backend``. With
        ``tail="upper"``, ``q`` is the upper probability :math:`P(Z^*>z)`, which can be far below
        the rounding error of ``1 - q``.
        """
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be either 'lower' or 'upper'")
        if self._parts is None:
            backend = self._cdf_backend if backend is None else backend
            self.approx._check_backend(backend, self._backends)
            return self.approx.marginal_ppf(0, q, backend=backend, tail=tail)
        self._check_parts_backend(backend)
        q = np.asarray(q, dtype=float)
        if np.any((q < 0) | (q > 1)):
            raise ValueError("q must lie in [0, 1]")
        ends = [part._marginal_grid(0, "integrate")[0] for part, _ in self._parts]
        lo, hi = min(ax[0] for ax in ends), max(ax[-1] for ax in ends)

        def invert(v):
            if v in (0.0, 1.0):
                return lo if (v == 0) == (tail == "lower") else hi
            if tail == "upper":
                S = lambda t: self.cdf(t, tail="upper")  # noqa: E731
                return _upper_quantile(S, v, (lo + hi) / 2, (hi - lo) / 8, 1e-10)
            return spo.brentq(lambda t: self.cdf(t) - v, lo, hi, xtol=1e-10)

        y = np.array([invert(v) for v in q.ravel()]).reshape(q.shape)
        return float(y) if y.ndim == 0 else y

    def interval(self, confidence=0.95, backend=None):
        r"""
        Equal-tailed bootstrap-t confidence interval
        :math:`[\hat\theta-\text{se}\,z^*_{1-\alpha/2},\hat\theta-\text{se}\,z^*_{\alpha/2}]`
        with :math:`\alpha=1-\text{confidence}`, the quantiles from :meth:`ppf`.

        Returns
        -------
        tuple of float
            The lower and the upper limit.
        """
        if not 0 < confidence < 1:
            raise ValueError("confidence must lie in (0, 1)")
        alpha = 1 - confidence
        lo, hi = self.ppf([alpha / 2, 1 - alpha / 2], backend=backend)
        return self.estimate - self.se * hi, self.estimate - self.se * lo


class StudentizedMeanSaddlePointApprox(_StudentizedSaddlePointApprox):
    r"""
    Saddle point approximation of the bootstrap distribution of the studentized mean, and the
    bootstrap-t confidence interval for the mean that follows from it, without resampling.

    For a sample :math:`x_1,\ldots,x_n` with mean :math:`\bar x` and standard deviation
    :math:`s` (divisor :math:`n`), and a bootstrap resample with mean :math:`\bar X^*` and
    standard deviation :math:`S^*`, the studentized mean is

    .. math::
        Z^*=\frac{\bar X^*-\bar x}{S^*}.

    Its bootstrap distribution approximates that of the pivot :math:`(\bar x-\mu)/s`, which
    gives the bootstrap-t interval :math:`[\bar x-s z^*_{1-\alpha/2},\bar x-s z^*_{\alpha/2}]`
    with :math:`z^*_q` the quantiles of :math:`Z^*`. With divisor :math:`n` and without a factor
    :math:`\sqrt n`, :math:`Z^*` is Daniels and Young's :math:`\Lambda`; Student's statistic is
    :math:`\sqrt{n-1}\,Z^*`. Mind the factor when comparing with papers: the argument
    :math:`a_1` of Jing, Feuerverger and Robinson (1994) and of Daniels and Young (1991),
    Section 6, is :math:`\sqrt n\,Z^*`, so evaluate the cdf at :math:`a_1/\sqrt n`.

    With the centred data :math:`x_i-\bar x`, :math:`Z^*` and the bootstrap variance
    :math:`V^*={S^*}^2` solve the estimating equations [2], (6.3),

    .. math::
        \sum_i f_i^*\begin{pmatrix}x_i-z\sqrt v\\x_i^2-v(1+z^2)\end{pmatrix}=0,

    with multinomial frequencies :math:`f_i^*`, i.e., Poisson weights given that they add up to
    :math:`n`. Their joint density follows from
    :class:`MultivariateEstimatingEquationSaddlePointApprox`, and :math:`V^*` is integrated out
    with Laplace's method. By default, the cdf and the quantiles use Temme's approximation of
    the tail probability [1], [3], the density Laplace's method. Both need about twenty saddle
    points per value. ``backend="laplace"`` integrates the Laplace density on a grid instead,
    and ``backend="integrate"`` integrates out :math:`V^*` numerically, see
    :class:`MultivariateEstimatingEquationSaddlePointApprox`. The grids lie within the bounds
    :math:`|z|\leq\sqrt{n-1}` and :math:`0\leq v\leq(\max_i x_i-\min_i x_i)^2/4` of a
    resample.

    Parameters
    ----------
    x : array_like
        The sample, one-dimensional, with at least two distinct values.
    outlier : int or sequence of int, optional
        The index of an outlier, or the indices of several, which leave at least three distinct
        values among the other points. The distribution is then a mixture over the number of
        times each outlier is resampled, as in
        :meth:`MixtureSaddlePointApprox.from_bootstrap_outlier`, and the only backend is
        ``"integrate"``. Default: no outliers.
    tail_tol : float, optional
        With ``outlier``, leave out the least likely resample counts, of total probability below
        ``tail_tol``. Default ``1e-4``, about seven components for one outlier, of about one
        second each; the number grows fast with the number of distinct outliers.

    Notes
    -----
    With an outlier in the sample, pass ``outlier``: the variance of a resample depends mostly on
    how often it holds the outlier, and one approximation for all counts misses the bootstrap
    distribution. For Kuonen's EMT6 data (n = 20, one outlier) the cdf errs by 0.14 (Temme) and
    0.085 (``"integrate"``) against a Monte Carlo bootstrap, and by 0.002 with ``outlier``. See
    ``docs/outlier_studentized_plan.md`` and ``examples/example_outlier_studentized.py``.

    The saddle point approximation smooths the discrete bootstrap distribution, and is less
    accurate if the sample contains an outlier or ties, see [1], Section 6. Compared with
    Monte Carlo bootstraps of Davison and Hinkley's data, the Temme cdf errs by at most 0.007,
    and for the Cushny and Peebles data, whose bootstrap distribution is lumpy, by 0.03.

    See ``examples/example_studentized_bootstrap.py``.

    References
    ----------
    [1] Daniels and Young (1991) - Saddlepoint approximation for the studentized mean, with an
        application to the bootstrap
    [2] Kuonen (2001) - Computer-intensive statistical methods: saddlepoint approximations
        with applications in bootstrap and robust inference, PhD thesis, Chapter 6
    [3] Davison and Hinkley (1997) - Bootstrap methods and their application, Section 9.5.3
    [4] Jing, Feuerverger and Robinson (1994) - On the bootstrap saddlepoint approximations
    """

    def __init__(self, x, outlier=None, tail_tol=1e-4):
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or len(x) < 2:
            raise ValueError("x must be a one-dimensional sample of at least two values")
        self.x = x
        self.n = len(x)
        self.xbar = float(x.mean())
        self.s = float(x.std())
        if not self.s > 0:
            raise ValueError("x must contain at least two distinct values")
        self.estimate, self.se = self.xbar, self.s
        r = np.sqrt(self.n - 1)
        self.approx = MultivariateEstimatingEquationSaddlePointApprox(
            self._psi,
            x - self.xbar,
            poisson(1),
            given=self.n,
            dpsi=self._dpsi,
            bracket=[(-r, r), (0.0, np.ptp(x) ** 2 / 4)],
            tau_hat=[0.0, self.s**2],
            vectorized=True,
        )
        self._set_outliers(outlier, tail_tol)

    @staticmethod
    def _weighted_estimate(x, w):
        """``(z, v)`` of the sample ``x``, centred at the observed mean, with weights ``w``."""
        mean = np.average(x, weights=w)
        v = np.average((x - mean) ** 2, weights=w)
        return np.array([mean / np.sqrt(v), v])

    @staticmethod
    def _psi(x, tau):
        z, v = tau[..., :1], tau[..., 1:]
        return np.stack([x - z * np.sqrt(v), x**2 - v * (1 + z**2)], axis=-1)

    @staticmethod
    def _dpsi(x, tau):
        z, v = tau[..., :1], tau[..., 1:]
        d = np.empty(tau.shape[:-1] + (len(x), 2, 2))
        d[..., 0, 0] = -np.sqrt(v)
        d[..., 0, 1] = -z / (2 * np.sqrt(v))
        d[..., 1, 0] = -2 * v * z
        d[..., 1, 1] = -(1 + z**2)
        return d


class StudentizedHuberSaddlePointApprox(_StudentizedSaddlePointApprox):
    r"""
    Saddle point approximation of the bootstrap distribution of a studentized Huber
    M-estimate of location, and the bootstrap-t confidence interval that follows from it,
    without resampling.

    With Huber's function :math:`\psi_k(e)=\max(-k,\min(k,e))`, the location estimate
    :math:`\hat\theta` solves :math:`\sum_i\psi_k\{(x_i-\theta)/\sigma\}=0`, with a scale
    :math:`\sigma` that is

    - ``scale="proposal2"`` (default): Huber's proposal 2, estimated jointly from
      :math:`\sum_i\psi_k^2\{(x_i-\theta)/\sigma\}=n\gamma`, with
      :math:`\gamma=2\Phi(k)-1-2k\phi(k)+2k^2\{1-\Phi(k)\}` for consistency at the
      normal. Location and scale equivariant.
    - ``scale="mad"``: the MAD of the sample, :math:`\text{med}_i|x_i-\text{med}(x)|/
      \Phi^{-1}(3/4)`, fixed in the resamples ([1], 6.4.2).
    - a positive number: that fixed scale; ``1`` is Huber's estimate of location ([1], 6.4.1),
      which is not scale equivariant.

    The studentized statistic is :math:`Z=(\hat\theta-\theta)/\text{se}` with the delta method
    standard error :math:`\text{se}=\sigma\{\sum_i\psi_k^2(e_i)\}^{1/2}/\sum_i\psi_k'(e_i)`,
    :math:`e_i=(x_i-\hat\theta)/\sigma` ([1], (6.4.1)), and :math:`Z^*` its bootstrap
    version.

    The sum :math:`\sum_i\psi_k'(e_i)` counts the observations within :math:`k\sigma` of
    :math:`\hat\theta`; it is a lattice variable. With ``count="fixed"``, as Davison and
    Hinkley [2] (Example 9.20) and Kuonen [1] (6.4.3) do for proposal 2, it is fixed at its
    observed value :math:`nc` in the resamples, here for all three scales. With :math:`A=n^{-1}\sum_i\psi_k^2(e_i)` (:math:`A=
    \gamma` for proposal 2), :math:`Z^*=z` then means :math:`\hat\theta^*=\hat\theta+z\sigma^*
    \sqrt{A^*}/(c\sqrt n)`, and :math:`z` and a nuisance statistic solve two estimating
    equations in

    .. math::
        e_i=\frac{x_i-\hat\theta}{\sigma}-\frac{z\sqrt A}{c\sqrt n},\qquad
        \psi(x_i;z,\cdot)=\begin{pmatrix}\psi_k(e_i)\\\psi_k^2(e_i)-A\end{pmatrix},

    with nuisance :math:`\sigma` for proposal 2 (and :math:`A=\gamma`), and :math:`A` for a
    fixed scale. Their joint density follows from
    :class:`MultivariateEstimatingEquationSaddlePointApprox`.

    With ``count="random"``, the default, the count :math:`C^*=nc` of the resample varies, as
    in the bootstrap itself. For each count :math:`m`, :math:`c=m/n` in the residuals and a third
    equation :math:`\sum_if_i^*(1\{|e_i|<k\}-m/n)=0` fixes the count; its sum is an integer,
    so its saddle point density is the probability of :math:`C^*=m`. The distribution of
    :math:`Z^*` sums the parts over :math:`m`, see ``docs/huber_random_count_plan.md``.
    :attr:`count_probabilities` gives the approximate distribution of the count.

    Parameters
    ----------
    x : array_like
        The sample, one-dimensional.
    k : float, optional
        Huber's tuning constant, default 1.345.
    scale : {"proposal2", "mad"} or float, optional
        The scale, see above. Default ``"proposal2"``.
    count : {"random", "fixed"}, optional
        Whether the count within :math:`k` is random (default), as in the bootstrap, or fixed at
        its observed value. With ``"random"`` the only backend is ``"integrate"``; ``"fixed"``
        is five to ten times faster and also allows ``"temme"`` and ``"laplace"``.
    outlier, tail_tol : optional
        Split the distribution by the number of times each outlier is resampled, see
        :class:`StudentizedMeanSaddlePointApprox`. The only backend is then ``"integrate"``, and
        it takes about five times as long. The scale ``"mad"`` stays that of the sample.

    Notes
    -----
    With the default ``k`` and twenty observations or more, ``outlier`` is not needed:
    :math:`\psi_k` bounds the influence of the outlier, and the error, below 0.01, does not
    drop. It helps with proposal 2 for small samples and for a large ``k``, where the outlier can
    come within :math:`k\sigma`. With a fixed scale it does not, and it can do harm in a small
    sample. For the EMT6 data and ``k=2.5`` the error falls from 0.068 to
    0.002, see ``docs/outlier_studentized_plan.md``.

    With ``count="fixed"``, the approximation targets :math:`Z^*` with the count fixed, which
    differs from the full bootstrap :math:`Z^*` by the variation of the count. In Kuonen's data
    sets (EMT6, copper, Michelson) the saddle point cdf errs by at most 0.011 against Monte
    Carlo bootstraps of the statistic with the count fixed, but the quantiles of the two
    statistics differ by up to 20% in the tails. With ``count="random"``, the cdf errs by at
    most 0.007 against Monte Carlo bootstraps of the full statistic, and the whole distribution
    takes five to ten seconds, one part per count.

    Huber's :math:`\psi_k` has kinks, so the joint density jumps where an observation crosses
    :math:`|e_i|=k`. Laplace's method and Temme's approximation use local derivatives, which
    can fail there: for proposal 2 Temme's cdf was off by 0.28 at one point. Therefore the
    default backend is ``"integrate"``, which integrates over the kinks, in about one to two seconds
    for the whole distribution. ``"temme"`` takes about 0.05 seconds per value of the cdf, and
    for the fixed scales it was as accurate in the tests (0.002). Smoothing its derivatives
    across the kinks, or :math:`\psi_k` itself, did not make it as accurate as
    ``"integrate"`` for proposal 2.

    See ``examples/example_studentized_huber.py``.

    References
    ----------
    [1] Kuonen (2001) - Computer-intensive statistical methods: saddlepoint approximations
        with applications in bootstrap and robust inference, PhD thesis, Section 6.4
    [2] Davison and Hinkley (1997) - Bootstrap methods and their application, Example 9.20
    [3] Huber (1981) - Robust statistics
    """

    _pdf_backend = "integrate"
    _cdf_backend = "integrate"
    _count_rtol = 1e-6

    def __init__(
        self, x, k=1.345, scale="proposal2", count="random", outlier=None, tail_tol=1e-4
    ):
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or len(x) < 3:
            raise ValueError("x must be a one-dimensional sample of at least three values")
        if not k > 0:
            raise ValueError("k must be positive")
        if count not in ("fixed", "random"):
            raise ValueError('count must be "fixed" or "random"')
        self.x, self.n, self.k, self.count = x, len(x), float(k), count
        self.proposal2 = isinstance(scale, str) and scale == "proposal2"
        self.gamma = float(
            2 * sps.norm.cdf(k) - 1 - 2 * k * sps.norm.pdf(k) + 2 * k**2 * sps.norm.sf(k)
        )
        if self.proposal2:
            self.theta, self.sigma = self._estimate_proposal2(x, self.k, self.gamma)
        else:
            if isinstance(scale, str):
                if scale != "mad":
                    raise ValueError('scale must be "proposal2", "mad" or a positive number')
                sigma = float(np.median(np.abs(x - np.median(x))) / sps.norm.ppf(0.75))
            else:
                sigma = float(scale)
            if not sigma > 0:
                raise ValueError("The scale must be positive")
            self.sigma = sigma
            self.theta = self._estimate_location(x, self.k, sigma)
        e = (x - self.theta) / self.sigma
        inside = np.abs(e) < self.k
        if inside.sum() < 2:
            raise ValueError(
                "Fewer than two observations lie within k scale units of the estimate"
            )
        self.c = float(inside.mean())
        self.A = self.gamma if self.proposal2 else float(np.mean(np.clip(e, -k, k) ** 2))
        self.estimate = self.theta
        self.se = self.sigma * np.sqrt(self.A) / (self.c * np.sqrt(self.n))
        nuisance = (0.0, np.inf) if self.proposal2 else (0.0, self.k**2)
        self.approx = MultivariateEstimatingEquationSaddlePointApprox(
            self._psi,
            x,
            poisson(1),
            given=self.n,
            dpsi=self._dpsi,
            bracket=[(-np.inf, np.inf), nuisance],
            tau_hat=[0.0, self.sigma if self.proposal2 else self.A],
            vectorized=True,
        )
        self._set_outliers(outlier, tail_tol)

    def _weighted_estimate(self, x, w):
        """``z``, for the observed count, and the nuisance statistic of the sample ``x`` with
        weights ``w``."""
        k, sigma = self.k, self.sigma
        if self.proposal2:
            theta, sigma = self._estimate_proposal2(x, k, self.gamma, w=w, start=(self.theta, sigma))
            A, nuisance = self.gamma, sigma
        else:
            f = lambda t: np.sum(w * np.clip((x - t) / sigma, -k, k))  # noqa: E731
            theta = spo.brentq(f, x.min(), x.max(), xtol=1e-14 * np.ptp(x))
            A = nuisance = np.average(np.clip((x - theta) / sigma, -k, k) ** 2, weights=w)
        z = (theta - self.theta) / sigma * self.c * np.sqrt(self.n / A)
        return np.array([z, nuisance])

    @staticmethod
    def _estimate_location(x, k, sigma, tol=1e-12, max_iter=1000):
        """Huber's location with a fixed scale, by Newton's method from the median."""
        theta = float(np.median(x))
        for _ in range(max_iter):
            e = (x - theta) / sigma
            count = np.sum(np.abs(e) < k)
            if count == 0:
                raise ValueError("No observation lies within k scale units of the median")
            step = sigma * np.sum(np.clip(e, -k, k)) / count
            theta += step
            if abs(step) < tol * sigma:
                return theta
        raise RuntimeError("Huber's location estimate did not converge")

    @staticmethod
    def _estimate_proposal2(x, k, gamma, tol=1e-12, max_iter=10000, w=None, start=None):
        """Huber's proposal 2, by his iterations (Huber, 1981, Section 6.7), from the median
        and the MAD, or from ``start``. With weights ``w`` of the observations if given."""
        w = np.ones(len(x)) if w is None else w
        if start is None:
            theta = float(np.median(x))
            sigma = float(np.median(np.abs(x - theta)) / sps.norm.ppf(0.75))
        else:
            theta, sigma = start
        if not sigma > 0:
            sigma = float(x.std())
        if not sigma > 0:
            raise ValueError("x must contain at least two distinct values")
        for _ in range(max_iter):
            e = (x - theta) / sigma
            new_sigma = sigma * np.sqrt(np.average(np.clip(e, -k, k) ** 2, weights=w) / gamma)
            e = (x - theta) / new_sigma
            count = np.sum(w * (np.abs(e) < k))
            if count == 0:
                raise ValueError("No observation lies within k scale units of the estimate")
            step = new_sigma * np.sum(w * np.clip(e, -k, k)) / count
            theta += step
            done = abs(step) < tol * new_sigma and abs(new_sigma - sigma) < tol * sigma
            sigma = new_sigma
            if done:
                return theta, sigma
        raise RuntimeError("Huber's proposal 2 did not converge")

    def _residuals(self, x, tau, c=None):
        """The residuals :math:`e_i` at ``tau``, with the fraction ``c`` within :math:`k`,
        by default the observed one."""
        c = self.c if c is None else c
        z, nuisance = tau[..., :1], tau[..., 1:]
        if self.proposal2:
            return (x - self.theta) / nuisance - z * np.sqrt(self.gamma) / (c * np.sqrt(self.n))
        return (x - self.theta) / self.sigma - z * np.sqrt(nuisance) / (c * np.sqrt(self.n))

    def _psi(self, x, tau):
        p = np.clip(self._residuals(x, tau), -self.k, self.k)
        A = self.gamma if self.proposal2 else tau[..., 1:]
        return np.stack([p, p**2 - A], axis=-1)

    def _dpsi(self, x, tau, c=None):
        c = self.c if c is None else c
        z, nuisance = tau[..., :1], tau[..., 1:]
        e = self._residuals(x, tau, c)
        p, dp = np.clip(e, -self.k, self.k), (np.abs(e) < self.k).astype(float)
        if self.proposal2:
            de_dz = np.full_like(e, -np.sqrt(self.gamma) / (c * np.sqrt(self.n)))
            de_dn = -(x - self.theta) / nuisance**2
        else:
            de_dz = np.full_like(e, -np.sqrt(nuisance) / (c * np.sqrt(self.n)))
            de_dn = -z / (2 * c * np.sqrt(self.n * nuisance))
        d = np.empty(e.shape + (2, 2))
        d[..., 0, 0] = dp * de_dz
        d[..., 0, 1] = dp * de_dn
        d[..., 1, 0] = 2 * p * dp * de_dz
        d[..., 1, 1] = 2 * p * dp * de_dn - (0.0 if self.proposal2 else 1.0)
        return d

    def _check_parts_backend(self, backend):
        if self.count == "fixed":
            super()._check_parts_backend(backend)
        elif backend not in (None, "integrate"):
            hint = "" if self.outlier else '; for "temme" or "laplace", pass count="fixed"'
            raise ValueError(f'With count="random", the only backend is "integrate"{hint}')

    @property
    def _parts(self):
        if self.count == "fixed" or self.outlier is not None:
            return super()._parts
        if not hasattr(self, "_parts_cache"):
            self._parts_cache = self._split(self.approx)
        return self._parts_cache

    @property
    def count_probabilities(self):
        r"""
        With ``count="random"``, the approximate distribution of the count :math:`C^*` of the
        resample, as a dict ``{m: P(C* = m)}`` over the counts with non-negligible mass.
        """
        if self.count == "fixed":
            raise ValueError('The count is random only with count="random"')
        p = {}
        for part, w in self._parts:
            p[part.m] = p.get(part.m, 0.0) + w
        return dict(sorted(p.items()))

    def _split(self, component):
        r"""
        With ``count="random"``, the parts :class:`_HuberCountPart` of the counts with
        non-negligible mass, and their probabilities. Starts at the observed count and moves
        outwards in both directions until a part's mass falls below ``_count_rtol`` times the
        largest; the count with all draws inside, or all but those of the outliers, is always
        included, as it can be likely while one less is not.
        """
        if self.count == "fixed":
            return super()._split(component)
        masses = {}

        def mass(m):
            if m not in masses:
                masses[m] = (None, 0.0)
                for search in (False, True):
                    try:
                        part = _HuberCountPart(self, m, component, search)
                        masses[m] = (part, part._marginal_grid(0, "integrate")[2])
                        break
                    except ValueError:
                        continue
            return masses[m][1]

        # The expected frequencies of the resample, whose estimate is component.tau_hat
        values, r = _component_outliers(component)
        inside = np.abs(self._residuals(component.x, component.tau_hat)) < self.k
        inside_J = np.abs(self._residuals(values, component.tau_hat)) < self.k
        m0 = int(np.clip(round(component.given * inside.mean() + inside_J @ r), 1, self.n))
        mass(m0)
        mass(self.n)
        if component.given < self.n:
            mass(int(component.given))
        # An outlier drawn r times changes the count by r when it crosses k, which leaves gaps
        gap = int(np.max(r, initial=1))
        for direction in (1, -1):
            m, empty = m0 + direction, 0
            while 1 <= m < self.n and empty < gap:
                top = max(v for _, v in masses.values())
                empty = empty + 1 if mass(m) <= self._count_rtol * top else 0
                m += direction
        total = float(sum(v for _, v in masses.values()))
        if not total > 0:
            raise ValueError("The density with a random count could not be evaluated")
        return [(p, v / total) for m, (p, v) in sorted(masses.items()) if v > 0]


class _HuberCountPart(MultivariateEstimatingEquationSaddlePointApprox):
    r"""
    The part of :class:`StudentizedHuberSaddlePointApprox` with ``count="random"`` where the
    count of the resample is :math:`C^*=m`: the joint density of :math:`(Z^*,\cdot)`, the
    nuisance statistic, and probability of :math:`C^*=m`, see ``docs/huber_random_count_plan.md``.

    With :math:`c=m/n` in the residuals, a third estimating equation
    :math:`\sum_if_i^*(1\{|e_i|<k\}-c)=0` fixes the count. Its sum is an integer, a lattice
    variable with span one as :math:`T=\sum_iW_i`, and its derivative in :math:`\tau` vanishes
    almost everywhere, so the density is :math:`|\det J|` of the first two equations times the
    four-dimensional saddle point density, at zero, of :math:`(T,S)` divided by that of
    :math:`T`. For :math:`m=n` the target lies at the edge of the support: then exactly the
    observations outside have weight zero, with probability :math:`P(W=0)^{n-n_{\text{in}}}`, and
    the density is the three-dimensional one over the observations inside.

    ``component`` is the fixed-count approximation: that of the sample, or that given the
    resample counts :math:`r` of outliers. With the latter, the sums run over the other points,
    whose frequencies add up to ``given``, the terms of the outliers are added as in
    :class:`_StudentizedSaddlePointApprox`, and the other points hold
    :math:`m-\sum_jr_j1\{|e_j|<k\}` of the count.

    The scales are those of the fixed-count approximation, which give the steps of the marginal
    grid. The grid starts at :math:`z=0` and the mode of the part in the nuisance there, which
    can lie far from the observed value: with few observations inside, :math:`A` is large.
    """

    # log P(W = 0) of the Poisson(1) weights of the bootstrap
    _log_p0 = -1.0

    def __init__(self, huber, m, component, search=False):
        super().__init__(
            component.psi,
            component.x,
            component.weights,
            given=component.given,
            bracket=component.bracket,
            vectorized=True,
        )
        self.huber, self.m, self._outliers = huber, int(m), _component_outliers(component)
        self._tau_scale_cache = component._tau_scale
        self._tau_hessian_cache = component._tau_hessian
        # The same estimate and standard deviation, but the count m
        z, nuisance = component.tau_hat
        start = np.array([z * m / (huber.n * huber.c), nuisance])
        self._tau_hat_cache = self._search(start) if search else self._mode(start)

    def _mode(self, tau_hat, width=10.0, num=201):
        r"""
        The start of the marginal grid: :math:`z=\hat z` and the nuisance where the density is
        largest, on ``num`` points within ``width`` standard deviations of the observed value.
        Raises ``ValueError`` if the density is zero there.
        """
        f, v = self._table(tau_hat, np.zeros(1), width, num)
        if not np.any(f > 0):
            raise ValueError(f"The density of the count {self.m} is zero at z = {tau_hat[0]}")
        return np.array([tau_hat[0], v[np.argmax(f)]])

    def _table(self, tau_hat, steps, width=10.0, num=201):
        """The density at ``steps`` standard deviations of :math:`z` from ``tau_hat`` (rows) and
        ``num`` points of the nuisance within ``width``, and those points."""
        sd, scale = self._tau_scale_cache
        lo, hi = self.bracket[1]
        v = np.linspace(tau_hat[1] - width * scale, tau_hat[1] + width * scale, num)
        v = v[(v > lo) & (v < hi)]
        taus = np.stack(np.meshgrid(tau_hat[0] + sd * steps, v, indexing="ij"), axis=-1)
        taus = taus.reshape(-1, 2)
        f, _, _ = self._pdf_batch(taus, np.tile(self._start(4), (len(taus), 1)))
        return f.reshape(len(steps), len(v)), v

    def _search(self, tau_hat):
        r"""
        The start if the sweep from :meth:`_mode` fails, because the density is zero there or
        ends within a step: the median of :math:`z` in a coarse table of the density, and the
        nuisance where the density is largest. The step in :math:`z` becomes at most a quarter
        of the standard deviation in the table.
        """
        sd, scale = self._tau_scale_cache
        steps = np.arange(-40, 41) / 8
        f, v = self._table(tau_hat, steps)
        mass = f.sum(axis=1)
        if not np.any(mass > 0):
            raise ValueError(f"The density of the count {self.m} is zero near z = {tau_hat[0]}")
        mass /= mass.sum()
        i = int(np.searchsorted(np.cumsum(mass), 0.5))
        spread = np.sqrt(mass @ (steps - mass @ steps) ** 2)
        self._tau_scale_cache = np.array([sd * np.clip(spread, 0.1, 1.0), scale])
        return np.array([tau_hat[0] + sd * steps[i], v[np.argmax(f[i])]])

    def _pdf_batch(self, taus, s, max_exponent=750.0):
        h, m, n, draws = self.huber, self.m, self.n, self.given
        c = m / h.n
        values, r = self._outliers
        K, dK, d2K = self._weight_fns
        exponent_T, logP_T = self._marginal_terms
        size = len(taus)
        f, E, s_out = np.zeros(size), np.full(size, np.nan), np.full((size, 4), np.nan)
        if s.shape[1] < 4:
            s = np.hstack([s, np.zeros((size, 4 - s.shape[1]))])
        with np.errstate(all="ignore"):
            e = h._residuals(self.x, taus, c)
            inside = (np.abs(e) < h.k).astype(float)
            n_in = inside.sum(axis=1)
            p = np.clip(e, -h.k, h.k)
            A = h.gamma if h.proposal2 else taus[:, 1:]
            design = np.stack([np.ones_like(p), p, p**2 - A, inside - c], axis=-1)
            d = h._dpsi(self.x, taus, c)
            m_rest = np.full(size, float(m))  # the draws inside that are not outliers
            if len(r):
                e = h._residuals(values, taus, c)
                inside_J, p = (np.abs(e) < h.k).astype(float), np.clip(e, -h.k, h.k)
                m_rest -= inside_J @ r
                terms = np.stack([np.zeros_like(p), p, p**2 - A, inside_J - c], axis=-1)
                design = design + _weighted_sum(terms, r) / draws
                d = d + _weighted_sum(h._dpsi(values, taus, c), r, 3) / draws
            for edge in (False, True):
                if edge:
                    rows = (n_in > 0) & (m_rest == draws)
                else:
                    rows = (n_in > 0) & (n_in < n) & (m_rest > 0) & (m_rest < draws)
                if not rows.any():
                    continue
                if edge:
                    # Only the observations inside, the others have weight zero
                    weight = inside[rows]
                    Ad = design[rows][..., :3] * weight[..., None]
                    log_factor = (n - n_in[rows]) * self._log_p0
                else:
                    weight = np.ones_like(p[rows])
                    Ad = design[rows]
                    log_factor = 0.0
                dim = Ad.shape[2]
                target = np.zeros(dim)
                target[0] = self.given
                sr = self._solve_batch(Ad, target, s[rows, :dim], floor=exponent_T - max_exponent)
                a = (Ad @ sr[..., None])[..., 0]
                H = (Ad * d2K(a)[..., None]).transpose(0, 2, 1) @ Ad
                sign, logdet = np.linalg.slogdet(H)
                exponent = exponent_T - (np.sum(K(a), axis=1) - sr @ target) - log_factor
                logP = logP_T - (dim * np.log(2 * np.pi) + logdet) / 2
                J = np.einsum("mi,mijk->mjk", dK(a) * weight, d[rows])
                fr = np.abs(np.linalg.det(J)) * np.exp(logP - exponent)
                ok = (sign > 0) & np.isfinite(fr) & (exponent <= max_exponent)
                f[rows] = np.where(ok, fr, 0.0)
                E[rows] = exponent
                s_out[rows, :dim] = sr
                if edge:
                    s_out[rows, 3] = 0.0
        return f, E, s_out
