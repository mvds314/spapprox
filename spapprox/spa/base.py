"""Base class of the saddle point approximations, and the helpers that several modules share."""

import itertools
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import scipy.optimize as spo
import scipy.stats as sps
from scipy.special import gammaln

from ..cgfs import MultivariateCumulantGeneratingFunction, UnivariateCumulantGeneratingFunction
from ..util import PandasWrapper, type_wrapper


class SaddlePointApprox(ABC):
    """
    Interface for saddle point approximation of probability density functions.

    Parameters
    ----------
    cgf : UnivariateCumulantGeneratingFunction or MultivariateCumulantGeneratingFunction
        The cumulant generating function of the random variable or vector, available as the
        attribute ``cgf``.
    pdf_normalization : float, optional
        The normalization constant of the probability density function. If not provided, it
        is computed by numerical integration when a normalized pdf is requested.
    """

    # Half-width, in standardized units t * sqrt(K''(0)), of the window around t=0
    # in which cdf approximations are interpolated rather than evaluated directly.
    # The direct formulas suffer from catastrophic cancellation as t -> 0.
    _cdf_singular_width = 1e-2
    # The same for the Butler-Wood correction of the partial expectation, which cancels
    # to a higher order (1 / t^2), so it gets a wider window.
    _pe_singular_width = 5e-2

    def __init__(self, cgf, pdf_normalization=None):
        if not isinstance(
            cgf, (UnivariateCumulantGeneratingFunction, MultivariateCumulantGeneratingFunction)
        ):
            raise TypeError("cgf should be a cumulant generating function")
        self.cgf = cgf
        self._pdf_normalization_user = pdf_normalization
        self._pdf_normalization_cache = pdf_normalization

    def pdf(self, x=None, t=None, normalize_pdf=True, fillna=np.nan, **solver_kwargs):
        r"""
        Saddle point approximation of the probability density function.
        Given by

        .. math::
            f(x) \approx \frac{1}{\sqrt{2\pi K''(t)}} \exp\left(K(t) - tx\right)

        where :math:`t` solves the saddle point equation.

        Parameters
        ----------
        x : array_like, optional (either x or t must be provided)
            The values at which to evaluate the probability density function.
        t : array_like, optional (either x or t must be provided)
            Solution of the saddle point equation. If not provided, it will be
            computed using numerical root finding.
        normalize_pdf : bool, optional
            Whether to normalize the probability density function. Default is
            True.
        fillna : float, optional
            The value to replace NaNs with.
        **solver_kwargs
            Passed on to the solver of the saddle point equation, see
            :meth:`~spapprox.UnivariateCumulantGeneratingFunction.dK_inv`.

        Returns
        -------
        float or array_like
            The approximate density at ``x`` (or at :math:`K'(t)`), of the container type of
            ``x``.

        References
        ----------
        [1] Daniels (1954) - Saddlepoint approximations in statistics
        [2] Butler (2007) - Saddlepoint Approximations with Applications, Section 1.1
        """
        if x is None and t is None:
            raise ValueError("either x or t should be specified")
        if x is None:
            x = self.cgf.dK(t)
        elif t is None:
            t = self._dK_inv(x, **solver_kwargs)
        wrapper = PandasWrapper(x)
        y = np.asanyarray(self._spapprox_pdf(np.asanyarray(x), np.asanyarray(t)))
        if normalize_pdf:
            y *= 1 / self._pdf_normalization
        y = np.where(np.isnan(y), fillna, y)
        return y.tolist() if y.ndim == 0 else wrapper.wrap(y)

    def logpdf(
        self, x=None, t=None, normalize_pdf=True, fillna=np.nan, order=1, **solver_kwargs
    ):
        r"""
        Logarithm of the saddle point density of :meth:`pdf`, for a vector :math:`X`

        .. math::
            \log\hat f(x) = K(t) - t^\top x - \tfrac12\log\det\{2\pi K''(t)\}.

        It stays finite far in the tails, where :meth:`pdf` underflows to 0, and its sum over
        a sample is the saddle point log-likelihood.

        The parameters are those of :meth:`pdf`; ``fillna`` replaces NaNs of the logarithm. With
        ``order=2`` it is NaN where the second-order density is not positive.

        Returns
        -------
        float or array_like
            The log density at ``x`` (or at :math:`K'(t)`), of the container type of ``x``.
        """
        if x is None and t is None:
            raise ValueError("either x or t should be specified")
        _check_order(order)
        if x is None:
            x = self.cgf.dK(t)
        elif t is None:
            t = self._dK_inv(x, **solver_kwargs)
        wrapper = PandasWrapper(x)
        t = np.asanyarray(t)
        y = np.asanyarray(self._spapprox_logpdf(np.asanyarray(x), t))
        if order == 2:
            with np.errstate(divide="ignore", invalid="ignore"):
                factor = np.asarray(self._second_order_factor(t))
                y = y + np.where(factor > 0, np.log(factor), np.nan)
        if normalize_pdf:
            norm = self._pdf_normalization if order == 1 else self._pdf_normalization_order2
            y = y - np.log(norm)
        y = np.where(np.isnan(y), fillna, y)
        return y.tolist() if y.ndim == 0 else wrapper.wrap(y)

    def cdf(self, *args, x=None, t=None, fillna=np.nan, **solver_kwargs):
        """
        Saddle point approximation of the cumulative distribution function. Raises
        ``NotImplementedError`` unless implemented by the subclass.
        """
        raise NotImplementedError(f"CDF not implemented for {self.__class__.__name__}")

    def ppf(self, q, *args, fillna=np.nan, t0=None, ttol=1e-4, **kwargs):
        """
        Percent point function, the inverse of :meth:`cdf`. Raises ``NotImplementedError``
        unless implemented by the subclass; only univariate approximations implement it.
        """
        raise NotImplementedError(f"PPF not implemented for {self.__class__.__name__}")

    @type_wrapper(xloc=1)
    def _dK_inv(self, x, **solver_kwargs):
        return self.cgf.dK_inv(x, **solver_kwargs)

    @property
    @abstractmethod
    def _pdf_normalization(self):
        raise NotImplementedError

    @property
    @abstractmethod
    def dim(self):
        """
        Dimension of the random variable, 1 for univariate approximations.
        """
        raise NotImplementedError

    def clear_cache(self):
        """
        Clear any information stored by the fit functions, e.g.,
        :meth:`~UnivariateSaddlePointApprox.fit_saddle_point_eqn`, and the computed pdf
        normalization (a user-supplied ``pdf_normalization`` is kept).
        """
        # Use vars, as inspect.getmembers would evaluate (expensive) properties
        for attr in [k for k in vars(self) if k.endswith("_cache")]:
            delattr(self, attr)
        # Keep a user-supplied pdf normalization
        if getattr(self, "_pdf_normalization_user", None) is not None:
            self._pdf_normalization_cache = self._pdf_normalization_user


def _saddle_point_offset(tail, delta, correction):
    """Shift of the point at which the tail expectations of :meth:`es_contributions` solve the
    saddle point equation: the continuity correction of a lattice."""
    if delta is None:
        return 0.0
    if tail == "upper":
        return 0.0 if correction == 1 else -delta / 2
    return delta if correction == 1 else delta / 2


def _check_tilted_mean(tilted_mean, needed):
    """Validate a sequence of tilted-mean callables :math:`g, g', \\ldots`, of which at least
    ``needed`` are required, and return it as a list."""
    if tilted_mean is None:
        raise ValueError("tilted_mean is required")
    tilted = list(tilted_mean)
    if len(tilted) < needed or not all(callable(f) for f in tilted):
        raise ValueError(f"tilted_mean must be a sequence of at least {needed} callables")
    return tilted


def _contributions_output(c, given, fillna):
    """Contributions of shape ``(n, m)`` in the container of ``given``: one row for a scalar,
    a DataFrame for a Series."""
    c = np.where(np.isnan(c), fillna, c)
    if np.ndim(given) == 0:
        return c[0]
    if isinstance(given, pd.Series):
        return pd.DataFrame(c, index=given.index)
    return c


def _check_order(order):
    """Validate the ``order`` argument of the univariate approximations."""
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")


def _check_correction(correction, delta):
    """Validate the ``correction`` argument of the lattice cdfs, and return its value."""
    if correction is None:
        return 2
    if delta is None:
        raise ValueError("correction requires delta")
    if correction not in (1, 2):
        raise ValueError("correction must be 1 or 2")
    return correction


def _parse_delta(delta, dim):
    """
    Lattice spans ``delta`` of the multivariate cdfs as a float array of length ``dim``, with
    0 for continuous components (``None`` or 0 entries).
    """
    if np.ndim(delta) == 0:
        delta = [delta] * dim
    if len(delta) != dim:
        raise ValueError(f"delta must be a scalar or have length {dim}")
    delta = np.array([0.0 if d is None else float(d) for d in delta])
    if not (np.isfinite(delta).all() and (delta >= 0).all()):
        raise ValueError("delta must be non-negative")
    return delta


def _solve_increasing(F, q, x0, step, xtol=1e-10, max_iter=100):
    r"""
    Solve :math:`F(x)=q` for an increasing function :math:`F`, such as a cdf, by Brent's
    method. The bracket is searched from ``x0``, in steps that double from ``step``. Where
    :math:`F` is NaN, e.g., outside the support, the search bisects between the last finite
    point and the NaN instead. Returns NaN if no bracket is found.
    """
    f0 = F(x0)
    if not np.isfinite(f0):
        return np.nan
    if f0 == q:
        return x0
    sign = 1.0 if f0 < q else -1.0
    limit = None
    for _ in range(max_iter):
        if limit is not None and abs(limit - x0) <= xtol:
            break
        x1 = x0 + sign * step if limit is None else (x0 + limit) / 2
        f1 = F(x1)
        if not np.isfinite(f1):
            limit = x1
            continue
        if sign * (f1 - q) >= 0:
            a, b = sorted((x0, x1))
            return spo.brentq(lambda x: F(x) - q, a, b, xtol=xtol)
        x0 = x1
        step *= 2
    return np.nan


def _lattice_u(t, d2Kt, delta=None, correction=2):
    r"""
    :math:`u = t\sqrt{K''(t)}`, or its lattice versions, see
    :meth:`UnivariateSaddlePointApprox._lattice_u`, from the value ``d2Kt`` of :math:`K''(t)`.
    """
    if delta is None:
        return t * np.sqrt(d2Kt)
    if correction == 1:
        return -np.expm1(-t * delta) / delta * np.sqrt(d2Kt)
    return 2 * np.sinh(t * delta / 2) / delta * np.sqrt(d2Kt)


def _lugannani_rice(x, t, Kt, d2Kt, delta=None, correction=2, tail="lower"):
    r"""
    The Lugannani-Rice cdf :math:`\Phi(w)+\phi(w)(1/w-1/u)`, or for ``tail="upper"`` its
    complement :math:`\Phi(-w)-\phi(w)(1/w-1/u)`, from the values ``Kt`` and ``d2Kt`` of
    :math:`K` and :math:`K''` at the saddle point ``t`` of ``x``. Elementwise, so it serves
    many cumulant generating functions at once, see
    :meth:`MixtureSaddlePointApprox._batched_cdf`. Singular at :math:`t=0`.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.sign(t) * np.sqrt(2 * (t * x - Kt))
        u = _lattice_u(t, d2Kt, delta, correction)
        if tail == "upper":
            return sps.norm.sf(w) - sps.norm.pdf(w) * (1 / w - 1 / u)
        return sps.norm.cdf(w) + sps.norm.pdf(w) * (1 / w - 1 / u)


def _barndorff_nielsen(x, t, Kt, d2Kt, delta=None, correction=2, tail="lower"):
    r"""
    The Barndorff-Nielsen cdf :math:`\Phi(w+\log(u/w)/w)`, or its complement for
    ``tail="upper"``. Elementwise, as :func:`_lugannani_rice`. Singular at :math:`t=0`.
    """
    sign = 1 if tail == "lower" else -1
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.sign(t) * np.sqrt(2 * (t * x - Kt))
        u = _lattice_u(t, d2Kt, delta, correction)
        return sps.norm.cdf(sign * (w + np.log(u / w) / w))


def _order2_unreliable(y, first, x, t, Kt, kappa, max_ratio=0.5):
    r"""
    Where the second-order cdf ``y``, or its upper tail, is not to be trusted, and the
    first-order one ``first`` is the better choice: a boolean array.

    The expansion is asymptotic, so its second-order term only helps while it is small. That
    fails for a very skewed variable, also at points where the outcome still is a possible
    probability. Two terms are checked: the difference of the two orders, relative to the
    probability of the smaller tail, for which the larger of :math:`\Phi(-|w|)` and the
    first-order value is taken; and :math:`|\kappa|`, with ``kappa`` the relative correction
    :math:`\rho_4/8-5\rho_3^2/24` of the density at the saddle point. Neither may exceed
    ``max_ratio``. The value 0.5 is empirical: of the inverse Gaussian, gamma, negative binomial,
    Poisson and noncentral chi-square distributions tried, with a skewness from 0.2 to 30, it
    rejects the second order where it is far off, and keeps it where it is the better one.
    NaN is not rejected. Elementwise, as :func:`_lugannani_rice`.
    """
    with np.errstate(all="ignore"):
        w = np.sqrt(np.maximum(2 * (t * x - Kt), 0))
        tail = np.fmax(sps.norm.sf(w), np.minimum(first, 1 - first))
        return (np.abs(y - first) > max_ratio * tail) | (np.abs(kappa) > max_ratio)


def _lr_too_small(y, x, t, Kt, tail="lower", bn=None, max_ratio=0.7, min_w=1.0):
    r"""
    Where the first-order Lugannani-Rice value ``y``, a cdf or its upper tail, is outside
    :math:`[0,1]`, or gives the tail in the direction of ``t`` less than ``max_ratio`` times the
    Barndorff-Nielsen probability ``bn`` while :math:`|w|` exceeds ``min_w``: a boolean array.

    Lugannani-Rice subtracts :math:`\phi(w)(1/w-1/u)` from :math:`\Phi(-w)`, and far in the tail
    of a very skewed variable nearly everything cancels: the relative error tends to
    :math:`-u/w^3`. For an inverse Gaussian variable with ratio :math:`\varphi` of shape to mean,
    that is :math:`-1/(2\varphi)`, so the tail is far too small just above
    :math:`\varphi=1/2`, and negative below. Barndorff-Nielsen has no such error.

    That argument holds in the tail only. Around the mean, and in the tail against the direction of
    ``t``, the formulas can differ as much, but there Lugannani-Rice can be the better one, e.g.,
    between the bulk of a sample and an outlier. The ratio 0.7 is empirical: of the inverse
    Gaussian, gamma, negative binomial, Poisson, binomial and noncentral chi-square distributions
    tried, Barndorff-Nielsen is the better one where this holds, except for a gamma with shape
    0.02, where both are far off, and 0.05, where they are equally rough.

    Without ``bn``, compare with :math:`\Phi(-|w|)` instead, a necessary condition that needs
    no other formula: where the Barndorff-Nielsen tail is above :math:`\Phi(-|w|)`, so is the
    Lugannani-Rice one. NaN gives ``False``. Elementwise, as :func:`_lugannani_rice`.
    """
    with np.errstate(all="ignore"):
        w = np.sqrt(np.maximum(2 * (t * x - Kt), 0))
        ahead = t < 0 if tail == "lower" else t > 0
        if bn is None:
            bn = sps.norm.sf(w)
        else:
            bn = np.where(ahead, bn, 1 - bn)
        too_small = (w > min_w) & (np.where(ahead, y, 1 - y) < max_ratio * bn)
        return too_small | (y < 0) | (y > 1)


def _replace_too_small(y, x, t, Kt, tail, fallback):
    """
    The first-order Lugannani-Rice values ``y``, replaced by the Barndorff-Nielsen ones, which the
    callable ``fallback`` returns, where :func:`_lr_too_small`.
    """
    if not np.any(_lr_too_small(y, x, t, Kt, tail)):
        return y
    bn = fallback()
    return np.where(np.isfinite(bn) & _lr_too_small(y, x, t, Kt, tail, bn), bn, y)


def _bound_by_atoms(y, point, lo, hi, p_lo, p_hi, tail="lower", delta=None):
    """
    The probability ``y`` of ``X <= point``, or of ``X > point`` for the upper tail, corrected
    with the ends ``lo`` and ``hi`` of the support and the probabilities ``p_lo`` and ``p_hi``
    there: exact at and beyond the ends, for a lattice also one point below the upper one, and
    bounded by the atoms in between. The arguments broadcast.
    """
    lower_tail = tail == "lower"

    def slack(end):  # for the rounding of the ends and of x
        if delta is not None:
            return delta / 4
        return np.where(np.isinf(end), 0.0, 1e-14 * np.abs(np.where(np.isinf(end), 0.0, end)))

    below, above = point < lo - slack(lo), point >= hi - slack(hi)
    inside = ~below & ~above
    # In between, the probability includes the atom of one end and excludes that of the other
    floor, cap = (p_lo, 1 - p_hi) if lower_tail else (p_hi, 1 - p_lo)
    y = np.where(inside, np.clip(y, floor, cap), y)
    y = np.where(below, 0.0 if lower_tail else 1.0, y)
    y = np.where(above, 1.0 if lower_tail else 0.0, y)
    # An atom of 0 at the end of a lattice was not found, and the approximation is kept
    at_lo = inside & (point <= lo + slack(lo)) & ((delta is None) | (p_lo > 0))
    y = np.where(at_lo, p_lo if lower_tail else 1 - p_lo, y)
    if delta is not None:
        # P(X > x) is that of the largest lattice point alone
        at_hi = inside & (point >= hi - 5 * delta / 4) & (p_hi > 0)
        y = np.where(at_hi, 1 - p_hi if lower_tail else p_hi, y)
    return y


def _chernoff_cap(y, x, t, Kt, tail="lower", first=None, fallback=None):
    r"""
    The cdf approximation ``y``, or its upper tail, corrected where it is impossible.

    For :math:`t>0`, every variable satisfies the Chernoff bound
    :math:`P(X\geq x)\leq e^{K(t)-tx}`, and for :math:`t<0` the lower tail does. Near an end of
    the support that carries an atom, :math:`K''(t)` vanishes and the formulas diverge, but the
    bound tends to the atom. ``first`` is for a second-order ``y``, whose extra term diverges
    with either sign: the first-order values, which replace ``y`` where
    it is negative or above the bound.

    The bound says nothing about the other tail, and nothing at :math:`t=0`, but the
    Lugannani-Rice formula leaves :math:`[0,1]` there too if the variable is very skewed: at
    the mean it is :math:`1/2+\rho_3/(6\sqrt{2\pi})`. ``fallback`` is a callable that returns
    the Barndorff-Nielsen values, which are probabilities by construction. They replace ``y``
    where it is outside :math:`[0,1]`, before the cap. Elementwise, as :func:`_lugannani_rice`.
    """
    with np.errstate(all="ignore"):
        bound = np.exp(Kt - t * x)
    # The bound is on the tail in the direction of t; y may be the other one
    same = t < 0 if tail == "lower" else t > 0
    other = t > 0 if tail == "lower" else t < 0
    if first is not None:
        bad = (y < 0) | (y > 1) | (same & (y > bound)) | (other & (y < 1 - bound))
        if np.any(bad):
            y = np.where(bad, first, y)
    if fallback is not None:
        bad = (y < 0) | (y > 1)
        if np.any(bad):
            bn = fallback()
            y = np.where(bad & np.isfinite(bn), bn, y)
    y = np.where(same & (y > bound), bound, y)
    y = np.where(other & (y < 1 - bound), 1 - bound, y)
    return np.clip(y, 0, 1)


def _outlier_indices(outlier, n):
    """The index or indices ``outlier`` of a sample of size ``n``, checked, as a list of
    non-negative integers."""
    J = [outlier] if np.ndim(outlier) == 0 else list(outlier)
    if not J:
        raise ValueError("outlier should name at least one point")
    for j in J:
        if isinstance(j, (bool, np.bool_)) or not isinstance(j, (int, np.integer)):
            raise ValueError("outlier should be an integer index, or a list of them")
        if not -n <= j < n:
            raise ValueError(f"outlier index {j} out of range for {n} points")
    J = [int(j) % n for j in J]
    if len(set(J)) != len(J):
        raise ValueError("An outlier is named twice")
    return J


def _outlier_counts(n, copies, tail_tol):
    r"""
    The resample counts of :math:`k` distinct outlying values, of which the sample of size ``n``
    holds ``copies`` each, and their multinomial probabilities: an integer array of shape
    ``(R, k)`` and an array of shape ``(R,)``. The least likely counts, with a total probability
    below ``tail_tol``, are left out, and the other probabilities scaled to sum to one.
    """
    k, p = len(copies), np.asarray(copies) / n
    s = np.arange(n + 1)
    tail = sps.binom.sf(s, n, p.sum())
    s_max = n if tail_tol == 0 else int(np.argmax(tail < tail_tol))
    # Stars and bars: every k counts with a sum of at most s_max
    bars = np.array(list(itertools.combinations(range(s_max + k), k)), dtype=int)
    counts = np.diff(bars, axis=1, prepend=-1) - 1
    rest = n - counts.sum(axis=1)
    pmf = np.exp(
        gammaln(n + 1)
        - gammaln(counts + 1).sum(axis=1)
        - gammaln(rest + 1)
        + counts @ np.log(p)
        + rest * np.log1p(-p.sum())
    )
    if tail_tol > 0:
        order = np.argsort(pmf)
        dropped = np.cumsum(pmf[order]) < tail_tol - tail[s_max]
        pmf[order[dropped]] = 0
    keep = pmf > 0  # also drops the counts whose probability underflows
    counts, pmf = counts[keep], pmf[keep]
    return counts, pmf / pmf.sum()
