"""Extended empirical saddle point approximation: a density estimate from a sample."""

import warnings

import numpy as np
import pandas as pd
import scipy.stats as sps
from scipy.special import logsumexp

from ..util import type_wrapper
from .base import _barndorff_nielsen, _lugannani_rice, _solve_increasing


def _ees_log_weight(y, gamma):
    r"""
    Logarithm of the weight of the empirical cgf, (11) of Fasiolo et al. (2018), at the
    whitened points ``y`` of shape ``(p, d)``:
    :math:`\gamma\{\log(1+u+u^2/2)-u\}` with :math:`u=\|y\|^2`.
    """
    u = np.square(y).sum(axis=1)
    # The series for small u, where the difference is lost to rounding
    base = np.where(u < 1e-4, -(u**3) / 6 + u**4 / 8, np.log1p(u + np.square(u) / 2) - u)
    if np.isinf(gamma):
        return np.where(np.isnan(u) | (u == 0), u, -np.inf)
    return gamma * base


def _ees_saddle(y, z, gamma, start=None, max_iter=100, rtol=1e-10):
    r"""
    Saddle points of the extended empirical cgf at the whitened points ``y``, of shape
    ``(p, d)``, for the whitened sample ``z``, of shape ``(n, d)``.

    Minimizes the strictly convex :math:`K(t;y)-t^\top y` for all points at once by Newton's
    method with step halving, from ``start`` or else the saddle point :math:`t=y` of the
    normal, until the step is ``rtol`` relative to :math:`t`, in the norm of the Hessian.

    Returns
    -------
    tuple
        The saddle points ``(p, d)``, the cgf ``(p,)``, its Hessian ``(p, d, d)`` there, and
        whether the solver converged ``(p,)``.
    """
    p, d = y.shape
    n = len(z)
    row, col = np.triu_indices(d)
    zz = z[:, row] * z[:, col]
    chunk = max(1, 4_000_000 // n)
    if p > chunk:
        start = y if start is None else start
        parts = [
            _ees_saddle(y[i : i + chunk], z, gamma, start[i : i + chunk], max_iter, rtol)
            for i in range(0, p, chunk)
        ]
        return tuple(np.concatenate(part) for part in zip(*parts))
    logg = _ees_log_weight(y, gamma)
    g, h = np.exp(logg), -np.expm1(logg)  # the weights of the empirical and the normal cgf

    def derivatives(t, i):
        a = t @ z.T
        top = a.max(axis=1, keepdims=True)
        w = np.exp(a - top)
        total = w.sum(axis=1, keepdims=True)
        w /= total
        m = w @ z
        H = np.empty((len(t), d, d))
        H[:, row, col] = H[:, col, row] = w @ zz - m[:, row] * m[:, col]
        K = g[i] * (top + np.log(total / n))[:, 0] + h[i] * np.square(t).sum(axis=1) / 2
        dK = g[i, None] * m + h[i, None] * t
        return K, dK, g[i, None, None] * H + h[i, None, None] * np.eye(d)

    t = y.copy() if start is None else start.copy()
    converged = np.zeros(p, dtype=bool)
    active = np.flatnonzero(np.isfinite(y).all(axis=1))
    t[~np.isfinite(y).all(axis=1)] = np.nan
    K, dK, H = np.full(p, np.nan), np.full((p, d), np.nan), np.full((p, d, d), np.nan)
    K[active], dK[active], H[active] = derivatives(t[active], active)
    for _ in range(max_iter):
        r = dK[active] - y[active]
        step = -np.linalg.solve(H[active], r[:, :, None])[:, :, 0]
        slope = np.sum(step * r, axis=1)  # minus the squared length of the step, in H
        size = np.einsum("pi,pij,pj->p", t[active], H[active], t[active])
        done = -slope <= np.square(rtol) * (1 + size)
        converged[active[done]] = True
        active, step, slope = active[~done], step[~done], slope[~done]
        if len(active) == 0:
            break
        ty = np.sum(t[active] * y[active], axis=1)
        f = K[active] - ty
        # K and t^T y nearly cancel, so allow for their rounding errors
        slack = 1e-14 * (1 + np.abs(K[active]) + np.abs(ty))
        todo, scale = np.arange(len(active)), 1.0
        for _ in range(50):
            i = active[todo]
            ti = t[i] + scale * step[todo]
            Ki, dKi, Hi = derivatives(ti, i)
            fi = Ki - np.sum(ti * y[i], axis=1)
            ok = fi <= f[todo] + 1e-4 * scale * slope[todo] + slack[todo]
            t[i[ok]], K[i[ok]], dK[i[ok]], H[i[ok]] = ti[ok], Ki[ok], dKi[ok], Hi[ok]
            todo = todo[~ok]
            if len(todo) == 0:
                break
            scale /= 2
    return t, K, H, converged


def _ees_log_density(y, z, gamma, start=None, rtol=1e-10):
    """
    Logarithm of the unnormalized extended empirical saddle point density at the whitened
    points ``y``, see :func:`_ees_saddle`, and the saddle points. Where the solver failed the
    density is NaN, with a warning, and the saddle point that of the normal.
    """
    t, K, H, converged = _ees_saddle(y, z, gamma, start=start, rtol=rtol)
    _warn_ees_failures(y, converged)
    logp = np.full(len(y), np.nan)
    tc, yc, Kc = t[converged], y[converged], K[converged]
    logdet = np.linalg.slogdet(H[converged])[1]
    logp[converged] = Kc - np.sum(tc * yc, axis=1) - (y.shape[1] * np.log(2 * np.pi) + logdet) / 2
    return logp, np.where(converged[:, None], t, y)


def _warn_ees_failures(y, converged):
    failed = int(np.sum(~converged & np.isfinite(y).all(axis=1)))
    if failed:
        warnings.warn(
            f"The saddle point equation was not solved at {failed} point(s), which give NaN",
            RuntimeWarning,
            stacklevel=4,
        )


def _ees_log_integral(z, gamma, rtol=1e-6):
    r"""
    Logarithm of the integral of the unnormalized density, for a one-dimensional whitened
    sample ``z``, by :func:`_integrate_panels`, up to 9 standard deviations beyond the sample.

    With :math:`b` the largest observation, :math:`\hat K(t)\leq tb` for :math:`t>0` gives
    :math:`K(\hat t;y)-\hat ty\leq-(y-gb)^2/\{2(1-g)\}\leq-(y-b)^2/2` for :math:`y>b`, so
    the rest is negligible.
    """

    def f(y):
        logp = _ees_log_density(y[:, None], z, gamma, rtol=min(rtol, 1e-6))[0]
        return np.exp(logp)

    lo, hi = z.min(), z.max()
    # No panel straddles an edge of the sample, where the density can drop like a cliff
    edges = np.concatenate(
        [
            np.linspace(a, b, int(np.ceil((b - a) / 2)), endpoint=False)
            for a, b in [(lo - 9, lo), (lo, hi), (hi, hi + 9)]
        ]
        + [[hi + 9]]
    )
    return np.log(_integrate_panels(f, edges, rtol))


def _ees_draws(z, num, rng):
    r"""
    Draws for importance sampling of the density for the whitened sample ``z``, of shape
    ``(num, d)``, and the logarithm of their density: a mixture of :math:`N(0,2I)`, with
    probability 0.3, which bounds the weights in the tails, and a kernel estimate from the
    sample with Scott's bandwidth, which is closer to skewed data.
    """
    n, d = z.shape
    p, var, h = 0.3, 2.0, n ** (-1 / (d + 4))
    normal = rng.random(num) < p
    eps = rng.standard_normal((num, d))
    near = z[rng.integers(n, size=num)] + h * eps
    y = np.where(normal[:, None], np.sqrt(var) * eps, near)
    r2 = np.square(y).sum(axis=1)
    log_normal = -r2 / (2 * var) - d / 2 * np.log(2 * np.pi * var)
    chunk = max(1, 4_000_000 // n)
    log_kernel = np.empty(num)
    for i in range(0, num, chunk):
        part = slice(i, i + chunk)
        dist2 = r2[part, None] + np.square(z).sum(axis=1) - 2 * y[part] @ z.T
        log_kernel[part] = logsumexp(-dist2 / (2 * h**2), axis=1)
    log_kernel -= np.log(n) + d / 2 * np.log(2 * np.pi * h**2)
    return y, np.logaddexp(np.log(p) + log_normal, np.log(1 - p) + log_kernel)


def _ees_log_importance(logp, logq):
    """
    Logarithm of the importance sampling estimate of the integral of a density and its
    relative standard error, from the logarithms of the density and of the density of the
    draws, at the draws.
    """
    ratio = np.nan_to_num(np.exp(logp - logq), nan=0.0)
    return np.log(ratio.mean()), ratio.std() / np.sqrt(len(ratio)) / ratio.mean()


def _integrate_panels(f, edges, rtol, max_rounds=40):
    """
    Integral of a nonnegative vectorized function ``f`` over the panels between ``edges``, by
    Gauss-Legendre quadrature with 8 nodes. A panel is halved until its halves agree with the
    whole to ``rtol`` times the integral, divided by the initial number of panels. Warns if
    that fails.
    """
    nodes, weights = np.polynomial.legendre.leggauss(8)

    def rule(a, b):
        x = (a + b)[:, None] / 2 + (b - a)[:, None] / 2 * nodes
        return (f(x.ravel()).reshape(x.shape) @ weights) * (b - a) / 2

    a, b = edges[:-1], edges[1:]
    num = len(a)
    val = rule(a, b)
    done = 0.0
    for _ in range(max_rounds):
        mid = (a + b) / 2
        halves = rule(np.r_[a, mid], np.r_[mid, b]).reshape(2, -1)
        refined = halves.sum(axis=0)
        total = done + refined.sum()
        split = ~(np.abs(refined - val) <= rtol * total / num)
        done += refined[~split].sum()
        if not np.any(split):
            return done
        a, b = np.r_[a[split], mid[split]], np.r_[mid[split], b[split]]
        val = halves[:, split].ravel()
    warnings.warn(
        "The normalization of the density did not converge", RuntimeWarning, stacklevel=3
    )
    return done + val.sum()


def _ees_whiten(x):
    """
    Mean, Cholesky factor of the covariance matrix (divided by ``n``) and whitened sample of
    ``x``, of shape ``(n, d)``.
    """
    mu = x.mean(axis=0)
    c = x - mu
    sd = np.sqrt(np.mean(np.square(c), axis=0))
    if np.all(sd > 0):
        corr = np.atleast_2d((c / sd).T @ (c / sd) / len(x))
        if np.linalg.eigvalsh(corr)[0] > 1e-12:
            L = sd[:, None] * np.linalg.cholesky(corr)
            return mu, L, np.linalg.solve(L, c.T).T
    raise ValueError("The covariance matrix of the sample must be invertible")


class ExtendedEmpiricalSaddlePointApprox:
    r"""
    Extended empirical saddle point approximation: a density estimate from a sample
    :math:`x_1,\ldots,x_n\in\mathbb{R}^d`, following Fasiolo, Wood, Hartig and Bravington
    (2018).

    The empirical cgf :math:`\hat K(t)=\log\frac1n\sum_ie^{t^\top x_i}` (see
    :func:`~spapprox.univariate_empirical` and :func:`~spapprox.multivariate_empirical`) has a
    saddle point only for :math:`x` inside the convex hull of the sample, and is inaccurate
    near its edge. Here it is blended with the cgf of the normal distribution with the mean
    :math:`\hat\mu` and covariance matrix :math:`\hat\Sigma` of the sample, [1] (8),

    .. math::
        K(t;x) = g(x)\hat K(t) + \{1-g(x)\}\left(t^\top\hat\mu
        +\tfrac12t^\top\hat\Sigma t\right),

    with a weight that is 1 at the mean and tends to 0 far from it, [1] (11),

    .. math::
        g(x) = \left(\frac{1+u+u^2/2}{e^u}\right)^\gamma, \qquad
        u = (x-\hat\mu)^\top\hat\Sigma^{-1}(x-\hat\mu).

    The saddle point equation :math:`K'(t;x)=x`, with :math:`x` in the weight held fixed, then
    has a solution for every :math:`x\in\mathbb{R}^d`, and the density estimate is

    .. math::
        \hat f(x) = \frac{\exp\{K(t;x)-t^\top x\}}{(2\pi)^{d/2}\sqrt{\det K''(t;x)}},

    divided by its integral. As the cgf depends on the point :math:`x`, this is not a
    :class:`SaddlePointApprox` of a single cgf, and there is no argument ``t``.

    The tuning parameter :math:`\gamma` balances the two: a small :math:`\gamma` follows the
    sample (low bias, high variance), and :math:`\gamma=\infty` gives the normal
    distribution. By default it is chosen by cross-validation, see :meth:`select_gamma`.

    Parameters
    ----------
    x : array_like
        The sample, of shape ``(n,)`` or ``(n, d)``, with an invertible covariance matrix.
    gamma : float, optional
        The tuning parameter :math:`\gamma>0`, possibly ``np.inf``. Default is ``None``:
        selected by :meth:`select_gamma`, with the scores in the attribute ``gamma_scores``.
    rng : int or numpy.random.Generator, optional
        Seed or generator for the folds of the cross-validation and, in more than one
        dimension, the normalization. Default is ``None``: a fixed seed, so that the result is
        reproducible.
    num_draws : int, optional
        Number of draws of the importance sampling estimate of the integral of the density,
        for :math:`d\geq2`. Default is 4000. A warning follows if its relative
        standard error is above 5%.

    Notes
    -----
    It estimates the density of a single observation, not of the sample mean; for the
    bootstrap distribution of a mean see :func:`~spapprox.univariate_sample_mean`. It is most
    useful for skewed data and in several dimensions, where a kernel density estimate needs
    many more observations. It has few modes: for well separated clusters a kernel estimate or
    a mixture is better.

    **The tails are those of the normal distribution.** The estimate is defined beyond the data,
    but it does not learn from the sample how heavy the tail is, and it underestimates the
    probability of extremes of a heavy-tailed variable. Do not use it to extrapolate risk
    measures.

    The value of :math:`\gamma` is that of [1]. The R package ``esaddle`` of the authors
    divides its ``decay`` by :math:`d^2` first, and also downweights outliers, which is not
    done here. The covariance matrix is divided by :math:`n`, as for the empirical cgf.

    Examples
    --------
    >>> import numpy as np
    >>> import spapprox as spa
    >>> x = np.random.default_rng(0).exponential(size=500)
    >>> approx = spa.ExtendedEmpiricalSaddlePointApprox(x, gamma=0.01)
    >>> bool(np.isfinite(approx.logpdf(2 * x.max())))  # outside the data
    True

    See ``examples/example_extended_empirical.py``.

    References
    ----------
    [1] Fasiolo, Wood, Hartig, Bravington (2018) - An extended empirical saddlepoint
        approximation for intractable likelihoods

    [2] Davison, Hinkley (1988) - Saddlepoint approximations in resampling methods

    [3] Feuerverger (1989) - On the empirical saddlepoint approximation
    """

    # Half-width in standard deviations around the mean where the cdf is interpolated, as in
    # SaddlePointApprox._cdf_singular_width
    _cdf_singular_width = 1e-2

    def __init__(self, x, gamma=None, rng=None, num_draws=4000):
        sample = self._check_sample(x)
        rng = np.random.default_rng(0 if rng is None else rng)
        self.gamma_scores = None
        self._mu, self._L, self._z = _ees_whiten(sample)
        if gamma is None:
            self.gamma_scores = self.select_gamma(sample, rng=rng)
            gamma = self.gamma_scores.idxmin()
        self.gamma = self._check_gamma(gamma)
        self._logdet = np.sum(np.log(np.diag(self._L)))
        self._rng = rng
        self._num_draws = int(num_draws)

    @staticmethod
    def _check_sample(x):
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or len(x) < 2 or x.shape[1] < 1:
            raise ValueError("x must have shape (n,) or (n, d), with n >= 2")
        if not np.all(np.isfinite(x)):
            raise ValueError("x must be finite")
        return x

    @staticmethod
    def _check_gamma(gamma):
        gamma = float(gamma)
        if not gamma > 0:
            raise ValueError("gamma must be positive")
        return gamma

    @classmethod
    def select_gamma(cls, x, gammas=None, folds=5, rng=None, num_draws=1000):
        r"""
        Cross-validation scores of the tuning parameter :math:`\gamma`, Algorithm 2 of
        Fasiolo et al. (2018): the mean negative log-likelihood of the observations, each under the normalized
        density estimated without its own fold. The best :math:`\gamma` has the lowest score,
        ``scores.idxmin()``.

        If that is the smallest value tried, try smaller ones. The cost is that of
        ``len(gammas) * folds`` fits: a few seconds for 1000 observations in up to
        three dimensions, and it grows in proportion to their number.

        Parameters
        ----------
        x : array_like
            The sample, as for the class.
        gammas : array_like, optional
            The values to try. Default is 11 values from 1e-4 to 10, evenly spaced on a log
            scale, and infinity (the normal distribution).
        folds : int, optional
            Number of folds. Default is 5.
        rng : int or numpy.random.Generator, optional
            As for the class.
        num_draws : int, optional
            Number of draws per fold for the integral of the density, for :math:`d\geq2`.
            Default is 1000. The integral is noisy from about 10 dimensions, and so are the
            scores; more draws help.

        Returns
        -------
        pandas.Series
            The scores, indexed by :math:`\gamma`.
        """
        x = cls._check_sample(x)
        n, d = x.shape
        gammas = np.r_[np.geomspace(1e-4, 10, 11), np.inf] if gammas is None else gammas
        gammas = [cls._check_gamma(gamma) for gamma in np.atleast_1d(gammas)]
        if not 2 <= folds <= n:
            raise ValueError("folds must be between 2 and the number of observations")
        rng = np.random.default_rng(0 if rng is None else rng)
        fold = rng.permutation(n) % folds
        scores = np.zeros(len(gammas))
        for k in range(folds):
            mu, L, z = _ees_whiten(x[fold != k])
            y = np.linalg.solve(L, (x[fold == k] - mu).T).T
            logdet = np.sum(np.log(np.diag(L)))
            points = y
            if d > 1:
                # The same draws for all gammas, so that their noise partly cancels
                draws, logq = _ees_draws(z, num_draws, rng)
                points = np.r_[y, draws]
            t = points
            # From the normal downwards, so that each gamma starts from the previous solution
            for j in np.argsort(gammas)[::-1]:
                logp, t = _ees_log_density(points, z, gammas[j], start=t, rtol=1e-6)
                if np.isinf(gammas[j]):
                    log_total = 0.0
                elif d == 1:
                    log_total = _ees_log_integral(z, gammas[j], rtol=1e-3)
                else:
                    log_total = _ees_log_importance(logp[len(y) :], logq)[0]
                scores[j] -= np.sum(logp[: len(y)] - logdet - log_total) / n
        return pd.Series(scores, index=pd.Index(gammas, name="gamma"), name="score")

    @property
    def dim(self):
        """
        Dimension of the observations.
        """
        return self._z.shape[1]

    def _whitened(self, x):
        """
        The points ``x`` in whitened coordinates, of shape ``(p, d)``, and the shape of the
        result.
        """
        x = np.asarray(x, dtype=float)
        if self.dim == 1:
            shape = x.shape
            x = x.reshape(-1, 1)
        else:
            if x.ndim not in (1, 2) or x.shape[-1] != self.dim:
                raise ValueError(f"x must have shape ({self.dim},) or (n, {self.dim})")
            shape = x.shape[:-1]
            x = x.reshape(-1, self.dim)
        return np.linalg.solve(self._L, (x - self._mu).T).T, shape

    def _saddle(self, y):
        return _ees_saddle(y, self._z, self.gamma)

    @property
    def _log_normalization(self):
        """
        Logarithm of the integral of the unnormalized density.
        """
        if not hasattr(self, "_log_normalization_cache"):
            if np.isinf(self.gamma):
                val = 0.0  # exact for the normal
            elif self.dim == 1:
                val = _ees_log_integral(self._z, self.gamma)
            else:
                draws, logq = _ees_draws(self._z, self._num_draws, self._rng)
                logp = _ees_log_density(draws, self._z, self.gamma, rtol=1e-6)[0]
                val, se = _ees_log_importance(logp, logq)
                if not se < 0.05:
                    warnings.warn(
                        f"The normalization of the density has a relative standard error of "
                        f"{se:.0%}; increase num_draws, or use normalize_pdf=False",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            self._log_normalization_cache = val
        return self._log_normalization_cache

    @type_wrapper(xloc=1)
    def weight(self, x):
        r"""
        The weight :math:`g(x)` of the empirical cgf, between 0 (normal) and 1 (empirical).

        Parameters
        ----------
        x : array_like
            The points, of shape ``(d,)`` or ``(n, d)``; of any shape if :math:`d=1`.

        Returns
        -------
        float or array_like
            The weight per point.
        """
        y, shape = self._whitened(x)
        return np.exp(_ees_log_weight(y, self.gamma)).reshape(shape)

    @type_wrapper(xloc=1)
    def logpdf(self, x, normalize_pdf=True, fillna=np.nan):
        r"""
        Logarithm of the density estimate, see :meth:`pdf`. It stays finite far outside the
        sample, where the density underflows.

        Parameters
        ----------
        x : array_like
            The points, of shape ``(d,)`` or ``(n, d)``; of any shape if :math:`d=1`.
        normalize_pdf : bool, optional
            Whether to divide the density by its integral. Default is ``True``.
        fillna : float, optional
            The value to replace NaNs with.

        Returns
        -------
        float or array_like
            The log density per point.
        """
        y, shape = self._whitened(x)
        logp = _ees_log_density(y, self._z, self.gamma)[0] - self._logdet
        if normalize_pdf:
            logp -= self._log_normalization
        return np.where(np.isnan(logp), fillna, logp).reshape(shape)

    @type_wrapper(xloc=1)
    def pdf(self, x, normalize_pdf=True, fillna=np.nan):
        r"""
        The density estimate :math:`\hat f(x)`, defined for every :math:`x\in\mathbb{R}^d`.

        The integral is computed once, at the first call: in one dimension by adaptive
        quadrature, and in more dimensions by importance sampling, with a relative error of
        about 1% in two dimensions, and more in higher ones. That error is the same factor for all points.

        Parameters
        ----------
        x : array_like
            The points, of shape ``(d,)`` or ``(n, d)``; of any shape if :math:`d=1`.
        normalize_pdf : bool, optional
            Whether to divide the density by its integral. Default is ``True``.
        fillna : float, optional
            The value to replace NaNs with.

        Returns
        -------
        float or array_like
            The density per point.
        """
        p = np.exp(np.asarray(self.logpdf(x, normalize_pdf=normalize_pdf)))
        return np.where(np.isnan(p), fillna, p)

    def _check_univariate(self, tail):
        if self.dim != 1:
            raise NotImplementedError("Only implemented for a one-dimensional sample")
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be 'lower' or 'upper'")

    def _cdf_whitened(self, y, tail):
        """
        The Lugannani-Rice cdf at the whitened points ``y``, of shape ``(p,)``; the
        Barndorff-Nielsen one where that is outside [0, 1].
        """
        F = self._cdf_formula(y, tail, _lugannani_rice)
        bad = (F < 0) | (F > 1)
        if np.any(bad):
            F[bad] = self._cdf_formula(y[bad], tail, _barndorff_nielsen)
        return np.clip(F, 0, 1)

    def _cdf_formula(self, y, tail, approximation):
        """
        The cdf at the whitened points ``y`` by ``approximation``, either ``_lugannani_rice`` or
        ``_barndorff_nielsen``, interpolated near the mean.
        """

        def formula(y):
            t, K, H, converged = self._saddle(y[:, None])
            _warn_ees_failures(y[:, None], converged)
            return np.where(
                converged, approximation(y, t[:, 0], K, H[:, 0, 0], tail=tail), np.nan
            )

        # Near the mean g(x) = 1 + O((x - mu)^6), so the limit is that of the empirical cgf
        skew = np.mean(self._z**3) if np.isfinite(self.gamma) else 0.0
        h = self._cdf_singular_width / max(1.0, abs(skew))
        near = np.abs(y) < h
        F = np.empty_like(y)
        F[~near] = formula(y[~near])
        if np.any(near):
            limit = skew / 6 * (1 if tail == "lower" else -1)
            if approximation is _barndorff_nielsen:
                limit = sps.norm.cdf(limit)
            else:
                limit = 1 / 2 + limit / np.sqrt(2 * np.pi)
            fm, fp = formula(np.array([-h, h]))
            v = y[near] / h
            F[near] = limit + (fp - fm) / 2 * v + (fp - 2 * limit + fm) / 2 * np.square(v)
        return F

    @type_wrapper(xloc=1)
    def cdf(self, x, fillna=np.nan, tail="lower"):
        r"""
        The cdf estimate, for a one-dimensional sample: the Lugannani-Rice formula

        .. math::
            F(x) \approx \Phi(w)+\phi(w)\left(\frac1w-\frac1u\right),\quad
            w = \mathrm{sgn}(t)\sqrt{2\{tx-K(t;x)\}},\quad u = t\sqrt{K''(t;x)},

        at the saddle point :math:`t` of :math:`x`, with its limit at the mean. For a very skewed
        sample, e.g., one with a far outlier, it can leave :math:`[0,1]`; there the
        Barndorff-Nielsen formula :math:`\Phi(w+\log(u/w)/w)` is used, and the cdf can jump down.

        This is not part of Fasiolo et al. (2018), which only treats the density. As the cgf changes with
        :math:`x`, it is not exactly the integral of :meth:`pdf`, from which it differed by
        a few hundredths at most in our tests. For a tiny :math:`\gamma`, about 0.001 or less,
        it can decrease slightly near the edge of the sample (by at most 0.006 in our tests).

        Parameters
        ----------
        x : array_like
            The points.
        fillna : float, optional
            The value to replace NaNs with.
        tail : str, optional
            ``"lower"`` (default) for :math:`P(X\leq x)`, ``"upper"`` for :math:`P(X>x)`,
            without the cancellation of one minus the cdf.

        Returns
        -------
        float or array_like
            The probability per point.
        """
        self._check_univariate(tail)
        y, shape = self._whitened(x)
        F = self._cdf_whitened(y[:, 0], tail)
        return np.where(np.isnan(F), fillna, F).reshape(shape)

    @type_wrapper(xloc=1)
    def ppf(self, q, fillna=np.nan, tail="lower"):
        r"""
        Quantiles: the inverse of :meth:`cdf`, for a one-dimensional sample.

        Solved per value by Brent's method, in log scale so that small probabilities keep their relative accuracy. Where the cdf
        decreases slightly, one of the solutions is returned.

        Parameters
        ----------
        q : array_like
            The probabilities. For 0 and 1 the result is infinite, outside :math:`[0,1]` it is
            ``fillna``.
        fillna : float, optional
            The value to replace NaNs with.
        tail : str, optional
            ``"lower"`` (default) for :math:`P(X\leq x)=q`, ``"upper"`` for
            :math:`P(X>x)=q`.

        Returns
        -------
        float or array_like
            The quantiles.
        """
        self._check_univariate(tail)
        q = np.asarray(q, dtype=float)
        y = np.array([self._ppf_whitened(p, tail) for p in q.ravel()]).reshape(q.shape)
        x = self._mu[0] + self._L[0, 0] * y
        return np.where(np.isnan(x), fillna, x)

    def _ppf_whitened(self, q, tail):
        if not 0 <= q <= 1:
            return np.nan
        if q > 0.5:  # solve for the smaller of the two tail probabilities
            q, tail = 1 - q, "upper" if tail == "lower" else "lower"
        sign = 1 if tail == "lower" else -1
        if q == 0:
            return -sign * np.inf

        def F(y):
            with np.errstate(divide="ignore", invalid="ignore"):
                return sign * np.log(self._cdf_whitened(np.array([y]), tail)[0])

        # From the mean, as the cdf can underflow to zero outside the sample
        return _solve_increasing(F, sign * np.log(q), 0.0, 0.25, xtol=1e-12)
