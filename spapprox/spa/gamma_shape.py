"""Tests and confidence intervals for the shape of a gamma distribution with unknown scale."""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2

from ..cgfs import _gamma_log_ratio_inv, gamma_log_ratio
from .base import _check_order
from .univariate import UnivariateSaddlePointApprox

_ALTERNATIVES = ("two-sided", "less", "greater")


class GammaShapeInference:
    r"""
    Tests and confidence intervals for the shape :math:`a` of a gamma distribution with unknown
    scale, from a sample :math:`x_1,\ldots,x_n`.

    They use the logarithm of the ratio of the arithmetic to the geometric mean,

    .. math::
        R = \log\bar X-\frac1n\sum_{i=1}^n\log X_i,

    whose distribution does not depend on the scale and has a closed-form cgf, see
    :func:`~spapprox.gamma_log_ratio`. No large-sample approximation is involved: the only
    error is that of the saddle point approximation of the tail probabilities of :math:`R`.

    :math:`R` decreases stochastically in :math:`a`, so a small :math:`R` points to a large
    shape. The one-sided tests are the uniformly most powerful unbiased ones, as :math:`R` is
    independent of :math:`\bar X`. The two-sided p-value doubles the smaller tail, and the
    confidence limits invert the tests: the shape :math:`a_0` lies in :meth:`interval` if and
    only if :meth:`pvalue` is at least one minus the confidence.

    Parameters
    ----------
    x : array_like
        The sample, one-dimensional, positive, with at least two distinct values.
    order : int, optional
        Order of the saddle point approximation of the tail probabilities, 1 or 2 (default),
        see :meth:`UnivariateSaddlePointApprox.cdf`.

    Attributes
    ----------
    n : int
        The sample size.
    statistic : float
        The observed value :math:`r` of :math:`R`.
    mle : float
        The maximum likelihood estimate of the shape, the root of :math:`\log a-\psi(a)=r`. It
        is biased upwards in small samples.

    Notes
    -----
    Largest relative error found for the tail probabilities with ``order=2``, for shapes from
    0.01 to 100 and probabilities from 0.001 to 0.5: 6% for ``n = 2``, 1.4% for ``n = 3``, 0.7%
    for ``n = 4`` and 5, and 0.05% for ``n = 10``.

    The results assume that the data are gamma distributed. Values rounded to zero cannot be
    used, and small values rounded coarsely distort :math:`R`, as it depends on logarithms.

    Examples
    --------
    >>> import spapprox as spa
    >>> x = [0.8, 1.9, 0.4, 3.1, 1.2, 0.9, 2.2, 1.5]
    >>> shape = spa.GammaShapeInference(x)
    >>> print("%.3f %.3f" % (shape.mle, shape.median_unbiased()))
    3.144 2.544
    >>> print("%.3f %.3f" % shape.interval(0.95))
    0.787 6.158
    >>> print("%.4f" % shape.pvalue(1))  # are the data exponential?
    0.1100

    See ``examples/example_gamma_shape.py``.

    References
    ----------
    [1] Johnson, Kotz, Balakrishnan (1994) - Continuous Univariate Distributions, Volume 1,
    Chapter 17
    [2] Butler (2007) - Saddlepoint Approximations with Applications
    """

    def __init__(self, x, order=2):
        _check_order(order)
        x = np.asarray(x, dtype=float)
        if x.ndim != 1:
            raise ValueError("x should be one-dimensional")
        if not np.all((x > 0) & np.isfinite(x)):
            raise ValueError("x should be positive and finite")
        if len(x) < 2 or np.all(x == x[0]):
            raise ValueError("x should have at least two distinct values")
        self.order = order
        self.n = len(x)
        # Deviations d from the mean add up to zero, so R is the mean of d - log(1 + d), which
        # keeps its digits when the data are close together
        scaled = x / x.max()  # the sum of x can overflow
        mean = scaled.mean()
        d = (scaled - mean) / mean
        # An x / x.max() that underflows to zero has d = -1: take its logarithm separately
        log1p_d = np.where(d > -0.5, np.log1p(np.maximum(d, -0.5)), 0)
        far = d <= -0.5
        log1p_d[far] = np.log(x[far]) - np.log(x.max()) - np.log(mean)
        self.statistic = float(np.mean(d - log1p_d))
        # log(a) - psi(a) is the limit of psi(n a) - log(n) - psi(a) for large n
        self.mle = float(_gamma_log_ratio_inv(self.statistic, 1e18))

    def _tail(self, a, tail):
        """P(R <= r) or P(R > r), with r the observed statistic, for shape ``a``."""
        approx = UnivariateSaddlePointApprox(gamma_log_ratio(a, self.n))
        return float(approx.cdf(self.statistic, tail=tail, order=self.order))

    def pvalue(self, a0, alternative="two-sided"):
        r"""
        P-value of the test of the hypothesis that the shape equals ``a0``.

        Parameters
        ----------
        a0 : float
            The shape under the null hypothesis, positive. ``a0=1`` tests whether the data are
            exponential, against other gamma distributions.
        alternative : {"two-sided", "less", "greater"}, optional
            The alternative hypothesis: the shape differs from ``a0`` (default), is less than
            ``a0`` or is greater than ``a0``.

        Returns
        -------
        float
        """
        _check_alternative(alternative)
        if alternative == "greater":
            return self._tail(a0, "lower")
        if alternative == "less":
            return self._tail(a0, "upper")
        return min(1.0, 2 * min(self._tail(a0, "lower"), self._tail(a0, "upper")))

    def interval(self, confidence=0.95, alternative="two-sided"):
        r"""
        Confidence interval for the shape, the values of ``a0`` that :meth:`pvalue` does not
        reject at level ``1 - confidence``.

        Parameters
        ----------
        confidence : float, optional
            The confidence level. Default 0.95.
        alternative : {"two-sided", "less", "greater"}, optional
            ``"two-sided"`` (default) gives the equal-tailed interval, ``"less"`` an upper
            confidence limit, i.e., an interval from zero, and ``"greater"`` a lower
            confidence limit, i.e., an interval to infinity.

        Returns
        -------
        tuple of float
            The lower and the upper limit.
        """
        _check_alternative(alternative)
        if not 0 < confidence < 1:
            raise ValueError("confidence must lie in (0, 1)")
        alpha = 1 - confidence
        if alternative == "two-sided":
            alpha /= 2
        lower = 0.0 if alternative == "less" else self._solve(alpha, "lower")
        upper = np.inf if alternative == "greater" else self._solve(alpha, "upper")
        return lower, upper

    def median_unbiased(self):
        r"""
        The median unbiased estimate of the shape: the value for which the observed statistic is
        the median of its distribution. It exceeds the true shape with probability one half.

        Returns
        -------
        float
        """
        return self._solve(0.5, "lower")

    def _solve(self, prob, tail):
        """The shape for which the ``tail`` probability at the observed statistic is ``prob``."""

        def f(log_a):
            # The probability underflows to zero far from the root
            return np.log(max(self._tail(np.exp(log_a), tail), 1e-300)) - np.log(prob)

        # 2 n a R is chi-square with n - 1 degrees of freedom for large a, 2 (n - 1) for small a
        quantile = chi2.ppf if tail == "lower" else chi2.isf
        ends = quantile(prob, [self.n - 1, 2 * (self.n - 1)]) / (2 * self.n * self.statistic)
        lo, hi = np.log(ends) + [-0.1, 0.1]
        sign = 1 if tail == "lower" else -1  # P(R <= r) increases in a, P(R > r) decreases
        for _ in range(50):
            if sign * f(lo) < 0:
                break
            lo -= 1
        for _ in range(50):
            if sign * f(hi) > 0:
                break
            hi += 1
        return float(np.exp(brentq(f, lo, hi, xtol=1e-12, rtol=1e-12)))


def _check_alternative(alternative):
    if alternative not in _ALTERNATIVES:
        raise ValueError(f"alternative must be one of {_ALTERNATIVES}")
