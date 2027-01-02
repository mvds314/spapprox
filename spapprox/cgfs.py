r"""
Cumulant generating functions of common distributions.

Every function in this module is a factory returning a configured
:class:`~spapprox.UnivariateCumulantGeneratingFunction` or
:class:`~spapprox.MultivariateCumulantGeneratingFunction`. Each supplies as many analytic
derivatives as are cheaply available, an analytic inverse ``dK_inv`` of the first derivative
where it exists, and a :class:`~spapprox.Domain` when the cgf is not finite everywhere.

Where a factory takes ``loc`` and ``scale``, the cgf and its domain are stated for the
standardized variable :math:`Z`, and the object represents :math:`X=\text{scale}\cdot Z+\text{loc}`
with :math:`K_X(t)=K_Z(\text{scale}\cdot t)+\text{loc}\cdot t`; the base class applies the
transformation. The parametrizations follow ``scipy.stats`` where possible.

:func:`quadratic_form` gives the distribution of a quadratic form in normal variables, by way
of its canonical form :func:`weighted_chi2`, a weighted sum of :func:`noncentral_chi2`
variables, see ``examples/example_quadratic_form.py``. :func:`multivariate_quadratic_form` gives
the joint distribution of several quadratic forms in the same normal vector, e.g., for a ratio
of two, see ``examples/example_ratio_quadratic_forms.py``.

Two factories are transformations rather than distributions: :func:`univariate_empirical`,
the cgf of drawing uniformly from a sample, and :func:`univariate_sample_mean`, the cgf of the
mean of i.i.d. copies. Composed, they give the bootstrap distribution of a sample mean, see
``examples/example_nonparametric_bootstrap.py``. Their multivariate analogues
:func:`multivariate_empirical` and :func:`multivariate_sample_mean` give the bootstrap
distribution of a vector mean, also conditionally, see
``examples/example_bootstrap_conditional.py``.

Examples
--------
>>> import spapprox as spa
>>> cgf = spa.gamma(a=2, scale=3)
>>> float(cgf.dK0), float(cgf.d2K0)
(6.0, 18.0)

References
----------
[1] Butler (2007) - Saddlepoint Approximations with Applications
[2] Johnson, Kotz, Balakrishnan (1994) - Continuous Univariate Distributions
"""

import itertools
import warnings
from math import factorial
from numbers import Real

import numpy as np
from scipy.optimize import brentq
from scipy.special import (
    bernoulli as bernoulli_numbers,
    betaln,
    digamma,
    expit,
    gammaln,
    log_expit,
    log_ndtr,
    logit,
    logsumexp,
    poch,
    polygamma,
    softmax,
)

from .cgf_base import (
    MultivariateCumulantGeneratingFunction,
    UnivariateCumulantGeneratingFunction,
    _compound,
    _equilibrium,
    _mixture,
    _size_biased,
)
from .domain import Domain
from .util import type_wrapper


def norm(loc=0, scale=1):
    r"""
    Normal distribution with mean ``loc`` and standard deviation ``scale``, as
    ``scipy.stats.norm(loc, scale)``.

    The cgf of the standard normal is exact and in closed form,

    .. math::
        K(t) = \frac{t^2}{2}, \qquad t\in\mathbb{R},

    and the saddle point approximation of the density is exact.

    Parameters
    ----------
    loc : float, optional
        Mean. Default is 0.
    scale : float, optional
        Standard deviation. Default is 1.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, with analytic derivatives and ``dK_inv``.

    Examples
    --------
    >>> import spapprox as spa
    >>> spa.norm(loc=1, scale=2).K(0.5)
    1.0

    See ``examples/basic_example.py``.

    References
    ----------
    [1] Butler (2007) - Saddlepoint Approximations with Applications, Section 1.1
    """
    return UnivariateCumulantGeneratingFunction(
        K=lambda t: t**2 / 2,
        dK=lambda t: t,
        dK_inv=lambda x: x,
        d2K=lambda t: np.ones(np.asanyarray(t).shape),
        d3K=lambda t: np.zeros(np.asanyarray(t).shape),
        d4K=lambda t: np.zeros(np.asanyarray(t).shape),
        loc=loc,
        scale=scale,
    )


def multivariate_norm(loc=0, scale=None, dim=None, cov=None):
    r"""
    Multivariate normal distribution with mean vector `loc` and scale `scale`, i.e., the
    distribution of :math:`X=\text{scale}\cdot Z+\text{loc}` for a standard normal vector
    :math:`Z`, with covariance matrix :math:`\text{scale}\cdot\text{scale}^T`.
    Scale can also be a vector of standard deviations, or the covariance matrix can be
    given through `cov`.

    The cgf is exact and in closed form, :math:`K(t)=<t,t>/2` for :math:`Z`, finite
    everywhere, as ``scipy.stats.multivariate_normal(loc, cov)``.

    Parameters
    ----------
    loc: array_like, or float
       location vector
    scale: matrix, array_like, or float
       scale matrix. When a vector is provided, it is interpreted as a vector of standard
       deviations.
    dim: int
       dimension of the multivariate normal distribution. When not specified, it is either
       inferred or defaults to 2 if, loc and scale can be scalars.
    cov: matrix, array_like, or float
       can be used instead of scale to provide the covariance matrix. The scale equals
       the Cholesky decomposition of the covariance matrix, or its symmetric square root if
       the matrix is singular. A vector is interpreted as a vector of variances, and a float
       as the variance of every component.

    Returns
    -------
    MultivariateCumulantGeneratingFunction
        The cgf, with analytic derivatives and ``dK_inv``.

    Examples
    --------
    >>> import numpy as np
    >>> import spapprox as spa
    >>> cgf = spa.multivariate_norm(loc=[0, 1], cov=[[1, 0.5], [0.5, 2]])
    >>> cgf.cov.tolist()
    [[1.0, 0.5], [0.5, 2.0]]

    References
    ----------
    [1] Butler (2007) - Saddlepoint Approximations with Applications
    """
    # Initialize scale
    if cov is None and scale is None:
        scale = 1
    elif cov is not None:
        assert scale is None, "Cannot specify both scale and cov"
        scale = _covariance_root(cov)
    if scale is None:
        raise ValueError("either scale or cov should be specified")
    scale = np.asanyarray(scale)
    # Initialize loc
    if loc is None:
        raise ValueError("loc should be specified")
    loc = np.asanyarray(loc)
    # Infer dimension
    if dim is None:
        if loc is not None and loc.ndim > 0:
            dim = loc.shape[0]
        elif scale is not None and scale.ndim > 0:
            dim = scale.shape[0]
        else:
            dim = 2
    # Validate input
    assert loc is None or loc.ndim == 0 or (loc.ndim == 1 and loc.shape[0] == dim), (
        "loc has wrong shape"
    )
    assert (
        scale is None
        or scale.ndim == 0
        or (scale.ndim == 1 and scale.shape[0] == dim)
        or (scale.ndim == 2 and scale.shape[1] == dim)
    ), "scale has wrong shape"
    # Return
    return MultivariateCumulantGeneratingFunction(
        K=lambda t: np.sum(t * t, axis=-1) / 2,
        dim=dim,
        dK=lambda t: t,
        dK_inv=lambda x: x,
        d2K=lambda t: (
            np.tile(np.eye(dim), (np.asanyarray(t).shape[0], 1, 1))
            if np.asanyarray(t).ndim == 2
            else np.eye(dim)
        ),
        d3K=np.vectorize(
            lambda t, dim=dim: np.zeros((dim, dim, dim)), signature=f"({dim})->({dim},{dim},{dim})"
        ),
        d4K=np.vectorize(
            lambda t, dim=dim: np.zeros((dim,) * 4),
            signature=f"({dim})->({dim},{dim},{dim},{dim})",
        ),
        loc=loc if loc is None or loc.ndim > 0 else loc.tolist(),
        scale=scale if scale is None or scale.ndim > 0 else scale.tolist(),
    )


def _covariance_root(cov):
    r"""
    A scale :math:`A` with :math:`AA^T` the covariance matrix ``cov``. For a float or a vector,
    the variances, it is the standard deviation(s).
    """
    cov = np.asarray(cov, dtype=float)
    if cov.ndim < 2:
        if not np.all(cov >= 0):
            raise ValueError("Variances cannot be negative")
        return np.sqrt(cov)
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        lam, V = np.linalg.eigh(cov)
        # Singular up to rounding is fine, a negative eigenvalue is not
        if not lam[0] >= -1e-12 * lam[-1]:
            raise
        return (V * np.sqrt(np.maximum(lam, 0))) @ V.T


def exponential(loc=0, scale=1):
    r"""
    Exponential distribution with location ``loc`` and scale (mean) ``scale``, as
    ``scipy.stats.expon(loc, scale)``.

    The cgf of the standard exponential is exact and in closed form,

    .. math::
        K(t) = -\log(1-t), \qquad t<1,

    so :math:`t<1/\text{scale}` for the scaled variable.

    Parameters
    ----------
    loc : float, optional
        Location. Default is 0.
    scale : float, optional
        Scale, the mean of the unshifted variable. Default is 1.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, with analytic derivatives and ``dK_inv``.

    Examples
    --------
    >>> import spapprox as spa
    >>> float(spa.exponential(scale=2).dK0)
    2.0

    See ``examples/basic_example.py``.

    References
    ----------
    [1] Butler (2007) - Saddlepoint Approximations with Applications, Section 1.1
    """
    return UnivariateCumulantGeneratingFunction(
        K=lambda t: np.log(1 / (1 - t)),
        dK=lambda t: 1 / (1 - t),
        dK_inv=lambda x: 1 - 1 / x,
        d2K=lambda t: 1 / (1 - t) ** 2,
        d3K=lambda t: 2 / (1 - t) ** 3,
        d4K=lambda t: 6 / (1 - t) ** 4,
        domain=Domain(l=1),
        loc=loc,
        scale=scale,
    )


def gamma(a=1, scale=1):
    r"""
    Gamma distribution with shape ``a`` and scale ``scale``, as
    ``scipy.stats.gamma(a, scale=scale)``.

    The cgf of the gamma distribution with unit scale is exact and in closed form,

    .. math::
        K(t) = -a\log(1-t), \qquad t<1,

    so :math:`t<1/\text{scale}` for the scaled variable. Unlike most other factories there
    is no ``loc`` parameter; add a constant instead, e.g., ``gamma(a) + 1``. The saddle
    point density is exact up to normalization (Stirling's approximation of
    :math:`\Gamma(a)`).

    Parameters
    ----------
    a : float, optional
        Shape parameter, positive. Default is 1, the exponential distribution.
    scale : float, optional
        Scale parameter. Default is 1.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, with analytic derivatives and ``dK_inv``.

    Examples
    --------
    >>> import spapprox as spa
    >>> cgf = spa.gamma(a=2, scale=3)
    >>> float(cgf.dK0), float(cgf.d2K0)
    (6.0, 18.0)

    See ``examples/example_parametric_bootstrap.py``.

    References
    ----------
    [1] Butler (2007) - Saddlepoint Approximations with Applications, Section 1.1
    """
    return UnivariateCumulantGeneratingFunction(
        K=lambda t, a=a: -a * np.log(1 - t),
        dK=lambda t, a=a: a / (1 - t),
        dK_inv=lambda x, a=a: 1 - a / x,
        d2K=lambda t, a=a: a / (1 - t) ** 2,
        d3K=lambda t, a=a: 2 * a / (1 - t) ** 3,
        d4K=lambda t, a=a: 6 * a / (1 - t) ** 4,
        domain=Domain(l=1),
        scale=scale,
    )


def truncated_gamma(a=1, lower=0, upper=np.inf, scale=1):
    r"""
    Gamma distribution with shape ``a`` and scale ``scale``, conditional on the interval from
    ``lower`` to ``upper``.

    With unit scale the density is proportional to :math:`x^{a-1}e^{-x}` on :math:`(l,u)`, and

    .. math::
        K(t) = \log\frac{\int_l^u x^{a-1}e^{-(1-t)x}dx}{\int_l^u x^{a-1}e^{-x}dx},

    for every :math:`t` if :math:`u` is finite, and for :math:`t<1` otherwise. The integrals are
    incomplete gamma functions, or :math:`{}_1F_1` for :math:`l=0`, but these overflow or cancel
    for large :math:`|t|`. The cgf and its derivatives, the cumulants of the tilted density, are
    therefore computed by a fixed double exponential quadrature.

    The cdf of the truncated variable itself is known, ``(F(x) - F(lower)) / (F(upper) -
    F(lower))`` with ``F`` that of ``scipy.stats.gamma``. The cgf is of use for sums and means of
    such variables, e.g., of insurance claims between a deductible and a limit.

    Parameters
    ----------
    a : float, optional
        Shape parameter, positive. Default is 1, the truncated exponential distribution.
    lower, upper : float, optional
        Ends of the interval, for the variable with the given ``scale``, with
        ``0 <= lower < upper``. Default is no truncation, which gives :func:`gamma`.
    scale : float, optional
        Scale parameter of the gamma variable before truncation, positive. Default is 1.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, with derivatives up to the fourth and a numerical ``dK_inv``.

    Examples
    --------
    >>> import spapprox as spa
    >>> cgf = spa.truncated_gamma(a=2, upper=3)
    >>> round(float(cgf.dK0), 6)
    1.440491

    References
    ----------
    [1] Butler, Wood (2004) - Saddlepoint approximation for moment generating functions of
    truncated random variables. Annals of Statistics 32(6)
    """
    if not (a > 0 and np.isfinite(a)):
        raise ValueError("a should be positive and finite")
    if not (scale > 0 and np.isfinite(scale)):
        raise ValueError("scale should be positive and finite")
    if not 0 <= lower < upper:
        raise ValueError("lower and upper should satisfy 0 <= lower < upper")
    if lower == 0 and np.isinf(upper):
        return gamma(a, scale=scale)
    lo, up = lower / scale, upper / scale
    logmass = _truncated_gamma_tilted(np.zeros(1), a, lo, up)[0][0]

    def cumulant(k):
        def f(t):
            t = np.asarray(t, dtype=float)
            y = _truncated_gamma_tilted(t.reshape(-1), a, lo, up)[k].reshape(t.shape)
            return y - logmass if k == 0 else y

        return f

    return UnivariateCumulantGeneratingFunction(
        K=cumulant(0),
        dK=cumulant(1),
        d2K=cumulant(2),
        d3K=cumulant(3),
        d4K=cumulant(4),
        domain=Domain(l=1) if np.isinf(up) else None,
        scale=scale,
    )


def _truncated_gamma_tilted(t, a, lower, upper):
    r"""
    Log mass (without the normalizing constant), mean, variance, third central moment and fourth
    cumulant of the density proportional to :math:`y^{a-1}e^{-\theta y}`, :math:`\theta=1-t`,
    between ``lower`` and ``upper``, for a 1-d array ``t``.

    As a density of :math:`z=\log y` it is :math:`e^{az-\theta e^z}`, which has one mode for every
    :math:`a>0` and :math:`\theta`: at :math:`\log(a/\theta)`, or at the end of the interval nearest
    to it. On each side of the mode :math:`y_0`, the distance :math:`\delta=|z-\log y_0|` runs over
    a double exponential rule as in :func:`_gn_half_line`, scaled by the distance :math:`d` where
    the log density has dropped by one. The drop is :math:`c(e^s-1)-as` with
    :math:`c=\theta y_0` and :math:`s=\pm\delta`.
    """
    theta = 1 - t
    with np.errstate(all="ignore"):
        y0 = np.where(theta > 0, np.clip(a / theta, lower, upper), upper)
        c = np.where((y0 > lower) & (y0 < upper), a, theta * y0)
        # Lengths of the two sides in z, accurate for a short interval as well
        right = np.log1p((upper - y0) / y0) if np.isfinite(upper) else np.full(t.shape, np.inf)
        left = np.log1p((y0 - lower) / lower) if lower > 0 else np.full(t.shape, np.inf)
        # Beyond the mode the density falls off around z = log(1 / a), but over a distance of one;
        # the log scale needs a finer step to follow it when a is small
        h = 1 / (24 * np.ceil(max(1, -np.log(a) / 2)))
        tj = np.arange(-4, 4 + h / 2, h)
        q = np.pi / 2 * np.sinh(tj)
        dq = np.pi / 2 * np.cosh(tj) * h
        offsets, logs, weights = [], [], []
        for sign, length in ((1, right), (-1, left)):

            def drop(delta):
                return c[:, None] * np.expm1(sign * delta) - a * sign * delta

            # Bisection in log(delta) for drop(delta) = 1, which increases in delta
            lo = np.log(0.3 / (1 + a + np.abs(c)))
            hi = np.full(t.shape, np.log(2 + 2 / a))
            for _ in range(16):
                mid = (lo + hi) / 2
                big = drop(np.exp(mid)[:, None])[:, 0] > 1
                hi, lo = np.where(big, mid, hi), np.where(big, lo, mid)
            d = np.minimum(np.exp(hi), length)
            if np.all(np.isinf(length)):
                delta = d[:, None] * np.exp(q)
                w = delta * dq
            else:
                shifted = q - np.log(length / d)[:, None]
                delta = length[:, None] * expit(shifted)
                w = delta * expit(-shifted) * dq
            empty = (length == 0)[:, None]  # the mode is at this end of the interval
            offsets.append(np.where(empty, 0.0, sign * delta))
            logs.append(np.where(empty, 0.0, -drop(delta)))
            weights.append(np.where(empty, 0.0, w))
        s = np.hstack(offsets)
        w = np.hstack(weights) * np.exp(np.hstack(logs))
        used = w > 0  # not where exp(s) overflows
        s, w = np.where(used, s, 0.0), np.where(used, w, 0.0)
        mass = w.sum(1)
        w = w / mass[:, None]
        # Central moments, about a mean that is itself relative to the mode, in units of the
        # standard deviation
        u = np.expm1(s)
        u = u - (w * u).sum(1)[:, None]
        sd = np.sqrt((w * u**2).sum(1))
        u = u / sd[:, None]
        m3, m4 = (w * u**3).sum(1), (w * u**4).sum(1)
        sd = sd * y0
        return (
            a * np.log(y0) - c + np.log(mass),
            y0 * (w * np.exp(s)).sum(1),
            sd**2,
            sd**3 * m3,
            sd**4 * (m4 - 3),
        )


def inverse_gaussian(mu=1, scale=1):
    r"""
    Inverse Gaussian distribution, as ``scipy.stats.invgauss(mu, scale=scale)``, i.e., with
    mean :math:`\mu\cdot\text{scale}` and shape parameter :math:`\lambda=\text{scale}`.

    With unit scale, the cgf is exact and in closed form,

    .. math::
        K(t) = \frac{1-\sqrt{1-2\mu^2t}}{\mu}, \qquad t<\frac{1}{2\mu^2}.

    :math:`K` is finite at the boundary of its domain, but its derivatives are not, so the
    domain is taken open. As for the gamma distribution there is no ``loc`` parameter, and
    the saddle point density is exact up to normalization. The standard form
    :math:`\pi^{-1/2}u^{-3/2}e^{2-u-1/u}` of Barndorff-Nielsen and Cox (1979) is
    ``inverse_gaussian(mu=0.5, scale=2)``.

    Parameters
    ----------
    mu : float, optional
        Mean of the unscaled variable, positive. Default is 1.
    scale : float, optional
        Scale parameter, positive. Default is 1.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, with analytic derivatives and ``dK_inv``.

    Examples
    --------
    >>> import spapprox as spa
    >>> cgf = spa.inverse_gaussian(mu=2, scale=3)
    >>> float(cgf.dK0), float(cgf.d2K0)
    (6.0, 72.0)

    References
    ----------
    [1] Barndorff-Nielsen, Cox (1979) - Edgeworth and saddle-point approximations with
    statistical applications, Section 3.4

    [2] Butler (2007) - Saddlepoint Approximations with Applications, Section 1.1
    """

    def dK_inv(x, mu=mu):
        x = np.asanyarray(x, dtype=float)
        # K' is positive; the formula is even in x and would give -x the saddle point of x
        x = np.where(x > 0, x, np.nan)
        return 1 / (2 * mu**2) - 1 / (2 * x**2)

    return UnivariateCumulantGeneratingFunction(
        K=lambda t, mu=mu: (1 - np.sqrt(1 - 2 * mu**2 * t)) / mu,
        dK=lambda t, mu=mu: mu / np.sqrt(1 - 2 * mu**2 * t),
        dK_inv=dK_inv,
        d2K=lambda t, mu=mu: mu**3 / (1 - 2 * mu**2 * t) ** 1.5,
        d3K=lambda t, mu=mu: 3 * mu**5 / (1 - 2 * mu**2 * t) ** 2.5,
        d4K=lambda t, mu=mu: 15 * mu**7 / (1 - 2 * mu**2 * t) ** 3.5,
        domain=Domain(l=1 / (2 * mu**2)),
        scale=scale,
    )


def _digamma_inv(y):
    r"""
    Inverse of the digamma function on :math:`(0,\infty)`, by Newton's method from the starting
    point of Minka (2000), Appendix C, which is close enough for a fixed number of steps to
    reach machine precision. Vectorized; overflows to infinity for ``y`` above 709.

    References
    ----------
    [1] Minka (2000) - Estimating a Dirichlet distribution
    """
    y = np.asarray(y, dtype=float)
    with np.errstate(all="ignore"):
        x = np.where(y >= -2.22, np.exp(y) + 0.5, -1 / (y - digamma(1)))
        for _ in range(6):
            step = (digamma(x) - y) / polygamma(1, x)
            x = np.where(np.isfinite(x), x - step, x)
    return x


def gumbel(loc=0, scale=1):
    r"""
    Gumbel distribution of the maximum (type I extreme value distribution) with location
    ``loc`` and scale ``scale``, as ``scipy.stats.gumbel_r(loc, scale)``.

    The standard Gumbel variable, with cdf :math:`\exp(-e^{-x})`, is :math:`-\log E` for a
    standard exponential :math:`E`, so its cgf is exact and in closed form,

    .. math::
        K(t) = \log\Gamma(1-t), \qquad t<1,

    so :math:`t<1/\text{scale}` for the scaled variable. Its derivatives are polygamma
    functions, :math:`K^{(k)}(t)=(-1)^k\psi^{(k-1)}(1-t)`, and the saddle point
    :math:`t=1-\psi^{-1}(-x)` follows from the inverse of the digamma function :math:`\psi`.

    The Gumbel distribution of the minimum, ``scipy.stats.gumbel_l(loc, scale)``, is that of
    the negative: ``-1 * gumbel(-loc, scale)``, with cgf
    :math:`\log\Gamma(1+\text{scale}\cdot t)+\text{loc}\cdot t`. It is the distribution of the
    logarithm of a Weibull variable.

    Parameters
    ----------
    loc : float, optional
        Location, the mode. Default is 0.
    scale : float, optional
        Scale, positive. Default is 1, i.e., variance :math:`\pi^2/6`.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, with analytic derivatives and ``dK_inv``.

    Notes
    -----
    Ohman-Strickland and Casella (2002) give this cgf, but print the density of the minimum
    next to it. Their mean, :math:`\text{loc}-\text{scale}\cdot\psi(1)`, belongs to the
    maximum, their third cumulant, :math:`\text{scale}^3\psi''(1)<0`, to the minimum; that of
    the maximum is :math:`-\text{scale}^3\psi''(1)`.

    Examples
    --------
    >>> import spapprox as spa
    >>> cgf = spa.gumbel(loc=1, scale=2)
    >>> round(float(cgf.dK0), 6), round(float(cgf.d2K0), 6)
    (2.154431, 6.579736)

    References
    ----------
    [1] Ohman-Strickland, Casella (2002) - Approximate and estimated saddlepoint
    approximations, Section 5.2

    [2] Johnson, Kotz, Balakrishnan (1995) - Continuous Univariate Distributions, Volume 2,
    Chapter 22
    """
    return UnivariateCumulantGeneratingFunction(
        K=lambda t: gammaln(1 - t),
        dK=lambda t: -digamma(1 - t),
        dK_inv=lambda x: 1 - _digamma_inv(-x),
        d2K=lambda t: polygamma(1, 1 - t),
        d3K=lambda t: -polygamma(2, 1 - t),
        d4K=lambda t: polygamma(3, 1 - t),
        domain=Domain(l=1),
        loc=loc,
        scale=scale,
    )


def loggamma(a=1, loc=0, scale=1):
    r"""
    Distribution of the logarithm of a gamma variable with shape ``a``, with location ``loc``
    and scale ``scale``, as ``scipy.stats.loggamma(a, loc, scale)``.

    For :math:`X=\log G` with :math:`G` a gamma variable with unit scale,
    :math:`E[e^{tX}]=E[G^t]`, so the cgf is exact and in closed form,

    .. math::
        K(t) = \log\Gamma(a+t)-\log\Gamma(a), \qquad t>-a,

    so :math:`t>-a/\text{scale}` for the scaled variable. Its derivatives are polygamma
    functions, :math:`K^{(k)}(t)=\psi^{(k-1)}(a+t)`, and the saddle point
    :math:`t=\psi^{-1}(x)-a` follows from the inverse of the digamma function :math:`\psi`.

    Sums of these variables are logarithms of products and ratios of gamma variables:

    - A gamma variable with scale :math:`b` has logarithm ``loggamma(a, loc=log(b))``.
    - The product of independent gamma variables has the logarithm
      ``loggamma(a1) + loggamma(a2)``, their ratio ``loggamma(a1) - loggamma(a2)``.
    - The generalized gamma variable :math:`Z=bG^{1/c}`, as ``scipy.stats.gengamma(a, c,
      scale=b)``, has logarithm ``loggamma(a, loc=log(b), scale=1/c)``. For :math:`0<c<1`,
      :math:`Z` has no cgf to the right of zero itself.
    - ``loggamma(1)`` is the Gumbel distribution of the minimum, ``-1 * gumbel()``.
    - ``loggamma(1) - loggamma(1)`` is the standard logistic distribution.

    Some books, among them [1] in its Section 8.3, use the name log-gamma for the distribution
    of :math:`e^{-G}` instead.

    Parameters
    ----------
    a : float, optional
        Shape parameter of the gamma variable, positive. Default is 1.
    loc : float, optional
        Location. Default is 0.
    scale : float, optional
        Scale. Default is 1.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, with analytic derivatives and ``dK_inv``.

    Examples
    --------
    The upper tail of the product of two gamma variables with shapes 1.5 and 3 at 100, exact
    2.51667e-06:

    >>> import numpy as np
    >>> import spapprox as spa
    >>> approx = spa.UnivariateSaddlePointApprox(spa.loggamma(1.5) + spa.loggamma(3))
    >>> print(f"{approx.cdf(np.log(100), tail='upper'):.3e}")
    2.523e-06

    See ``examples/example_products.py``.

    References
    ----------
    [1] Johnson, Kotz, Balakrishnan (1994) - Continuous Univariate Distributions, Volume 1,
    Chapter 17, (17.28)-(17.29)
    """
    if not a > 0:
        raise ValueError("a should be positive")
    return UnivariateCumulantGeneratingFunction(
        K=lambda t, a=a: gammaln(a + t) - gammaln(a),
        dK=lambda t, a=a: digamma(a + t),
        dK_inv=lambda x, a=a: _digamma_inv(x) - a,
        d2K=lambda t, a=a: polygamma(1, a + t),
        d3K=lambda t, a=a: polygamma(2, a + t),
        d4K=lambda t, a=a: polygamma(3, a + t),
        domain=Domain(g=-a),
        loc=loc,
        scale=scale,
    )


_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(16)


def _polygamma_difference(n, z, b):
    r"""
    :math:`\psi^{(n)}(z+b)-\psi^{(n)}(z)` for :math:`z,b>0`, to machine precision. Vectorized in
    ``z``.

    For ``z`` above ``b`` the two terms cancel, so there the difference is computed as
    :math:`\int_0^1 b\,\psi^{(n+1)}(z+bu)\,du` with Gauss-Legendre quadrature. The nearest
    singularity of the integrand is then at :math:`u\leq-1`, so 16 nodes suffice.
    """
    z = np.asarray(z, dtype=float)
    # polygamma(0, .) is the digamma function
    nodes = z[..., None] + b * (_GL_NODES + 1) / 2
    integral = b / 2 * (polygamma(n + 1, nodes) @ _GL_WEIGHTS)
    return np.where(z > b, integral, polygamma(n, z + b) - polygamma(n, z))


def _digamma_difference_inv(y, b):
    r"""
    The :math:`z>0` that solves :math:`\psi(z+b)-\psi(z)=y` for :math:`y>0`, by Newton's method
    on the logarithms of both sides. Vectorized; NaN for ``y`` negative and infinity for ``y`` zero.

    The start combines the limit :math:`1/z` for small ``z`` with :math:`\log(1+b/z)` for large
    ``z``. For ``b`` from 1e-6 to 1e6 and ``z`` from 1e-10 to 1e14, 8 steps reach machine precision.
    """
    y = np.asarray(y, dtype=float)
    with np.errstate(all="ignore"):
        z = np.where(y > 0, np.maximum(b / np.expm1(y), min(1, b) / y), np.nan)
        for _ in range(10):
            g = _polygamma_difference(0, z, b)
            slope = z * _polygamma_difference(1, z, b) / g
            step = np.clip(np.log(g / y) / slope, -5, 5)
            z = np.where(np.isfinite(step), z * np.exp(-step), z)
    return np.where(y == 0, np.inf, z)


def logbeta(a=1, b=1, loc=0, scale=1):
    r"""
    Distribution of the logarithm of a beta variable with shapes ``a`` and ``b``, i.e., of
    :math:`\text{scale}\cdot\log B+\text{loc}` with :math:`B` as ``scipy.stats.beta(a, b)``.

    For :math:`X=\log B`, :math:`E[e^{tX}]=E[B^t]`, so the cgf is exact and in closed form,

    .. math::
        K(t) = \log\frac{\Gamma(a+t)\,\Gamma(a+b)}{\Gamma(a)\,\Gamma(a+b+t)}, \qquad t>-a,

    so :math:`t>-a/\text{scale}` for the scaled variable. Its derivatives are differences of
    polygamma functions, :math:`K^{(k)}(t)=\psi^{(k-1)}(a+t)-\psi^{(k-1)}(a+b+t)`. The support is
    :math:`(-\infty,0)`.

    Sums give the logarithm of a product of independent beta variables, the distribution of
    many likelihood ratio statistics of normal samples, such as Wilks' lambda of the
    multivariate analysis of variance.

    Parameters
    ----------
    a, b : float, optional
        Shape parameters of the beta variable, positive. Default is 1, the uniform distribution,
        whose logarithm is minus an exponential variable.
    loc : float, optional
        Location. Default is 0.
    scale : float, optional
        Scale. Default is 1.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, with analytic derivatives and ``dK_inv``.

    Examples
    --------
    >>> import numpy as np
    >>> import spapprox as spa
    >>> cgf = spa.logbeta(a=2, b=2)
    >>> round(float(cgf.dK0), 6)  # -1/2 - 1/3
    -0.833333
    >>> approx = spa.UnivariateSaddlePointApprox(cgf)
    >>> round(float(approx.cdf(np.log(0.1))), 4)  # P(B <= 0.1), exact 0.0280
    0.0277

    See ``examples/example_products.py``.

    References
    ----------
    [1] Butler (2007) - Saddlepoint Approximations with Applications
    """
    if not (a > 0 and b > 0):
        raise ValueError("a and b should be positive")
    return UnivariateCumulantGeneratingFunction(
        K=lambda t, a=a, b=b: betaln(a + t, b) - betaln(a, b),
        dK=lambda t, a=a, b=b: -_polygamma_difference(0, a + t, b),
        dK_inv=lambda x, a=a, b=b: _digamma_difference_inv(-x, b) - a,
        d2K=lambda t, a=a, b=b: -_polygamma_difference(1, a + t, b),
        d3K=lambda t, a=a, b=b: -_polygamma_difference(2, a + t, b),
        d4K=lambda t, a=a, b=b: -_polygamma_difference(3, a + t, b),
        domain=Domain(g=-a),
        loc=loc,
        scale=scale,
    )


# Coefficients B_2j / (2j (2j - 1)) of the Stirling series, j = 1, ..., 10
_STIRLING_J = np.arange(1, 11)
_STIRLING_COEF = bernoulli_numbers(20)[2::2] / (2 * _STIRLING_J * (2 * _STIRLING_J - 1))


def beta(a=1, b=1, loc=0, scale=1):
    r"""
    Beta distribution with shapes ``a`` and ``b`` on the interval from ``loc`` to
    ``loc + scale``, as ``scipy.stats.beta(a, b, loc, scale)``. The default ``beta(1, 1)`` is the
    uniform distribution.

    The density of the standard variable is proportional to :math:`x^{a-1}(1-x)^{b-1}` on
    :math:`(0,1)`, and

    .. math::
        K(t) = \log{}_1F_1(a;a+b;t), \qquad t\in\mathbb{R},

    with Kummer's confluent hypergeometric function. That function overflows and underflows for
    large shapes and large :math:`|t|`. The cgf and its derivatives, the cumulants of the tilted
    density, are therefore computed by a fixed quadrature on the logit scale, for :math:`t>0`
    from the variable :math:`1-X`: :math:`K(t;a,b)=t+K(-t;b,a)`.

    The cgf is of use for sums and means of beta variables. For a single one use
    ``scipy.stats.beta``: its density can be infinite at the ends, which no saddle point
    approximation follows, and the cdf can be off by 17% for shapes of 0.5. For products of beta
    variables see :func:`logbeta`.

    Parameters
    ----------
    a, b : float, optional
        Shape parameters, positive. Default is 1.
    loc : float, optional
        Lower end of the support. Default is 0.
    scale : float, optional
        Length of the support. Default is 1.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, with derivatives up to the fourth and ``dK_inv``.

    Examples
    --------
    >>> import spapprox as spa
    >>> cgf = spa.beta(a=2, b=3)
    >>> round(float(cgf.dK0), 6), round(float(cgf.d2K0), 6)
    (0.4, 0.04)

    The sum of three uniform variables, whose cdf at 1 is 1/6:

    >>> approx = spa.UnivariateSaddlePointApprox(spa.beta() + spa.beta() + spa.beta())
    >>> round(float(approx.cdf(1.0)), 3)
    0.167

    References
    ----------
    [1] Johnson, Kotz, Balakrishnan (1995) - Continuous Univariate Distributions, Volume 2,
        Chapter 25
    """
    for name, value in (("a", a), ("b", b), ("scale", scale)):
        if not (value > 0 and np.isfinite(value)):
            raise ValueError(f"{name} should be positive and finite")

    def cumulant(k):
        def f(t):
            t = np.asarray(t, dtype=float)
            return _beta_tilted(t.reshape(-1), a, b)[k].reshape(t.shape)

        return f

    return UnivariateCumulantGeneratingFunction(
        K=cumulant(0),
        dK=cumulant(1),
        dK_inv=lambda x: _beta_dK_inv(x, a, b),
        d2K=cumulant(2),
        d3K=cumulant(3),
        d4K=cumulant(4),
        loc=loc,
        scale=scale,
    )


def _beta_tilted(t, a, b):
    r"""
    The standard beta cgf and its first four derivatives for a 1-d array ``t``, and as a last
    element :math:`1-K'(t)` where :math:`t>0`, else :math:`K'(t)`: the distance of the tilted
    mean to the end it is drawn to, with full relative accuracy.

    With :math:`x=1/(1+e^{-z})` and :math:`t\leq 0`, the tilted density of :math:`z` is
    proportional to :math:`e^{g(z)}`, :math:`g(z)=a\log x+b\log(1-x)+tx`. It has one mode, at the
    root of :math:`tx(1-x)-(a+b)x+a`, with :math:`-g''=x(1-x)(a+b-t(1-2x))` there, and tails
    that are at least exponential. So the trapezoidal rule in :math:`v`,
    :math:`z=z_0+(-g'')^{-1/2}\sinh v`, converges fast for all shapes and :math:`t`. A shape
    :math:`a<0.3` gives a tail of width :math:`1/a` next to an edge of width 1, and needs a
    step that is smaller by that ratio.
    """
    num = 300 * int(np.clip(np.ceil(0.3 / min(a, b)), 1, 100)) + 1
    block = max(1, 2_000_000 // num)
    if t.size > block:
        parts = [_beta_tilted(t[i : i + block], a, b) for i in range(0, t.size, block)]
        return [np.concatenate(p) for p in zip(*parts)]
    v = np.linspace(-7.5, 7.5, num)
    up = t > 0
    a, b, s = np.where(up, b, a)[:, None], np.where(up, a, b)[:, None], a + b
    y = np.abs(t)[:, None]
    # The root without cancellation, and 1 - x of the same quadratic, which is not small
    root = np.sqrt((s - y) ** 2 + 4 * y * b)
    x0 = 2 * a / (s + y + root)
    x0c = np.where(y > s, (y - s + root) / np.where(y > 0, 2 * y, 1), 2 * b / (s - y + root))
    curvature = x0 * x0c * (s + y * (x0c - x0))
    z = np.log(x0) - np.log(x0c) + np.sinh(v) / np.sqrt(curvature)
    x = expit(z)
    g = a * log_expit(z) + b * log_expit(-z) - y * x
    top = g.max(axis=1, keepdims=True)
    w = np.exp(g - top) * np.cosh(v) * (v[1] - v[0])
    mass = w.sum(axis=1, keepdims=True)
    w /= mass
    mean = np.sum(w * x, axis=1, keepdims=True)
    d = x - mean
    m2, m3, m4 = (np.sum(w * d**k, axis=1) for k in (2, 3, 4))
    K = (top + np.log(mass) - np.log(curvature) / 2)[:, 0] - betaln(a, b)[:, 0]
    mean = mean[:, 0]
    return [
        np.where(up, t + K, K),
        np.where(up, 1 - mean, mean),
        m2,
        np.where(up, -m3, m3),
        m4 - 3 * m2**2,
        mean,
    ]


def _beta_dK_inv(x, a, b, max_iter=60):
    r"""
    The saddle point of the standard beta cgf, NaN outside :math:`(0,1)`, by Newton's method on
    :math:`\operatorname{logit}K'(t)=\operatorname{logit}x`. It starts at
    :math:`t=b/(1-x)-a/x`, the solution for large shapes.
    """
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, np.nan)
    ok = (x > 0) & (x < 1)
    x = x[ok]
    if x.size:
        t, target = b / (1 - x) - a / x, logit(x)
        for _ in range(max_iter):
            terms = _beta_tilted(t, a, b)
            m = terms[-1]
            step = (np.where(t > 0, -1, 1) * logit(m) - target) * m * (1 - m) / terms[2]
            t = t - step
            if np.all(np.abs(step) <= 1e-13 * (np.abs(t) + 1)):
                break
        out[ok] = t
    return out


def _binet(k, z):
    r"""
    The ``k``-th derivative of Binet's function
    :math:`\mu(z)=\log\Gamma(z)-(z-\tfrac12)\log z+z-\tfrac12\log(2\pi)`, the remainder of
    Stirling's formula, for :math:`z>0`. Vectorized in ``z``.

    From ``z = 15`` on by the Stirling series, where the terms of the definition cancel.
    """
    z = np.asarray(z, dtype=float)
    large = np.maximum(z, 15.0)
    coef = _STIRLING_COEF * poch(2 * _STIRLING_J - 1, k)
    series = (-1) ** k * np.polyval(coef[::-1], large**-2.0) / large ** (k + 1.0)
    small = np.minimum(z, 15.0)
    if k == 0:
        direct = gammaln(small) - (small - 0.5) * np.log(small) + small - np.log(2 * np.pi) / 2
    elif k == 1:
        direct = digamma(small) - np.log(small) + 0.5 / small
    else:
        stirling = factorial(k - 2) / small ** (k - 1) + factorial(k - 1) / (2 * small**k)
        direct = polygamma(k - 1, small) - (-1) ** k * stirling
    return np.where(z >= 15, series, direct)


def _gamma_log_ratio_derivative(k, z, n):
    r"""
    The ``k``-th derivative, :math:`k\geq1`, of
    :math:`n\log\Gamma(z)-\log\Gamma(nz)+nz\log n`, without the cancellation for large ``z``.
    """
    log_term = (n - 1) / 2 * (-1) ** k * factorial(k - 1) / z**k
    return n * _binet(k, z) - float(n) ** k * _binet(k, n * z) + log_term


def _gamma_log_ratio_inv(x, n):
    r"""
    The :math:`z>0` that solves :math:`\psi(nz)-\log n-\psi(z)=x`, by Newton's method on the
    logarithms of both sides. Vectorized; infinity for ``x`` zero and NaN for ``x`` negative.

    The left-hand side is :math:`(1-1/n)/z` for small ``z``, the starting point, and half of
    that for large ``z``.
    """
    x = np.asarray(x, dtype=float)
    with np.errstate(all="ignore"):
        z = np.where(x > 0, (1 - 1 / n) / x, np.nan)
        for _ in range(10):
            value = -_gamma_log_ratio_derivative(1, z, n) / n
            slope = -z * _gamma_log_ratio_derivative(2, z, n) / n / value
            step = np.log(value / x) / slope
            z = np.where(np.isfinite(step), z * np.exp(-step), z)
    return np.where(x == 0, np.inf, z)


def gamma_log_ratio(a=1, n=2):
    r"""
    Distribution of the logarithm of the ratio of the arithmetic to the geometric mean of a
    sample of ``n`` independent gamma variables with shape ``a`` and any common scale,

    .. math::
        R = \log\bar X-\frac1n\sum_{i=1}^n\log X_i \geq 0.

    The scale drops out of :math:`R`, which is therefore independent of :math:`\bar X` (Basu's
    theorem). So :math:`E[e^{-t\overline{\log X}}]=E[e^{tR}]\,E[\bar X^{-t}]`, and the cgf is
    exact and in closed form,

    .. math::
        K(t) = n\log\frac{\Gamma(a-t/n)}{\Gamma(a)}+\log\frac{\Gamma(na)}{\Gamma(na-t)}
        -t\log n, \qquad t<na.

    By the multiplication formula of the gamma function, :math:`-nR` is a sum of :math:`n-1`
    independent logarithms of beta variables with shapes :math:`a` and :math:`k/n`,
    :math:`k=1,\ldots,n-1`, see :func:`logbeta`. So :math:`R` decreases stochastically in
    :math:`a`. For large :math:`a`, :math:`2naR` is close to a chi-square variable with
    :math:`n-1` degrees of freedom.

    :math:`R` is the statistic for tests on the shape when the scale is unknown, see
    :class:`~spapprox.GammaShapeInference`. For exponential variables, ``a=1``, it is Moran's
    statistic, and for ``a=df/2`` it is Bartlett's statistic for equal variances in ``n``
    groups with ``df`` degrees of freedom each, up to a factor.

    Parameters
    ----------
    a : float, optional
        Shape parameter of the gamma variables, positive. Default is 1.
    n : int, optional
        Sample size, at least 2. Default is 2.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, with analytic derivatives and ``dK_inv``.

    Notes
    -----
    The gamma functions cancel for large shapes. The cgf is therefore computed from the
    remainder of Stirling's formula, accurate for every ``a``.

    Examples
    --------
    >>> import spapprox as spa
    >>> cgf = spa.gamma_log_ratio(a=1, n=2)
    >>> round(float(cgf.dK0), 6)  # 1 - log(2)
    0.306853

    References
    ----------
    [1] Johnson, Kotz, Balakrishnan (1994) - Continuous Univariate Distributions, Volume 1,
    Chapter 17
    """
    if not (a > 0 and np.isfinite(a)):
        raise ValueError("a should be positive and finite")
    if not (n >= 2 and n == int(n)):
        raise ValueError("n should be an integer of at least 2")
    n = int(n)

    def K(t):
        return (
            n * (_binet(0, a - t / n) - _binet(0, a))
            - (_binet(0, n * a - t) - _binet(0, n * a))
            - (n - 1) / 2 * np.log1p(-t / (n * a))
        )

    def derivative(k):
        return lambda t: _gamma_log_ratio_derivative(k, a - t / n, n) / (-float(n)) ** k

    return UnivariateCumulantGeneratingFunction(
        K=K,
        dK=derivative(1),
        dK_inv=lambda x: n * (a - _gamma_log_ratio_inv(x, n)),
        d2K=derivative(2),
        d3K=derivative(3),
        d4K=derivative(4),
        domain=Domain(l=n * a),
    )


def bivariate_gamma(a=None, loc=0, scale=1):
    r"""
    Bivariate gamma distribution with shape parameter `a` and scale parameter `scale`.

    There are many definitions of the multivariate gamma distribution [3].
    A general requirement is that the (conditional) marginals are univariate gamma distributions.
    Here, we use what is referred to as the Cheriyan and Ramabhadran's bivariate gamma distribution [3].
    Saddlepoint approximations are discussed in [2].
    The bivariate gamma distribution discussed in [1] differs and is known as the Jensen bivariate gamma distribution [3].

    Specifically, let :math:`Y_0, Y_1` and :math:`Y_2` have a gamma distribution with shape parameters :math:`a_i`.
    Then the random vector :math:`(X_1, X_2)` defined by :math:`X_1 = Y_0 + Y_1` and :math:`X_2 = Y_0 + Y_2`
    has a bivariate gamma distribution with shape parameter :math:`a = (a_0, a_1, a_2)`.

    Its density is given by:

    .. math::
        p_{X_1,X_2}(x_1,x_2) = \frac{\exp(-x_1-x_2)}{\Gamma(a_0)\Gamma(a_1)\Gamma(a_2)} \int_0^{\min(x_1,x_2)} y_0^{a_0-1} (x_1-y_0)^{a_1-1} (x_2-y_0)^{a_2-1} \exp(y_0) dy_0

    Note that :math:`X_1` and :math:`X_2` are independent when :math:`a_0 = 0`.
    More specifically, we have that :math:`\text{Cov}(X_1, X_2) = \text{Var}(Y_0) = a_0`.

    Also, :math:`a_1` and :math:`a_2` further control the shape of the marginals.
    More specifically, the marginal density of :math:`X_1` and :math:`X_2` are gamma distributions
    with shape parameters :math:`a_0+a_1` and :math:`a_0+a_2`, respectively.

    As we have :math:`\text{Var}(X_1)=a_0+a_1` and :math:`Var(X_2)=a_0+a_2`, it follows that the correlation
    between :math:`X_1` and :math:`X_2` is given by:

    .. math::
        \rho = \frac{\text{Cov}(X_1, X_2)}{\sqrt{\text{Var}(X_1)\text{Var}(X_2)}} = \frac{a_0}{\sqrt{(a_0+a_1)(a_0+a_2)}}

    Finally, the cumulant generating function is given by:

    .. math::
        K(t_1,t_2) &=\log \text{E} \left[ \exp(t_1 X_1 + t_2 X_2) \right] \\
        &=\log\left[ \frac{1}{(1-t_1)^{a_1}(1-t_2)^{a_2}(1-t_1-t_2)^{a_0}}\right]\\
        &= -a_1 \log(1-t_1) - a_2 \log(1-t_2) - a_0 \log(1-t_1-t_2)


    References
    ----------
    [1] Butler (2007) - Saddlepoint Approximations with Applications
    [2] Kotz, Balakrishnan, Johnson (2000) - Continuous Multivariate distributions. Volume 1
    """
    # Initialize a
    if a is None:
        a = np.array([0, 1, 1])
    else:
        a = np.asanyarray(a)
    if a.shape != (3,):
        raise ValueError("a must be a vector of length 3")
    if a[0] < 0:
        raise ValueError("a[0] must be non-negative")
    if np.any(a[1:] <= 0):
        raise ValueError("a[1] and a[2] must be positive")
    # Initialize loc and scale
    loc = np.asanyarray(loc)
    scale = np.asanyarray(scale)

    def K(t, a=a):
        t = np.asanyarray(t)
        val = -a[1] * np.log(1 - t.T[0]) - a[2] * np.log(1 - t.T[1])
        if a[0] > 0:
            # For a[0] = 0, skip the term, as it would evaluate to 0 * nan for t1 + t2 >= 1
            val = val - a[0] * np.log(1 - t.T[0] - t.T[1])
        return val

    def dK(t, a=a):
        t = np.asanyarray(t)
        return np.add(
            np.array([a[1] / (1 - t.T[0]), a[2] / (1 - t.T[1])]),
            a[0] / (1 - t.T[0] - t.T[1]),
        ).T

    def d2K(t, a=a):
        t = np.asanyarray(t)
        return (
            np.diag([a[1] / (1 - t.T[0]) ** 2, a[2] / (1 - t.T[1]) ** 2])
            + a[0] / (1 - t.T[0] - t.T[1]) ** 2
        )

    def d3K(t, a=a):
        t = np.asanyarray(t)
        return (
            np.array(
                [
                    [[2 * a[1] / (1 - t[0]) ** 3, 0], [0, 0]],
                    [[0, 0], [0, 2 * a[2] / (1 - t[1]) ** 3]],
                ]
            )
            + 2 * a[0] / (1 - t[0] - t[1]) ** 3
        )

    def d4K(t, a=a):
        t = np.asanyarray(t)
        val = np.zeros((2, 2, 2, 2))
        val[0, 0, 0, 0] = 6 * a[1] / (1 - t[0]) ** 4
        val[1, 1, 1, 1] = 6 * a[2] / (1 - t[1]) ** 4
        if a[0] > 0:  # as in K, skip the term for a[0] = 0
            val = val + 6 * a[0] / (1 - t[0] - t[1]) ** 4
        return val

    return MultivariateCumulantGeneratingFunction(
        K=K,
        dK=dK,
        d2K=np.vectorize(d2K, signature="(2)->(2,2)"),
        d3K=np.vectorize(d3K, signature="(2)->(2,2,2)"),
        d4K=np.vectorize(d4K, signature="(2)->(2,2,2,2)"),
        dim=2,
        domain=(
            Domain(l=np.ones(2), B=np.ones((1, 2)), b=np.ones(1), dim=2)
            if a[0] > 0
            else Domain(l=np.ones(2), dim=2)
        ),
        loc=loc,
        scale=scale,
    )


def _chi_tilted(t, n):
    r"""
    Log mass, mean, variance, third central moment and fourth cumulant of the density proportional
    to :math:`y^{n-1}e^{-y^2/2+ty}` on :math:`y>0`, for a 1-d array ``t``. The log mass leaves out
    :math:`n\log\sqrt n-n/2`, a constant in ``t``.

    As a density of :math:`z=\log y` it is :math:`e^{nz-y^2/2+ty}`, with a single mode at
    :math:`y_0=(t+\sqrt{t^2+4n})/2`. At :math:`y=y_0e^s` its log has dropped by
    :math:`n(e^s-1-s)+y_0^2(e^s-1)^2/2`, in which the large terms in ``t`` no longer cancel. On each
    side of the mode, :math:`|s|` runs over an exp-sinh rule, scaled by the distance where the drop
    is one, as in :func:`_truncated_gamma_tilted`.
    """
    with np.errstate(all="ignore"):
        root = np.hypot(t, 2 * np.sqrt(n))
        y0 = np.where(t > 0, (t + root) / 2, 2 * n / (root - t))
        h = 1 / (48 * np.ceil(max(1, -np.log(n) / 2)))
        tj = np.arange(-4, 4 + h / 2, h)
        q = np.pi / 2 * np.sinh(tj)
        dq = np.pi / 2 * np.cosh(tj) * h

        def drop(s):
            u = np.expm1(s)
            return n * (u - s) + (y0[:, None] * u) ** 2 / 2

        # The quadratic term alone drops by one here. On the right the other terms add to it
        width = np.sqrt(2) / np.hypot(y0, np.sqrt(n))
        offsets, weights = [], []
        for sign, far in ((1, width), (-1, np.full(t.shape, 2 + 2 / n))):
            lo, hi = np.log(0.3 * width), np.log(far)
            for _ in range(16):
                mid = (lo + hi) / 2
                big = drop(sign * np.exp(mid)[:, None])[:, 0] > 1
                hi, lo = np.where(big, mid, hi), np.where(big, lo, mid)
            delta = np.exp(hi)[:, None] * np.exp(q)
            offsets.append(sign * delta)
            weights.append(np.exp(-drop(sign * delta)) * delta * dq)
        s, w = np.hstack(offsets), np.hstack(weights)
        used = w > 0  # not where exp(s) overflows
        s, w = np.where(used, s, 0.0), np.where(used, w, 0.0)
        mass = w.sum(1)
        w = w / mass[:, None]
        # Central moments in units of the standard deviation, from the distance to the mode
        u = np.expm1(s)
        shift = (w * u).sum(1)
        u = u - shift[:, None]
        sd = np.sqrt((w * u**2).sum(1))
        u = u / sd[:, None]
        m3, m4 = (w * u**3).sum(1), (w * u**4).sum(1)
        sd = sd * y0
        return (
            n * np.arcsinh(t / (2 * np.sqrt(n))) + t * y0 / 2 + np.log(mass),
            y0 * (1 + shift),
            sd**2,
            sd**3 * m3,
            sd**4 * (m4 - 3),
        )


def chi(df=1, scale=1):
    r"""
    Chi distribution with ``df`` degrees of freedom, the distribution of ``scale`` times the root
    of a chi-square variable, as ``scipy.stats.chi(df, scale=scale)``. Its density is, for
    ``scale=1``,

    .. math::
        f(x) = \frac{2^{1-n/2}}{\Gamma(n/2)}x^{n-1}e^{-x^2/2},\quad x>0,\ n=\text{df}.

    With ``df=1`` it is the half normal distribution (:func:`half_normal` has it in closed form),
    with ``df=2`` the Rayleigh and with ``df=3`` the Maxwell distribution. It is the length of a
    vector of ``df`` independent normal variables with standard deviation ``scale``.

    The cgf is finite for all :math:`t`:

    .. math::
        e^{K(t)} = {}_1F_1\left(\tfrac n2;\tfrac12;\tfrac{t^2}2\right)
        +\sqrt2\,t\,\frac{\Gamma((n+1)/2)}{\Gamma(n/2)}
        {}_1F_1\left(\tfrac{n+1}2;\tfrac32;\tfrac{t^2}2\right).

    These terms overflow for a large :math:`t>0` and cancel for :math:`t<0`. So the cgf and its
    derivatives, the cumulants of the density tilted by :math:`e^{tx}`, are computed by quadrature
    around the mode of the tilted density, which is accurate for every :math:`t`. The saddle point
    equation is solved by Newton's method.

    For a single chi variable the distribution is known exactly, in ``scipy.stats.chi``. The cgf
    is meant for sums, such as the total length of independent random steps.

    Parameters
    ----------
    df : float, optional
        Degrees of freedom :math:`n>0`, not necessarily an integer. Default is 1.
    scale : float, optional
        Scale of the distribution. Default is 1.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf of the chi distribution.

    Raises
    ------
    ValueError
        If ``df`` is not a finite positive number.

    See Also
    --------
    chi2, half_normal

    Examples
    --------
    The upper tail of a sum of three Rayleigh variables, exactly 0.0331378:

    >>> import spapprox as spa
    >>> cgf = spa.chi(df=2) + spa.chi(df=2) + spa.chi(df=2)
    >>> round(float(spa.UnivariateSaddlePointApprox(cgf).cdf(x=6.0, tail="upper")), 4)
    0.0331

    References
    ----------
    [1] Johnson, Kotz, Balakrishnan (1994) - Continuous Univariate Distributions, Volume 1,
        Chapter 18
    """
    if not (isinstance(df, Real) and np.isfinite(df) and df > 0):
        raise ValueError(f"df should be a finite positive number, got {df}")
    n = float(df)
    log_mass0 = _chi_tilted(np.zeros(1), n)[0][0]

    def part(k):
        def f(t):
            t = np.asarray(t, dtype=float)
            return _chi_tilted(t.ravel(), n)[k].reshape(t.shape)

        return f

    def dK_inv(x):
        x = np.asarray(x, dtype=float)
        y = x.ravel()
        out = np.full(y.shape, np.nan)
        todo = np.flatnonzero((y > 0) & np.isfinite(y))
        # K'' = n + t K' - K'^2, so t = x - (n - K'') / x. This K'' is right at both ends
        y = y[todo]
        t = y - (n - y**2 / (n + y**2)) / y
        for _ in range(50):
            if todo.size == 0:
                break
            _, m, v = _chi_tilted(t, n)[:3]
            step = (m - y) / v
            t = t - step
            # In units of the tilted standard deviation, or of t where rounding is larger
            done = np.abs(step) <= 1e-13 * (1 / np.sqrt(v) + np.abs(t))
            out[todo[done]] = t[done]
            todo, t, y = todo[~done], t[~done], y[~done]
        return out.reshape(x.shape)

    return UnivariateCumulantGeneratingFunction(
        K=lambda t, K=part(0): K(t) - log_mass0,
        dK=part(1),
        d2K=part(2),
        d3K=part(3),
        d4K=part(4),
        dK_inv=dK_inv,
        scale=scale,
    )


def chi2(df=1):
    r"""
    Chi-squared distribution with ``df`` degrees of freedom, as ``scipy.stats.chi2(df)``.

    Equivalent to ``gamma(a=df / 2, scale=2)``, so the cgf is exact and in closed form,

    .. math::
        K(t) = -\frac{\text{df}}{2}\log(1-2t), \qquad t<1/2.

    Parameters
    ----------
    df : float, optional
        Degrees of freedom, positive. Default is 1.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, see :func:`gamma`.
    """
    return gamma(a=df / 2, scale=2)


def noncentral_chi2(df=1, nc=0):
    r"""
    Noncentral chi-squared distribution with ``df`` degrees of freedom and noncentrality
    ``nc``, as ``scipy.stats.ncx2(df, nc)``.

    The distribution of :math:`\sum_{i=1}^{\text{df}}(Z_i+\nu_i)^2` with :math:`Z_i` standard
    normal and :math:`\text{nc}=\sum_i\nu_i^2`. Its cgf is exact and in closed form,

    .. math::
        K(t) = -\frac{\text{df}}{2}\log(1-2t) + \frac{\text{nc}\, t}{1-2t}, \qquad t<1/2.

    With :math:`\theta=1/(1-2t)`, :math:`K'(t)=\text{df}\,\theta+\text{nc}\,\theta^2` is a
    quadratic in :math:`\theta`, so the saddle point equation has an analytic solution.

    Parameters
    ----------
    df : float, optional
        Degrees of freedom, positive. Default is 1.
    nc : float, optional
        Noncentrality, nonnegative. Default is 0, the central :func:`chi2`.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, with analytic derivatives and ``dK_inv``.

    Examples
    --------
    >>> import spapprox as spa
    >>> cgf = spa.noncentral_chi2(df=3, nc=2)
    >>> float(cgf.dK0), float(cgf.d2K0)
    (5.0, 14.0)

    References
    ----------
    [1] Johnson, Kotz, Balakrishnan (1995) - Continuous Univariate Distributions, Vol. 2,
        Chapter 29
    """
    if not df > 0:
        raise ValueError("df should be positive")
    if not nc >= 0:
        raise ValueError("nc should be nonnegative")

    def dK_inv(x, df=df, nc=nc):
        x = np.asanyarray(x, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            # Positive root of nc * th**2 + df * th - x = 0, written to avoid cancellation
            th = x / df if nc == 0 else 2 * x / (df + np.sqrt(df**2 + 4 * nc * x))
            return np.where(x > 0, (1 - 1 / th) / 2, np.nan)

    return UnivariateCumulantGeneratingFunction(
        K=lambda t, df=df, nc=nc: -df / 2 * np.log(1 - 2 * t) + nc * t / (1 - 2 * t),
        dK=lambda t, df=df, nc=nc: df / (1 - 2 * t) + nc / (1 - 2 * t) ** 2,
        dK_inv=dK_inv,
        d2K=lambda t, df=df, nc=nc: 2 * df / (1 - 2 * t) ** 2 + 4 * nc / (1 - 2 * t) ** 3,
        d3K=lambda t, df=df, nc=nc: 8 * df / (1 - 2 * t) ** 3 + 24 * nc / (1 - 2 * t) ** 4,
        d4K=lambda t, df=df, nc=nc: 48 * df / (1 - 2 * t) ** 4 + 192 * nc / (1 - 2 * t) ** 5,
        dK0=df + nc,
        d2K0=2 * df + 4 * nc,
        d3K0=8 * df + 24 * nc,
        d4K0=48 * df + 192 * nc,
        domain=Domain(l=0.5),
    )


def weighted_chi2(weights, df=1, nc=0):
    r"""
    Weighted sum of independent noncentral chi-squared variables,
    :math:`Q=\sum_i \lambda_i X_i` with :math:`X_i\sim\chi^2(h_i, \delta_i)`, as in
    ``noncentral_chi2(h_i, delta_i)``.

    This is the canonical form of a quadratic form in normal variables, see
    :func:`quadratic_form`, and the form in which Imhof (1961) and Kuonen (1999) state their
    examples. The weights may have either sign. The cgf is exact and in closed form,

    .. math::
        K(t) = \sum_i\left[-\frac{h_i}{2}\log(1-2t\lambda_i)
        + \frac{\delta_i\lambda_i t}{1-2t\lambda_i}\right],
        \qquad \frac{1}{2\min_i\lambda_i}<t<\frac{1}{2\max_i\lambda_i},

    where a bound is absent if no weight has the corresponding sign. The approximation is
    the same as for a matrix :func:`quadratic_form`; see there for the derivatives.

    Parameters
    ----------
    weights : array_like
        The weights :math:`\lambda_i`, not all zero.
    df : float or array_like, optional
        Degrees of freedom :math:`h_i`, positive, broadcast against ``weights``. Default is 1.
    nc : float or array_like, optional
        Noncentralities :math:`\delta_i`, nonnegative, broadcast against ``weights``. Default
        is 0.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, with analytic derivatives and cumulants.

    Examples
    --------
    Kuonen's (1999) form :math:`Q_1=0.6\chi^2_1+0.3\chi^2_1+0.1\chi^2_1`:

    >>> import spapprox as spa
    >>> cgf = spa.weighted_chi2([0.6, 0.3, 0.1])
    >>> round(float(cgf.dK0), 6), round(float(cgf.d2K0), 6)
    (1.0, 0.92)

    References
    ----------
    [1] Imhof (1961) - Computing the distribution of quadratic forms in normal variables
    [2] Kuonen (1999) - Saddlepoint approximations for distributions of quadratic forms in
        normal variables
    """
    weights = np.atleast_1d(np.asanyarray(weights, dtype=float))
    if weights.ndim != 1:
        raise ValueError("weights should be one-dimensional")
    df, nc = (np.broadcast_to(np.asanyarray(v, dtype=float), weights.shape) for v in (df, nc))
    if not np.all(df > 0):
        raise ValueError("df should be positive")
    if not np.all(nc >= 0):
        raise ValueError("nc should be nonnegative")
    # lam * chi2(h, delta) = lam * ((Z_1 + sqrt(delta))^2 + Z_2^2 + ... + Z_h^2)
    #                      = lam * sum Z_j^2 + 2 * lam * sqrt(delta) * Z_1 + lam * delta
    return _quadratic_form_cgf(
        lam=weights, h=df, beta2=4 * weights**2 * nc, gamma=float(np.sum(weights * nc))
    )


def quadratic_form(A, mu=None, cov=None, b=None, c=0):
    r"""
    Quadratic form in normal variables, :math:`Q=x^TAx+b^Tx+c` with
    :math:`x\sim N(\mu,\Sigma)`.

    Write :math:`x=\mu+Lw` with :math:`w\sim N(0,I)` and :math:`LL^T=\Sigma`, and
    diagonalize :math:`L^TAL=P\Lambda P^T`. Then

    .. math::
        Q = \gamma + \sum_i\left(\lambda_iw_i^2+\beta_iw_i\right), \qquad
        \beta=P^TL^T(2A\mu+b), \quad \gamma=\mu^TA\mu+b^T\mu+c,

    with :math:`w_i` independent standard normal, and the cgf is exact and in closed form,

    .. math::
        K(t) = \gamma t + \sum_i\left[-\frac{1}{2}\log(1-2t\lambda_i)
        + \frac{\beta_i^2t^2}{2(1-2t\lambda_i)}\right],
        \qquad \frac{1}{2\min_i\lambda_i}<t<\frac{1}{2\max_i\lambda_i},

    where a bound is absent if no eigenvalue has the corresponding sign. With
    :math:`\theta_i=1/(1-2t\lambda_i)` the derivatives are

    .. math::
        K'(t) &= \gamma + \sum_i\left[\lambda_i\theta_i + \beta_i^2t\theta_i^2(1-t\lambda_i)
        \right], \\
        K''(t) &= \sum_i\left[2\lambda_i^2\theta_i^2+\beta_i^2\theta_i^3\right], \qquad
        K'''(t) = \sum_i\left[8\lambda_i^3\theta_i^3+6\lambda_i\beta_i^2\theta_i^4\right].

    A zero eigenvalue contributes a normal term, so :math:`A` and :math:`\Sigma` may be
    singular. Without the linear term this is :func:`weighted_chi2` with weights
    :math:`\lambda_i` and noncentralities :math:`(\beta_i/(2\lambda_i))^2`. Applications
    include the Durbin-Watson and other tests of serial correlation, variance component tests
    and delta-gamma approximations of portfolio losses. A ratio of quadratic forms with a
    positive denominator reduces to a quadratic form,
    :math:`P(x^TAx/x^TBx\le r)=P(x^T(A-rB)x\le 0)`.

    Parameters
    ----------
    A : array_like
        Square matrix of the quadratic term; only its symmetric part :math:`(A+A^T)/2` matters.
    mu : array_like, optional
        Mean of :math:`x`. Default is zero.
    cov : array_like, optional
        Covariance matrix of :math:`x`, symmetric positive semidefinite. Default is the
        identity.
    b : array_like, optional
        Vector of the linear term. Default is zero.
    c : float, optional
        Constant. Default is 0.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, with analytic derivatives and cumulants.

    Examples
    --------
    >>> import numpy as np
    >>> import spapprox as spa
    >>> cgf = spa.quadratic_form(np.diag([0.6, 0.3, 0.1]))
    >>> round(float(cgf.dK0), 6), round(float(cgf.d2K0), 6)
    (1.0, 0.92)

    See ``examples/example_quadratic_form.py``.

    References
    ----------
    [1] Kuonen (1999) - Saddlepoint approximations for distributions of quadratic forms in
        normal variables
    [2] Butler (2007) - Saddlepoint Approximations with Applications, Section 12.1.6
    [3] Broda, Paolella (2011) - Saddlepoint approximations: a review and some new
        applications, Section 5
    """
    A = np.atleast_2d(np.asanyarray(A, dtype=float))
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A should be a square matrix")
    n = A.shape[0]
    At, a, gamma = _rotate_quadratic_forms(A[None], mu, cov, None if b is None else [b], [c])
    lam, P = np.linalg.eigh(At[0])
    beta = P.T @ a[0]
    gamma = float(gamma[0])
    return _quadratic_form_cgf(lam=lam, h=np.ones(n), beta2=beta**2, gamma=gamma)


def _quadratic_form_cgf(lam, h, beta2, gamma):
    r"""
    Cgf of :math:`\gamma+\sum_i(\lambda_iS_i+\beta_iw_i)`, with :math:`S_i\sim\chi^2(h_i)` and
    :math:`w_i` standard normal, all independent; see :func:`quadratic_form`.
    """
    lam, h, beta2 = (np.asanyarray(v, dtype=float) for v in (lam, h, beta2))
    scale = np.max(np.abs(lam), initial=0)
    # Eigenvalues at rounding level are zero; they would only push a domain bound to ~1e15
    lam = np.where(np.abs(lam) <= 1e-12 * scale, 0, lam)
    keep = (lam != 0) | (beta2 > 0)
    lam, h, beta2 = lam[keep], h[keep], beta2[keep]
    if len(lam) == 0:
        raise ValueError("The quadratic form is degenerate: it is a constant")
    hl = h * lam

    def theta(t):
        t = np.asanyarray(t, dtype=float)[..., None]
        with np.errstate(divide="ignore"):
            return t, 1 / (1 - 2 * t * lam)

    def K(t):
        t, th = theta(t)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.sum(h / 2 * np.log(th) + beta2 * t**2 * th / 2, axis=-1)

    def dK(t):
        t, th = theta(t)
        return np.sum(hl * th + beta2 * t * th**2 * (1 - t * lam), axis=-1)

    def d2K(t):
        _, th = theta(t)
        return np.sum(2 * hl * lam * th**2 + beta2 * th**3, axis=-1)

    def d3K(t):
        _, th = theta(t)
        return np.sum(8 * hl * lam**2 * th**3 + 6 * lam * beta2 * th**4, axis=-1)

    def d4K(t):
        _, th = theta(t)
        return np.sum(48 * hl * lam**3 * th**4 + 48 * lam**2 * beta2 * th**5, axis=-1)

    lmin, lmax = lam.min(), lam.max()
    return UnivariateCumulantGeneratingFunction(
        K=K,
        dK=dK,
        d2K=d2K,
        d3K=d3K,
        d4K=d4K,
        dK0=float(np.sum(hl)),
        d2K0=float(np.sum(2 * hl * lam + beta2)),
        d3K0=float(np.sum(8 * hl * lam**2 + 6 * lam * beta2)),
        d4K0=float(np.sum(48 * hl * lam**3 + 48 * lam**2 * beta2)),
        loc=gamma,
        domain=Domain(
            g=1 / (2 * lmin) if lmin < 0 else None, l=1 / (2 * lmax) if lmax > 0 else None
        ),
    )


def _rotate_quadratic_forms(A, mu, cov, b, c):
    r"""
    Standardize the quadratic forms :math:`Q_k=x^TA_kx+b_k^Tx+c_k`, :math:`x\sim N(\mu,\Sigma)`,
    to :math:`Q_k=w^T\tilde A_kw+a_k^Tw+\gamma_k` with :math:`w\sim N(0,I)`: with
    :math:`x=\mu+Lw` and :math:`LL^T=\Sigma` from the eigendecomposition of :math:`\Sigma`
    (so a singular :math:`\Sigma` works),

    .. math::
        \tilde A_k = L^T\frac{A_k+A_k^T}{2}L, \qquad a_k = L^T(2A_k\mu+b_k), \qquad
        \gamma_k = \mu^TA_k\mu+b_k^T\mu+c_k.

    ``A`` has shape ``(d, n, n)``, ``b`` shape ``(d, n)`` or is ``None``, ``c`` length ``d``.
    Returns ``(At, a, gamma)``.
    """
    A = np.asanyarray(A, dtype=float)
    if A.ndim != 3 or A.shape[1] != A.shape[2]:
        raise ValueError("A should be a square matrix, or a stack of square matrices")
    d, n = A.shape[0], A.shape[-1]
    A = (A + np.swapaxes(A, -1, -2)) / 2
    mu = np.zeros(n) if mu is None else np.atleast_1d(np.asanyarray(mu, dtype=float))
    if mu.shape != (n,):
        raise ValueError(f"mu should be a vector of length {n}")
    if b is None:
        b = np.zeros((d, n))
    else:
        b = np.asanyarray(b, dtype=float)
        if b.shape != (d, n):
            raise ValueError(f"b should have shape {(d, n)}" if d > 1 else f"b should be a vector of length {n}")
    c = np.broadcast_to(np.asanyarray(c, dtype=float), (d,))
    if cov is None:
        L = np.eye(n)
    else:
        cov = np.atleast_2d(np.asanyarray(cov, dtype=float))
        if cov.shape != (n, n):
            raise ValueError(f"cov should be a {n}x{n} matrix")
        if not np.allclose(cov, cov.T):
            raise ValueError("cov should be symmetric")
        s, V = np.linalg.eigh(cov)
        if s.min() < -1e-10 * max(s.max(), 1):
            raise ValueError("cov should be positive semidefinite")
        L = V * np.sqrt(np.clip(s, 0, None))
    At = L.T @ A @ L
    a = (2 * np.einsum("kij,j->ki", A, mu) + b) @ L
    gamma = np.einsum("i,kij,j->k", mu, A, mu) + b @ mu + c
    return At, a, gamma


def multivariate_quadratic_form(A, mu=None, cov=None, b=None, c=None):
    r"""
    Joint distribution of several quadratic forms in the same normal vector,
    :math:`Q_k=x^TA_kx+b_k^Tx+c_k`, :math:`k=1,\ldots,d`, with :math:`x\sim N(\mu,\Sigma)`.

    Standardized as in :func:`quadratic_form`, :math:`Q_k=w^T\tilde A_kw+a_k^Tw+\gamma_k` with
    :math:`w\sim N(0,I)`. With :math:`M=\sum_k\tau_k\tilde A_k` and
    :math:`v=\sum_k\tau_ka_k`, the cgf is exact and in closed form,

    .. math::
        K(\tau) = \tau^T\gamma - \frac{1}{2}\log\det(I-2M) + \frac{1}{2}v^T(I-2M)^{-1}v,

    finite where :math:`I-2M` is positive definite, a convex set. Unless the
    :math:`\tilde A_k` commute, there is no joint eigendecomposition, but with
    :math:`G=(I-2M)^{-1}`, :math:`B_k=G\tilde A_k`, :math:`u=Gv`,
    :math:`z_k=a_k+2\tilde A_ku` and :math:`y_k=Gz_k`, the derivatives are

    .. math::
        \partial_iK &= \gamma_i + \mathrm{tr}\,B_i + a_i^Tu + u^T\tilde A_iu, \\
        \partial_{ij}K &= 2\,\mathrm{tr}(B_iB_j) + z_i^Ty_j, \\
        \partial_{ijk}K &= 4\left[\mathrm{tr}(B_iB_jB_k)+\mathrm{tr}(B_iB_kB_j)\right]
        + 2\left[y_j^T\tilde A_iy_k + y_i^T\tilde A_ky_j + y_i^T\tilde A_jy_k\right],

    and the cumulants follow at :math:`\tau=0`, where :math:`G=I`, :math:`u=0` and
    :math:`z_k=y_k=a_k`. No domain is declared: the cgf evaluates to NaN where :math:`I-2M`
    is not positive definite. Each evaluation costs :math:`O(n^3)`.

    The main use is a ratio :math:`Q_1/Q_2` with :class:`RatioSaddlePointApprox`, see
    :meth:`RatioSaddlePointApprox.from_quadratic_forms`. If the forms are sums over
    independent observations, build the cgf of one observation and pass it to
    :func:`multivariate_sample_mean`: a ratio of sums is a ratio of means, and the matrices
    stay small.

    Parameters
    ----------
    A : array_like
        Stack of :math:`d` square matrices, shape ``(d, n, n)``; only the symmetric parts
        matter.
    mu : array_like, optional
        Mean of :math:`x`. Default is zero.
    cov : array_like, optional
        Covariance matrix of :math:`x`, symmetric positive semidefinite. Default is the
        identity.
    b : array_like, optional
        The vectors of the linear terms, shape ``(d, n)``. Default is zero.
    c : array_like, optional
        The constants, length ``d``. Default is zero.

    Returns
    -------
    MultivariateCumulantGeneratingFunction
        The cgf of :math:`(Q_1,\ldots,Q_d)`, with analytic derivatives and cumulants.

    Examples
    --------
    >>> import numpy as np
    >>> import spapprox as spa
    >>> cgf = spa.multivariate_quadratic_form([np.diag([1.0, 0.0]), np.eye(2)])
    >>> cgf.dK0.tolist(), cgf.d2K0.tolist()
    ([1.0, 2.0], [[2.0, 2.0], [2.0, 4.0]])

    See ``examples/example_ratio_quadratic_forms.py``.

    References
    ----------
    [1] Butler (2007) - Saddlepoint Approximations with Applications, Section 12.1.6
    [2] Broda, Kan (2016) - On distributions of ratios
    """
    A = np.asanyarray(A, dtype=float)
    if A.ndim == 2:
        A = A[None]
    d = A.shape[0]
    At, a, gamma = _rotate_quadratic_forms(A, mu, cov, b, np.zeros(d) if c is None else c)
    n = At.shape[-1]
    # A form whose matrix and linear term are zero up to rounding is a constant
    scale = max(np.max(np.abs(At), initial=0), np.max(np.abs(a), initial=0))
    for k in range(d):
        if max(np.max(np.abs(At[k]), initial=0), np.max(np.abs(a[k]), initial=0)) <= (
            1e-12 * scale
        ):
            raise ValueError(f"Quadratic form {k} is degenerate: it is a constant")
    eye = np.eye(n)

    def solve(t):
        r"""Eigenvalues of :math:`I-2M`, the domain mask, :math:`G` and :math:`u`."""
        t = np.asanyarray(t, dtype=float)
        e, V = np.linalg.eigh(eye - 2 * np.einsum("...k,kij->...ij", t, At))
        ok = np.all(e > 0, axis=-1)
        e = np.where(ok[..., None], e, 1.0)
        G = np.einsum("...ij,...j,...kj->...ik", V, 1 / e, V)
        u = np.einsum("...ij,...j->...i", G, t @ a)
        return t, ok, e, G, u

    def derivatives(t):
        _, ok, _, G, u = solve(t)
        B = np.einsum("...ij,kjl->...kil", G, At)
        z = a + 2 * np.einsum("kij,...j->...ki", At, u)
        y = np.einsum("...ij,...kj->...ki", G, z)
        return ok, u, B, z, y, G

    def K(t):
        t, ok, e, _, u = solve(t)
        val = -np.sum(np.log(e), axis=-1) / 2 + np.einsum("...i,...i->...", t @ a, u) / 2
        return np.where(ok, val, np.nan)

    def dK(t):
        ok, u, B, _, _, _ = derivatives(t)
        val = (
            np.einsum("...kii->...k", B)
            + np.einsum("ki,...i->...k", a, u)
            + np.einsum("...i,kij,...j->...k", u, At, u)
        )
        return np.where(ok[..., None], val, np.nan)

    def d2K(t):
        ok, _, B, z, y, _ = derivatives(t)
        val = 2 * np.einsum("...kij,...lji->...kl", B, B) + np.einsum("...ki,...li->...kl", z, y)
        return np.where(ok[..., None, None], val, np.nan)

    def third(B, y):
        P = B[..., :, None, :, :] @ B[..., None, :, :, :]  # B_i B_j
        tr3 = np.einsum("...ijac,...kca->...ijk", P, B)
        yAy = np.einsum("...ja,iab,...kb->...ijk", y, At, y)  # y_j^T A_i y_k
        return 4 * (tr3 + np.swapaxes(tr3, -1, -2)) + 2 * (
            yAy + np.einsum("...ijk->...kji", yAy) + np.einsum("...ijk->...jik", yAy)
        )

    def d3K(t):
        ok, _, B, _, y, _ = derivatives(t)
        return np.where(ok[..., None, None, None], third(B, y), np.nan)

    def fourth(G, B, y):
        # 8 times the sum over the six cyclic orders of tr(B_i B_j B_k B_l), from
        # dB_i/dt_l = 2 B_l B_i, plus the derivative of the linear-term part of third, from
        # dy_j/dt_l = 2 (B_l y_j + B_j y_l)
        P = B[..., :, None, :, :] @ B[..., None, :, :, :]  # B_i B_j
        tr4 = np.einsum("...ijac,...klca->...ijkl", P, P)
        cyc = sum(
            np.einsum("...ijkl->...i" + "".join(q), tr4) for q in itertools.permutations("jkl")
        )
        yA = np.einsum("...pa,qab->...pqb", y, At)
        yAG = yA @ G[..., None, :, :]
        W = np.einsum("...pqc,...src->...pqrs", yAG, yA)  # y_p A_q G A_r y_s
        D = 2 * (
            np.einsum("...jlik->...ijkl", W)
            + np.einsum("...ljik->...ijkl", W)
            + np.einsum("...jilk->...ijkl", W)
            + np.einsum("...jikl->...ijkl", W)
        )
        return 8 * cyc + 2 * (
            D + np.einsum("...kjil->...ijkl", D) + np.einsum("...jikl->...ijkl", D)
        )

    def d4K(t):
        ok, _, B, _, y, G = derivatives(t)
        return np.where(ok[..., None, None, None, None], fourth(G, B, y), np.nan)

    return MultivariateCumulantGeneratingFunction(
        K=K,
        dK=dK,
        d2K=d2K,
        d3K=d3K,
        d4K=d4K,
        dK0=np.einsum("kii->k", At),
        d2K0=2 * np.einsum("kij,lji->kl", At, At) + a @ a.T,
        d3K0=third(At, a),
        d4K0=fourth(eye, At, a),
        dim=d,
        loc=gamma,
    )


def jensen_multivariate_gamma(a=1, sigma=None, dim=None):
    r"""
    Jensen's multivariate gamma distribution with shape :math:`a` and positive definite
    scale matrix :math:`\Sigma`, with moment generating function, see [1, Section 3.1],

    .. math::
        M(t) = |I - \Sigma T|^{-a}, \qquad T = \text{diag}(t),

    finite where :math:`\Sigma^{-1}-T` is positive definite. For :math:`2a` a positive integer,
    it is the distribution of half the diagonal of a Wishart matrix with :math:`2a` degrees of
    freedom and scale :math:`\Sigma`. The marginals are gamma with shape :math:`a` and scales
    :math:`\Sigma_{ii}`, and :math:`\text{Cov}(X_i, X_j) = a\Sigma_{ij}^2`. In two dimensions it
    is a valid distribution for every :math:`a>0` (Kibble's bivariate gamma), in :math:`d`
    dimensions in general only for :math:`2a\in\{1,\ldots,d-2\}` or :math:`2a>d-2` [3].

    With :math:`S(t) = (\Sigma^{-1}-T)^{-1}`, the derivatives are

    .. math::
        K'_i = aS_{ii}, \qquad K''_{ij} = aS_{ij}^2, \qquad K'''_{ijk} = 2aS_{ij}S_{jk}S_{ki}.

    The domain declared to the cgf is the linear outer bound :math:`t_i < (\Sigma^{-1})_{ii}`, the
    cgf evaluates to NaN where :math:`\Sigma^{-1}-T` is not positive definite. The bound
    :math:`t_i < 1/\Sigma_{ii}` of the marginals is smaller, and :math:`t_i` can exceed it when
    another :math:`t_j` is negative.

    Parameters
    ----------
    a: float
        positive shape parameter
    sigma: matrix
        positive definite scale matrix, defaults to the identity
    dim: int
        dimension, only used when `sigma` is not given, defaults to 2

    References
    ----------
    [1] Butler (2007) - Saddlepoint Approximations with Applications
    [2] Jensen (1970) - The joint distribution of quadratic forms and related distributions
    [3] Kotz, Balakrishnan, Johnson (2000) - Continuous Multivariate distributions. Volume 1
    """
    if not a > 0:
        raise ValueError("a must be positive")
    sigma = np.eye(2 if dim is None else dim) if sigma is None else np.asanyarray(sigma, float)
    if sigma.ndim != 2 or sigma.shape[0] != sigma.shape[1]:
        raise ValueError("sigma must be a square matrix")
    if not np.allclose(sigma, sigma.T) or np.linalg.eigvalsh(sigma).min() <= 0:
        raise ValueError("sigma must be symmetric positive definite")
    dim = sigma.shape[0]
    sigma_inv = np.linalg.inv(sigma)
    logdet_sigma = np.linalg.slogdet(sigma)[1]

    def S(t):
        # (Sigma^{-1} - T)^{-1}, NaN where Sigma^{-1} - T is not positive definite
        t = np.asanyarray(t, float)
        A = sigma_inv - t[..., None, :] * np.eye(dim)
        pd = np.linalg.eigvalsh(A).min(axis=-1) > 0
        A = np.where(pd[..., None, None], A, np.eye(dim))
        return np.where(pd[..., None, None], np.linalg.inv(A), np.nan), A, pd

    def K(t):
        _, A, pd = S(t)
        return np.where(pd, -a * (logdet_sigma + np.linalg.slogdet(A)[1]), np.nan)

    return MultivariateCumulantGeneratingFunction(
        K=K,
        dK=lambda t: a * np.diagonal(S(t)[0], axis1=-2, axis2=-1),
        d2K=lambda t: a * S(t)[0] ** 2,
        d3K=lambda t: 2 * a * np.einsum("...ij,...jk,...ki->...ijk", *[S(t)[0]] * 3),
        d4K=lambda t: 2 * a * _jensen_fourth(S(t)[0]),
        dim=dim,
        domain=Domain(l=np.diag(sigma_inv), dim=dim),
    )


def multinomial(n=1, p=None):
    r"""
    Multinomial distribution with :math:`n` trials and cell probabilities
    :math:`p=(p_1,\ldots,p_k)`, as ``scipy.stats.multinomial(n, p)``.

    The counts sum to :math:`n`, so the cgf describes the first :math:`d=k-1` counts, whose
    covariance is non-singular, see [1, Section 3.1]:

    .. math::
        K(t) = n\log\left(p_k + \sum_{i=1}^{k-1} p_ie^{t_i}\right).

    With :math:`w_i = p_ie^{t_i}/(p_k + \sum_j p_je^{t_j})`, :math:`K'_i=nw_i`,
    :math:`K''_{ij}=n(\delta_{ij}w_i-w_iw_j)`, and the saddle point equation is solved by
    :math:`t_i=\log(x_ip_k/(x_kp_i))` with :math:`x_k=n-\sum_i x_i`. The distribution is a
    lattice distribution with span 1 in every coordinate.

    References
    ----------
    [1] Butler (2007) - Saddlepoint Approximations with Applications
    """
    p = np.full(2, 0.5) if p is None else np.asanyarray(p, float)
    if p.ndim != 1 or len(p) < 2:
        raise ValueError("p must be a vector of at least two probabilities")
    if np.any(p <= 0) or not np.isclose(p.sum(), 1):
        raise ValueError("p must be positive and sum to one")
    if not n > 0:
        raise ValueError("n must be positive")
    dim = len(p) - 1
    logp = np.log(p)
    eye = np.eye(dim)

    def logS(t):
        t = np.asanyarray(t, float)
        z = np.concatenate([logp[:-1] + t, np.broadcast_to(logp[-1], t[..., :1].shape)], -1)
        return logsumexp(z, axis=-1)

    def w(t):
        t = np.asanyarray(t, float)
        return np.exp(logp[:-1] + t - logS(t)[..., None])

    def d2K(t):
        ww = w(t)
        return n * (ww[..., None, :] * eye - ww[..., :, None] * ww[..., None, :])

    def d3K(t):
        ww = w(t)
        d3 = np.einsum("...i,ij,ik->...ijk", ww, eye, eye)
        d2w = np.einsum("...i,...k,ij->...ijk", ww, ww, eye)
        return n * (
            d3
            - d2w
            - np.swapaxes(d2w, -1, -2)
            - np.einsum("...ijk->...kij", d2w)
            + 2 * np.einsum("...i,...j,...k->...ijk", ww, ww, ww)
        )

    def d4K(t):
        # n times the fourth cumulant of the tilted categorical, with outcomes e_1, ..., e_dim
        # and 0 (the last category)
        ww = w(t)
        weights = np.concatenate([ww, 1 - ww.sum(axis=-1, keepdims=True)], axis=-1)
        outcomes = np.vstack([eye, np.zeros(dim)])
        return n * _fourth_cumulant(weights, outcomes - ww[..., None, :])

    def dK_inv(x):
        x = np.asanyarray(x, float)
        xk = n - x.sum(axis=-1, keepdims=True)
        return np.log(x / xk) + logp[-1] - logp[:-1]

    return MultivariateCumulantGeneratingFunction(
        K=lambda t: n * logS(t),
        dK=lambda t: n * w(t),
        dK_inv=dK_inv,
        d2K=d2K,
        d3K=d3K,
        d4K=d4K,
        dim=dim,
    )


def bivariate_poisson(mu=None):
    r"""
    Bivariate Poisson distribution of :math:`(X_1, X_2)=(Y_0+Y_1, Y_0+Y_2)` for independent
    Poisson :math:`Y_i` with means :math:`\mu=(\mu_0,\mu_1,\mu_2)`, see [1, Section 3.1]:

    .. math::
        K(t) = \mu_1(e^{t_1}-1) + \mu_2(e^{t_2}-1) + \mu_0(e^{t_1+t_2}-1).

    The marginals are Poisson with means :math:`\mu_0+\mu_1` and :math:`\mu_0+\mu_2`, and
    :math:`\text{Cov}(X_1,X_2)=\mu_0`. With :math:`a=e^{t_1}` and :math:`b=e^{t_2}`, the saddle
    point equation reduces to the quadratic
    :math:`\mu_0\mu_2b^2+(\mu_1\mu_2+\mu_0(x_1-x_2))b-\mu_1x_2=0` and
    :math:`a=x_1/(\mu_1+\mu_0b)`. The distribution is a lattice distribution with span 1 in
    both coordinates.

    References
    ----------
    [1] Butler (2007) - Saddlepoint Approximations with Applications
    [2] Kocherlakota, Kocherlakota (1992) - Bivariate Discrete Distributions
    """
    mu = np.array([0, 1, 1], float) if mu is None else np.asanyarray(mu, float)
    if mu.shape != (3,):
        raise ValueError("mu must be a vector of length 3")
    if mu[0] < 0:
        raise ValueError("mu[0] must be non-negative")
    if np.any(mu[1:] <= 0):
        raise ValueError("mu[1] and mu[2] must be positive")
    m0, m1, m2 = mu

    def terms(t):
        # The three Poisson terms e^{t1}, e^{t2} and e^{t1 + t2}, weighted by their means
        t = np.asanyarray(t, float)
        return m1 * np.exp(t[..., 0]), m2 * np.exp(t[..., 1]), m0 * np.exp(t[..., 0] + t[..., 1])

    def K(t):
        e1, e2, e0 = terms(t)
        return e1 + e2 + e0 - mu.sum()

    def dK(t):
        e1, e2, e0 = terms(t)
        return np.stack([e1 + e0, e2 + e0], axis=-1)

    def d2K(t):
        e1, e2, e0 = terms(t)
        return np.stack([np.stack([e1, 0 * e1], -1), np.stack([0 * e2, e2], -1)], -2) + e0[
            ..., None, None
        ] * np.ones((2, 2))

    def d3K(t):
        e1, e2, e0 = terms(t)
        val = e0[..., None, None, None] * np.ones((2, 2, 2))
        val[..., 0, 0, 0] += e1
        val[..., 1, 1, 1] += e2
        return val

    def d4K(t):
        e1, e2, e0 = terms(t)
        val = e0[..., None, None, None, None] * np.ones((2, 2, 2, 2))
        val[..., 0, 0, 0, 0] += e1
        val[..., 1, 1, 1, 1] += e2
        return val

    def dK_inv(x):
        x = np.asanyarray(x, float)
        x1, x2 = x[..., 0], x[..., 1]
        B = m1 * m2 + m0 * (x1 - x2)
        b = 2 * m1 * x2 / (B + np.sqrt(B**2 + 4 * m0 * m2 * m1 * x2))
        return np.log(np.stack([x1 / (m1 + m0 * b), b], axis=-1))

    return MultivariateCumulantGeneratingFunction(
        K=K, dK=dK, dK_inv=dK_inv, d2K=d2K, d3K=d3K, d4K=d4K, dim=2
    )


def laplace(loc=0, scale=1):
    r"""
    Laplace (double exponential) distribution with location ``loc`` and scale ``scale``, as
    ``scipy.stats.laplace(loc, scale)``.

    The cgf of the standard Laplace distribution is exact and in closed form,

    .. math::
        K(t) = -\log(1-t^2), \qquad -1<t<1,

    so :math:`|t|<1/\text{scale}` for the scaled variable.

    Parameters
    ----------
    loc : float, optional
        Location, the mean. Default is 0.
    scale : float, optional
        Scale. Default is 1, i.e., variance 2.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, with analytic derivatives and ``dK_inv``.

    See Also
    --------
    asymmetric_laplace, generalized_normal

    References
    ----------
    [1] Kotz, Kozubowski, Podgorski (2001) - The Laplace Distribution and Generalizations
    [2] Butler (2007) - Saddlepoint Approximations with Applications, Section 1.1
    """
    return UnivariateCumulantGeneratingFunction(
        K=lambda t: -np.log(1 - t**2),
        dK=lambda t: 2 * t / (1 - t**2),
        dK_inv=lambda x: x / (1 + np.sqrt(1 + x**2)),
        d2K=lambda t: 2 * (1 + t**2) / (1 - t**2) ** 2,
        d3K=lambda t: 4 * t * (3 + t**2) / (1 - t**2) ** 3,
        d4K=lambda t: 6 / (1 - t) ** 4 + 6 / (1 + t) ** 4,
        domain=Domain(g=-1, l=1),
        loc=loc,
        scale=scale,
    )


def hyperbolic_secant(rho=1, loc=0, scale=1):
    r"""
    Generalized hyperbolic secant distribution with shape ``rho``, location ``loc`` and scale
    ``scale``. The default ``rho=1`` is the hyperbolic secant distribution, with density
    :math:`\operatorname{sech}(x)/\pi`, as ``scipy.stats.hypsecant(loc, scale)``.

    The characteristic function of the standard variable is
    :math:`\operatorname{sech}(\pi t/2)^\rho`, so the cgf is exact and in closed form,

    .. math::
        K(t) = -\rho\log\cos(\pi t/2), \qquad -1<t<1,

    so :math:`|t|<1/\text{scale}` for the scaled variable. The sum of independent variables with
    the same scale is of the same type, and their shapes add: the sum of :math:`n` hyperbolic
    secant variables has ``rho=n``. Where the characteristic function is written as
    :math:`\operatorname{sech}(\theta t)^\rho`, ``scale`` is :math:`2\theta/\pi`.

    Parameters
    ----------
    rho : float, optional
        Shape parameter, positive. Default is 1.
    loc : float, optional
        Location, the mean. Default is 0.
    scale : float, optional
        Scale. Default is 1, i.e., variance :math:`\rho\pi^2/4`.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, with analytic derivatives and ``dK_inv``.

    See Also
    --------
    loggamma : ``loggamma(1) - loggamma(1)`` is the logistic distribution.

    Examples
    --------
    The upper tail at 6, exact :math:`2\arctan(e^{-6})/\pi` = 1.57803e-03:

    >>> import spapprox as spa
    >>> approx = spa.UnivariateSaddlePointApprox(spa.hyperbolic_secant())
    >>> print(f"{approx.cdf(6, tail='upper'):.3e}")
    1.609e-03

    References
    ----------
    [1] Johnson, Kotz, Balakrishnan (1995) - Continuous Univariate Distributions, Volume 2,
        Chapter 23
    """
    for name, value in (("rho", rho), ("scale", scale)):
        if not (value > 0 and np.isfinite(value)):
            raise ValueError(f"{name} should be positive and finite")
    theta = np.pi / 2

    def K(t):
        t = np.abs(t)
        # From the distance to the bound of the domain, where the cosine vanishes
        far = np.log(np.sin(theta * (1 - np.maximum(t, 0.5))))
        near = np.log1p(-(np.sin(theta * np.minimum(t, 0.5)) ** 2)) / 2
        return -rho * np.where(t > 0.5, far, near)

    def tan(t):
        a = np.abs(t)
        far = 1 / np.tan(theta * (1 - np.maximum(a, 0.5)))
        return np.sign(t) * np.where(a > 0.5, far, np.tan(theta * np.minimum(a, 0.5)))

    return UnivariateCumulantGeneratingFunction(
        K=K,
        dK=lambda t: rho * theta * tan(t),
        dK_inv=lambda x: np.arctan(x / (rho * theta)) / theta,
        d2K=lambda t: rho * theta**2 * (1 + tan(t) ** 2),
        d3K=lambda t: 2 * rho * theta**3 * tan(t) * (1 + tan(t) ** 2),
        d4K=lambda t: 2 * rho * theta**4 * (1 + tan(t) ** 2) * (1 + 3 * tan(t) ** 2),
        domain=Domain(g=-1, l=1),
        loc=loc,
        scale=scale,
    )


def half_logistic(loc=0, scale=1):
    r"""
    Half logistic distribution, the distribution of :math:`|Y|` for a standard logistic variable
    :math:`Y`, with location ``loc`` and scale ``scale``, as
    ``scipy.stats.halflogistic(loc, scale)``.

    The cgf of the standard variable is exact, with :math:`\psi` the digamma function,

    .. math::
        K(t) = \log\big(1+t\{\psi(1-t/2)-\psi((1-t)/2)\}\big), \qquad t<1,

    so :math:`t<1/\text{scale}` for the scaled variable. For :math:`t<-19`, where the terms
    cancel, Gauss-Laguerre quadrature of the density is used.

    Parameters
    ----------
    loc : float, optional
        Lower end of the support. Default is 0.
    scale : float, optional
        Scale. Default is 1, i.e., mean :math:`2\log 2` and variance
        :math:`\pi^2/3-4\log^2 2`.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, with derivatives up to the fourth and ``dK_inv``.

    See Also
    --------
    half_normal, folded

    Examples
    --------
    The upper tail of the sum of two half logistic variables at 12, exact 2.60855e-04:

    >>> import spapprox as spa
    >>> approx = spa.UnivariateSaddlePointApprox(spa.half_logistic() + spa.half_logistic())
    >>> print(f"{approx.cdf(12, tail='upper'):.3e}")
    2.613e-04

    References
    ----------
    [1] Johnson, Kotz, Balakrishnan (1995) - Continuous Univariate Distributions, Volume 2,
        Chapter 23
    """
    if not (scale > 0 and np.isfinite(scale)):
        raise ValueError("scale should be positive and finite")

    def cumulant(k):
        def f(t):
            t = np.asarray(t, dtype=float)
            return _half_logistic_cumulants(1 - t.reshape(-1))[k].reshape(t.shape)

        return f

    return UnivariateCumulantGeneratingFunction(
        K=cumulant(0),
        dK=cumulant(1),
        dK_inv=_half_logistic_dK_inv,
        d2K=cumulant(2),
        d3K=cumulant(3),
        d4K=cumulant(4),
        domain=Domain(l=1),
        loc=loc,
        scale=scale,
    )


_LAGUERRE_NODES, _LAGUERRE_WEIGHTS = np.polynomial.laguerre.laggauss(40)


def _half_logistic_cumulants(s, s_max=20):
    r"""
    The standard half logistic cgf and its first four derivatives at :math:`t=1-s`, for a 1-d
    array ``s`` of positive numbers, NaN elsewhere.

    With :math:`d_j` the :math:`j`-th derivative of :math:`\psi(1-t/2)-\psi((1-t)/2)`, those of
    the mgf are :math:`M^{(j)}=td_j+jd_{j-1}`, plus 1 for :math:`j=0`. For large :math:`s` the
    terms cancel. Then :math:`M=\frac2s\int_0^\infty e^{-y}(1+e^{-y/s})^{-2}dy` is the integral
    of a smooth function against :math:`e^{-y}`, and the cumulants are those of the
    Gauss-Laguerre nodes.
    """
    out = np.full((5, s.size), np.nan)
    near = (s > 0) & (s <= s_max)
    if np.any(near):
        u = s[near]
        t = 1 - u
        d = [(-0.5) ** j * (polygamma(j, (1 + u) / 2) - polygamma(j, u / 2)) for j in range(5)]
        M = 1 + t * d[0]
        m1, m2, m3, m4 = ((t * d[j] + j * d[j - 1]) / M for j in range(1, 5))
        out[:, near] = [
            np.log(M),
            m1,
            m2 - m1**2,
            m3 - 3 * m1 * m2 + 2 * m1**3,
            m4 - 4 * m1 * m3 - 3 * m2**2 + 12 * m1**2 * m2 - 6 * m1**4,
        ]
    far = s > s_max
    if np.any(far):
        u = s[far]
        y = _LAGUERRE_NODES
        w = _LAGUERRE_WEIGHTS / (1 + np.exp(-y / u[:, None])) ** 2
        mass = w.sum(axis=1)
        w = w / mass[:, None]
        mean = w @ y
        c2, c3, c4 = (np.sum(w * (y - mean[:, None]) ** k, axis=1) for k in (2, 3, 4))
        out[:, far] = [
            np.log(2 * mass / u),
            mean / u,
            c2 / u**2,
            c3 / u**3,
            (c4 - 3 * c2**2) / u**4,
        ]
    return out


def _half_logistic_dK_inv(x):
    r"""
    The saddle point of the standard half logistic cgf, NaN for :math:`x\leq 0`, by Newton's
    method on :math:`\log K'(1-s)=\log x` in :math:`\log s`. It starts at :math:`s=1/x`, the limit
    at both ends; 8 steps reach machine precision.
    """
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, np.nan)
    ok = (x > 0) & np.isfinite(x)
    target = x[ok]
    if target.size:
        s = 1 / target
        for _ in range(8):
            _, mean, var, *_ = _half_logistic_cumulants(s)
            s = s * np.exp(np.log(mean / target) * mean / (s * var))
        out[ok] = 1 - s
    return out


def asymmetric_laplace(kappa=1, loc=0, scale=1):
    r"""
    Asymmetric Laplace distribution, parametrized as ``scipy.stats.laplace_asymmetric``.

    The standardized density is :math:`e^{-\kappa x}/(\kappa+1/\kappa)` for :math:`x\geq 0`
    and :math:`e^{x/\kappa}/(\kappa+1/\kappa)` for :math:`x<0`, i.e., the distribution of
    :math:`E_1/\kappa-\kappa E_2` for independent standard exponentials :math:`E_1, E_2`. Hence

    .. math::
        K(t) = -\log(1-t/\kappa) - \log(1+\kappa t), \qquad -1/\kappa < t < \kappa.

    For :math:`\kappa=1` it reduces to :func:`laplace`.

    References
    ----------
    [1] Kotz, Kozubowski, Podgorski (2001) - The Laplace Distribution and Generalizations
    """
    if not kappa > 0:
        raise ValueError("kappa must be positive")

    def dK_inv(x, k=kappa):
        # The root in (-1/k, k) of the quadratic obtained by multiplying x = dK(t) by
        # (k - t)(1 + k t); this rationalized form has no removable singularities
        x = np.asanyarray(x)
        A = x * k
        B = 2 * k - x * (k**2 - 1)
        C = -(x * k + k**2 - 1)
        return -2 * C / (B + np.sqrt(B**2 - 4 * A * C))

    return UnivariateCumulantGeneratingFunction(
        K=lambda t, k=kappa: -np.log(1 - t / k) - np.log(1 + k * t),
        dK=lambda t, k=kappa: 1 / (k - t) - k / (1 + k * t),
        dK_inv=dK_inv,
        d2K=lambda t, k=kappa: 1 / (k - t) ** 2 + k**2 / (1 + k * t) ** 2,
        d3K=lambda t, k=kappa: 2 / (k - t) ** 3 - 2 * k**3 / (1 + k * t) ** 3,
        d4K=lambda t, k=kappa: 6 / (k - t) ** 4 + 6 * k**4 / (1 + k * t) ** 4,
        domain=Domain(g=-1 / kappa, l=kappa),
        loc=loc,
        scale=scale,
    )


def generalized_normal(beta=2, loc=0, scale=1):
    r"""
    Generalized normal distribution, parametrized as ``scipy.stats.gennorm``.

    The standardized density is :math:`\beta/(2\Gamma(1/\beta))\exp(-|x|^\beta)`. The moment
    generating function is finite for all :math:`t` when :math:`\beta>1`, but has no closed
    form, so it is evaluated by quadrature, see :func:`asymmetric_generalized_normal`:

    .. math::
        K(t) = \log\frac{\beta}{2\Gamma(1/\beta)}\int e^{tx-|x|^\beta}\,dx.

    For :math:`\beta=1` this is the Laplace distribution, see :func:`laplace`, for
    :math:`\beta=2` a normal distribution with variance :math:`1/2`, see :func:`norm`, and for
    :math:`\beta<1` the moment generating function is infinite for all :math:`t\neq 0`, so no
    saddle point approximation exists.

    References
    ----------
    [1] Nadarajah (2005) - A generalized normal distribution
    """
    if beta == 1:
        return laplace(loc=loc, scale=scale)
    if beta == 2:
        return norm(loc=loc, scale=scale / np.sqrt(2))
    return asymmetric_generalized_normal(beta=beta, sigma=1, loc=loc, scale=scale)


def asymmetric_generalized_normal(beta=2, sigma=None, loc=0, scale=1, kappa=None):
    r"""
    Asymmetric generalized normal (asymmetric exponential power) distribution, with shapes
    :math:`\beta=(\beta_L,\beta_R)` and scales :math:`\sigma=(\sigma_L,\sigma_R)` to the left
    and right of zero. The standardized density is

    .. math::
        f(x) = c\exp\left(-|x/\sigma_L|^{\beta_L}\right) \text{ for } x<0, \qquad
        f(x) = c\exp\left(-(x/\sigma_R)^{\beta_R}\right) \text{ for } x\geq 0,

    with :math:`1/c=\sigma_L\Gamma(1+1/\beta_L)+\sigma_R\Gamma(1+1/\beta_R)`, so the
    density is continuous at zero, and the raw moments are
    :math:`\text{E}X^k=c\left(\sigma_R^{k+1}\Gamma((k+1)/\beta_R)/\beta_R
    +(-1)^k\sigma_L^{k+1}\Gamma((k+1)/\beta_L)/\beta_L\right)`. Scalar `beta` or `sigma`
    apply to both sides; equal sides give :func:`generalized_normal`, and so does the default,
    :math:`\sigma=1`.

    Instead of `sigma`, a skewness :math:`\kappa>0` can be given, which skews the density by
    inverse scale factors as in [2], [3] and in :func:`asymmetric_laplace`. This is
    :math:`\sigma=(\kappa,1/\kappa)`, so with a single shape :math:`\beta`

    .. math::
        f(x) = c\exp\left(-(|x|/\kappa)^\beta\right) \text{ for } x<0, \qquad
        f(x) = c\exp\left(-(\kappa x)^\beta\right) \text{ for } x\geq 0, \qquad
        c = \frac{\beta}{\Gamma(1/\beta)(\kappa+1/\kappa)}.

    Then :math:`P(X<0)=\kappa^2/(1+\kappa^2)`, so :math:`\kappa>1` makes the left side the wider
    one; the skewness :math:`\gamma` of [2] is :math:`1/\kappa`. Conversely, `sigma` with scale
    one is :math:`\kappa=\sqrt{\sigma_L/\sigma_R}` with scale :math:`\sqrt{\sigma_L\sigma_R}`.
    Two shapes can be combined with `kappa`, but then :math:`P(X<0)` depends on them as well.

    In general, the cgf has no closed form and is evaluated by quadrature of the exponentially
    tilted density; its derivatives are the mean, variance, third central moment and fourth
    cumulant of that density. The quadrature is a fixed double exponential rule around the mode of the tilted
    density, vectorized over :math:`t`, accurate to about :math:`10^{-10}`, see
    :func:`_gn_half_line`. With both shapes two (the split normal), the tilted density is a mixture of two
    half normals, with :math:`N(t\sigma_R^2/2,\sigma_R^2/2)` truncated to :math:`x\geq 0` and
    :math:`N(t\sigma_L^2/2,\sigma_L^2/2)` truncated to :math:`x<0`, which gives the exact cgf

    .. math::
        K(t) = \log c + \log\left(\sigma_R J(t\sigma_R) + \sigma_L J(-t\sigma_L)\right),
        \qquad J(s) = \int_0^\infty e^{sy-y^2}dy = \sqrt{\pi}e^{s^2/4}\Phi(s/\sqrt{2}),

    and its derivatives from the moments of the truncated normals.
    A side with shape above one leaves the cgf finite in that direction, a side with shape one
    bounds the domain, :math:`t<1/\sigma_R` or :math:`t>-1/\sigma_L`. Shapes below one make the
    cgf infinite on that side, so no saddle point approximation exists. With both shapes one,
    this is :func:`asymmetric_laplace` with :math:`\kappa=\sqrt{\sigma_L/\sigma_R}` and scale
    :math:`\sqrt{\sigma_L\sigma_R}`, which is returned instead.

    References
    ----------
    [1] Zhu, Zinde-Walsh (2009) - Properties and estimation of asymmetric exponential power
        distribution
    [2] Fernandez, Steel (1998) - On Bayesian modeling of fat tails and skewness
    [3] Ayebo, Kozubowski (2003) - An asymmetric generalization of Gaussian and Laplace laws
    """
    if kappa is not None:
        if sigma is not None:
            raise ValueError("Specify either sigma or kappa, not both")
        if not (np.ndim(kappa) == 0 and 0 < kappa < np.inf):
            raise ValueError("kappa must be a positive number")
        sigma = (kappa, 1 / kappa)
    elif sigma is None:
        sigma = 1
    bl, br = np.broadcast_to(np.asanyarray(beta, float), 2)
    sl, sr = np.broadcast_to(np.asanyarray(sigma, float), 2)
    if not (bl >= 1 and br >= 1):
        raise ValueError("beta must be at least 1, otherwise the cgf is infinite on that side")
    if not (sl > 0 and sr > 0):
        raise ValueError("sigma must be positive")
    if bl == 1 and br == 1:
        return asymmetric_laplace(kappa=np.sqrt(sl / sr), loc=loc, scale=scale * np.sqrt(sl * sr))
    lognorm = -np.log(sl * np.exp(gammaln(1 + 1 / bl)) + sr * np.exp(gammaln(1 + 1 / br)))
    k = np.arange(1, 5)
    raw = np.exp(lognorm) * (
        sr ** (k + 1) * np.exp(gammaln((k + 1) / br)) / br
        + (-1) ** k * sl ** (k + 1) * np.exp(gammaln((k + 1) / bl)) / bl
    )
    cumulants = dict(
        dK0=raw[0],
        d2K0=raw[1] - raw[0] ** 2,
        d3K0=raw[2] - 3 * raw[0] * raw[1] + 2 * raw[0] ** 3,
        d4K0=raw[3]
        - 4 * raw[2] * raw[0]
        - 3 * raw[1] ** 2
        + 12 * raw[1] * raw[0] ** 2
        - 6 * raw[0] ** 4,
    )
    if bl == 2 and br == 2:
        return _split_normal(sl, sr, lognorm, cumulants, loc=loc, scale=scale)

    last = {}

    def tilted(t):
        # K, dK, d2K, d3K, d4K at once, as the log mass, mean, variance, third central moment
        # and fourth cumulant of the tilted density; the last call is cached as K, dK, ... are
        # called with the same t
        t = np.asanyarray(t, float)
        key = (t.shape, t.tobytes())
        if last.get("key") != key:
            val = _gn_tilted(t.ravel(), bl, br, sl, sr)
            last.update(key=key, val=[v.reshape(t.shape) for v in val])
        return last["val"]

    def moment(i):
        return lambda t: tilted(t)[i] + (lognorm if i == 0 else 0)

    return UnivariateCumulantGeneratingFunction(
        K=moment(0),
        dK=moment(1),
        d2K=moment(2),
        d3K=moment(3),
        d4K=moment(4),
        **cumulants,
        domain=Domain(g=-1 / sl if bl == 1 else None, l=1 / sr if br == 1 else None),
        loc=loc,
        scale=scale,
    )


def _gn_half_line(tau, b, s):
    r"""
    Nodes for the integrals of :math:`y^k e^{f(y)}` over :math:`y\geq 0`, with the log of the
    tilted generalized normal density :math:`f(y)=\tau y-(y/s)^b`, :math:`b\geq 1`, for an array
    of tilts :math:`\tau`, see :func:`_gn_tilted`.

    The integral is split at the mode :math:`y^*` of :math:`f`. Beyond the mode, the distance
    :math:`\delta=y-y^*` runs over an exp-sinh rule, :math:`\delta=d e^{\pi\sinh(\tau_j)/2}`,
    with :math:`d` where :math:`f` dropped by one from its maximum. Before the mode,
    :math:`\delta=y^*-y=y^*\operatorname{expit}(\pi\sinh(\tau_j)/2-\log(y^*/d))`, which
    starts as the same exp-sinh rule and clusters double exponentially at the kink
    :math:`y=0`. Both are trapezoidal rules in :math:`\tau_j`, with the step decreasing in
    :math:`b`, as :math:`e^{-(\delta/d)^b}` is analytic in a strip of width
    :math:`\propto 1/b` in :math:`\log\delta`.

    Returns the mode :math:`y^*`, the maximum :math:`f(y^*)`, the scale :math:`d`, and per
    tilt (rows) and node (columns) the offset :math:`y-y^*`, :math:`f(y)-f(y^*)` and the weight.
    """
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        if b == 1:
            ystar = np.zeros_like(tau)
        else:
            ystar = np.where(tau > 0, s * (np.maximum(tau, 0) * s / b) ** (1 / (b - 1)), 0.0)
        inner = ystar > 0
        A = (ystar / s) ** b
        c = tau * ystar - A

        def drop(delta, r, log1pr):
            # f(y*) - f(y* + delta) >= 0, with r = delta / y* on the interior mode rows,
            # as A (b r - (1 + r)^b + 1) avoids cancelling the large terms tau y and (y / s)^b
            interior = -A[:, None] * (b * r - np.expm1(b * log1pr))
            boundary = -tau[:, None] * delta + (np.abs(delta) / s) ** b
            return np.where(inner[:, None], interior, boundary)

        def drop_right(delta):
            r = delta / ystar[:, None]
            return drop(delta, r, np.log1p(r))

        def drop_left(delta):
            r = -delta / ystar[:, None]
            return drop(delta, r, np.log1p(r))

        def scale(dropfun, hi):
            # Bisection in log(delta) for drop(delta) = 1, between hi e^-60 and hi; drop is
            # monotone on each side of the mode, as f is concave
            lo_, hi_ = np.log(hi) - 60, np.log(hi)
            for _ in range(14):
                mid = (lo_ + hi_) / 2
                big = dropfun(np.exp(mid)[:, None])[:, 0] > 1
                hi_, lo_ = np.where(big, mid, hi_), np.where(big, lo_, mid)
            return np.exp(hi_)

        if b == 1:
            dr = 1 / (1 / s - tau)
        else:
            dr = scale(drop_right, 1e13 * (s + ystar))
        dl = np.where(inner, np.minimum(scale(drop_left, ystar), ystar), 1.0)

        h = 1 / (8 * np.ceil(max(2, b)))
        tj = np.arange(-3.5, 3.5 + h / 2, h)
        z = np.pi / 2 * np.sinh(tj)
        dz = np.pi / 2 * np.cosh(tj) * h
        # Right of the mode
        dright = dr[:, None] * np.exp(z)
        wright = dright * dz
        lright = -drop_right(dright)
        # Left of the mode, with p = delta / y* and 1 - p = y / y*
        q = z - np.log(ystar / dl)[:, None]
        p = expit(q)
        dleft = ystar[:, None] * p
        wleft = ystar[:, None] * p * expit(-q) * dz
        lleft = A[:, None] * (-b * p - np.expm1(b * log_expit(-q)))
        wleft = np.where(inner[:, None], wleft, 0.0)
        lleft = np.where(inner[:, None], lleft, -np.inf)
    return (
        ystar,
        c,
        dr,
        np.hstack([dright, -dleft]),
        np.hstack([lright, lleft]),
        np.hstack([wright, wleft]),
    )


def _gn_tilted(t, bl, br, sl, sr):
    r"""
    Log mass (without the normalizing constant), mean, variance, third central moment and
    fourth cumulant of the tilted asymmetric generalized normal density, see
    :func:`asymmetric_generalized_normal`, for a 1-d array ``t``, by fixed double exponential
    quadrature, see :func:`_gn_half_line`. The two sides of zero are half lines with tilts
    :math:`t` and :math:`-t`. The moments are taken about the mode and in units of the width of
    the tilted density, to keep them of order one.
    """
    yr, cr, dr, ur, lr, wr = _gn_half_line(t, br, sr)
    yl, cl, dl, ul, ll, wl = _gn_half_line(-t, bl, sl)
    C = np.maximum(cr, cl)
    xref = np.where(yr > 0, yr, -yl)
    D = np.where(yr > 0, dr, np.where(yl > 0, dl, np.maximum(dr, dl)))[:, None]
    # x - xref, exact on the side of the mode
    zr = np.where((yr > 0)[:, None], ur, (yr - xref)[:, None] + ur) / D
    zl = np.where((yl > 0)[:, None], -ul, -(yl + xref)[:, None] - ul) / D
    with np.errstate(over="ignore", invalid="ignore"):
        er = np.where(wr > 0, wr * np.exp(lr + (cr - C)[:, None]), 0.0)
        el = np.where(wl > 0, wl * np.exp(ll + (cl - C)[:, None]), 0.0)
    mom = np.array([(er * zr**k).sum(1) + (el * zl**k).sum(1) for k in range(5)])
    m1, m2, m3, m4 = mom[1:] / mom[0]
    D = D[:, 0]
    var = m2 - m1**2
    return (
        C + np.log(mom[0]),
        xref + D * m1,
        D**2 * var,
        D**3 * (m3 - 3 * m1 * m2 + 2 * m1**3),
        D**4 * (m4 - 4 * m1 * m3 + 6 * m1**2 * m2 - 3 * m1**4 - 3 * var**2),
    )


def _split_normal(sl, sr, lognorm, cumulants, loc=0, scale=1):
    """
    Exact cgf of the split normal, see :func:`asymmetric_generalized_normal` with both shapes
    two: the tilted density is a mixture of two truncated normals.
    """

    def logJ(s):
        return 0.5 * np.log(np.pi) + s**2 / 4 + log_ndtr(s / np.sqrt(2))

    def half(t, sigma):
        # Mean, variance, third and fourth central moment of N(t sigma^2 / 2, sigma^2 / 2)
        # truncated to x >= 0, with lambda the inverse Mills ratio at the truncation point alpha
        sd = sigma / np.sqrt(2)
        alpha = -t * sigma**2 / 2 / sd
        lam = np.exp(-(alpha**2) / 2 - 0.5 * np.log(2 * np.pi) - log_ndtr(-alpha))
        return (
            t * sigma**2 / 2 + sd * lam,
            sd**2 * (1 + alpha * lam - lam**2),
            sd**3 * lam * (alpha**2 - 1 - 3 * alpha * lam + 2 * lam**2),
            sd**4
            * (
                3
                + lam * (alpha**3 + 3 * alpha)
                - lam**2 * (4 * alpha**2 + 2)
                + 6 * alpha * lam**3
                - 3 * lam**4
            ),
        )

    def parts(t):
        t = np.asanyarray(t, float)
        lr, ll = np.log(sr) + logJ(t * sr), np.log(sl) + logJ(-t * sl)
        logM = np.logaddexp(lr, ll)
        wr, wl = np.exp(lr - logM), np.exp(ll - logM)
        mr, vr, cr, qr = half(t, sr)
        ml, vl, cl, ql = half(-t, sl)
        ml, cl = -ml, -cl  # reflect the right half of -X to the left half of X
        m = wr * mr + wl * ml
        dr, dl = mr - m, ml - m
        v = wr * (vr + dr**2) + wl * (vl + dl**2)
        c3 = wr * (cr + 3 * vr * dr + dr**3) + wl * (cl + 3 * vl * dl + dl**3)
        c4 = wr * (qr + 4 * cr * dr + 6 * vr * dr**2 + dr**4) + wl * (
            ql + 4 * cl * dl + 6 * vl * dl**2 + dl**4
        )
        return lognorm + logM, m, v, c3, c4 - 3 * v**2

    return UnivariateCumulantGeneratingFunction(
        K=lambda t: parts(t)[0],
        dK=lambda t: parts(t)[1],
        d2K=lambda t: parts(t)[2],
        d3K=lambda t: parts(t)[3],
        d4K=lambda t: parts(t)[4],
        **cumulants,
        loc=loc,
        scale=scale,
    )


def half_normal(scale=1):
    r"""
    Half normal distribution, the distribution of :math:`|X|` for a normal variable :math:`X`
    with mean zero and standard deviation ``scale``, as ``scipy.stats.halfnorm(scale=scale)``.

    The cgf is exact, with :math:`\Phi` the standard normal cdf,

    .. math::
        K(t) = \log 2 + t^2/2 + \log\Phi(t),

    finite for all :math:`t`. For :math:`t<-15`, where the terms cancel, the asymptotic series
    of :math:`\Phi` is used.

    See Also
    --------
    folded, two_piece
    """

    def terms(t):
        t = np.asanyarray(t, float)
        far = t < -15
        s = np.where(far, 0, t)
        r = np.exp(-(s**2) / 2 - 0.5 * np.log(2 * np.pi) - log_ndtr(s))
        d2 = 1 - r * (s + r)
        val = [
            np.log(2) + s**2 / 2 + log_ndtr(s),
            s + r,
            d2,
            r * (s**2 - 1 + 3 * s * r + 2 * r**2),
            r * (3 * s - s**3 - r * (7 * s**2 - 4) - 12 * s * r**2 - 6 * r**3),
        ]
        # K = log(2 / sqrt(2 pi)) - log(a) + sum_n c_n a^(-2n), a = -t
        a = np.where(far, -t, 1)
        c = np.array([1, 5, 37, 353, 4081, 55205, 854197, 14876033]) / np.arange(1, 9)
        for k in range(5):
            lead = 0.5 * np.log(2 / np.pi) - np.log(a) if k == 0 else factorial(k - 1) / a**k
            tail = sum(
                (-1) ** n * cn * poch(2 * n, k) * a ** (-2.0 * n - k) for n, cn in enumerate(c, 1)
            )
            val[k] = np.where(far, lead + tail, val[k])
        return val

    return UnivariateCumulantGeneratingFunction(
        K=lambda t: terms(t)[0],
        dK=lambda t: terms(t)[1],
        d2K=lambda t: terms(t)[2],
        d3K=lambda t: terms(t)[3],
        d4K=lambda t: terms(t)[4],
        scale=scale,
    )


def folded(dist, rate=None):
    r"""
    Distribution of :math:`|X|`, the positive half of any distribution that is symmetric around
    zero, from its density :math:`f`.

    The cgf is computed by quadrature,

    .. math::
        K(t) = \log\left(2\int_0^\infty e^{tx}f(x)\,dx\right),

    and its derivatives are the cumulants of the tilted density. As in
    :func:`asymmetric_generalized_normal`, the integral is split at the mode of the tilted
    density with a double exponential rule on either side. The step is halved until the result
    settles, with a warning if it does not.

    The cgf is finite for :math:`t` below the exponential decay rate of the tail,
    :math:`\lambda=\lim_{x\to\infty}-\log f(x)/x`. With heavier than exponential tails, such as
    those of Student's t distribution, :math:`\lambda=0` and there is no saddle point
    approximation.

    Parameters
    ----------
    dist : frozen continuous scipy.stats distribution or callable
        The symmetric distribution, or its log density: a vectorized function on the whole
        real line that integrates to one.
    rate : float, optional
        The decay rate :math:`\lambda` of the tail, ``np.inf`` if it is lighter than
        exponential. By default it is determined from the log density far into the tail. This
        needs a log density that does not underflow there. If it does, as when it is computed as
        the log of the density, and the rate is not clear, an exception asks for `rate`.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf of :math:`|X|`.

    Raises
    ------
    ValueError
        If the density is not symmetric around zero or does not integrate to one, or if its
        tail is too heavy or its decay rate cannot be determined.

    See Also
    --------
    half_normal, two_piece

    Examples
    --------
    >>> import scipy.stats as sps
    >>> import spapprox as spa
    >>> cgf = spa.folded(sps.laplace())  # the exponential distribution
    >>> round(float(cgf.K(0.5)), 8), round(float(spa.exponential().K(0.5)), 8)
    (0.69314718, 0.69314718)
    """
    if hasattr(dist, "logpdf"):
        logpdf, end = dist.logpdf, float(dist.support()[1])
    elif callable(dist):
        logpdf, end = dist, np.inf
    else:
        raise TypeError("dist should be a continuous scipy.stats distribution or a log density")

    def logf(x):
        with np.errstate(all="ignore"):
            val = np.asarray(logpdf(x), float)
        return np.where(np.isnan(val), -np.inf, val)

    # The scale of the distribution, as the mode of log|X|
    grid = np.logspace(-100, 100, 4001)
    grid = grid[grid < end]
    width = grid[np.argmax(np.log(grid) + logf(grid))]
    x = width * np.array([0.1, 0.3, 0.6, 1, 1.5, 2.5])
    x = x[x < end]
    if not np.allclose(logf(x), logf(-x), rtol=1e-6, atol=1e-6):
        raise ValueError("The density should be symmetric around zero")
    if np.isfinite(end):
        rate = np.inf
    elif rate is None:
        rate = _tail_rate(logf, width)
    if not rate > 0:
        raise ValueError(
            "The tail is heavier than exponential, so the cgf is infinite and no saddle point "
            "approximation exists"
        )

    if np.isfinite(rate):
        # Where the density underflows, continue its log with the slope of the tail
        y = width * np.logspace(0, 11, 2000)
        fy = logf(y)
        if not np.all(np.isfinite(fy)):
            y0 = y[np.isfinite(fy) & (fy > -600)][-1]
            f0, logf_raw = logf(y0), logf

            def logf(x):
                return np.where(x > y0, f0 - rate * (x - y0), logf_raw(np.minimum(x, y0)))

    cache = {}

    def tilted(t):
        # All derivatives at once. The last few calls are cached, as K, dK, ... share the same
        # t, and the two sides in two_piece call this with a t each
        t = np.asanyarray(t, float)
        key = (t.shape, t.tobytes())
        val = cache.get(key)
        if val is None:
            val = [v.reshape(t.shape) for v in _folded_tilted(t.ravel(), logf, width, end, rate)]
            while len(cache) >= 8:
                cache.pop(next(iter(cache)), None)
            cache[key] = val
        return val

    if not np.abs(tilted(0.0)[0] + np.log(2)) < 1e-6:
        raise ValueError(
            "The density does not integrate to one, or is too irregular for the quadrature"
        )
    return UnivariateCumulantGeneratingFunction(
        K=lambda t: tilted(t)[0] + np.log(2),
        dK=lambda t: tilted(t)[1],
        d2K=lambda t: tilted(t)[2],
        d3K=lambda t: tilted(t)[3],
        d4K=lambda t: tilted(t)[4],
        domain=Domain(l=rate if np.isfinite(rate) else None),
    )


def _tail_rate(logf, width):
    """
    Exponential decay rate of a density from the slope of its log far into the tail: infinite if
    the slope keeps increasing, zero if it keeps decreasing. See :func:`folded`.
    """
    x = width * np.array([1e8, 1e10])
    f1, f2 = logf(x), logf(2 * x)
    if not np.all(np.isfinite([f1, f2])):
        # Either log f overflows, in a very light tail, or f underflows
        y = width * np.logspace(0, 11, 2000)
        fy = logf(y)
        y, fy = y[np.isfinite(fy)], fy[np.isfinite(fy)]
        if np.min(fy, initial=0) < -1e100:
            return np.inf
        # Before the underflow only a clear answer counts: a slope that is constant up to
        # rounding, or one that clearly increases
        x = y[-1] * np.array([0.2, 0.4])
        slope = (logf(x) - logf(2 * x)) / x
        if slope[0] > 0 and abs(slope[1] / slope[0] - 1) < 1e-10:
            return slope[1]
        if slope[0] > 0 and slope[1] > 1.1 * slope[0]:
            return np.inf
        raise ValueError(
            "The log density underflows, so the decay rate of its tail cannot be determined: "
            "specify rate, or an accurate log density"
        )
    slope = (f1 - f2) / x
    if not np.all(slope > 0) or slope[1] < slope[0] * (1 - 1e-3):
        return 0.0
    return np.inf if slope[1] > slope[0] * (1 + 1e-3) else slope[1]


def _folded_tilted(t, logf, width, end, rate, rtol=1e-9):
    r"""
    Log mass, mean, variance, third central moment and fourth cumulant of the density
    proportional to :math:`e^{tx}f(x)` on :math:`0<x<` ``end``, for a 1-d array ``t``, see
    :func:`folded`.
    """
    t = t[:, None]
    below_end = np.nextafter(end, 0)

    def g(y):
        return t * y + logf(np.minimum(y, below_end))

    # The mode, from a grid refined between the neighbours of its maximum
    if np.isfinite(end):
        u = np.linspace(-30, 30, 601)
        grid = end * expit(u)
        grid = grid[grid < end]
    else:
        grid = width * np.logspace(-12, 12, 961)
    n = len(grid)
    i = np.argmax(g(grid[None, :]), axis=1)
    lo, hi = np.log(grid[np.maximum(i - 1, 0)]), np.log(grid[np.minimum(i + 1, n - 1)])
    rows, frac = np.arange(len(t)), np.linspace(0, 1, 17)
    for _ in range(6):
        u = lo[:, None] + (hi - lo)[:, None] * frac
        j = np.argmax(g(np.exp(u)), axis=1)
        lo, hi = u[rows, np.maximum(j - 1, 0)], u[rows, np.minimum(j + 1, 16)]
    first = i == 0
    mode = np.where(first, 0.0, np.exp((lo + hi) / 2))[:, None]
    top = g(np.where(first, grid[0], mode[:, 0])[:, None])
    left, right = mode, end - mode

    def drop_scale(sign, length):
        # Distance from the mode where the log density dropped by one, by repeated subdivision
        hi = np.log(np.minimum(np.maximum(length, 1e-300), 1e13 * (width + mode)))
        lo = hi - 80
        for _ in range(4):
            u = lo + (hi - lo) * frac
            big = top - g(mode + sign * np.exp(u)) > 1
            big[:, -1] = True
            j = np.maximum(np.argmax(big, axis=1), 1)
            lo, hi = u[rows, j - 1][:, None], u[rows, j][:, None]
        return np.exp(hi)

    dr, dl = drop_scale(1, right), drop_scale(-1, left)
    D = np.where(first[:, None], dr, np.maximum(dr, dl))

    def piece(sign, d, length, z, dz):
        # Offsets from the mode, times the density relative to its maximum and the weights
        if np.all(np.isinf(length)):
            delta = d * np.exp(z)
            w = delta * dz
        else:
            q = z - np.log(np.maximum(length, 1e-300) / d)
            delta = length * expit(q)
            w = delta * expit(-q) * dz
        with np.errstate(over="ignore", invalid="ignore"):
            e = np.where(w > 0, w * np.exp(g(mode + sign * delta) - top), 0.0)
            return sign * delta / D, np.where(np.isfinite(e), e, 0.0)

    def cumulants(x, e):
        m0 = e.sum(1)
        with np.errstate(over="ignore", invalid="ignore"):
            m1, m2, m3, m4 = (np.where(e > 0, e * x**k, 0.0).sum(1) / m0 for k in range(1, 5))
        var = m2 - m1**2
        c4 = m4 - 4 * m1 * m3 + 6 * m1**2 * m2 - 3 * m1**4
        return np.array([np.log(m0), m1, var, m3 - 3 * m1 * m2 + 2 * m1**3, c4 - 3 * var**2])

    for h in [1 / 16, 1 / 32, 1 / 64, 1 / 128, 1 / 256]:
        tj = np.arange(-round(3.5 / h), round(3.5 / h) + 1) * h
        z, dz = np.pi / 2 * np.sinh(tj), np.pi / 2 * np.cosh(tj) * h
        xr, er = piece(1, dr, right, z, dz)
        xl, el = piece(-1, dl, left, z, dz)
        x, e = np.hstack([xr, xl]), np.hstack([er, el])
        val = cumulants(x, e)
        # Every other node is the rule with twice the step
        half = np.r_[np.arange(0, len(tj), 2), len(tj) + np.arange(0, len(tj), 2)]
        error = np.abs(val - cumulants(x[:, half], 2 * e[:, half]))
        settled = np.all(error <= rtol * (1 + np.abs(val)), axis=0)
        if np.all(settled):
            break
    # Next to the end of the domain rounding dominates, but there root finders only probe the
    # limit of K'
    settled |= t[:, 0] > rate * (1 - 1e-5)
    if not np.all(settled):
        warnings.warn(
            f"The quadrature of the cgf did not settle, estimated error "
            f"{np.max(error[:, ~settled]):.1e}"
        )
    D = D[:, 0]
    return [
        top[:, 0] + val[0],
        mode[:, 0] + D * val[1],
        D**2 * val[2],
        D**3 * val[3],
        D**4 * val[4],
    ]


def two_piece(dist, kappa=1, loc=0, scale=1, rate=None):
    r"""
    Skewed version of any distribution that is symmetric around zero, by inverse scale factors
    left and right of its center [1].

    With :math:`f` the symmetric density, the standardized density is

    .. math::
        \frac{2}{\kappa+1/\kappa}f(x/\kappa) \text{ for } x<0, \qquad
        \frac{2}{\kappa+1/\kappa}f(\kappa x) \text{ for } x\geq 0,

    the convention of :func:`asymmetric_laplace`, which is the special case of the Laplace
    distribution. So :math:`P(X<0)=\kappa^2/(1+\kappa^2)`, :math:`\kappa>1` makes the left side
    the wider one, and the skewness :math:`\gamma` of [1] is :math:`1/\kappa`.

    This is a :func:`mixture`: with :math:`Y` the absolute value of the symmetric variable, it
    is :math:`-\kappa Y` with probability :math:`\kappa^2/(1+\kappa^2)` and :math:`Y/\kappa`
    otherwise. Hence the cgf of :math:`Y` is all that is needed. The cgf of the symmetric
    variable itself is not enough, as it does not separate the two sides.

    Parameters
    ----------
    dist : frozen continuous scipy.stats distribution, callable or \
            UnivariateCumulantGeneratingFunction
        The symmetric distribution or its log density, see :func:`folded`, or the cgf of the
        absolute value :math:`Y`, such as :func:`half_normal` or :func:`exponential`.
    kappa : float, optional
        Skewness, positive. Default is 1, the symmetric distribution.
    loc, scale : float, optional
        Location, the point where the two sides meet, and scale. Default is 0 and 1.
    rate : float, optional
        Exponential decay rate of the tail of the symmetric density, see :func:`folded`.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf of the skewed distribution.

    See Also
    --------
    asymmetric_laplace, asymmetric_generalized_normal, folded, half_normal

    Examples
    --------
    A skewed logistic distribution, and the sum of ten independent copies:

    >>> import scipy.stats as sps
    >>> import spapprox as spa
    >>> cgf = spa.two_piece(sps.logistic(), kappa=1.5)
    >>> total = spa.univariate_sample_mean(10 * cgf, 10)

    The skewed normal distribution, exact:

    >>> cgf = spa.two_piece(spa.half_normal(), kappa=1.5)

    References
    ----------
    [1] Fernandez, Steel (1998) - On Bayesian modeling of fat tails and skewness
    """
    if not (np.ndim(kappa) == 0 and 0 < kappa < np.inf):
        raise ValueError("kappa must be a positive number")
    if isinstance(dist, UnivariateCumulantGeneratingFunction):
        if rate is not None:
            raise ValueError("rate only applies to a distribution or a log density")
        half = dist
        # K'(t) is the mean of a tilted, still positive, variable
        if not half.dK(-10 / half.std) > 0:
            raise ValueError(
                "The cgf should be that of the absolute value of the symmetric variable, not "
                "of the variable itself"
            )
    else:
        half = folded(dist, rate=rate)
    p = kappa**2 / (1 + kappa**2)
    return scale * mixture([-kappa * half, (1 / kappa) * half], [p, 1 - p]) + loc


def univariate_sample_mean(cgf, sample_size):
    r"""
    Cumulant generating function of the sample mean of i.i.d. copies of a random variable.

    Given :math:`n` i.i.d. random variables :math:`X_1, \ldots, X_n` with
    cumulant generating function :math:`K`, the cumulant generating function
    of the sample mean :math:`\bar{X}` is given by

    .. math::
        K_{\bar{X}}(t) = \sum_{i=1}^n K(t/n) = n K(t/n),

    which is finite for :math:`t/n` in the domain of :math:`K`. The derivatives and
    ``dK_inv`` follow from those of ``cgf``: :math:`K_{\bar{X}}'(t)=K'(t/n)` and
    :math:`(K_{\bar{X}}')^{-1}(x)=n(K')^{-1}(x)`.

    Parameters
    ----------
    cgf : UnivariateCumulantGeneratingFunction
        The cgf :math:`K` of a single observation.
    sample_size : int
        The sample size :math:`n`, a positive integer.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf of :math:`\bar{X}`.

    Examples
    --------
    >>> import spapprox as spa
    >>> cgf = spa.univariate_sample_mean(spa.exponential(), 10)  # gamma(a=10, scale=0.1)
    >>> round(float(cgf.d2K0), 6)
    0.1

    See ``examples/example_parametric_bootstrap.py`` and
    ``examples/example_nonparametric_bootstrap.py``, and
    :class:`~spapprox.UnivariateSaddlePointApproxMean`.

    References
    ----------
    [1] Daniels (1954) - Saddlepoint approximations in statistics
    [2] Butler (2007) - Saddlepoint Approximations with Applications, Section 3.1
    """
    if not isinstance(cgf, UnivariateCumulantGeneratingFunction):
        raise TypeError("cgf should be a UnivariateCumulantGeneratingFunction")
    if not isinstance(sample_size, int) or sample_size <= 0:
        raise ValueError("sample_size should be a positive integer")
    return UnivariateCumulantGeneratingFunction(
        lambda t, n=sample_size, cgf=cgf: n * cgf.K(t / n),
        dK=lambda t, n=sample_size, cgf=cgf: cgf.dK(t / n),
        dK_inv=lambda x, n=sample_size, cgf=cgf: n * cgf.dK_inv(x),
        d2K=lambda t, n=sample_size, cgf=cgf: cgf.d2K(t / n) / n,
        d3K=lambda t, n=sample_size, cgf=cgf: cgf.d3K(t / n) / n**2,
        d4K=lambda t, n=sample_size, cgf=cgf: cgf.d4K(t / n) / n**3,
        domain=cgf.domain.mul(sample_size / cgf.scale),
    )


def mixture(cgfs, weights):
    r"""
    Cumulant generating function of a finite mixture.

    With probability :math:`p_i` the variable :math:`X` is drawn from the distribution with
    cgf :math:`K_i`, so its moment generating function is :math:`\sum_ip_ie^{K_i(t)}` and

    .. math::
        K(t) = \log\sum_{i=1}^k p_i e^{K_i(t)},

    finite where all :math:`K_i` are. The derivatives up to the fourth are analytic, by the
    law of total cumulance: with the tilted weights :math:`w_i(t)=p_ie^{K_i(t)-K(t)}`,
    :math:`K'(t)=\sum_iw_i(t)K_i'(t)`, and so on. No ``dK_inv``: the saddle point equation is
    solved numerically.

    The cgf is exact, but a single draw from a mixture is far from normal, and the saddle point
    approximation of :math:`K` can be poor: for a scale mixture of normals it is about 20% low
    at the peak, and with well separated components it misses the trough between the modes.
    For the mixture itself, mix the approximations of the components instead, with
    :class:`~spapprox.MixtureSaddlePointApprox`. The mixture cgf is meant for further algebra:
    the sum or mean of i.i.d. mixture variables, a regime model aggregated over periods, a
    compound sum with mixture severities.

    The components can also be random vectors of the same dimension, e.g., a regime model for a
    vector of returns: a multivariate mixture, whose components are dependent through the
    regime even if they are independent within each.

    Parameters
    ----------
    cgfs : sequence of UnivariateCumulantGeneratingFunction or \
            MultivariateCumulantGeneratingFunction
        The cgfs :math:`K_i` of the components, all univariate or all multivariate with the
        same dimension.
    weights : array_like
        The mixing probabilities :math:`p_i`, positive and summing to one.

    Returns
    -------
    UnivariateCumulantGeneratingFunction or MultivariateCumulantGeneratingFunction
        The cgf of the mixture.

    Examples
    --------
    A scale mixture of normals, and the mean of 20 i.i.d. copies:

    >>> import spapprox as spa
    >>> cgf = spa.mixture([spa.norm(scale=1), spa.norm(scale=3)], [0.8, 0.2])
    >>> round(float(cgf.d2K0), 6)
    2.6
    >>> mean20 = spa.univariate_sample_mean(cgf, 20)

    Two assets, independent in both regimes, with a negative mean in the second:

    >>> calm = spa.multivariate_norm(loc=[1.0, 1.0], scale=[1.0, 1.0])
    >>> crisis = spa.multivariate_norm(loc=[-4.0, -4.0], scale=[3.0, 3.0])
    >>> cgf = spa.mixture([calm, crisis], [0.8, 0.2])
    >>> cgf.cov.round(6).tolist()
    [[6.6, 4.0], [4.0, 6.6]]

    References
    ----------
    [1] Butler (2007) - Saddlepoint Approximations with Applications
    [2] Kuonen (2001) - Computer-intensive statistical methods: saddlepoint approximations
        with applications in bootstrap and robust inference, EPFL thesis 2449, section 5.2
    """
    return _mixture(cgfs, weights)


def compound(count, severity, given_positive=False, p0=None):
    r"""
    Cumulant generating function of a compound (random) sum
    :math:`S=Y_1+\cdots+Y_N`, with :math:`Y_1,Y_2,\ldots` i.i.d. and independent of the count
    :math:`N`.

    Conditioning on :math:`N` gives :math:`E[e^{tS}]=E[e^{NK_Y(t)}]`, so

    .. math::
        K_S(t) = K_N(K_Y(t)),

    finite where :math:`K_Y(t)` is finite and in the domain of :math:`K_N`. The derivatives
    up to the fourth follow by the chain rule. When the count's domain is bounded,
    :math:`u<c`, the domain of :math:`K_S` is the interval around 0 where :math:`K_Y(t)<c`,
    found once by bisection. Example: aggregate losses, :math:`N` the number of claims and
    :math:`Y` the claim size.

    With :math:`p_0=P(N=0)>0` and a continuous :math:`Y`, :math:`S` has an atom at 0, which the
    saddle point approximation of :math:`K_S` smears out. Then use ``given_positive=True``:
    the result is the cgf of :math:`S\mid N>0`, the compound sum with the zero-truncated count
    :math:`K_{N|N>0}(u)=\log\big((e^{K_N(u)}-p_0)/(1-p_0)\big)`, and
    :math:`P(S\le x)=p_0+(1-p_0)P(S\le x\mid N>0)` for :math:`x\ge 0`.

    Two multivariate versions, with the same analytic derivatives as tensors:

    * A univariate count and a *vector severity*: each claim :math:`Y_k\in\mathbb{R}^d` hits
      several lines of business at once, and :math:`K_S(t)=K_N(K_Y(t))` with
      :math:`t\in\mathbb{R}^d`.
    * A *vector count* and a list of :math:`d` univariate severities:
      :math:`S_j=\sum_{k\le N_j}Y_{jk}`, all claims independent, with dependent counts, and

      .. math::
          K_S(t) = K_N(K_{Y_1}(t_1),\ldots,K_{Y_d}(t_d)).

      With :func:`bivariate_poisson` this is the common shock model of insurance.

    Their domain :math:`\{t:K_Y(t)<c\}` for a bounded count is convex but not given by linear
    inequalities. So the declared domain is the severities' domain, and the cgf evaluates to
    NaN where :math:`K_Y(t)` leaves the domain of the count. For a vector count every
    :math:`S_j` has its own atom :math:`P(N_j=0)` at 0. When those probabilities are not
    negligible, use :meth:`spapprox.MultivariateMixtureSaddlePointApprox.from_compound`, which
    splits them off.

    Parameters
    ----------
    count : UnivariateCumulantGeneratingFunction or MultivariateCumulantGeneratingFunction
        The cgf :math:`K_N` of the count, a variable with values in :math:`\{0,1,2,\ldots\}`,
        e.g., :func:`poisson`, :func:`negative_binomial` or :func:`binomial`. A shifted or
        scaled count, such as ``poisson(3) + 1``, is fine as long as its values stay whole
        numbers; that is not checked. Or the cgf of a vector of counts, e.g.,
        :func:`bivariate_poisson` or :func:`multinomial`.
    severity : UnivariateCumulantGeneratingFunction, \
            MultivariateCumulantGeneratingFunction or list
        The cgf :math:`K_Y` of a single term, a random variable or vector. For a vector count,
        a list with one univariate cgf per component of the count.
    given_positive : bool, optional
        Return the cgf of :math:`S\mid N>0` instead of :math:`S`. Default is ``False``. Only
        for a univariate count.
    p0 : float, optional
        :math:`P(N=0)`, only with ``given_positive``. By default
        :math:`\lim_{u\to-\infty}e^{K_N(u)}`, evaluated at :math:`u=-700`.

    Returns
    -------
    UnivariateCumulantGeneratingFunction or MultivariateCumulantGeneratingFunction
        The cgf of :math:`S`, or of :math:`S\mid N>0`.

    Examples
    --------
    Negative binomial claim counts with exponential claim sizes:

    >>> import spapprox as spa
    >>> cgf = spa.compound(spa.negative_binomial(r=2, p=0.4), spa.exponential(scale=2))
    >>> round(float(cgf.dK0), 6)  # E[N] E[Y] = 3 * 2
    6.0
    >>> round(float(cgf.domain.l), 6)  # K_Y(t) < -log(0.6), i.e., t < p / scale
    0.2

    Two lines of business with on average 2 common claims, 8 of the first line only and 5 of
    the second line only:

    >>> cgf = spa.compound(
    ...     spa.bivariate_poisson(mu=[2, 8, 5]), [spa.gamma(a=2), spa.exponential(scale=3)]
    ... )
    >>> cgf.dK0.round(6).tolist()  # E[N_j] E[Y_j]
    [20.0, 21.0]
    >>> cgf.cov.round(6).tolist()  # covariance 2 * 2 * 3
    [[60.0, 12.0], [12.0, 126.0]]

    See ``examples/example_compound_poisson.py`` and ``examples/example_lines_of_business.py``.

    References
    ----------
    [1] Butler (2007) - Saddlepoint Approximations with Applications
    [2] Gatto (2020) - The stability of the probability of ruin, eq. (7): the compound sum
        given :math:`N>0`
    """
    return _compound(count, severity, given_positive=given_positive, p0=p0)


def compound_poisson(mu, severity, given_positive=False):
    r"""
    Cumulant generating function of a compound Poisson sum :math:`S=Y_1+\cdots+Y_N`, with
    :math:`N` Poisson with mean ``mu``:

    .. math::
        K_S(t) = \mu\big(e^{K_Y(t)}-1\big).

    Same as ``compound(poisson(mu), severity, given_positive)``; :math:`P(N=0)=e^{-\mu}`.

    Parameters
    ----------
    mu : float
        Mean number of terms, positive.
    severity : UnivariateCumulantGeneratingFunction or MultivariateCumulantGeneratingFunction
        The cgf :math:`K_Y` of a single term, a random variable or vector.
    given_positive : bool, optional
        Return the cgf of :math:`S\mid N>0` instead of :math:`S`, see :func:`compound`.

    Returns
    -------
    UnivariateCumulantGeneratingFunction or MultivariateCumulantGeneratingFunction
        The cgf of :math:`S`, or of :math:`S\mid N>0`.

    Examples
    --------
    Poisson-gamma (Tweedie) aggregate losses:

    >>> import spapprox as spa
    >>> cgf = spa.compound_poisson(5, spa.gamma(a=2, scale=3))
    >>> float(cgf.dK0), float(cgf.d2K0)  # mu E[Y], mu E[Y^2]
    (30.0, 270.0)
    """
    p0 = np.exp(-mu) if given_positive else None
    return _compound(poisson(mu), severity, given_positive=given_positive, p0=p0)


def creditrisk_plus(
    exposures, pd, loadings=None, sector_var=None, sector_mean=1, background_var=0.0
):
    r"""
    Cumulant generating function of the portfolio loss in the CreditRisk+ model.

    Obligor :math:`i` has exposure :math:`v_i` and default probability :math:`p_i`, and its
    number of defaults is Poisson, given sector factors :math:`X_1,\ldots,X_M`, with intensity
    :math:`p_i\big(w_{i0}+\sum_m w_{im}X_m/\nu_m\big)`. The factors are independent gamma
    variables with means :math:`\nu_m` and variances :math:`\sigma_m^2`, the loadings
    :math:`w_{im}\geq 0` sum to at most one, and :math:`w_{i0}=1-\sum_mw_{im}` is the
    idiosyncratic weight. The loss is :math:`L=\sum_iv_iD_i`, with :math:`D_i` the number of
    defaults of obligor :math:`i`. Its pgf is (Kwok and Zheng, 2018, (5.8))

    .. math::
        F(z) = e^{\mu_0(P_0(z)-1)}\prod_{m=1}^M\Big(\frac{1-Q_m}{1-Q_mP_m(z)}\Big)^{\alpha_m},

    with :math:`\mu_m=\sum_iw_{im}p_i`, :math:`P_m(z)=\sum_iw_{im}p_iz^{v_i}/\mu_m`,
    :math:`\alpha_m=\nu_m^2/\sigma_m^2` and :math:`Q_m=s_m^2\mu_m/(1+s_m^2\mu_m)`, where
    :math:`s_m^2=\sigma_m^2/\nu_m^2`. So :math:`L` is a sum of independent compound sums: the
    idiosyncratic part is compound Poisson with mean count :math:`\mu_0`, and sector :math:`m`
    is a compound negative binomial (a gamma mixed Poisson) with :math:`r=\alpha_m` and
    :math:`p=1-Q_m`, both with the :func:`discrete` severity :math:`P_m`. This factory
    evaluates the logarithm of :math:`F(e^t)` and its first four derivatives in closed form,
    from the sums :math:`\sum_iw_{im}p_iv_i^je^{tv_i}`, in one pass for all sectors: much
    faster than the same sum built from :func:`compound` and :func:`compound_poisson`. The
    domain is :math:`t<\min_mt_m`, with :math:`Q_mP_m(e^{t_m})=1`. A sector with
    :math:`\sigma_m^2=0` is Poisson.

    With integer exposures, :math:`L` is a lattice variable with span
    :math:`\gcd(v_1,\ldots,v_n)`, which should be passed as ``delta`` to the lattice cdf. Its
    expected shortfall is best computed with ``backend="Gordy"`` of
    :meth:`UnivariateSaddlePointApprox.expected_shortfall`, see
    ``examples/example_creditrisk_plus.py``.

    Parameters
    ----------
    exposures : array_like
        The exposures :math:`v_i>0`, shape ``(n,)``, in a common loss unit.
    pd : array_like
        The default probabilities :math:`p_i\in[0,1]`, shape ``(n,)``.
    loadings : array_like, optional
        The sector loadings :math:`w_{im}\geq 0`, shape ``(n, M)``, with row sums at most one.
        Default: no sectors, all defaults independent.
    sector_var : array_like, optional
        The variances :math:`\sigma_m^2\geq 0` of the sector factors, shape ``(M,)``. Required
        with ``loadings``.
    sector_mean : array_like, optional
        The means :math:`\nu_m>0` of the sector factors, a scalar or shape ``(M,)``. Default
        1. Only the relative variance :math:`\sigma_m^2/\nu_m^2` matters.
    background_var : float, optional
        The variance :math:`\sigma_0^2\geq0` of the common background factor, see above.
        Default 0: independent sectors.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf of the loss :math:`L`.

    Examples
    --------
    Three obligors in one sector, with half of their default risk idiosyncratic:

    >>> import spapprox as spa
    >>> cgf = spa.creditrisk_plus(
    ...     [1, 2, 3], [0.01, 0.02, 0.03], [[0.5], [0.5], [0.5]], sector_var=[2.0]
    ... )
    >>> round(float(cgf.dK0), 6)  # sum_i v_i p_i
    0.14
    >>> round(float(cgf.d2K0), 6)  # sum_i v_i^2 p_i + s^2 (sum_i w_i v_i p_i)^2
    0.3698

    **Correlated sectors.** With ``background_var`` :math:`\sigma_0^2>0` the sector factors
    share a common gamma factor :math:`Y` with mean 1 and variance :math:`\sigma_0^2`: given
    :math:`Y`, the relative sector factors :math:`S_m=X_m/\nu_m` are independent gamma
    variables with mean :math:`Y` and variance :math:`s_m^2Y` (a sector with :math:`s_m^2=0`
    is :math:`S_m=Y`), and the idiosyncratic part stays independent of :math:`Y`. Then
    :math:`\operatorname{Var}S_m=s_m^2+\sigma_0^2` and
    :math:`\operatorname{Cov}(S_k,S_m)=\sigma_0^2`, the same for every pair of sectors.
    Given :math:`Y=y` the sector part of the cgf is :math:`y\Lambda(t)`, with

    .. math::
        \Lambda(t) = -\sum_m\frac{1}{s_m^2}\log\big(1-s_m^2\mu_m(P_m(e^t)-1)\big),

    the sector part of the model without background factor, so

    .. math::
        K(t) = \mu_0(P_0(e^t)-1) - \frac{1}{\sigma_0^2}\log\big(1-\sigma_0^2\Lambda(t)\big),

    finite where also :math:`\sigma_0^2\Lambda(t)<1`. This is a compound gamma model in the
    sense of Giese (2003), who introduced sector correlation in CreditRisk+ through a common
    gamma variable; the definition here is the one stated above, which has not been checked
    against Giese's article. Note that ``sector_var`` is then the variance given :math:`Y`.
    Correlations that differ between pairs of sectors can be built with the standard model
    instead: load obligors on a shared sector next to their own.

    References
    ----------
    [1] Credit Suisse First Boston (1997) - CreditRisk+: A credit risk management framework
    [2] Gordy (2002) - Saddlepoint approximation of CreditRisk+. Journal of Banking & Finance
    [3] Kwok, Zheng (2018) - Saddlepoint Approximation Methods in Financial Engineering,
        Section 5.1.1
    [4] Giese (2003) - Enhancing CreditRisk+. Risk 16(4), 73-77
    """
    v, p, W, s2, w0 = _creditrisk_plus_inputs(exposures, pd, loadings, sector_var, sector_mean)
    s0 = _check_background_var(background_var)
    if not np.any(p > 0):
        raise ValueError("All default probabilities are zero")
    C, b, alpha, logc = _creditrisk_plus_columns(p, W, s2, w0, s0)
    terms = _creditrisk_plus_terms(v, C, b, alpha, logc, s0)
    # The domain: b_m A_m(t) < 1 for each gamma sector, with A_m(t) = sum_i w_im p_i e^{t v_i}
    # increasing in t, so t < t_m with log A_m(t_m) = -log b_m; with a background factor also
    # s0 Lambda(t) < 1, Lambda increasing from 0
    bounds = [_increasing_root(v, C[:, m + 2], -np.log(b[m])) for m in range(b.size)]
    if s0 > 0 and np.any(C[:, 1:] > 0):
        hi = min(bounds) * (1 - 1e-12) if bounds else 1.0
        if not bounds:
            while s0 * terms(hi)[5] < 1:
                hi *= 2
        if s0 * terms(hi)[5] > 1 or not np.isfinite(terms(hi)[5]):
            bounds.append(brentq(lambda t: s0 * terms(t)[5] - 1, 0.0, hi, xtol=1e-15))
    return UnivariateCumulantGeneratingFunction(
        lambda t: terms(t)[0],
        dK=lambda t: terms(t)[1],
        d2K=lambda t: terms(t)[2],
        d3K=lambda t: terms(t)[3],
        d4K=lambda t: terms(t)[4],
        domain=Domain(l=min(bounds)) if bounds else None,
    )


def _check_background_var(background_var):
    s0 = float(background_var)
    if not (np.isfinite(s0) and s0 >= 0):
        raise ValueError("background_var should be nonnegative")
    return s0


def _creditrisk_plus_columns(p, W, s2, w0, s0):
    r"""
    The weight columns of :func:`_creditrisk_plus_terms`: column 0 the Poisson part outside the
    background factor (idiosyncratic, plus the sectors without variance if ``s0 == 0``),
    column 1 the sectors without variance tied to the background factor (zero if ``s0 == 0``),
    then one column :math:`w_{im}p_i` per gamma sector, with :math:`b_m=Q_m/\mu_m`,
    :math:`\alpha_m=1/s_m^2` and :math:`\log(1-Q_m)`.
    """
    poisson, tied = w0 * p, np.zeros(p.shape)
    cols, b, alpha, logc = [], [], [], []
    for m in range(W.shape[1]):
        a = W[:, m] * p
        mu = a.sum()
        if not mu > 0:
            continue  # a sector without loading
        if s2[m] > 0:
            Q = s2[m] * mu / (1 + s2[m] * mu)
            cols.append(a)
            b.append(Q / mu)
            alpha.append(1 / s2[m])
            logc.append(np.log1p(-Q))
        elif s0 > 0:
            tied = tied + a
        else:
            poisson = poisson + a
    C = np.column_stack([poisson, tied] + cols)
    return C, np.array(b), np.array(alpha), np.array(logc)


def _background_derivatives(lam, s0):
    r"""
    :math:`G^{(j)}(\lambda)`, :math:`j=0,\ldots,4`, of
    :math:`G(\lambda)=-\log(1-\sigma_0^2\lambda)/\sigma_0^2`: :math:`1/E`,
    :math:`\sigma_0^2/E^2`, :math:`2\sigma_0^4/E^3`, :math:`6\sigma_0^6/E^4` with
    :math:`E=1-\sigma_0^2\lambda`; NaN where :math:`E\leq0`.
    """
    E = 1 - s0 * lam
    E = np.where(E > 0, E, np.nan)
    G0 = -np.log1p(np.where(E > 0, -s0 * lam, np.nan)) / s0  # log1p: exact for small s0
    return [G0, 1 / E, s0 / E**2, 2 * s0**2 / E**3, 6 * s0**3 / E**4]


def _increasing_root(v, a, target):
    r"""
    The :math:`t>0` where :math:`\log\sum_ia_ie^{tv_i}=` ``target``, for :math:`v_i>0`,
    :math:`a_i\geq 0` and a target above :math:`\log\sum_ia_i`, by bisection on a bracket
    found by doubling.
    """
    loga = np.log(a, out=np.full(a.shape, -np.inf), where=a > 0)

    def f(t):
        return logsumexp(t * v + loga) - target

    hi = 1.0
    while f(hi) < 0:
        hi *= 2
    return float(brentq(f, 0.0, hi, xtol=1e-15, rtol=4 * np.finfo(float).eps))


def _creditrisk_plus_terms(v, C, b, alpha, logc, s0=0.0):
    r"""
    :math:`K` and its first four derivatives of the CreditRisk+ loss, see
    :func:`creditrisk_plus`, as one function of ``t`` returning the list of five arrays; the
    last ``t`` is cached, since the derivatives are usually wanted at the same points.

    With :math:`A_m^{(j)}(t)=\sum_iC_{im}v_i^je^{tv_i}`, the Poisson part (column 0) is
    :math:`A_0(t)-A_0(0)`, and gamma sector :math:`m` is
    :math:`\alpha_m(\log(1-Q_m)-\log D_m)`, :math:`D_m=1-b_mA_m`, evaluated as
    :math:`-\alpha_m\log(1-b_m(A_m(t)-A_m(0))/(1-Q_m))` for accuracy near :math:`t=0`. Its derivatives follow
    from those of :math:`-\log D` with :math:`B_j=b_mA_m^{(j)}`:
    :math:`B_1/D`, :math:`B_2/D+B_1^2/D^2`, :math:`B_3/D+3B_1B_2/D^2+2B_1^3/D^3` and
    :math:`B_4/D+(4B_1B_3+3B_2^2)/D^2+12B_1^2B_2/D^3+6B_1^4/D^4`. Column 1 (sectors without
    variance tied to the background factor) adds :math:`A_1(t)-A_1(0)` to :math:`\Lambda`.

    The sector part is :math:`\Lambda(t)` and its derivatives; with a background factor
    (``s0`` :math:`=\sigma_0^2>0`) it enters as :math:`G(\Lambda)`, see
    :func:`_background_derivatives`, by Faa di Bruno. The list holds :math:`K` to
    :math:`K^{(4)}` and then :math:`\Lambda`.
    """
    V = v[None, :] ** np.arange(5)[:, None]  # v_i^j, j = 0, ..., 4
    cache = {}

    def terms(t):
        t = np.asarray(t, dtype=float)
        key = (t.shape, t.tobytes())
        if key in cache:
            return cache[key]
        flat = t.reshape(-1, 1)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            ev = np.exp(flat * v[None, :])
            # A[j] has shape (n_t, 2 + n_sectors)
            A = [(ev * V[j]) @ C for j in range(5)]
            # A(t) - A(0) by expm1: K is exact near t = 0, where the difference would cancel
            dA = np.expm1(flat * v[None, :]) @ C
            out = [dA[:, 0]] + [A[j][:, 0] for j in range(1, 5)]
            lam = [dA[:, 1]] + [A[j][:, 1] for j in range(1, 5)]
            if b.size:
                B = [A[j][:, 2:] * b for j in range(5)]
                D = 1 - B[0]
                D = np.where(D > 0, D, np.nan)
                d = [
                    # log(1 - Q) - log D = -log1p(-b (A - A(0)) / (1 - Q)), as b A(0) = Q
                    -np.log1p(-dA[:, 2:] * b / np.exp(logc)),
                    B[1] / D,
                    B[2] / D + B[1] ** 2 / D**2,
                    B[3] / D + 3 * B[1] * B[2] / D**2 + 2 * B[1] ** 3 / D**3,
                    B[4] / D
                    + (4 * B[1] * B[3] + 3 * B[2] ** 2) / D**2
                    + 12 * B[1] ** 2 * B[2] / D**3
                    + 6 * B[1] ** 4 / D**4,
                ]
                lam = [lj + dj @ alpha for lj, dj in zip(lam, d)]
            if s0 > 0:
                G = _background_derivatives(lam[0], s0)
                L1, L2, L3, L4 = lam[1:]
                sector = [
                    G[0],
                    G[1] * L1,
                    G[2] * L1**2 + G[1] * L2,
                    G[3] * L1**3 + 3 * G[2] * L1 * L2 + G[1] * L3,
                    G[4] * L1**4
                    + 6 * G[3] * L1**2 * L2
                    + G[2] * (3 * L2**2 + 4 * L1 * L3)
                    + G[1] * L4,
                ]
            else:
                sector = lam
            out = [o + sj for o, sj in zip(out, sector)]
        cache.clear()
        cache[key] = [o.reshape(t.shape) for o in out + [lam[0]]]
        return cache[key]

    return terms


def _creditrisk_plus_inputs(exposures, pd, loadings, sector_var, sector_mean):
    """Validated exposures, default probabilities, loadings, relative sector variances and
    idiosyncratic weights of :func:`creditrisk_plus`."""
    v = np.asanyarray(exposures, dtype=float).ravel()
    p = np.asanyarray(pd, dtype=float).ravel()
    if v.shape != p.shape or v.size == 0:
        raise ValueError("exposures and pd should be nonempty and of the same length")
    if not (np.all(np.isfinite(v)) and np.all(v > 0)):
        raise ValueError("exposures should be positive")
    if not (np.all(p >= 0) and np.all(p <= 1)):
        raise ValueError("pd should lie in [0, 1]")
    if loadings is None:
        if sector_var is not None:
            raise ValueError("sector_var requires loadings")
        W = np.zeros((v.size, 0))
        s2 = np.zeros(0)
    else:
        W = np.asanyarray(loadings, dtype=float)
        W = W.reshape(-1, 1) if W.ndim == 1 else W
        if W.shape[0] != v.size:
            raise ValueError(f"loadings should have {v.size} rows, got {W.shape[0]}")
        if not (np.all(np.isfinite(W)) and np.all(W >= 0)):
            raise ValueError("loadings should be nonnegative")
        if sector_var is None:
            raise ValueError("loadings require sector_var")
        var = np.broadcast_to(np.asanyarray(sector_var, dtype=float), W.shape[1:])
        nu = np.broadcast_to(np.asanyarray(sector_mean, dtype=float), W.shape[1:])
        if not (np.all(np.isfinite(var)) and np.all(var >= 0)):
            raise ValueError("sector_var should be nonnegative")
        if not (np.all(np.isfinite(nu)) and np.all(nu > 0)):
            raise ValueError("sector_mean should be positive")
        s2 = var / nu**2
    w0 = 1 - W.sum(axis=1)
    if np.any(w0 < -1e-12):
        raise ValueError("The loadings of each obligor should sum to at most one")
    w0 = np.clip(w0, 0, None)
    return v, p, W, s2, w0


def creditrisk_plus_tilted_mean(
    exposures, pd, loadings=None, sector_var=None, sector_mean=1, background_var=0.0
):
    r"""
    Tilted means of the obligor losses in the CreditRisk+ model, for their risk contributions.

    The loss of obligor :math:`i` is :math:`L_i=v_iD_i`, and :math:`L=\sum_iL_i`, see
    :func:`creditrisk_plus` for the model and the notation. Its tilted mean is

    .. math::
        g_i(s) = \frac{\mathbb{E}[L_ie^{sL}]}{\mathbb{E}[e^{sL}]}
        = v_ip_ie^{sv_i}\Big(w_{i0}+\sum_{m=1}^Mw_{im}c_m(s)\Big),\qquad
        c_m(s) = \frac{Q_m}{s_m^2\mu_m\big(1-Q_mP_m(e^s)\big)},

    the derivative of :math:`K_L` in the exposure of obligor :math:`i`, with :math:`c_m=1`
    for a sector without variance. With a background factor (``background_var``
    :math:`\sigma_0^2>0`, see :func:`creditrisk_plus`) the sector terms are multiplied by
    :math:`H(s)=1/(1-\sigma_0^2\Lambda(s))`. So :math:`g_i(0)=v_ip_i=\mathbb{E}[L_i]` and
    :math:`\sum_ig_i=K_L'`. The derivatives in :math:`s` are explicit as well. The result
    goes with :meth:`UnivariateSaddlePointApprox.var_contributions` and
    :meth:`UnivariateSaddlePointApprox.es_contributions` of the approximation of
    :func:`creditrisk_plus` with the same arguments, for the contributions
    :math:`\mathbb{E}[L_i\mid L=x]` and :math:`\mathbb{E}[L_i\mid L\geq x]` (Gordy, 2002;
    Kwok and Zheng, 2018, Section 5.2.2).

    Parameters
    ----------
    exposures, pd, loadings, sector_var, sector_mean, background_var
        As for :func:`creditrisk_plus`.

    Returns
    -------
    tuple of callable
        :math:`g`, :math:`g'`, :math:`g''` and :math:`g'''`, each mapping an array of
        :math:`s` to an array of shape ``s.shape + (n,)``, one column per obligor. NaN outside
        the domain of :math:`K_L`.

    Examples
    --------
    >>> import numpy as np
    >>> import spapprox as spa
    >>> args = ([1, 2, 3], [0.01, 0.02, 0.03], [[0.5], [0.5], [0.5]], [2.0])
    >>> g = spa.creditrisk_plus_tilted_mean(*args)[0]
    >>> np.round(g(0.0), 6)  # the expected losses v_i p_i
    array([0.01, 0.04, 0.09])
    >>> cgf = spa.creditrisk_plus(*args)
    >>> bool(np.isclose(g(0.4).sum(), cgf.dK(0.4)))
    True

    References
    ----------
    [1] Gordy (2002) - Saddlepoint approximation of CreditRisk+. Journal of Banking & Finance
    [2] Kwok, Zheng (2018) - Saddlepoint Approximation Methods in Financial Engineering,
        Section 5.2.2
    """
    v, p, W, s2, w0 = _creditrisk_plus_inputs(exposures, pd, loadings, sector_var, sector_mean)
    s0 = _check_background_var(background_var)
    # With a background factor, the sector part (const_r and the gamma sectors) is multiplied by
    # H(s) = G'(Lambda(s)); Lambda and its derivatives are the cgf terms without column 0
    const_r = np.zeros(v.shape)
    lam_terms = None
    if s0 > 0:
        C, b, alpha, logc = _creditrisk_plus_columns(p, W, s2, w0, s0)
        C[:, 0] = 0
        lam_terms = _creditrisk_plus_terms(v, C, b, alpha, logc, 0.0)
    const = w0.copy()
    sectors = []
    for m in range(W.shape[1]):
        mu = W[:, m] @ p
        if not mu > 0:
            continue
        if s2[m] > 0:
            Q = s2[m] * mu / (1 + s2[m] * mu)
            sectors.append((W[:, m] * p / mu, Q, Q / (s2[m] * mu), W[:, m]))
        elif s0 > 0:
            const_r = const_r + W[:, m]  # Poisson sector tied to the background: c_m = 1
        else:
            const = const + W[:, m]  # Poisson sector: c_m = 1

    cache = {}

    def derivatives(s):
        s = np.asarray(s, dtype=float)
        key = (s.shape, s.tobytes())
        if key in cache:  # g, g', g'' are usually wanted at the same points
            return cache[key]
        flat = s.reshape(-1)[:, None]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            ev = np.exp(flat * v[None, :])
            R = [np.broadcast_to(const_r, ev.shape).astype(float)] + [np.zeros(ev.shape)] * 3
            for q, Q, kappa, wm in sectors:
                B = [Q * ((ev * v**j) @ q) for j in range(4)]
                D = 1 - B[0]
                D = np.where(D > 0, D, np.nan)
                c = [
                    kappa / D,
                    kappa * B[1] / D**2,
                    kappa * (B[2] / D**2 + 2 * B[1] ** 2 / D**3),
                    kappa * (B[3] / D**2 + 6 * B[1] * B[2] / D**3 + 6 * B[1] ** 3 / D**4),
                ]
                R = [Rj + cj[:, None] * wm for Rj, cj in zip(R, c)]
            if lam_terms is None:
                H = [np.ones(flat.shape), *(np.zeros(flat.shape) for _ in range(3))]
            else:
                L = [np.asarray(x).reshape(-1, 1) for x in lam_terms(flat[:, 0])[:4]]
                G = _background_derivatives(L[0], s0)
                H = [
                    G[1],
                    G[2] * L[1],
                    G[3] * L[1] ** 2 + G[2] * L[2],
                    G[4] * L[1] ** 3 + 3 * G[3] * L[1] * L[2] + G[2] * L[3],
                ]
            # S = const + H R, by Leibniz
            S = [
                const + H[0] * R[0],
                H[1] * R[0] + H[0] * R[1],
                H[2] * R[0] + 2 * H[1] * R[1] + H[0] * R[2],
                H[3] * R[0] + 3 * H[2] * R[1] + 3 * H[1] * R[2] + H[0] * R[3],
            ]
            E = [p * v ** (j + 1) * ev for j in range(4)]
            out = [
                E[0] * S[0],
                E[1] * S[0] + E[0] * S[1],
                E[2] * S[0] + 2 * E[1] * S[1] + E[0] * S[2],
                E[3] * S[0] + 3 * E[2] * S[1] + 3 * E[1] * S[2] + E[0] * S[3],
            ]
        cache.clear()
        cache[key] = [o.reshape(s.shape + (v.size,)) for o in out]
        return cache[key]

    return tuple((lambda s, k=k: derivatives(s)[k]) for k in range(4))


def bernoulli_portfolio(exposures, pd):
    r"""
    Cumulant generating function of the loss :math:`L=\sum_iv_iD_i` of a portfolio of
    independent obligors, with :math:`D_i` Bernoulli with default probability :math:`p_i`:

    .. math::
        K(t) = \sum_{i=1}^n\log\big(1-p_i+p_ie^{tv_i}\big).

    Its :math:`k`-th derivative is :math:`\sum_iv_i^k\kappa_k(\tilde p_i(t))`, with the
    tilted default probability :math:`\tilde p_i(t)=p_ie^{tv_i}/(1-p_i+p_ie^{tv_i})` and
    :math:`\kappa_k(p)` the :math:`k`-th cumulant of a Bernoulli(:math:`p`): :math:`p`,
    :math:`p(1-p)`, :math:`p(1-p)(1-2p)` and :math:`p(1-p)(1-6p(1-p))`. It is the loss given
    the factors in a conditionally independent default model, see
    :meth:`MixtureSaddlePointApprox.from_gaussian_copula`. With integer exposures, :math:`L`
    is a lattice variable with span :math:`\gcd(v_1,\ldots,v_n)`.

    Parameters
    ----------
    exposures : array_like
        The exposures :math:`v_i>0`, shape ``(n,)``.
    pd : array_like
        The default probabilities :math:`p_i\in[0,1]`, shape ``(n,)``.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf of the loss :math:`L`.

    Examples
    --------
    >>> import spapprox as spa
    >>> cgf = spa.bernoulli_portfolio([1, 2, 5], [0.1, 0.2, 0.05])
    >>> round(float(cgf.dK0), 6), round(float(cgf.d2K0), 6)  # sum v p, sum v^2 p (1 - p)
    (0.75, 1.9175)

    References
    ----------
    [1] Kwok, Zheng (2018) - Saddlepoint Approximation Methods in Financial Engineering,
        (5.36)
    [2] Huang, Oosterlee, van der Weide (2007) - Higher-order saddlepoint approximations in
        the Vasicek portfolio credit loss model
    """
    v, p = _bernoulli_portfolio_inputs(exposures, pd)
    tilted = _bernoulli_tilted_cumulants(v, p)
    with np.errstate(divide="ignore"):
        log_q, log_p = np.log1p(-p), np.log(p)

    def K(t):
        tv = np.multiply.outer(np.asarray(t, dtype=float), v)
        with np.errstate(over="ignore", invalid="ignore"):
            # log1p(p expm1(tv)) is exact near t = 0; logaddexp does not overflow
            small = np.log1p(p * np.expm1(np.minimum(tv, 1.0)))
        return np.where(tv <= 1, small, np.logaddexp(log_q, log_p + tv)).sum(-1)

    return UnivariateCumulantGeneratingFunction(
        K,
        dK=lambda t: tilted(t, 0).sum(-1),
        d2K=lambda t: tilted(t, 1).sum(-1),
        d3K=lambda t: tilted(t, 2).sum(-1),
        d4K=lambda t: tilted(t, 3).sum(-1),
    )


def bernoulli_portfolio_tilted_mean(exposures, pd):
    r"""
    Tilted means of the obligor losses :math:`v_iD_i` of :func:`bernoulli_portfolio`, for their
    risk contributions:

    .. math::
        g_i(s) = \frac{\mathbb{E}[v_iD_ie^{sL}]}{\mathbb{E}[e^{sL}]} = v_i\tilde p_i(s),

    with derivatives :math:`g_i^{(k)}=v_i^{k+1}\kappa_{k+1}(\tilde p_i(s))`, so
    :math:`\sum_ig_i=K'`. They go with :meth:`UnivariateSaddlePointApprox.var_contributions` and
    :meth:`UnivariateSaddlePointApprox.es_contributions`, as
    :func:`creditrisk_plus_tilted_mean` does.

    Parameters
    ----------
    exposures, pd
        As for :func:`bernoulli_portfolio`.

    Returns
    -------
    tuple of callable
        :math:`g`, :math:`g'`, :math:`g''` and :math:`g'''`, each mapping an array of
        :math:`s` to an array of shape ``s.shape + (n,)``.

    Examples
    --------
    >>> import numpy as np
    >>> import spapprox as spa
    >>> g = spa.bernoulli_portfolio_tilted_mean([1, 2, 5], [0.1, 0.2, 0.05])[0]
    >>> np.round(g(0.0), 6)  # the expected losses v_i p_i
    array([0.1 , 0.4 , 0.25])
    """
    v, p = _bernoulli_portfolio_inputs(exposures, pd)
    tilted = _bernoulli_tilted_cumulants(v, p)
    # The k-th derivative of g_i is v_i^{k+1} kappa_{k+1}: the terms of K^{(k+1)}
    return tuple((lambda s, k=k: tilted(s, k)) for k in range(4))


def _bernoulli_portfolio_inputs(exposures, pd):
    """Validated exposures and default probabilities of :func:`bernoulli_portfolio`."""
    v = np.asanyarray(exposures, dtype=float).ravel()
    p = np.asanyarray(pd, dtype=float).ravel()
    if v.shape != p.shape or v.size == 0:
        raise ValueError("exposures and pd should be nonempty and of the same length")
    if not (np.all(np.isfinite(v)) and np.all(v > 0)):
        raise ValueError("exposures should be positive")
    if not (np.all(p >= 0) and np.all(p <= 1)):
        raise ValueError("pd should lie in [0, 1]")
    return v, p


def _bernoulli_tilted_cumulants(v, p):
    r"""
    ``f(t, k)``: the terms :math:`v_i^{k+1}\kappa_{k+1}(\tilde p_i(t))` of the
    :math:`(k+1)`-th derivative of :func:`bernoulli_portfolio`, shape ``t.shape + (n,)``; the
    last ``t`` is cached, since the derivatives are usually wanted at the same points.
    """
    with np.errstate(divide="ignore"):
        logit = np.log(p) - np.log1p(-p)
    V = v[None, :] ** np.arange(1, 5)[:, None]
    cache = {}

    def f(t, k):
        t = np.asarray(t, dtype=float)
        key = (t.shape, t.tobytes())
        if key not in cache:
            w = expit(np.multiply.outer(t, v) + logit)
            u = w * (1 - w)
            cache.clear()
            cache[key] = [w, u, u * (1 - 2 * w), u * (1 - 6 * u)]
        return cache[key][k] * V[k]

    return f


def _bernoulli_portfolio_saddle_points(
    v, pd, x, size_biased=False, tol=1e-12, max_iter=200, chunk=4_000_000
):
    r"""
    The saddle points of many :func:`bernoulli_portfolio` cgfs with shared exposures at once:
    :math:`t_{kj}` with :math:`K_k'(t_{kj})=x_j`, for the default probabilities ``pd[k]`` of
    shape ``(K, n)`` and points ``x`` of shape ``(P,)``. With ``size_biased``, of their
    size-biased versions instead (see :func:`size_biased`), with
    :math:`\tilde K'=K'+K''/K'`.

    One vectorized Newton iteration over all ``(k, j)``, safeguarded by a bracket: the
    derivative of a cgf increases in :math:`t`, so the sign of the residual moves one end of
    the bracket. A Newton step that leaves the bracket bisects it, or, while the bracket is
    open on one side, steps :math:`4/\min_iv_i` towards that side; steps are capped at that
    length too. Returns shape ``(K, P)``, NaN outside the open support of a cgf and where the
    iteration did not converge.
    """
    v = np.asarray(v, dtype=float)
    pd = np.atleast_2d(np.asarray(pd, dtype=float))
    x = np.asarray(x, dtype=float).reshape(-1)
    with np.errstate(divide="ignore"):
        logit = np.log(pd) - np.log1p(-pd)
    lo, hi = _bernoulli_portfolio_support(v, pd, size_biased)
    out = np.full((pd.shape[0], x.size), np.nan)
    step_max = 4 / v.min()
    rows = max(1, chunk // max(1, x.size * v.size))
    for start in range(0, pd.shape[0], rows):
        sl = slice(start, start + rows)
        block_logit = logit[sl]
        xs = np.broadcast_to(x, (block_logit.shape[0], x.size))
        span = np.broadcast_to((hi[sl] - lo[sl])[:, None], xs.shape)
        inside = (lo[sl, None] < xs) & (xs < hi[sl, None])
        # Only the entries inside the supports are solved, and of those only the unconverged
        rr, cc = np.nonzero(inside)
        lg, xa = block_logit[rr], x[cc]
        xtol = tol * np.maximum(1.0, span[rr, cc])
        t = np.zeros(rr.shape)
        a, b = np.full(rr.shape, -np.inf), np.full(rr.shape, np.inf)
        todo = np.arange(rr.size)
        for _ in range(max_iter):
            if todo.size == 0:
                break
            tt, at, bt = t[todo], a[todo], b[todo]
            with np.errstate(all="ignore"):
                f, d = _bernoulli_saddle_point_residual(lg[todo], tt, v, xa[todo], size_biased)
            conv = np.abs(f) <= xtol[todo]
            at, bt = np.where(f < 0, tt, at), np.where(f > 0, tt, bt)
            with np.errstate(all="ignore"):
                tn = np.clip(tt - f / d, tt - step_max, tt + step_max)
            both = np.isfinite(at) & np.isfinite(bt)
            # Converged where the bracket is too narrow to move the iterate any further
            conv |= both & (bt - at <= 4 * np.finfo(float).eps * np.maximum(1.0, np.abs(tt)))
            bad = ~(np.isfinite(tn) & (tn > at) & (tn < bt))
            side = np.where(np.isfinite(at), at + step_max, bt - step_max)
            tn = np.where(bad, np.where(both, (at + bt) / 2, side), tn)
            a[todo], b[todo] = at, bt
            t[todo] = np.where(conv, tt, tn)
            todo = todo[~conv]
        with np.errstate(all="ignore"):
            f, _ = _bernoulli_saddle_point_residual(lg, t, v, xa, size_biased)
        block = np.full(xs.shape, np.nan)
        block[rr, cc] = np.where(np.abs(f) <= 1e3 * xtol, t, np.nan)
        out[sl] = block
    return out


def _bernoulli_portfolio_support(v, pd, size_biased=False):
    r"""
    The bounds ``(lo, hi)`` of the support of :func:`bernoulli_portfolio` for the default
    probabilities ``pd`` of shape ``(K, n)``, each of shape ``(K,)``, or of its size-biased
    version: that tends to the smallest possible positive loss as :math:`t\to-\infty`.
    """
    v, pd = np.asarray(v, dtype=float), np.atleast_2d(np.asarray(pd, dtype=float))
    lo, hi = (v * (pd >= 1)).sum(-1), (v * (pd > 0)).sum(-1)
    if size_biased:
        smallest = np.where(pd > 0, v, np.inf).min(-1)
        lo = np.where(lo > 0, lo, smallest)
    return lo, hi


def _bernoulli_portfolio_derivatives(v, pd, t, chunk=4_000_000):
    r"""
    :math:`K` and its first four derivatives of many :func:`bernoulli_portfolio` cgfs with
    shared exposures, at once: ``pd`` of shape ``(K, n)``, ``t`` of shape ``(K, P)`` (one row
    of points per cgf). Returns five arrays of shape ``(K, P)``, NaN where ``t`` is NaN.
    """
    v = np.asarray(v, dtype=float)
    pd = np.atleast_2d(np.asarray(pd, dtype=float))
    t = np.asarray(t, dtype=float)
    with np.errstate(divide="ignore"):
        logit = np.log(pd) - np.log1p(-pd)
        log_q, log_p = np.log1p(-pd), np.log(pd)
    out = [np.full(t.shape, np.nan) for _ in range(5)]
    rows = max(1, chunk // max(1, t.shape[1] * v.size))
    for start in range(0, t.shape[0], rows):
        sl = slice(start, start + rows)
        tt = np.nan_to_num(t[sl])[..., None]
        tv = tt * v
        p, lq, lp = pd[sl, None, :], log_q[sl, None, :], log_p[sl, None, :]
        with np.errstate(over="ignore", invalid="ignore"):
            # as bernoulli_portfolio: log1p(p expm1(tv)) near 0, logaddexp beyond
            small = np.log1p(p * np.expm1(np.minimum(tv, 1.0)))
            K = np.where(tv <= 1, small, np.logaddexp(lq, lp + tv)).sum(-1)
        w = expit(logit[sl, None, :] + tv)
        u = w * (1 - w)
        terms = [w, u, u * (1 - 2 * w), u * (1 - 6 * u)]
        derivs = [K] + [(c * v ** (k + 1)).sum(-1) for k, c in enumerate(terms)]
        nan = np.isnan(t[sl])
        for o, d in zip(out, derivs):
            o[sl] = np.where(nan, np.nan, d)
    return out


def _bernoulli_saddle_point_residual(logit, t, v, x, size_biased):
    """Residual and derivative of the saddle point equation of
    :func:`_bernoulli_portfolio_saddle_points`."""
    w = expit(logit + t[..., None] * v)
    u = w * (1 - w)
    k1, k2 = (w * v).sum(-1), (u * v**2).sum(-1)
    if not size_biased:
        return k1 - x, k2
    k3 = (u * (1 - 2 * w) * v**3).sum(-1)
    return k1 + k2 / k1 - x, k2 + (k3 * k1 - k2**2) / k1**2


def equilibrium(cgf):
    r"""
    Cumulant generating function of the equilibrium (integrated tail) distribution of a
    nonnegative variable :math:`Y` with mean :math:`\mu>0`: the density
    :math:`(1-H(x))/\mu` on :math:`x>0`, with :math:`H` the distribution function of
    :math:`Y`. Its moment generating function is :math:`(M_Y(t)-1)/(t\mu)`, so

    .. math::
        K_e(t) = \log\big(M_Y(t)-1\big) - \log(t\mu),

    finite where :math:`K_Y` is. Its raw moments are
    :math:`E[X_e^k]=E[Y^{k+1}]/((k+1)\mu)`. In ruin theory it is the distribution of a ladder
    height of the claim surplus process, see :class:`~spapprox.RuinProbability`.

    :math:`K_e` has a removable singularity at :math:`t=0`. Away from it the derivatives
    follow from :math:`tg(t)=M_Y(t)-1`, :math:`g(t)=(M_Y(t)-1)/t`, by a recursion; close to
    it, for :math:`|t|<0.05/\sqrt{K_Y''(0)}`, from
    :math:`g^{(k)}(t)=\int_0^1s^kM_Y^{(k+1)}(st)\,ds` by Gauss-Legendre quadrature. The third
    derivative uses :math:`K_Y''''`; the fourth is computed numerically from the third.

    Parameters
    ----------
    cgf : UnivariateCumulantGeneratingFunction
        The cgf :math:`K_Y` of a nonnegative variable with positive mean. Nonnegativity is not
        checked.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf of the equilibrium distribution.

    Examples
    --------
    The exponential distribution is its own equilibrium distribution:

    >>> import spapprox as spa
    >>> cgf = spa.equilibrium(spa.exponential(scale=2))
    >>> round(float(cgf.K(0.3)), 10), round(float(spa.exponential(scale=2).K(0.3)), 10)
    (0.9162907319, 0.9162907319)

    References
    ----------
    [1] Asmussen, Albrecher (2010) - Ruin Probabilities, chapter IV
    [2] Gatto (2020) - The stability of the probability of ruin
    """
    return _equilibrium(cgf)


def size_biased(cgf):
    r"""
    Cumulant generating function of the size-biased distribution of a nonnegative variable
    :math:`X` with mean :math:`\mu>0`: the distribution with density (or probability function)
    :math:`xf(x)/\mu`. Its moment generating function is :math:`M'(t)/\mu`, so

    .. math::
        \tilde K(t) = K(t) + \log K'(t) - \log K'(0),

    finite where :math:`K` is. The first three derivatives follow from those of :math:`K` up
    to the fourth; the fourth is computed numerically from the third.

    Its use is the tail expectation :math:`E[X1_{X>x}]=\mu P(\tilde X>x)`, which turns an
    expected shortfall into a tail probability (Gordy, 2004), see
    :meth:`UnivariateSaddlePointApprox.expected_shortfall` with ``backend="Gordy"``. Example:
    the size-biased :math:`\text{Gamma}(a, s)` is :math:`\text{Gamma}(a+1, s)`, and the
    size-biased Poisson is one plus the same Poisson.

    Parameters
    ----------
    cgf : UnivariateCumulantGeneratingFunction
        The cgf :math:`K` of a nonnegative variable with positive mean. Nonnegativity is not
        checked; with mass below zero, :math:`xf(x)/\mu` is no density.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf of the size-biased distribution.

    Examples
    --------
    >>> import spapprox as spa
    >>> cgf = spa.size_biased(spa.gamma(a=2, scale=3))
    >>> round(float(cgf.dK0), 6), round(float(cgf.d2K0), 6)  # Gamma(3, 3)
    (9.0, 27.0)

    References
    ----------
    [1] Gordy (2004) - Saddlepoint approximation. In: Gundlach, Lehrbass (eds.), CreditRisk+
        in the Banking Industry
    [2] Kwok, Zheng (2018) - Saddlepoint Approximation Methods in Financial Engineering,
        (5.33)-(5.34)
    """
    return _size_biased(cgf)


def _convexity_interval(r3, r4):
    """The open interval around 0 where ``1 + r3 t + r4 t^2 / 2 > 0``, possibly infinite."""
    disc = r3**2 - 2 * r4
    if disc < 0 or (r3 == 0 and r4 == 0):
        return -np.inf, np.inf
    # Numerically stable roots; q is nonzero as r3 and r4 are not both zero
    q = -(r3 + np.copysign(np.sqrt(disc), r3)) / 2
    roots = [1 / q] + ([2 * q / r4] if r4 != 0 else [])
    return (
        max((r for r in roots if r < 0), default=-np.inf),
        min((r for r in roots if r > 0), default=np.inf),
    )


def _damping_bound(r3, r4, margin):
    r"""
    The smallest :math:`b` so that every larger damping keeps :math:`K''\geq` ``margin``.

    With :math:`s=bt` and :math:`u=1/b`, the damped :math:`K''` is
    :math:`1+u\,r_3p_3(s)+u^2r_4p_4(s)`: a quadratic in :math:`u` for every :math:`s`. The
    bound is its smallest positive root, minimized over a grid of :math:`s`.
    """
    s = np.linspace(-15, 15, 6001)
    g = np.exp(-(s**2) / 2)
    p = r3 * (s - 7 * s**3 / 6 + s**5 / 6) * g
    q = r4 * (s**2 / 2 - 3 * s**4 / 8 + s**6 / 24) * g
    c = 1 - margin
    # c + p u + q u^2 = 0, divided by u^2: c b^2 + p b + q = 0, of which b is the largest root
    disc = p**2 - 4 * c * q
    b = np.where(disc >= 0, (-p + np.sqrt(np.maximum(disc, 0))) / (2 * c), 0)
    return max(float(np.max(b)), 0.0)


def _largest_kink(f, rows, slope, reach=0.8, cells=8, halvings=10, candidates=3):
    """
    The largest jump in the slope of ``f`` along one of the ``rows``, for moves of up to ``reach``
    times the row in both directions, relative to ``slope``; 0 if there is none.

    ``f`` is evaluated on a coarse grid in every direction. Where the slope changes most between two
    cells, the cells are halved around the largest change: a jump stays as it is, and the change of
    a smooth function halves every time. Three such places are tried.

    A kink of an L statistic lies where the cumulative weight passes a fixed level. That is at most
    half the weight of an observation away from the equal weights, so within ``reach``.
    """

    def value(row, h):
        try:
            with np.errstate(all="ignore"):
                return f(h * row)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return np.nan  # f may not exist that far

    grid, width = np.linspace(-reach, reach, cells + 1, retstep=True)
    F = np.array([[value(row, h) for h in grid] for row in rows])
    change = np.abs(np.diff(F, 2, axis=1)) / width
    change = np.where(np.isfinite(change), change, 0.0)
    largest = 0.0
    for k in np.argsort(-change, axis=None)[:candidates]:
        i, j = np.unravel_index(k, change.shape)
        start, h, w, y = change[i, j], grid[j : j + 3], width, F[i, j : j + 3]
        for _ in range(halvings):
            w /= 2
            h = np.linspace(h[0], h[-1], 5)
            y = np.array([y[0], value(rows[i], h[1]), y[1], value(rows[i], h[3]), y[2]])
            c = np.abs(np.diff(y, 2)) / w
            m = int(np.argmax(c))
            h, y = h[m : m + 3], y[m : m + 3]
        if 0.1 * start < c[m] < 10 * start:  # rounding errors grow
            largest = max(largest, c[m])
    return largest / slope


def von_mises_cumulants(statistic, x, step=0.01):
    r"""
    Approximate first four cumulants of a statistic, from a sample, for use in
    :func:`truncated_cgf`. They follow from how the statistic reacts to small changes of the
    weights of the observations, its von Mises expansion; nothing is simulated.

    Let :math:`T(w)` be the statistic with weight :math:`w_i` on observation :math:`x_i`, and
    :math:`g_i`, :math:`g_{ij}`, :math:`g_{ijk}` its derivatives at equal weights when weight
    moves from all observations to the observations :math:`i`, :math:`j`, :math:`k`. With
    :math:`E` the average over the sample, for every index independently,

    .. math::
        \kappa_1 &= T + \frac{E g_{ii}}{2n}, \\
        \kappa_2 &= \frac{E g_i^2}{n}
            + \frac{E g_ig_{ii} + E g_{ij}^2/2 + E g_ig_{ijj}}{n^2}, \\
        \kappa_3 &= \frac{E g_i^3 + 3E g_ig_jg_{ij}}{n^2}, \\
        \kappa_4 &= \frac{E g_i^4 - 3(E g_i^2)^2 + 12E g_i^2g_jg_{ij}
            + 12E g_ig_jg_{ik}g_{jk} + 4E g_ig_jg_kg_{ijk}}{n^3},

    with errors of order :math:`n^{-2}`, :math:`n^{-3}`, :math:`n^{-3}` and :math:`n^{-4}`.

    The sample takes the place of the unknown distribution, so these are the cumulants of the
    bootstrap distribution of the statistic: that of :math:`n` draws with replacement from
    :math:`x`. As an estimate of the true distribution they share the errors of the bootstrap.

    Parameters
    ----------
    statistic : callable
        ``statistic(x, w)`` returns the statistic, a number, of the data ``x`` with weights ``w``:
        an array of length :math:`n`, positive and summing to 1, with ``1 / n`` everywhere for the
        statistic of the sample itself. It should be a smooth function of the weights, like means,
        variances, correlations, regression coefficients, and M-estimates with a smooth
        :math:`\psi`. Quantiles are not, nor are trimmed and Winsorized means and other L
        statistics whose weight function has jumps or kinks: they have kinks in the weights, and
        the cumulants can be far off. There is a ``RuntimeWarning`` for a kink, see the notes.
    x : array-like
        The sample, with the observations along the first axis. Pandas objects reach
        ``statistic`` as they are, anything else as a numpy array.
    step : float, optional
        Relative change of the weights in the numerical derivatives, between 0 and 0.25. Default
        0.01. Larger may help if ``statistic`` itself is computed with a limited accuracy, e.g.,
        iteratively.

    Returns
    -------
    tuple of float
        ``(k1, k2, k3, k4)``, the arguments of :func:`truncated_cgf`. The correction in
        :math:`\kappa_2` can make it negative for a small sample, which ``truncated_cgf`` refuses.

    Notes
    -----
    The statistic is evaluated about :math:`n^2+16n` times.

    There is a ``RuntimeWarning`` if the second derivatives change much when ``step`` is halved. Then
    the statistic has a kink at the equal weights, or its own numerical error is too large for this
    ``step``. There is another if the slope of the statistic jumps anywhere while the weight of a
    single observation changes by up to 80%. The cumulative weights of a trimmed mean or a quantile always
    pass their kink then. A kink that only changes of several weights reach gives no warning.

    Examples
    --------
    The variance of ten observations:

    >>> import numpy as np
    >>> import spapprox as spa
    >>> x = np.array([9.6, 10.4, 13.0, 15.0, 16.6, 17.2, 17.3, 21.8, 24.0, 33.8])
    >>> k = spa.von_mises_cumulants(lambda x, w: w @ (x - w @ x) ** 2, x)
    >>> round(float(k[0]), 3), round(float(0.9 * np.var(x)), 3)  # the bias is included
    (41.879, 41.879)

    See ``examples/example_von_mises_cumulants.py``.

    References
    ----------
    [1] Easton, Ronchetti (1986) - General saddlepoint approximations with applications to L
        statistics
    [2] Wang (1992) - General saddlepoint approximations in the bootstrap. Statistics &
        Probability Letters 13, 61-66
    [3] Withers (1983) - Expansions for the distribution and quantiles of a regular functional
        of the empirical distribution with applications to nonparametric confidence intervals.
        Annals of Statistics 11, 577-587
    """
    if not hasattr(x, "iloc"):
        x = np.asarray(x)
    n = len(x) if np.ndim(x) > 0 else 0
    if n < 2:
        raise ValueError("x should have at least two observations")
    if not 0 < step <= 0.25:
        raise ValueError("step should be positive and at most 0.25")

    def f(change):
        value = np.asarray(statistic(x, 1 / n + change))
        if value.size != 1 or not np.isfinite(value).all():
            raise ValueError("statistic should return a finite number for all weights near 1 / n")
        return float(value.reshape(()))

    # Row i moves a fraction eps of the weight to observation i; weights stay positive for +-2 rows
    eps = step / n
    e = eps * (np.eye(n) - 1 / n)
    f0 = f(np.zeros(n))
    fp, fm = np.array([f(row) for row in e]), np.array([f(-row) for row in e])
    g1 = (fp - fm) / (2 * eps)
    g1 -= g1.mean()
    g1_max = np.max(np.abs(g1))
    if g1_max <= 10 * np.finfo(float).eps * max(np.max(np.abs(fp)), abs(f0)) / eps:
        raise ValueError(
            "statistic does not react to small changes of the weights: it should use them, and be "
            "a smooth function of them"
        )

    # Second derivatives, from the second difference along e_i + e_j
    second = fp + fm - 2 * f0
    # At a kink the second difference shrinks like eps instead of eps^2, so that halving eps
    # doubles the derivative. Compared with g1 as well, to ignore the rounding of a zero
    halved = 4 * (np.array([f(row / 2) + f(-row / 2) for row in e]) - 2 * f0)
    moved = np.max(np.abs(halved - second))
    if moved > 0.25 * np.max(np.abs(second)) and moved > 0.01 * n * g1_max * eps**2:
        warnings.warn(
            "The second derivatives of statistic in the weights depend on step, so the cumulants "
            "are unreliable. Probably statistic is not smooth in the weights, like a trimmed mean "
            "or a quantile; or it is computed with a limited accuracy, and a larger step may help",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        kink = _largest_kink(f, e / step, n * g1_max * eps / step)
        if kink > 1e-3:
            warnings.warn(
                "statistic has a kink within the range of the weights of a resample: its slope in a "
                f"weight jumps by {kink:.2g} times the largest slope. The cumulants can be far off. "
                "Trimmed means and quantiles are like this",
                RuntimeWarning,
                stacklevel=2,
            )
    g2 = np.diag(second)
    for i in range(n):
        for j in range(i):
            both = e[i] + e[j]
            g2[i, j] = g2[j, i] = (f(both) + f(-both) - 2 * f0 - second[i] - second[j]) / 2
    g2 /= eps**2

    # Third derivatives, only along h = g1 / n: g_ijk g_i g_j g_k and g_ijj g_i
    s = step / g1_max
    h = s * g1 / n
    fhp, fhm = f(h), f(-h)
    g3_hhh = (f(2 * h) - 2 * fhp + 2 * fhm - f(-2 * h)) / (2 * s**3)
    g3_hjj = np.mean(
        [(f(h + r) + f(h - r) - 2 * fhp) - (f(r - h) + f(-r - h) - 2 * fhm) for r in e]
    ) / (2 * s * eps**2)

    g2_diag = np.diag(g2)
    g2_h = g2 @ g1 / n
    var = np.mean(g1**2)
    k1 = f0 + np.mean(g2_diag) / (2 * n)
    k2 = var / n + (np.mean(g1 * g2_diag) + np.mean(g2**2) / 2 + g3_hjj) / n**2
    k3 = (np.mean(g1**3) + 3 * np.mean(g1 * g2_h)) / n**2
    k4 = (
        np.mean(g1**4)
        - 3 * var**2
        + 12 * np.mean(g1**2 * g2_h)
        + 12 * np.mean(g2_h**2)
        + 4 * g3_hhh
    ) / n**3
    return float(k1), float(k2), float(k3), float(k4)


def truncated_cgf(k1, k2, k3=0, k4=0, damping="auto"):
    r"""
    Approximate cumulant generating function of a statistic from its first four cumulants
    (Easton and Ronchetti, 1986), for statistics without a tractable cgf, e.g., a correlation
    coefficient. The cumulants may be approximations themselves, e.g., from a
    sample with :func:`von_mises_cumulants`.

    For the standardized statistic, with :math:`r_3=\kappa_3/\kappa_2^{3/2}` the skewness and
    :math:`r_4=\kappa_4/\kappa_2^2` the excess kurtosis, the series of the cgf is cut off after
    the fourth term,

    .. math::
        K(t) = \frac{t^2}{2} + \left(\frac{r_3t^3}{6} + \frac{r_4t^4}{24}\right)e^{-b^2t^2/2},

    where :math:`b=0` gives the plain truncated cgf. That one is convex on the whole line only if
    :math:`r_3^2<2r_4` or :math:`r_3=r_4=0`. Otherwise, e.g., with a negative excess kurtosis,
    the saddle point equation has no unique solution for every :math:`x`. A large enough
    damping :math:`b` makes :math:`K` convex, without changing the four cumulants (Wang, 1992,
    (13)). As :math:`b\to\infty` the approximation tends to the normal one. For a statistic of
    :math:`n` observations Wang's constant is :math:`\sqrt{n}b`, for which the paper takes 1/2, or
    the smallest value :math:`a\geq 0` that makes :math:`K` convex if that is larger. So where the
    plain cgf is convex, he takes 1/2, even if the damped one is not convex far from 0.

    The result is as good as four cumulants can be. It is unreliable for strongly skewed
    statistics and far in the tails, less accurate when damped, and not aware of bounds of the
    statistic, such as :math:`|r|\leq 1` for a correlation. Transforming the statistic first,
    e.g., with Fisher's :math:`z`, can help with each of these.

    Parameters
    ----------
    k1, k2 : float
        Mean and variance of the statistic, the variance positive.
    k3, k4 : float, optional
        Third and fourth cumulant: the third central moment, and the fourth central moment
        minus :math:`3\kappa_2^2`. Default is 0, as for the normal distribution.
    damping : "auto", float or None, optional
        The damping :math:`b` on the scale of the standardized statistic. ``"auto"`` (default)
        uses 0 if that keeps :math:`K''\geq 0.4`, and otherwise the smallest :math:`b` from
        which on this holds, with a ``RuntimeWarning``. This needs no sample size, and the
        bound 0.4 did best on a set of test cases (``docs/truncated_cgf_plan.md``): with a
        :math:`K''` close to 0 the tails are poor. This is not Wang's rule. A number is used as
        is, e.g., ``0.5 / np.sqrt(n)`` for Wang's usual choice. It raises a ``ValueError`` if
        it is too small to make a :math:`K` convex that is not convex without damping. If
        :math:`K` is convex without damping, nothing is checked: damping can then make
        :math:`K''` negative far from 0, which does no harm near the mean. ``None`` does not damp, but restricts
        the domain to the interval around 0 where :math:`K` is convex: the approximations are
        NaN for :math:`x` outside the range of :math:`K'` on it.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The approximate cgf, with analytic derivatives up to the fourth.

    Examples
    --------
    A gamma variable with shape 10 from its cumulants, at its 95% quantile:

    >>> import spapprox as spa
    >>> cgf = spa.truncated_cgf(10, 10, 20, 60)
    >>> approx = spa.UnivariateSaddlePointApprox(cgf)
    >>> round(float(approx.cdf(x=15.705)), 2)
    0.95

    See ``examples/example_correlation_coefficient.py``.

    References
    ----------
    [1] Easton, Ronchetti (1986) - General saddlepoint approximations with applications to L
        statistics
    [2] Wang (1992) - General saddlepoint approximations in the bootstrap. Statistics &
        Probability Letters 13, 61-66
    """
    k1, k2, k3, k4 = (float(k) for k in (k1, k2, k3, k4))
    if not np.all(np.isfinite([k1, k2, k3, k4])) or k2 <= 0:
        raise ValueError("The cumulants should be finite, and the variance k2 positive")
    sd = np.sqrt(k2)
    r3, r4 = k3 / sd**3, k4 / k2**2
    margin = 0.4
    lower, upper = -np.inf, np.inf
    # Lower bound of K'' on the whole line without damping
    if r3 == 0 and r4 == 0:
        min_d2K = 1.0
    else:
        min_d2K = 1 - r3**2 / (2 * r4) if r4 > 0 else -np.inf
    if damping is None:
        b = 0.0
        lower, upper = _convexity_interval(r3, r4)
    elif isinstance(damping, str):
        if damping != "auto":
            raise ValueError("damping should be 'auto', a nonnegative number or None")
        b = 0.0
        if min_d2K < margin:
            b = _damping_bound(r3, r4, margin)
            warnings.warn(
                f"The truncated cgf is not convex (or nearly so) for skewness {r3:.3g} and "
                f"excess kurtosis {r4:.3g}; damped it with b={b:.3g}, which makes the "
                "approximation less accurate. See the damping argument of truncated_cgf",
                RuntimeWarning,
                stacklevel=2,
            )
    else:
        b = float(damping)
        if not (np.isfinite(b) and b >= 0):
            raise ValueError("damping should be 'auto', a nonnegative number or None")
        if min_d2K <= 0:
            b_min = _damping_bound(r3, r4, 0.0)
            if b <= b_min:
                raise ValueError(f"K is not convex with damping={b:.3g}, use more than {b_min:.3g}")

    # The n-th derivative of p(t) exp(-b^2 t^2 / 2) is p_n(t) exp(-b^2 t^2 / 2), with
    # p_n = p_{n-1}' - b^2 t p_{n-1}
    Poly = np.polynomial.Polynomial
    base = [Poly([0, 0, 0.5])]
    damped = [Poly([0, 0, 0, r3 / 6, r4 / 24])]
    for _ in range(4):
        base.append(base[-1].deriv())
        damped.append(damped[-1].deriv() - Poly([0, b**2]) * damped[-1])

    def derivative(n):
        if b == 0:
            return base[n] + damped[n]
        return lambda t: base[n](t) + damped[n](t) * np.exp(-((b * t) ** 2) / 2)

    dK, d2K = derivative(1), derivative(2)
    x_lower = dK(lower) if np.isfinite(lower) else -np.inf
    x_upper = dK(upper) if np.isfinite(upper) else np.inf

    def dK_inv(x):
        # Newton's method safeguarded by bisection: K' increases between the bounds, and an x
        # beyond its range has no saddle point (NaN)
        x = np.asarray(x, dtype=float)
        solvable = (x > x_lower) & (x < x_upper)
        xs = np.where(solvable, x, 0.0)
        lb, ub = np.minimum(np.sign(xs), 0.0), np.maximum(np.sign(xs), 0.0)
        for _ in range(1100):
            lb_bad = (lb > lower) & (dK(np.maximum(lb, lower)) > xs)
            ub_bad = (ub < upper) & (dK(np.minimum(ub, upper)) < xs)
            if not (np.any(lb_bad) or np.any(ub_bad)):
                break
            lb, ub = np.where(lb_bad, 2 * lb, lb), np.where(ub_bad, 2 * ub, ub)
        lb, ub = np.maximum(lb, lower), np.minimum(ub, upper)
        t = np.clip(xs, lb, ub)
        for _ in range(200):
            res = dK(t) - xs
            lb, ub = np.where(res <= 0, t, lb), np.where(res >= 0, t, ub)
            with np.errstate(all="ignore"):
                new = t - res / d2K(t)
            new = np.where((new >= lb) & (new <= ub), new, (lb + ub) / 2)
            done = np.all(np.abs(new - t) <= 4 * np.finfo(float).eps * np.abs(new))
            t = new
            if done:
                break
        return np.where(solvable, t, np.nan)

    return UnivariateCumulantGeneratingFunction(
        K=derivative(0),
        dK=dK,
        dK_inv=dK_inv,
        d2K=d2K,
        d3K=derivative(3),
        d4K=derivative(4),
        dK0=0.0,
        d2K0=1.0,
        d3K0=r3,
        d4K0=r4,
        loc=k1,
        scale=sd,
        domain=Domain(
            g=lower if np.isfinite(lower) else None, l=upper if np.isfinite(upper) else None
        ),
    )


def univariate_empirical(x):
    r"""
    Empirical distribution of a sample: the cgf of drawing one of the observations
    :math:`x_1,\ldots,x_n` with equal probability,

    .. math::
        K(t) = \log\frac{1}{n}\sum_{i=1}^n e^{tx_i}, \qquad t\in\mathbb{R}.

    The cgf is that of the standardized sample, with ``loc`` and ``scale`` the sample mean and
    standard deviation (``scale`` is 1 for a constant sample), so numerical derivatives do not
    depend on the scale of the data. :math:`K` and its first three derivatives are exact
    (evaluated stably with ``logsumexp`` and ``softmax``): with the tilted weights
    :math:`w_i(t)\propto e^{tx_i}`, :math:`K'(t)=\sum_i w_i x_i`, and :math:`K''(t)` and
    :math:`K'''(t)` are the second and third central moments of the sample under these
    weights. The inverse of :math:`K'` is numerical. Note that the distribution is discrete, with support in
    :math:`[\min_i x_i, \max_i x_i]`.

    Combined with :func:`univariate_sample_mean` it approximates the bootstrap distribution
    of the sample mean without resampling (Davison and Hinkley, 1988).

    Parameters
    ----------
    x : array_like
        The observations.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf of the empirical distribution.

    Examples
    --------
    >>> import spapprox as spa
    >>> cgf = spa.univariate_empirical([1.0, 2.0, 6.0])
    >>> round(float(cgf.dK0), 6)
    3.0

    See ``examples/example_nonparametric_bootstrap.py``.

    References
    ----------
    [1] Davison, Hinkley (1988) - Saddlepoint approximations in resampling methods
    [2] Butler (2007) - Saddlepoint Approximations with Applications, Section 3.4
    """

    return _weighted_discrete(x, None)


def discrete(values, probs):
    r"""
    Finite discrete distribution: :math:`X=v_j` with probability :math:`p_j`, so

    .. math::
        K(t) = \log\sum_j p_j e^{tv_j}, \qquad t\in\mathbb{R}.

    As in :func:`univariate_empirical`, the cgf is that of the standardized variable, with
    ``loc`` and ``scale`` the mean and standard deviation, and :math:`K` and its first four
    derivatives are exact: with the tilted weights :math:`w_j(t)\propto p_je^{tv_j}`,
    :math:`K'(t)` is the tilted mean and :math:`K''(t)`, :math:`K'''(t)` and :math:`K''''(t)`
    are the tilted cumulants. The inverse of :math:`K'` is numerical. If the values are
    integers, :math:`X` is a lattice variable; pass their greatest common divisor as ``delta``
    to the lattice cdf.

    A typical use is the severity of a compound sum, as in :func:`creditrisk_plus`.

    Parameters
    ----------
    values : array_like
        The values :math:`v_j`, finite. They need not be distinct or sorted.
    probs : array_like
        The probabilities :math:`p_j`, nonnegative and summing to one. Values with probability
        0 are dropped.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf of the discrete distribution.

    Examples
    --------
    >>> import spapprox as spa
    >>> cgf = spa.discrete([0, 1, 5], [0.5, 0.3, 0.2])
    >>> round(float(cgf.dK0), 6), round(float(cgf.d2K0), 6)
    (1.3, 3.61)
    """
    values = np.asanyarray(values, dtype=float).ravel()
    probs = np.asanyarray(probs, dtype=float).ravel()
    if values.shape != probs.shape or values.size == 0:
        raise ValueError("values and probs should be nonempty and of the same length")
    if not np.all(np.isfinite(values)):
        raise ValueError("values should be finite")
    if not (np.all(np.isfinite(probs)) and np.all(probs >= 0)):
        raise ValueError("probs should be nonnegative")
    if not np.isclose(probs.sum(), 1, rtol=0, atol=1e-10):
        raise ValueError(f"probs should sum to one, got {probs.sum()}")
    keep = probs > 0
    return _weighted_discrete(values[keep], probs[keep] / probs[keep].sum())


def finite_population_sum(x, n):
    r"""
    The sum of ``n`` values drawn without replacement from a finite population
    :math:`x_1,\ldots,x_N`, all samples being equally likely:

    .. math::
        K(t) = \log\binom{N}{n}^{-1}\sum_{|A|=n}\exp\Big(t\sum_{j\in A}x_j\Big),
        \qquad t\in\mathbb{R}.

    The mean of the sample has cgf ``finite_population_sum(x, n) / n``. It varies less than that of
    a sample drawn with replacement, :func:`univariate_empirical` with
    :func:`univariate_sample_mean`: the variance is smaller by a factor :math:`(N-n)/(N-1)`.
    Typical uses are survey sampling and two-sample permutation tests, where ``x`` is the pooled
    sample. For a population of zeros and ones it is the hypergeometric distribution.

    :math:`K` and its first four derivatives are exact. For a small population they come from a
    recursion that adds the units one by one and has positive terms only, so nothing cancels. The
    recursion (5)-(6) of Wang (1993) does cancel, and fails from :math:`n\approx 20` on. For a large
    population, where the recursion is slow, they come from a representation with independent
    Bernoulli indicators :math:`I_j`, with :math:`P(I_j=1)=q_j=1/(1+e^{-\alpha-tx_j})` and
    :math:`\alpha` such that :math:`\sum_jq_j=n`:

    .. math::
        \sum_{|A|=n}\exp\Big(t\sum_{j\in A}x_j\Big)
        = e^{-n\alpha}\prod_j\big(1+e^{\alpha+tx_j}\big)\,P\Big(\sum_jI_j=n\Big),

    where the probability is a discrete Fourier sum of few terms. Both agree to about 1e-13. The
    second takes about 4 ms per value of :math:`t` for :math:`N=2000`, and its time is proportional
    to :math:`N`. More than half of the population is handled as what the sample leaves behind.

    If the values are integers, the sum is a lattice variable: pass their span as ``delta`` to the
    cdf, see the example. :math:`K'` runs from the sum of the ``n`` smallest to that of the ``n``
    largest values; at these ends there is no saddle point.

    Parameters
    ----------
    x : array_like
        The values of the population, a vector of length :math:`N`.
    n : int
        The size of the sample, :math:`1\leq n\leq N`. With :math:`n=N`, or a constant population,
        the sum is a constant.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf of the sum.

    Examples
    --------
    The mean of three out of five values, by its mean and variance:

    >>> import spapprox as spa
    >>> cgf = spa.finite_population_sum([1, 2, 4, 7, 11], 3) / 3
    >>> round(float(cgf.dK0), 6), round(float(cgf.d2K0), 6)
    (5.0, 2.2)

    The probability of at most 3 marked units in a sample of 15 out of 50, of which 20 are marked,
    which agrees with the exact value in four decimals:

    >>> cgf = spa.finite_population_sum([1] * 20 + [0] * 30, 15)
    >>> round(float(spa.UnivariateSaddlePointApprox(cgf).cdf(x=3.0, delta=1)), 4)
    0.0553

    References
    ----------
    [1] Wang (1993) - Saddlepoint expansions in finite population problems
    [2] Booth, Butler (1990) - Randomization distributions and saddlepoint approximations in
        generalized linear models
    """
    x = np.asanyarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("x should be one-dimensional")
    x = np.asarray(x)
    N = len(x)
    if N == 0 or not np.all(np.isfinite(x)):
        raise ValueError("x should be nonempty and finite")
    if not (isinstance(n, (int, np.integer)) and 1 <= n <= N):
        raise ValueError(f"n should be an integer from 1 to {N}, got {n}")
    n = int(n)
    mean = x.mean()
    z = x - mean
    var = n * (N - n) / (N - 1) * np.mean(z**2) if N > 1 else 0.0
    if not var > 0 or np.ptp(x) == 0:

        def zero(t):
            return np.zeros(np.shape(t))

        cgf = UnivariateCumulantGeneratingFunction(
            zero, dK=zero, d2K=zero, d3K=zero, d4K=zero, loc=n * mean
        )
        cgf._dK_range = (0.0, 0.0)
        return cgf
    scale = np.sqrt(var)
    z /= scale
    z -= z.mean()
    ends = np.sort(z)
    # The sample and the rest add up to zero, so K(t) for n is K(-t) for N - n
    m, units = (n, z) if 2 * n <= N else (N - n, -z)
    exact = _finite_population_recursion if N * m <= 1000 else _finite_population_contour
    last = {"t": None, "terms": None}

    def derivative(k):
        def f(t):
            # All orders come out of one pass, and are usually asked for at the same t
            t = np.asarray(t, dtype=float)
            if last["t"] is None or not np.array_equal(last["t"], t):
                last["terms"] = exact(units, m, t.ravel())
                last["t"] = t.copy()
            return last["terms"][k].reshape(t.shape).copy()

        return f

    cgf = UnivariateCumulantGeneratingFunction(
        derivative(0),
        dK=derivative(1),
        d2K=derivative(2),
        d3K=derivative(3),
        d4K=derivative(4),
        loc=n * mean,
        scale=scale,
    )
    cgf._dK_range = (float(ends[:n].sum()), float(ends[-n:].sum()))
    return cgf


def _finite_population_recursion(x, n, t):
    r"""
    :math:`K` to :math:`K''''` of :func:`finite_population_sum` at a vector ``t``, as an array of
    shape ``(5, len(t))``.

    After ``j`` units, the sum of a sample of size ``k`` from them is a mixture: unit ``j`` is in
    it with probability ``k / j``, and the others are a sample of size ``k - 1``, or else of size
    ``k``, from the first ``j - 1``. So ``L[k]``, the cgf for size ``k``, and the cumulants ``c``
    follow from those of ``j - 1`` units by the law of total cumulance.
    """
    N = len(x)
    L = np.full((n + 1, len(t)), -np.inf)
    L[0] = 0
    c = np.zeros((4, n + 1, len(t)))
    for j, xj in enumerate(x, 1):
        # Only the sizes that can still grow to n
        now = slice(max(1, n - N + j), min(j, n) + 1)
        before = slice(now.start - 1, now.stop - 1)
        k = np.arange(now.start, now.stop)[:, None]
        with np.errstate(divide="ignore"):
            without = np.log1p(-k / j) + L[now]
        including = np.log(k / j) + t * xj + L[before]
        total = np.logaddexp(without, including)
        p, q = np.exp(including - total), np.exp(without - total)
        k1, k2, k3, k4 = c[:, now]
        d, d2, d3 = c[0, before] + xj - k1, c[1, before] - k2, c[2, before] - k3
        pq, dd = p * q, d * d
        c[:, now] = (
            k1 + p * d,
            q * k2 + p * c[1, before] + pq * dd,
            q * k3 + p * c[2, before] + pq * d * (3 * d2 + (q - p) * dd),
            q * k4
            + p * c[3, before]
            + pq * (4 * d * d3 + 3 * d2**2 + 6 * (q - p) * dd * d2 + (1 - 6 * pq) * dd**2),
        )
        L[now] = total
    return np.concatenate([L[n:], c[:, n]])


def _finite_population_contour(x, n, t):
    r"""
    The same as :func:`_finite_population_recursion`, with ``0 < n < len(x)``, in time
    proportional to ``len(x)``.

    With the indicators :math:`I_j` of :func:`finite_population_sum`, :math:`P(\sum_jI_j=n)` is the
    average of :math:`e^{-in\omega}\prod_j(1-q_j+q_je^{i\omega})` over ``M`` equidistant
    :math:`\omega`, up to the probability that the count is off by a multiple of ``M``. As
    :math:`\alpha` is free, it is kept fixed while differentiating. The derivatives are then those
    of a mixture over :math:`\omega` with complex weights, whose components have the cumulants of
    Bernoulli sums. The :math:`\alpha` with :math:`\sum_jq_j=n` centres the count at ``n``, so the
    sum has little cancellation.
    """
    N = len(x)
    alpha0 = np.log(n / (N - n))

    def probability(q, p, v):
        """Weights that sum to one, ``log P(count = n)``, and the complex tilted ``q`` and ``p``."""
        # Bernstein's inequality: the count is off by M or more with probability below e^-40
        M = min(N + 1, int(np.ceil(14 + np.sqrt(178 + 80 * v))))
        M += 1 - M % 2  # odd, so that no node is at pi, where a factor can be zero
        w = 2 * np.pi * np.arange(M // 2 + 1) / M
        w = w[v * (1 - np.cos(w)) < 45]  # the product is at most exp(-v (1 - cos w))
        e = np.exp(1j * w)[:, None]
        factor = p + q * e
        # Every factor is at most 1 in absolute value, so the product cannot overflow
        g = np.prod(factor, axis=1) * np.exp(-1j * n * w)
        g[1:] *= 2  # conjugate pairs
        total = g.real.sum()
        return g / total, np.log(total / M), q * e / factor, p / factor

    # Computed as at the other t below, so that K(0) is exactly zero
    q0, p0 = expit(alpha0), expit(-alpha0)
    log_p0 = probability(np.full(N, q0), np.full(N, p0), np.full(N, q0 * p0).sum())[1]
    out = np.empty((5, len(t)))
    for i, ti in enumerate(t):
        y = ti * x
        # Relative to the edge of the sample at a large t, which keeps alpha moderate
        edge = np.partition(y, [N - n - 1, N - n])[[N - n - 1, N - n]].mean()
        y -= edge
        alpha = _count_tilt(y, n, alpha0)
        z = alpha + y
        q, p = expit(z), expit(-z)
        v = q * p
        V = v.sum()
        g, log_p, Q, P = probability(q, p, V)
        # The product over its value at t = 0
        shift = alpha - edge - alpha0
        step = z - alpha0
        small = np.abs(step) < 1
        ratio = np.where(
            small,
            np.log1p(q0 * np.expm1(np.where(small, step, 0))),
            np.logaddexp(np.log1p(-q0), np.log(q0) + step),
        )
        # Given the count, a shift of x only adds a constant: uncorrelate the sum and the count
        centre = v @ x / V if V > 0 else 0.0
        u = x - centre
        k2 = Q * P
        l1, l2, l3, l4 = Q @ u, k2 @ u**2, (k2 * (P - Q)) @ u**3, (k2 * (1 - 6 * k2)) @ u**4
        m = (g @ l1).real
        d = l1 - m
        c2 = (g @ (l2 + d**2)).real
        c3 = (g @ (l3 + 3 * l2 * d + d**3)).real
        c4 = (g @ (l4 + 3 * l2**2 + 4 * l3 * d + 6 * l2 * d**2 + d**4)).real - 3 * c2**2
        # Next to an end of the range K'' vanishes, and rounding can make it negative
        out[:, i] = ratio.sum() - n * shift + log_p - log_p0, n * centre + m, max(c2, 0.0), c3, c4
    return out


def _count_tilt(y, n, alpha0, max_iter=100):
    r"""
    The :math:`\alpha` with :math:`\sum_j1/(1+e^{-\alpha-y_j})=n`, by Newton's method within a
    bracket. Any value near it will do for :func:`_finite_population_contour`.
    """
    lo, hi = alpha0 - y.max(), alpha0 - y.min()
    # The first is right for a small spread of y, the second, at the edge, for a large one
    alpha = min((alpha0 - y.mean(), 0.0), key=lambda a: abs(expit(a + y).sum() - n))
    for _ in range(max_iter):
        q = expit(alpha + y)
        excess, v = q.sum() - n, q @ (1 - q)
        if abs(excess) <= 1e-6 * np.sqrt(v) + 1e-9:
            break
        lo, hi = (lo, alpha) if excess > 0 else (alpha, hi)
        new = alpha - excess / v if v > 0 else np.inf
        alpha = new if lo < new < hi else (lo + hi) / 2
    return alpha


def _weighted_discrete(x, p):
    r"""
    The cgf of :math:`X=x_j` with probability :math:`p_j` (equal if ``p`` is ``None``), see
    :func:`discrete` and :func:`univariate_empirical`.
    """
    x = np.asanyarray(x, dtype=float)
    p = np.full(len(x), 1 / len(x)) if p is None else np.asanyarray(p, dtype=float)
    logp = np.log(p)
    loc = p @ x
    scale = np.sqrt(p @ (x - loc) ** 2)
    scale = 1.0 if not scale > 0 else scale
    x = (x - loc) / scale

    def log_terms(t):
        tx = t * x if t.ndim == 0 else np.atleast_2d(t).T.dot(np.atleast_2d(x))
        return tx + logp

    # Use logsumexp and softmax to prevent overflow for large t * x
    @type_wrapper(xloc=0)
    def K(t):
        y = logsumexp(log_terms(t), axis=-1)
        return y.tolist() if t.ndim == 1 else y

    def tilted_weights(t):
        return softmax(log_terms(t), axis=-1)

    # The derivatives are the mean and central moments of the exponentially tilted distribution
    def tilted_central_moment(t, k):
        w = tilted_weights(t)
        m = (w * x).sum(axis=-1, keepdims=True)
        return (w * (x - m) ** k).sum(axis=-1)

    @type_wrapper(xloc=0)
    def dK(t):
        y = (tilted_weights(t) * x).sum(axis=-1)
        return y.tolist() if t.ndim == 1 else y

    @type_wrapper(xloc=0)
    def d2K(t):
        y = tilted_central_moment(t, 2)
        return y.tolist() if t.ndim == 1 else y

    @type_wrapper(xloc=0)
    def d3K(t):
        y = tilted_central_moment(t, 3)
        return y.tolist() if t.ndim == 1 else y

    @type_wrapper(xloc=0)
    def d4K(t):
        y = tilted_central_moment(t, 4) - 3 * tilted_central_moment(t, 2) ** 2
        return y.tolist() if t.ndim == 1 else y

    cgf = UnivariateCumulantGeneratingFunction(
        K, dK=dK, d2K=d2K, d3K=d3K, d4K=d4K, loc=loc, scale=scale
    )
    cgf._dK_range = (float(x.min()), float(x.max()))  # K' is a weighted mean of the x_j
    cgf._raw_points = (x, p)
    return cgf


def multivariate_sample_mean(cgf, sample_size):
    r"""
    Cumulant generating function of the sample mean of i.i.d. copies of a random vector.

    Given :math:`n` i.i.d. random vectors with cumulant generating function :math:`K`, the
    cumulant generating function of the sample mean :math:`\bar{X}` is

    .. math::
        K_{\bar{X}}(t) = n K(t/n),

    the multivariate analogue of :func:`univariate_sample_mean`. With :math:`X=AZ+b`, as
    described by the ``loc`` :math:`b` and ``scale`` :math:`A` of ``cgf``,
    :math:`K_{\bar{X}}(t)=nK_Z(A^Tt/n)+<b,t>`. The result is therefore built from the
    standardized functions of ``cgf`` multiplied by :math:`n`, with scale :math:`A/n`, so the
    domain of ``cgf`` carries over unchanged. Supplied derivatives, ``dK_inv`` and cached
    cumulants are transformed accordingly; missing derivatives are computed numerically.

    Parameters
    ----------
    cgf : MultivariateCumulantGeneratingFunction
        The cgf :math:`K` of a single observation.
    sample_size : int
        The sample size :math:`n`, a positive integer.

    Returns
    -------
    MultivariateCumulantGeneratingFunction
        The cgf of :math:`\bar{X}`.

    Examples
    --------
    >>> import numpy as np
    >>> import spapprox as spa
    >>> cgf = spa.multivariate_sample_mean(spa.multivariate_norm(cov=np.eye(2)), 4)
    >>> cgf.cov.tolist()
    [[0.25, 0.0], [0.0, 0.25]]

    See :func:`multivariate_empirical` and ``examples/example_bootstrap_conditional.py``.

    References
    ----------
    [1] Butler (2007) - Saddlepoint Approximations with Applications, Section 3.1
    """
    if not isinstance(cgf, MultivariateCumulantGeneratingFunction):
        raise TypeError("cgf must be a MultivariateCumulantGeneratingFunction")
    if not (isinstance(sample_size, (int, np.integer)) and sample_size > 0):
        raise ValueError("sample_size must be a positive integer")
    n = int(sample_size)

    def times_n(f):
        return None if f is None else (lambda t, f=f: n * np.asanyarray(f(t)))

    def cache_times_n(c):
        return None if c is None else n * np.asanyarray(c)

    dK_inv = cgf._dK_inv
    return MultivariateCumulantGeneratingFunction(
        times_n(cgf._K),
        dim=cgf.dim,
        loc=cgf.loc,
        scale=np.asanyarray(cgf.scale) / n,
        dK=times_n(cgf._dK),
        dK_inv=None if dK_inv is None else (lambda x, f=dK_inv: f(np.asanyarray(x) / n)),
        d2K=times_n(cgf._d2K),
        d3K=times_n(cgf._d3K),
        d4K=times_n(cgf._d4K),
        dK0=cache_times_n(cgf._dK0_raw_cache),
        d2K0=cache_times_n(cgf._d2K0_raw_cache),
        d3K0=cache_times_n(cgf._d3K0_raw_cache),
        d4K0=cache_times_n(cgf._d4K0_raw_cache),
        domain=cgf.domain,
        numdiff_backend=cgf._numdiff_backend,
    )


def multivariate_empirical(x):
    r"""
    Empirical distribution of a multivariate sample: the cgf of drawing one of the
    observations :math:`x_1,\ldots,x_n\in\mathbb{R}^d` with equal probability,

    .. math::
        K(t) = \log\frac{1}{n}\sum_{i=1}^n e^{<t,x_i>}, \qquad t\in\mathbb{R}^d,

    the multivariate analogue of :func:`univariate_empirical`. The cgf is that of the
    standardized sample, with ``loc`` the sample mean and ``scale`` the vector of sample
    standard deviations (1 for a constant column). :math:`K` and its first three derivatives
    are exact, evaluated stably with ``logsumexp`` and ``softmax``: with the tilted weights
    :math:`w_i(t)\propto e^{<t,x_i>}`, :math:`K'(t)=\sum_i w_ix_i`, and :math:`K''(t)` and
    :math:`K'''(t)` are the second and third central moment tensors of the sample under these
    weights. The inverse of :math:`K'` is numerical, and exists in the interior of the convex
    hull of the sample.

    Combined with :func:`multivariate_sample_mean` it gives the bootstrap distribution of a
    vector mean without resampling, and with
    :meth:`~spapprox.MultivariateSaddlePointApprox.conditional_cdf` the conditional
    bootstrap distribution of one component of the mean given the others (Davison and
    Hinkley, 1988; Booth, Hall and Wood, 1992, Section 4).

    Parameters
    ----------
    x : array_like
        The observations, of shape ``(n, d)`` with ``d >= 2``.

    Returns
    -------
    MultivariateCumulantGeneratingFunction
        The cgf of the empirical distribution.

    Examples
    --------
    >>> import spapprox as spa
    >>> cgf = spa.multivariate_empirical([[1.0, 0.0], [2.0, 1.0], [6.0, 5.0]])
    >>> cgf.dK0.tolist()
    [3.0, 2.0]

    See ``examples/example_bootstrap_conditional.py``.

    References
    ----------
    [1] Davison, Hinkley (1988) - Saddlepoint approximations in resampling methods
    [2] Booth, Hall, Wood (1992) - Bootstrap estimation of conditional distributions
    [3] Butler (2007) - Saddlepoint Approximations with Applications, Section 3.4
    """
    x = np.asanyarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] < 2 or x.shape[0] < 1:
        raise ValueError("x must have shape (n, d) with n >= 1 and d >= 2")
    loc = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    z = (x - loc) / scale
    n = len(z)

    # Use logsumexp and softmax to prevent overflow for large <t, x>
    def K(t):
        return logsumexp(np.asanyarray(t, float) @ z.T, axis=-1) - np.log(n)

    def tilted(t):
        w = softmax(np.asanyarray(t, float) @ z.T, axis=-1)
        return w, z - (w @ z)[..., None, :]

    def dK(t):
        return softmax(np.asanyarray(t, float) @ z.T, axis=-1) @ z

    # The derivatives are the central moment tensors of the exponentially tilted sample
    def d2K(t):
        w, c = tilted(t)
        return np.einsum("...i,...ij,...ik->...jk", w, c, c)

    def d3K(t):
        w, c = tilted(t)
        return np.einsum("...i,...ij,...ik,...il->...jkl", w, c, c, c)

    def d4K(t):
        return _fourth_cumulant(*tilted(t))

    return MultivariateCumulantGeneratingFunction(
        K, dim=z.shape[1], dK=dK, d2K=d2K, d3K=d3K, d4K=d4K, loc=loc, scale=scale
    )


def _fourth_cumulant(w, c):
    r"""
    Fourth cumulant tensor of a discrete distribution with probabilities ``w`` (shape
    ``(..., m)``) on points with deviations ``c`` from the mean (shape ``(..., m, d)``):
    :math:`\mu_{ijkl}-\mu_{ij}\mu_{kl}-\mu_{ik}\mu_{jl}-\mu_{il}\mu_{jk}`, with
    :math:`\mu` the central moments.
    """
    mu4 = np.einsum("...o,...oi,...oj,...ok,...ol->...ijkl", w, c, c, c, c)
    mu2 = np.einsum("...o,...oi,...oj->...ij", w, c, c)
    return (
        mu4
        - np.einsum("...ij,...kl->...ijkl", mu2, mu2)
        - np.einsum("...ik,...jl->...ijkl", mu2, mu2)
        - np.einsum("...il,...jk->...ijkl", mu2, mu2)
    )


def _jensen_fourth(S):
    r"""
    :math:`S_{il}S_{lj}S_{jk}S_{ki}+S_{ij}S_{jl}S_{lk}S_{ki}+S_{ij}S_{jk}S_{kl}S_{li}`, the
    fourth derivative of :func:`jensen_multivariate_gamma` divided by :math:`2a`, from
    :math:`\partial S_{ij}/\partial t_l=S_{il}S_{lj}`.
    """
    return (
        np.einsum("...il,...lj,...jk,...ki->...ijkl", S, S, S, S)
        + np.einsum("...ij,...jl,...lk,...ki->...ijkl", S, S, S, S)
        + np.einsum("...ij,...jk,...kl,...li->...ijkl", S, S, S, S)
    )


def poisson(mu=1):
    r"""
    Poisson distribution with mean ``mu``, as ``scipy.stats.poisson(mu)``.

    The cgf is exact and in closed form,

    .. math::
        K(t) = \mu(e^t-1), \qquad t\in\mathbb{R}.

    There are no ``loc`` and ``scale`` parameters. The distribution is a lattice
    distribution with span 1; use the continuity-corrected cdf of the approximation classes
    for tail probabilities.

    Parameters
    ----------
    mu : float, optional
        Mean, positive. Default is 1.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, with analytic derivatives and ``dK_inv``.

    Examples
    --------
    >>> import spapprox as spa
    >>> float(spa.poisson(3).d3K0)
    3.0

    References
    ----------
    [1] Butler (2007) - Saddlepoint Approximations with Applications, Section 1.2
    """
    return UnivariateCumulantGeneratingFunction(
        K=lambda t, mu=mu: mu * (np.exp(t) - 1),
        dK=lambda t, mu=mu: mu * np.exp(t),
        dK_inv=lambda x, mu=mu: np.log(x / mu),
        d2K=lambda t, mu=mu: mu * np.exp(t),
        d3K=lambda t, mu=mu: mu * np.exp(t),
        d4K=lambda t, mu=mu: mu * np.exp(t),
    )


def binomial(n=1, p=0.5):
    r"""
    Binomial distribution with ``n`` trials and success probability ``p``, as
    ``scipy.stats.binom(n, p)``.

    The cgf is exact and in closed form,

    .. math::
        K(t) = n\log(1-p+pe^t), \qquad t\in\mathbb{R}.

    There are no ``loc`` and ``scale`` parameters. The distribution is a lattice
    distribution with span 1 and support :math:`\{0,\ldots,n\}`.

    Parameters
    ----------
    n : int, optional
        Number of trials. Default is 1.
    p : float, optional
        Success probability, in :math:`(0, 1)`. Default is 0.5.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, with analytic derivatives and ``dK_inv``.

    Examples
    --------
    >>> import spapprox as spa
    >>> cgf = spa.binomial(n=10, p=0.3)
    >>> round(float(cgf.dK0), 6), round(float(cgf.d2K0), 6)
    (3.0, 2.1)

    References
    ----------
    [1] Butler (2007) - Saddlepoint Approximations with Applications, Section 1.2
    """
    return UnivariateCumulantGeneratingFunction(
        K=lambda t: _binomial_K(t, n, p),
        dK=lambda t: n * _tilted_success(t, p)[0],
        dK_inv=lambda x: logit(np.asarray(x) / n) - logit(p),
        d2K=lambda t: n * np.prod(_tilted_success(t, p), axis=0),
        d3K=lambda t: _binomial_d3K(t, n, p),
        d4K=lambda t: _binomial_d4K(t, n, p),
    )


def _binomial_K(t, n, p):
    """The binomial cgf, without overflow for a large ``t`` or loss of digits for a small one."""
    t = np.asarray(t, dtype=float)
    a = p * np.expm1(np.minimum(t, 1.0))
    with np.errstate(divide="ignore"):  # p = 0 or 1
        large = np.logaddexp(np.log1p(-p), np.log(p) + t)
        return n * np.where((np.abs(a) < 0.5) & (t < 1), np.log1p(np.maximum(a, -0.5)), large)


def _tilted_success(t, p):
    r"""
    The tilted success probability :math:`p_t=pe^t/(1-p+pe^t)` and :math:`1-p_t`, each with
    full relative accuracy, and without overflow.
    """
    t = np.asarray(t, dtype=float)
    e = np.exp(-np.abs(t))
    a, b = np.where(t < 0, p * e, p), np.where(t < 0, 1 - p, (1 - p) * e)
    return a / (a + b), b / (a + b)


def _binomial_d3K(t, n, p):
    """Third derivative :math:`np_t(1-p_t)(1-2p_t)` of the binomial cgf."""
    a, b = _tilted_success(t, p)
    return n * a * b * (b - a)


def _binomial_d4K(t, n, p):
    """Fourth derivative :math:`np_t(1-p_t)(1-6p_t(1-p_t))` of the binomial cgf."""
    a, b = _tilted_success(t, p)
    return n * a * b * (1 - 6 * a * b)


def bernoulli(p=0.5):
    r"""
    Cumulant generating function of a Bernoulli distribution, :math:`K(t)=\log(1-p+pe^t)`.

    Equivalent to ``binomial(n=1, p=p)``.
    """
    return binomial(n=1, p=p)


def negative_binomial(r=1, p=0.5):
    r"""
    Negative binomial distribution of the number of failures before the :math:`r`-th success,
    with success probability :math:`p`, parametrized as ``scipy.stats.nbinom(r, p)``.

    With :math:`q=1-p`, the cumulant generating function is

    .. math::
        K(t) = r\log p - r\log(1-qe^t), \qquad t < -\log q,

    and with :math:`z=qe^t/(1-qe^t)`, :math:`K'(t)=rz`, :math:`K''(t)=rz(1+z)`,
    :math:`K'''(t)=rz(1+z)(1+2z)` and :math:`K''''(t)=rz(1+z)(1+6z(1+z))`. The distribution is
    a lattice distribution with span 1.

    References
    ----------
    [1] Butler (2007) - Saddlepoint Approximations with Applications, Exercise 1.1
    """
    if not r > 0:
        raise ValueError("r must be positive")
    if not 0 < p < 1:
        raise ValueError("p must be in (0, 1)")
    q = 1 - p

    def z(t):
        e = q * np.exp(t)
        return e / (1 - e)

    return UnivariateCumulantGeneratingFunction(
        K=lambda t, r=r: r * np.log(p) - r * np.log(1 - q * np.exp(t)),
        dK=lambda t, r=r: r * z(t),
        dK_inv=lambda x, r=r: np.log(x / (q * (r + x))),
        d2K=lambda t, r=r: r * z(t) * (1 + z(t)),
        d3K=lambda t, r=r: r * z(t) * (1 + z(t)) * (1 + 2 * z(t)),
        d4K=lambda t, r=r: r * z(t) * (1 + z(t)) * (1 + 6 * z(t) * (1 + z(t))),
        domain=Domain(l=-np.log(q)),
    )


def geometric(p=0.5):
    r"""
    Geometric distribution of the number of trials up to and including the first success, with
    success probability :math:`p`, as ``scipy.stats.geom(p)``. The support is 1, 2, ...

    With :math:`q=1-p`, the cgf is exact and in closed form,

    .. math::
        K(t) = \log p + t - \log(1-qe^t), \qquad t < -\log q.

    It is one plus the number of failures before the first success, ``negative_binomial(1, p)``,
    so use the latter for the geometric distribution that starts at 0. There are no ``loc`` and
    ``scale`` parameters. The distribution is a lattice distribution with span 1; use the
    continuity-corrected cdf of the approximation classes for tail probabilities.

    Parameters
    ----------
    p : float, optional
        Success probability, strictly between 0 and 1. Default is 0.5. For ``p = 1`` the
        variable is the constant 1, which can be added to a cgf as a number.

    Returns
    -------
    UnivariateCumulantGeneratingFunction
        The cgf, with analytic derivatives and ``dK_inv``.

    Examples
    --------
    >>> import spapprox as spa
    >>> float(spa.geometric(0.25).dK0)
    4.0

    The number of rolls of a die until all six faces have appeared (the first roll always shows
    a new face):

    >>> rolls = 1 + sum(spa.geometric(k / 6) for k in range(1, 6))
    >>> round(float(rolls.dK0), 4)
    14.7

    See ``examples/example_coupon_collector.py``.

    References
    ----------
    [1] Butler (2007) - Saddlepoint Approximations with Applications, Exercise 1.1
    """
    return negative_binomial(r=1, p=p) + 1
