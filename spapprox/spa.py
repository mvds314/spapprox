r"""
Saddle point approximations of densities and distribution functions.

Given the cumulant generating function :math:`K` of a random variable :math:`X` (see
:mod:`spapprox.cgf_base` and :mod:`spapprox.cgfs`), the saddle point approximation of the
density is

.. math::
    f(x) \approx \frac{1}{\sqrt{2\pi K''(t)}}\exp\big(K(t)-tx\big),
    \qquad K'(t)=x,

where :math:`t` solves the saddle point equation (Daniels, 1954). The cdf is approximated
with the Lugannani and Rice (1980) or the Barndorff-Nielsen (1986, 1990) formula, with the
continuity corrections of Daniels (1987) for lattice variables.

Classes
-------
:class:`UnivariateSaddlePointApprox`
    pdf, cdf and ppf of a univariate random variable.
:class:`UnivariateSaddlePointApproxMean`
    The same for the mean of i.i.d. copies, e.g., the bootstrap distribution of a mean.
:class:`MultivariateSaddlePointApprox`
    joint pdf, marginals, the joint cdf (Kolassa, 2003; Kolassa and Li, 2010) and the
    conditional pdf and cdf (Skovgaard, 1987) of a random vector.
:class:`BivariateSaddlePointApprox`
    adds the bivariate cdf of Wang (1990).
:class:`EstimatingEquationSaddlePointApprox`
    distribution of the root of an estimating equation, e.g., a bootstrapped or
    jackknifed M-estimator (Daniels, 1983; Booth and Butler, 1990).
:class:`MultivariateEstimatingEquationSaddlePointApprox`
    the same for a vector-valued root.
:class:`RatioSaddlePointApprox`
    distribution of a ratio :math:`X/Y` whose denominator may take both signs (Broda and
    Kan, 2016).
:class:`MixtureSaddlePointApprox`
    a finite mixture of approximations and atoms, e.g., a multimodal mixture or a compound
    sum with an atom at zero.
:class:`MultivariateMixtureSaddlePointApprox`
    the same for random vectors, e.g., the losses of several lines of business, some of which
    can be exactly zero.
:class:`ExtendedEmpiricalSaddlePointApprox`
    a density estimate from a sample, also outside its range (Fasiolo et al., 2018).

Every ``pdf`` and ``cdf`` accepts either ``x`` or the saddle point ``t``. Given ``t``,
``x=K'(t)`` is computed directly; given ``x``, the saddle point equation must be solved
numerically per point, which is slower. Generate ``t`` when sweeping a curve, or call
``fit_saddle_point_eqn`` first.

References
----------
[1] Daniels (1954) - Saddlepoint approximations in statistics
[2] Lugannani, Rice (1980) - Saddle point approximation for the distribution of the sum of
    independent random variables
[3] Daniels (1983) - Saddlepoint approximations for estimating equations
[4] Barndorff-Nielsen (1986) - Inference on full or partial parameters based on the
    standardized signed log likelihood ratio
[5] Daniels (1987) - Tail probability approximations
[6] Skovgaard (1987) - Saddlepoint expansions for conditional distributions
[7] Booth, Butler (1990) - Randomization distributions and saddlepoint approximations in
    generalized linear models
[8] Wang (1990) - Saddlepoint approximations for bivariate distributions
[9] Kolassa (2003) - Multivariate saddlepoint tail probability approximations
[10] Butler (2007) - Saddlepoint Approximations with Applications
[11] Kolassa, Li (2010) - Multivariate saddlepoint approximations in tail probability and
     conditional inference
[12] Broda, Kan (2016) - On distributions of ratios
[13] Fasiolo, Wood, Hartig, Bravington (2018) - An extended empirical saddlepoint
     approximation for intractable likelihoods
"""

import functools
import itertools
import operator
from collections.abc import Mapping
import warnings
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import scipy.optimize as spo
import scipy.stats as sps
from scipy.integrate import nquad, quad, trapezoid
from scipy.interpolate import CubicSpline, RegularGridInterpolator
from scipy.special import logsumexp

from .cgfs import (
    MultivariateCumulantGeneratingFunction,
    UnivariateCumulantGeneratingFunction,
    _bernoulli_portfolio_derivatives,
    _bernoulli_portfolio_inputs,
    _bernoulli_portfolio_saddle_points,
    _bernoulli_portfolio_support,
    _rotate_quadratic_forms,
    bernoulli_portfolio,
    bernoulli_portfolio_tilted_mean,
    equilibrium,
    mixture,
    multivariate_empirical,
    multivariate_quadratic_form,
    multivariate_sample_mean,
    negative_binomial,
    poisson,
    univariate_empirical,
    univariate_sample_mean,
)
from .cgf_base import (
    _compound,
    _count_cells,
    _count_p0,
    _ruin_kappa,
    _ruin_maximum_cgf,
    _ruin_time_cgf,
    _size_biased,
    _tilted_size_biased,
)
from .domain import Domain
from .kl import _kl_cdf as _kl_cdf_general
from .mvn import _kolassa_orthant, _mvn_logtail, _orthant_expansion
from .util import PandasWrapper, _lagrange_weights, fib, root_with_fallback, type_wrapper

try:
    import fastnorm
except ImportError:
    _has_fastnorm = False
else:
    _has_fastnorm = True


def _bvn_cdf(x, rho):
    """Standard bivariate normal cdf with correlation ``rho`` at the point ``x``."""
    if _has_fastnorm:
        return fastnorm.bivar_norm_cdf(x, rho)
    return sps.multivariate_normal([0, 0], np.array([[1, rho], [rho, 1]])).cdf(x)


def _bvn_tail_derivatives(b, c, logscale=0.0):
    r"""
    The tail probability :math:`T(\mathbf{b}) = P(\mathbf{Z}\geq\mathbf{b})` with
    :math:`\mathbf{Z}\sim N(0, A)`, :math:`A = [[1+c^2, c], [c, 1]]`, and its partial
    derivatives :math:`T_1, T_2, T_{11}, T_{12}, T_{111}, T_{112}` with respect to
    :math:`\mathbf{b}`, all multiplied by :math:`e^{c_0}` with :math:`c_0` the ``logscale``.

    The scale is applied in log-space, so that it may be large while :math:`T` underflows.
    If :math:`A^{-1}\mathbf{b}\geq 0`, i.e., if the mass of the tail is concentrated near
    its corner, :math:`T` is computed with relative accuracy by :func:`_mvn_logtail`.
    Otherwise, the bivariate normal cdf is used, which is only accurate in absolute terms.
    """
    s1 = np.sqrt(1 + c**2)
    g = c / s1
    # A^{-1} = [[1, -c], [-c, 1 + c^2]]
    if b[0] - c * b[1] >= 0 and (1 + c**2) * b[1] - c * b[0] >= 0:
        A = np.array([[1 + c**2, c], [c, 1.0]])
        T = np.exp(logscale + _mvn_logtail(b, A))
    else:
        T = np.exp(logscale) * _bvn_cdf(np.array([-b[0] / s1, -b[1]]), g)
    # Z2 | Z1 = b1 ~ N(c b1 / s1^2, 1 / s1^2), and Z1 | Z2 = b2 ~ N(c b2, 1)
    z = s1 * b[1] - g * b[0]
    lp = logscale + sps.norm.logpdf(b[0] / s1) - np.log(s1)
    # The density of Z1 at b1 times the conditional tail, and times the conditional density
    P = np.exp(lp + sps.norm.logsf(z))
    Q = np.exp(lp + sps.norm.logpdf(z))
    q1 = -b[0] / s1**2
    q2 = b[0] ** 2 / s1**4 - 1 / s1**2
    T1 = -P
    T2 = -np.exp(logscale + sps.norm.logpdf(b[1]) + sps.norm.logsf(b[0] - c * b[1]))
    T11 = -q1 * P - g * Q
    T12 = s1 * Q
    T111 = -q2 * P - 2 * g * q1 * Q - g**2 * z * Q
    T112 = s1 * q1 * Q + g * s1 * z * Q
    return T, T1, T2, T11, T12, T111, T112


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
        assert isinstance(
            cgf, (UnivariateCumulantGeneratingFunction, MultivariateCumulantGeneratingFunction)
        )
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
        assert x is not None or t is not None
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


class UnivariateSaddlePointApprox(SaddlePointApprox):
    """
    Given the cumulant generating function of a univariate random variable, this class
    provides the saddle point approximation of the probability density function
    and the cumulative distribution function.

    Parameters
    ----------
    cgf : UnivariateCumulantGeneratingFunction
        The cumulant generating function of the random variable.
    pdf_normalization : float, optional
        The normalization constant of the probability density function. If not
        provided, it will be computed using numerical integration.

    Examples
    --------
    >>> import numpy as np
    >>> import spapprox as spa
    >>> approx = spa.UnivariateSaddlePointApprox(spa.gamma(a=3))
    >>> t = np.array([-1.0, 0.0, 0.5])
    >>> np.round(approx.cdf(t=t), 4).tolist()  # at x = K'(t) = 1.5, 3, 6
    [0.1913, 0.5768, 0.938]

    The exact values are 0.1912, 0.5768 and 0.9380. For a lattice variable pass its span,
    e.g., ``approx.cdf(x=3, delta=1)``.

    See ``examples/basic_example.py`` and ``examples/example_sum_random_variables.py``.

    References
    ----------
    [1] https://en.wikipedia.org/wiki/Saddlepoint_approximation_method

    [2] Butler, R. W. (2007). Saddlepoint approximations with applications.

    [3] Kuonen, D. (2001). Computer-intensive statistical methods: Saddlepoint approximations in bootstrap and inference.
    """

    def __init__(self, cgf, pdf_normalization=None):
        assert isinstance(cgf, UnivariateCumulantGeneratingFunction)
        super().__init__(cgf, pdf_normalization)

    @type_wrapper(xloc=1)
    def _spapprox_pdf(self, x, t, fillna=np.nan):
        t = np.asanyarray(t)
        d2Kt = self.cgf.d2K(t, fillna=fillna)
        with np.errstate(divide="ignore", invalid="ignore"):
            retval = np.where(
                d2Kt > 0,
                np.exp(self.cgf.K(t) - t * x) * np.sqrt(np.divide(1, 2 * np.pi * d2Kt)),
                fillna,
            )
        return np.where(np.isnan(retval), fillna, retval)

    def _lattice_u(self, t, delta=None, correction=2):
        r"""
        :math:`u = t\sqrt{K''(t)}`, or for a lattice with span ``delta`` the Daniels (1987)
        versions :math:`2\sinh(t\delta/2)\sqrt{K''(t)}/\delta` (second continuity
        correction) and :math:`(1-e^{-t\delta})\sqrt{K''(t)}/\delta` (first).
        """
        return _lattice_u(t, self.cgf.d2K(t), delta, correction)

    def _cdf_limit_term(self, delta=None, correction=2):
        r"""
        Limit of :math:`1/w - 1/u` at :math:`t=0`: :math:`\rho_3/6`, minus
        :math:`\delta/(2\sqrt{K''(0)})` for the first continuity correction.
        """
        rho3 = self.cgf.d3K0 / np.power(self.cgf.d2K0, 3 / 2)
        if delta is not None and correction == 1:
            return rho3 / 6 - delta / 2 / np.sqrt(self.cgf.d2K0)
        return rho3 / 6

    @type_wrapper(xloc=1)
    def _spapprox_cdf_LR(self, x, t, fillna=np.nan, delta=None, correction=2, tail="lower"):
        r"""
        Lugannani-Rice saddle point approximation of the cumulative distribution as given by

        .. math::
            F(x) \approx \Phi(w) + \phi(w) \left(\frac{1}{w} - \frac{1}{u}\right)

        where :math:`\Phi` and :math:`\phi` are the cumulative and probability density
        of the standard normal distribution, respectively, and :math:`w` and :math:`u`
        are given by

        .. math::
            w = \text{sign}(t)\sqrt{2\left(tx - K(t)\right)},

        .. math::
            u = t\sqrt{K''(t)}.

        For :math:`t = 0`, the approximation is given by

        .. math::
            F(x) \approx \frac{1}{2} + \frac{K'''(0)}{6\sqrt{2\pi K''(0)^3}}.

        Reference
        ---------
        [1] Lugannani, R., & Rice, S. (1980). Saddle point approximation for the distribution of the sum of independent random variables. Advances in applied probability.

        [2] Kuonen, D. (2001). Computer-intensive statistical methods: Saddlepoint approximations in bootstrap and inference.
        """
        limit = 1 / 2 + self._cdf_limit_term(delta, correction) / np.sqrt(2 * np.pi)
        retval = self._interpolate_cdf_near_zero(
            lambda x, t: self._lugannani_rice(x, t, delta, correction, tail),
            x,
            t,
            limit if tail == "lower" else 1 - limit,
        )
        return np.where(np.isnan(retval), fillna, retval)

    def _lugannani_rice(self, x, t, delta=None, correction=2, tail="lower"):
        r"""
        :math:`\Phi(w)+\phi(w)(1/w-1/u)`, or for ``tail="upper"`` its complement
        :math:`\Phi(-w)-\phi(w)(1/w-1/u)`, which keeps its relative accuracy far in the upper
        tail, where one minus the cdf is lost to rounding.
        """
        return _lugannani_rice(x, t, self.cgf.K(t), self.cgf.d2K(t), delta, correction, tail)

    @type_wrapper(xloc=1)
    def _spapprox_cdf_BN(self, x, t, fillna=np.nan, delta=None, correction=2, tail="lower"):
        r"""
        This is an alternative implementation of the Lugannani-Rice saddle point
        approximation of the cumulative distribution.

        It is given by

        .. math::
            F(x) \approx \Phi(w + \log(u/w)/w)

        where :math:`\Phi` is the cumulative distribution of the standard normal.

        References
        ----------
        [1] Barndorff-Nielsen, O. E. (1986). Inference on full or partial parameters based on the standardized signed log likelihood ratio. Biometrika.

        [2] Bandorff-Nielsen, O. E. (1990) Approximate interval probabilities. Journal of the Royal Statistical Society. Series B (Methodological).

        [3] Kuonen, D. (2001). Computer-intensive statistical methods: Saddlepoint approximations in bootstrap and inference.
        """
        sign = 1 if tail == "lower" else -1
        retval = self._interpolate_cdf_near_zero(
            lambda x, t: self._barndorff_nielsen(x, t, delta, correction, tail),
            x,
            t,
            sps.norm.cdf(sign * self._cdf_limit_term(delta, correction)),
        )
        return np.where(np.isnan(retval), fillna, retval)

    def _barndorff_nielsen(self, x, t, delta=None, correction=2, tail="lower"):
        sign = 1 if tail == "lower" else -1
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.sign(t) * np.sqrt(2 * (t * x - self.cgf.K(t)))
            u = self._lattice_u(t, delta, correction)
            return sps.norm.cdf(sign * (w + np.log(u / w) / w))

    def _singular_width(self, width):
        r"""
        Half-width in :math:`t` of the window around :math:`t=0` that is interpolated:
        ``width`` in standardized units :math:`t\sqrt{K''(0)}`, divided by
        :math:`\max(1, |\rho_3|)` with :math:`\rho_3=K'''(0)/K''(0)^{3/2}`. The expansions
        around :math:`t=0` are in powers of :math:`\rho_3 t\sqrt{K''(0)}`, so a very skewed
        variable leaves the singular region much sooner, and a window in standardized units
        alone can reach far into its tail.
        """
        rho3 = self.cgf.d3K0 / np.power(self.cgf.d2K0, 3 / 2)
        return width / np.sqrt(self.cgf.d2K0) / max(1.0, abs(rho3))

    def _interpolate_cdf_near_zero(self, formula, x, t, limit):
        r"""
        Evaluate ``formula(x, t)``, but replace values with :math:`|t|<h` by quadratic
        interpolation through :math:`(-h, F(-h))`, :math:`(0, \text{limit})` and
        :math:`(h, F(h))`, where :math:`F` is the formula as a function of :math:`t`
        and :math:`h` is ``_cdf_singular_width``, see :meth:`_singular_width`.
        """
        x, t = np.asanyarray(x), np.asanyarray(t)
        retval = formula(x, t)
        h = self._singular_width(self._cdf_singular_width)
        # The formula may return a column per quantity, see _tilted_tail_expectation
        t = t.reshape(t.shape + (1,) * (np.ndim(retval) - t.ndim))
        near = np.abs(t) < h
        if np.any(near):
            nodes = np.array([-h, h])
            fm, fp = formula(self.cgf.dK(nodes), nodes)
            with np.errstate(invalid="ignore"):  # NaN at the nodes gives NaN, then fillna
                interp = (
                    limit
                    + (fp - fm) / (2 * h) * t
                    + (fp - 2 * limit + fm) / (2 * h**2) * np.square(t)
                )
            retval = np.where(near, interp, retval)
        return retval

    @property
    def dim(self):
        """
        Dimension of the random variable, always 1.
        """
        return 1

    @property
    def _pdf_normalization(self):
        r"""
        Integral of the unnormalized pdf, computed in terms of :math:`t` as
        :math:`\int \hat f(K'(t)) K''(t) dt`.

        The bulk is integrated over the inferred :math:`t` range. On each side where the cdf
        did reach 0 (or 1), the remaining tail is integrated up to the domain bound, so that
        the result is not biased by the truncation. Elsewhere, e.g., for lattice
        distributions, the tail is ignored, as the approximation becomes unreliable there.
        """
        if not hasattr(self, "_pdf_normalization_cache") or self._pdf_normalization_cache is None:
            self._pdf_normalization_cache = self._integrate_pdf(order=1)
        return self._pdf_normalization_cache

    @property
    def _pdf_normalization_order2(self):
        """
        Integral of the unnormalized second-order pdf, see :meth:`_pdf_normalization`.
        """
        if not hasattr(self, "_pdf_normalization_order2_cache"):
            self._pdf_normalization_order2_cache = self._integrate_pdf(order=2)
        return self._pdf_normalization_order2_cache

    def _integrate_pdf(self, order=1):
        def integrand(t):
            y = self.pdf(t=t, normalize_pdf=False, fillna=0, order=order)
            return y * self.cgf.d2K(t, fillna=0)

        def tail_integrand(t):
            # Numerical derivatives can fail (NaN) close to a domain bound, where the
            # tail mass is negligible anyway, as the cdf already reached 0 (or 1)
            return np.nan_to_num(integrand(t), nan=0.0)

        a, b, a_converged, b_converged = self._infer_t_range()
        val = quad(integrand, a=a, b=b)[0]
        lower, upper = self._t_domain_bounds()
        if a_converged and lower < a:
            val += quad(tail_integrand, a=lower, b=a)[0]
        if b_converged and b < upper:
            val += quad(tail_integrand, a=b, b=upper)[0]
        assert not np.isnan(val) and np.isfinite(val), ()
        return val

    def _second_order_terms(self, t):
        r"""
        :math:`\rho_3=K'''(t)/K''(t)^{3/2}` and
        :math:`\kappa=\rho_4/8-5\rho_3^2/24`, with :math:`\rho_4=K''''(t)/K''(t)^2`, at the
        saddle point :math:`t`.
        """
        return _second_order_terms(self.cgf.d2K(t), self.cgf.d3K(t), self.cgf.d4K(t))

    def pdf(
        self,
        x=None,
        t=None,
        normalize_pdf=None,
        fillna=np.nan,
        delta=None,
        order=1,
        **solver_kwargs,
    ):
        r"""
        Saddle point approximation of the probability density function, see
        :meth:`SaddlePointApprox.pdf`.

        With ``order=2``, the second-order approximation of Daniels (1954), Butler (2007),
        (2.32),

        .. math::
            \hat f_2(x) = \hat f(x)\left(1 + \frac{\rho_4}{8} - \frac{5\rho_3^2}{24}\right),
            \qquad \rho_3 = \frac{K'''(t)}{K''(t)^{3/2}},\quad
            \rho_4 = \frac{K''''(t)}{K''(t)^2},

        with the standardized cumulants evaluated at the saddle point :math:`t`. Where the
        correction is the same for all :math:`x`, as for the gamma distribution, normalizing
        removes it, and the normalized densities of both orders coincide. Elsewhere, e.g.,
        for a noncentral chi-square or a portfolio loss, it changes the shape of the tails.
        It uses :meth:`~spapprox.UnivariateCumulantGeneratingFunction.d4K`.

        Parameters
        ----------
        normalize_pdf : bool, optional
            Whether to normalize the density by integrating it. Default is ``None``: ``True``
            for a continuous variable, ``False`` if ``delta`` is given, as the integral of the
            density is a poor normalization for a lattice variable. The second-order density
            has a normalization of its own; ``pdf_normalization`` of the constructor is
            the one of the first-order density.
        delta : float, optional
            Span of the lattice, for a discrete random variable. Default is ``None``:
            continuous. Otherwise, the probability mass function :math:`P(X=x)\approx
            \delta f(x)` is returned, for ``x`` on the lattice. This is the saddle point
            approximation of Daniels (1983, 1987).
        order : int, optional
            1 (default) for the saddle point density, 2 for the second-order density above.

        For the other parameters see :meth:`SaddlePointApprox.pdf`.

        Returns
        -------
        float or array_like
            The approximate density, or probability mass if ``delta`` is given.

        References
        ----------
        [1] Daniels (1954) - Saddlepoint approximations in statistics

        [2] Butler (2007) - Saddlepoint Approximations with Applications, Section 2.3
        """
        if delta is not None and not delta > 0:
            raise ValueError("delta must be positive")
        _check_order(order)
        if normalize_pdf is None:
            normalize_pdf = delta is None
        if order == 1:
            y = super().pdf(x=x, t=t, normalize_pdf=normalize_pdf, fillna=fillna, **solver_kwargs)
        else:
            assert x is not None or t is not None
            if x is None:
                x = self.cgf.dK(t)
            elif t is None:
                t = self._dK_inv(x, **solver_kwargs)
            wrapper = PandasWrapper(x)
            x, t = np.asanyarray(x), np.asanyarray(t)
            with np.errstate(invalid="ignore"):
                y = np.asanyarray(self._spapprox_pdf(x, t)) * (1 + self._second_order_terms(t)[1])
            if normalize_pdf:
                y = y / self._pdf_normalization_order2
            y = np.where(np.isnan(y), fillna, y)
            y = y.tolist() if y.ndim == 0 else wrapper.wrap(y)
        return y if delta is None else y * delta

    def cdf(
        self,
        x=None,
        t=None,
        fillna=np.nan,
        backend="LR",
        delta=None,
        correction=None,
        order=1,
        tail="lower",
        **solver_kwargs,
    ):
        r"""
        Saddle point approximation of the cumulative distribution function.

        The standard Lugannani-Rice approximation is given by

        .. math::
            F(x) \approx \Phi(w) + \phi(w) \left(\frac{1}{w} - \frac{1}{u}\right)

        where :math:`\Phi` and :math:`\phi` are the cumulative and probability density
        of the standard normal distribution, respectively, and :math:`w` and :math:`u`
        are given by

        .. math::
            w = \text{sign}(t)\sqrt{2\left(tx - K(t)\right)},

        .. math::
            u = t\sqrt{K''(t)}.

        For :math:`t = 0`, the approximation is given by

        .. math::
            F(x) \approx \frac{1}{2} + \frac{K'''(0)}{6\sqrt{2\pi K''(0)^3}}.


        The alternative Barndorff-Nielsen approximation is given by

        .. math::
            F(x) \approx \Phi(w + \log(u/w)/w)

        where :math:`\Phi` is the cumulative distribution of the standard normal.
        For :math:`t = 0`, it is given by its limit

        .. math::
            F(x) \approx \Phi\left(\frac{K'''(0)}{6 K''(0)^{3/2}}\right).

        Close to :math:`t=0` both approximations suffer from catastrophic cancellation,
        so they are quadratically interpolated between the limit and the values at
        :math:`t=\pm h`, with :math:`h` given by ``_cdf_singular_width`` in
        standardized units :math:`t\sqrt{K''(0)}`.

        With ``order=2``, the second-order Lugannani-Rice approximation of Daniels (1987),
        Broda and Paolella (2011), (32.15), Butler (2007), (2.48),

        .. math::
            F(x) \approx \Phi(w) + \phi(w) \left(\frac{1}{w} - \frac{1}{u}\right)
            - \phi(w)\left(\frac{\kappa}{u} - \frac{1}{u^3} - \frac{\rho_3}{2u^2}
            + \frac{1}{w^3}\right),

        with :math:`\kappa=\rho_4/8-5\rho_3^2/24` and the standardized cumulants
        :math:`\rho_3`, :math:`\rho_4` at the saddle point, see :meth:`pdf`. For a sample
        mean its relative error is :math:`O(n^{-5/2})` instead of :math:`O(n^{-3/2})` in the
        normal deviation region. It is usually far more accurate in the tails, but not
        everywhere: far in the left tail of a noncentral chi-square it is less accurate than
        the first-order approximation. The added term cancels as :math:`1/t^3` close to
        :math:`t=0`, and is interpolated there by a cubic, see
        :meth:`partial_expectation`. It uses
        :meth:`~spapprox.UnivariateCumulantGeneratingFunction.d4K`.

        For a lattice (``delta``), the second-order term comes from the same expansion of the
        tail inversion integral :math:`\frac{1}{2\pi i}\int G(s)e^{K(s)-sx}\,ds`, with
        amplitude :math:`G(s)=\delta/(1-e^{-s\delta})` (first continuity correction) or
        :math:`\delta/(2\sinh(s\delta/2))` (second) instead of :math:`1/s`, Daniels (1987).
        Both have a simple pole with residue 1 at :math:`s=0`, and the bracket above becomes

        .. math::
            \frac{\kappa G}{\sqrt{K''}} + \frac{\rho_3 G'}{2K''} - \frac{G''}{2K''^{3/2}}
            + \frac{1}{w^3},

        at the saddle point, which for :math:`G=1/s` is the bracket above. This form is
        derived here, and checked with sympy and against exact Poisson and binomial cdfs; we
        have not seen Daniels' own second-order lattice formulas. For a binomial sum the
        relative error at a fixed :math:`x/n` falls like :math:`n^{-2}` instead of
        :math:`n^{-1}`, for both corrections and both tails. There is one exception in the tests:
        in the right tail of a Poisson variable the first continuity correction at order 1 is
        already far more accurate than its :math:`n^{-1}` rate suggests, and order 2 is less
        accurate there for large means. Far in the left tail (the first two lattice points)
        order 2 is about as accurate as order 1.

        Parameters
        ----------
        x : array_like, optional (either x or t must be provided)
            The values at which to evaluate the cumulative distribution function.
        t : array_like, optional (either x or t must be provided)
            Solution of the saddle point equation. If not provided, it will be
            computed using numerical root finding.
        fillna : float, optional
            The value to replace NaNs with.
        backend : str, optional
            The backend to use for the computation. Either 'LR' for Lugannani-Rice approximation
            or 'BN' for Barndorff-Nielsen approximation. Default is 'LR'.
        delta : float, optional
            Span of the lattice, for a discrete random variable. Default is ``None``:
            continuous. Otherwise ``x`` must lie on the lattice and the second continuity
            correction of Daniels (1987), see Butler (2007), Section 1.2.3, is used:
            :math:`P(X\leq x)` is approximated at :math:`x+\delta/2`, using
            :math:`u = 2\sinh(t\delta/2)\sqrt{K''(t)}/\delta`. If only ``t`` is
            given, it must solve the saddle point equation at :math:`x+\delta/2`.
        correction : int, optional
            Continuity correction for a lattice, only with ``delta``: 2 (default) for the
            second continuity correction above, or 1 for the first continuity correction of
            Daniels (1987), see Butler (2007), (1.27)-(1.29): :math:`P(X\leq x)=1-P(X\geq
            x+\delta)` is approximated with the saddle point at :math:`x+\delta`, without
            offset, using :math:`u=(1-e^{-t\delta})\sqrt{K''(t)}/\delta`. Its limit at
            :math:`t=0` has the extra term :math:`-\delta/(2\sqrt{K''(0)})` in
            :math:`1/w-1/u`. If only ``t`` is given, it must solve the saddle point equation
            at :math:`x+\delta`. Neither correction is uniformly more accurate; Butler
            (2007), Section 1.2.6, suggests computing both.
        order : int, optional
            1 (default), or 2 for the second-order approximation above. Order 2 requires
            ``backend="LR"``; it works with ``delta`` and either continuity correction.
        tail : str, optional
            ``"lower"`` (default) for :math:`P(X\leq x)`, or ``"upper"`` for the survival
            function :math:`P(X>x)`, one minus the approximation above, computed without the
            subtraction: :math:`\Phi(-w)-\phi(w)(1/w-1/u)` (plus the second-order term),
            :math:`\Phi(-w-\log(u/w)/w)` for ``backend="BN"``. So it keeps its relative
            accuracy far in the upper tail, where one minus the cdf is lost to rounding below
            about 1e-16. For a lattice it is :math:`P(X\geq x+\delta)`.
        **solver_kwargs
            Passed on to the solver of the saddle point equation.

        Returns
        -------
        float or array_like
            The approximate :math:`P(X\leq x)`, or :math:`P(X>x)` for ``tail="upper"``, of the
            container type of ``x``.

        References
        ----------
        [1] Lugannani, Rice (1980) - Saddle point approximation for the distribution of the
            sum of independent random variables
        [2] Barndorff-Nielsen (1986) - Inference on full or partial parameters based on the
            standardized signed log likelihood ratio
        [3] Daniels (1987) - Tail probability approximations
        [4] Butler (2007) - Saddlepoint Approximations with Applications, Sections 1.2, 2.4
        """
        assert x is not None or t is not None
        if delta is not None and not delta > 0:
            raise ValueError("delta must be positive")
        correction = _check_correction(correction, delta)
        _check_order(order)
        if order == 2 and backend != "LR":
            raise ValueError("order=2 requires backend='LR'")
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be either 'lower' or 'upper'")
        if x is None:
            x = self.cgf.dK(t)
            wrapper = PandasWrapper(x)
        else:
            wrapper = PandasWrapper(x)
            if delta is not None:
                x = np.asanyarray(x) + (delta if correction == 1 else delta / 2)
            if t is None:
                t = self._dK_inv(x, **solver_kwargs)
        kwargs = {"delta": delta, "correction": correction}
        if backend == "LR":
            y = np.asanyarray(
                self._spapprox_cdf_LR(np.asanyarray(x), np.asanyarray(t), tail=tail, **kwargs)
            )
            if order == 2:
                term = self._cdf_order2_term(np.asanyarray(x), np.asanyarray(t), **kwargs)
                y = y - term if tail == "lower" else y + term
        elif backend == "BN":
            y = np.asanyarray(
                self._spapprox_cdf_BN(np.asanyarray(x), np.asanyarray(t), tail=tail, **kwargs)
            )
        else:
            raise ValueError("backend must be either 'LR' or 'BN'")
        y = np.where(np.isnan(y), fillna, y)
        return y.tolist() if y.ndim == 0 else wrapper.wrap(y)

    def _cdf_order2_term(self, x, t, delta=None, correction=2):
        r"""
        The term :math:`\phi(w)B` that the second-order Lugannani-Rice cdf subtracts, see
        :meth:`cdf`, with

        .. math::
            B = \frac{\kappa G}{\sqrt{K''}} + \frac{\rho_3 G'}{2K''}
            - \frac{G''}{2K''^{3/2}} + \frac{1}{w^3}

        at the saddle point, where :math:`G` is the amplitude of the tail inversion integral,
        see :meth:`_tail_amplitude`. For :math:`G=1/s` this is
        :math:`\kappa/u-1/u^3-\rho_3/(2u^2)+1/w^3`. It cancels as :math:`1/t^3` close to
        :math:`t=0`, and its limit there needs the fifth cumulant, so near :math:`t=0` it is
        interpolated by the cubic through :math:`t=\pm h,\pm 2h`, see
        :meth:`_interpolate_near_zero_poly`.
        """

        def term(x, t):
            derivatives = [f(t) for f in (self.cgf.K, self.cgf.d2K, self.cgf.d3K, self.cgf.d4K)]
            return _cdf_order2_term(x, t, *derivatives, delta, correction)

        return self._interpolate_near_zero_poly(term, x, t)

    @staticmethod
    def _tail_amplitude(t, delta=None, correction=2):
        r"""
        The amplitude :math:`G(s)` of the inversion integral
        :math:`P(X\geq x)=\frac{1}{2\pi i}\int G(s)e^{K(s)-sx}\,ds`, and its first two
        derivatives, at :math:`s=t`. It has a simple pole with residue 1 at :math:`s=0`:
        :math:`1/s` for a continuous variable, and for a lattice with span :math:`\delta`
        :math:`\delta/(1-e^{-s\delta})` (first continuity correction) or
        :math:`\delta/(2\sinh(s\delta/2))` (second), Daniels (1987).
        """
        t = np.asarray(t, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if delta is None:
                return 1 / t, -1 / t**2, 2 / t**3
            if correction == 1:
                E = np.exp(-t * delta)
                d = -np.expm1(-t * delta)  # 1 - E, accurate near 0
                return (
                    delta / d,
                    -(delta**2) * E / d**2,
                    delta**3 * E * (1 + E) / d**3,
                )
            a = t * delta / 2
            csch = 1 / np.sinh(a)
            coth = 1 / np.tanh(a)
            return (
                delta / 2 * csch,
                -(delta**2) / 4 * csch * coth,
                delta**3 / 8 * csch * (coth**2 + csch**2),
            )

    @type_wrapper(xloc=1)
    def ppf(
        self,
        q,
        fillna=np.nan,
        t0=None,
        ttol=1e-4,
        order=1,
        delta=None,
        correction=None,
        tail="lower",
        **kwargs,
    ):
        r"""
        Percent point function computed as the inverse of the saddle point
        approximation of the cumulative distribution function.

        After :meth:`fit_ppf`, the ppf is interpolated linearly. Otherwise the equation
        :math:`\hat F(K'(t))=q` is solved for :math:`t` numerically, per point for scalar
        ``q`` (with :func:`scipy.optimize.root_scalar`, trying several methods and searching a
        bracket automatically) or jointly for array ``q`` (with :func:`scipy.optimize.root`),
        and :math:`K'(t)` is returned.

        Parameters
        ----------
        q : array_like
            The values at which to evaluate the inverse cumulative distribution function.
        fillna : float, optional
            The value to replace NaNs with.
        t0 : float or array_like, optional
            Starting value(s) of :math:`t` for the root finder. Default is 0.
        ttol : float, optional
            Absolute tolerance on the cdf for accepting a solution. Default is 1e-4.
        order : int, optional
            Order of the cdf that is inverted, see :meth:`cdf`. Default is 1. The fit of
            :meth:`fit_ppf` is only used for order 1.
        delta : float, optional
            Span of a lattice variable. Then the smallest lattice point :math:`x` with
            :math:`\hat F(x)\geq q` is returned, with :math:`\hat F` the lattice cdf of
            :meth:`cdf`. The lattice is assumed to contain the lower bound of the support if it
            is finite, else the upper bound if that is finite, else 0. The fit of
            :meth:`fit_ppf` is not used.
        correction : int, optional
            Continuity correction of the lattice cdf, only with ``delta``, see :meth:`cdf`.
        tail : str, optional
            ``"lower"`` (default), or ``"upper"`` for the inverse survival function: ``q`` is
            then an upper tail probability, and :math:`\hat P(X>x)=q` is solved with the upper
            tail of :meth:`cdf`, in :math:`\log` scale, by Brent's method on a bracket searched
            from :math:`t=0` towards the bound of the domain. So small upper probabilities,
            such as 1e-20, which one minus a probability cannot represent, keep their relative
            accuracy. With ``delta``, the smallest lattice point :math:`x` with
            :math:`\hat P(X>x)\leq q`.
        **kwargs
            Passed on to the root finder, e.g., ``method``; not with ``tail="upper"``.

        Returns
        -------
        float or array_like
            The approximate quantiles.

        Notes
        -----
        For ``q`` equal to 0 or 1, the lower or upper bound of the support is returned, see
        :meth:`support` (the other way round for ``tail="upper"``).
        """
        assert np.all((0 <= np.asanyarray(q)) & (np.asanyarray(q) <= 1))
        if delta is not None and not delta > 0:
            raise ValueError("delta must be positive")
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be either 'lower' or 'upper'")
        correction = _check_correction(correction, delta)
        edge = (q == 0) | (q == 1)
        if np.any(edge):
            lower, upper = self.support()
            if tail == "upper":
                lower, upper = upper, lower
            out = np.where(q == 0, lower, upper).astype(float)
            if not np.all(edge):
                if t0 is not None and np.ndim(t0) > 0:
                    t0 = np.asanyarray(t0)[~edge]
                out[~edge] = self.ppf(
                    q[~edge],
                    fillna=fillna,
                    t0=t0,
                    ttol=ttol,
                    order=order,
                    delta=delta,
                    correction=correction if delta is not None else None,
                    tail=tail,
                    **kwargs,
                )
            return out
        if delta is not None:
            return self._lattice_ppf(q, delta, correction, t0, ttol, order, tail, **kwargs)
        if tail == "upper":
            return self.cgf.dK(self._isf_t(q, order=order))
        return self.cgf.dK(self._ppf_t(q, t0=t0, ttol=ttol, order=order, **kwargs))

    def _lattice_ppf(
        self, q, delta, correction, t0=None, ttol=1e-4, order=1, tail="lower", **kwargs
    ):
        r"""
        Smallest lattice point :math:`x` with :math:`\hat F(x)\geq q`, for ``q`` strictly
        between 0 and 1, see :meth:`ppf`.

        The lattice cdf at :math:`x` uses the saddle point at :math:`x+\delta/2` (second
        continuity correction) or :math:`x+\delta` (first), and it is smooth and increasing
        in :math:`x` between the lattice points. So the continuous root :math:`x_c` of
        :math:`\hat F(x_c)=q` is found as for :meth:`ppf`, and rounded up to the lattice. The
        rounding is checked against the cdf at the neighbouring lattice points, as the root is
        only accurate to ``ttol``. Quantiles at a finite bound of the support are handled
        first, as the saddle point equation may have no root there. With ``tail="upper"``,
        ``q`` is an upper probability and the smallest lattice point with
        :math:`\hat P(X>x)\leq q` is returned, from :meth:`_isf_t`.
        """
        scalar = np.ndim(q) == 0
        q = np.atleast_1d(np.asanyarray(q, dtype=float))
        lower, upper = self.support()
        origin = lower if np.isfinite(lower) else upper if np.isfinite(upper) else 0.0
        cdf_kwargs = {"delta": delta, "correction": correction}

        def prob(x):  # the probability of the tail, P(X <= x) or P(X > x)
            with np.errstate(all="ignore"):
                y = self.cdf(
                    x=np.asanyarray(x, dtype=float), order=order, tail=tail, **cdf_kwargs
                )
            return np.asanyarray(y, dtype=float)

        def reached(x, q):  # x is at or above the quantile; False where prob is NaN
            return prob(x) >= q if tail == "lower" else prob(x) <= q

        def short(x, q):  # x is below the quantile; False where prob is NaN
            return prob(x) < q if tail == "lower" else prob(x) > q

        out = np.full(q.shape, np.nan)
        solve = np.ones(q.shape, dtype=bool)
        if np.isfinite(lower):
            at = reached(lower, q)
            out[at], solve = lower, solve & ~at
        if np.isfinite(upper):
            at = solve & short(upper - delta, q)
            out[at], solve = upper, solve & ~at
        if np.any(solve):
            if tail == "upper":
                t = self._isf_t(q[solve], order=order, cdf_kwargs=cdf_kwargs)
            else:
                if t0 is not None and np.ndim(t0) > 0:
                    t0 = np.atleast_1d(t0)[solve]
                t = self._ppf_t(
                    q[solve], t0=t0, ttol=ttol, order=order, cdf_kwargs=cdf_kwargs, **kwargs
                )
            offset = delta if correction == 1 else delta / 2
            xc = np.asanyarray(self.cgf.dK(t), dtype=float) - offset
            x = origin + delta * np.ceil((xc - origin) / delta)
            qs = q[solve]
            x = np.where(short(x, qs), x + delta, x)
            x = np.where(reached(x - delta, qs), x - delta, x)
            out[solve] = x
        return out[0] if scalar else out

    def _isf_t(self, q, order=1, cdf_kwargs=None, max_iter=200):
        r"""
        Saddle point :math:`t` of the upper quantile, the solution of
        :math:`\log\hat P(X>K'(t))=\log q`, for ``q`` strictly between 0 and 1, see
        :meth:`ppf`. The upper tail decreases in :math:`t`. The bracket is searched from
        :math:`t=0` in steps of :math:`1/\sqrt{K''(0)}` that double; a step that would leave
        the domain, or where the tail is not finite, halves the distance to the last good
        point instead. Then Brent's method. NaN where no bracket is found.
        """
        cdf_kwargs = {} if cdf_kwargs is None else cdf_kwargs
        lower, upper = self._t_domain_bounds()
        step0 = 1 / np.sqrt(float(self.cgf.d2K0))

        def f(t, logq):
            with np.errstate(all="ignore"):
                S = float(self.cdf(t=t, order=order, tail="upper", **cdf_kwargs))
            return np.log(S) - logq if 0 < S < np.inf else np.nan

        def solve(qq):
            logq = np.log(qq)
            f0 = f(0.0, logq)
            if f0 == 0:
                return 0.0
            sign = 1.0 if f0 > 0 else -1.0  # the direction of the root
            bound = upper if sign > 0 else lower
            a, step = 0.0, step0
            for _ in range(max_iter):
                b = a + sign * step
                if sign * (b - bound) >= 0:
                    b = (a + bound) / 2
                fb = f(b, logq)
                if np.isnan(fb):
                    # The tail underflowed or the formula broke down: come closer to the last
                    # good point
                    step = abs(b - a) / 2
                    if step < 1e-15 * max(1.0, abs(a)):
                        return np.nan
                    continue
                if sign * fb <= 0:
                    lo, hi = sorted((a, b))
                    return spo.brentq(lambda t: f(t, logq), lo, hi, xtol=1e-15, rtol=1e-13)
                a, step = b, 2 * abs(b - a)
            return np.nan

        q = np.asanyarray(q, dtype=float)
        return np.reshape([solve(qq) for qq in q.ravel()], q.shape)

    def _ppf_t(self, q, t0=None, ttol=1e-4, order=1, cdf_kwargs=None, **kwargs):
        r"""
        Saddle point :math:`t` of the quantile, the solution of :math:`\hat F(K'(t))=q`, for
        ``q`` strictly between 0 and 1, see :meth:`ppf`. The cdf is of the given ``order``,
        and ``cdf_kwargs`` (e.g., a lattice ``delta``) are passed on to it; the cdf is only
        ever evaluated given ``t``.
        """
        q = np.asanyarray(q)
        cdf_kwargs = {} if cdf_kwargs is None else cdf_kwargs

        def cdf(*args, **kw):
            return self.cdf(*args, order=order, **cdf_kwargs, **kw)

        if (
            order == 1
            and not cdf_kwargs
            and hasattr(self, "_cdf_cache")
            and hasattr(self, "_ppf_t_cache")
        ):
            t = np.interp(q, self._cdf_cache, self._ppf_t_cache)
        else:
            if q.ndim == 0:  # Then it is a scalar "array"
                q = q.tolist()
                kwargs["x0"] = 0 if t0 is None else t0
                bracket_methods = [
                    "bisect",
                    "brentq",
                    "brenth",
                    "ridder",
                    "toms748",
                ]
                if "method" in kwargs:
                    methods = [kwargs["method"]]
                else:
                    methods = [
                        "newton",
                        "secant",
                        "bisect",
                        "brentq",
                        "brenth",
                        "ridder",
                        "toms748",
                    ]
                # Failing methods and the bracket search hit overflow, division by zero and
                # "Derivative was zero"; the caller learns of a failure from the exception
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    for method in methods:
                        kwargs["method"] = method
                        if method in bracket_methods and "bracket" not in kwargs:
                            # find valid lb and ub
                            lb = next(
                                -1 * 0.9**i
                                for i in range(10000)
                                if ~np.isnan(self.cgf.dK(-1 * 0.9**i))
                            )
                            ub = next(
                                1 * 0.9**i
                                for i in range(10000)
                                if ~np.isnan(self.cgf.dK(1 * 0.9**i))
                            )
                            cdf_lb = cdf(t=lb, fillna=np.nan)
                            cdf_ub = cdf(t=ub, fillna=np.nan)
                            assert lb < ub and cdf_lb < cdf_ub, "cdf is assumed to be increasing"
                            lb_scalings = (1 - 1 / fib(i) for i in range(3, 100))
                            ub_scalings = (1 - 1 / fib(i) for i in range(3, 100))
                            lb_scaling = next(lb_scalings)
                            ub_scaling = next(ub_scalings)
                            # find lb through iterative scaling
                            while q < cdf_lb:
                                lb_new = lb / lb_scaling
                                x_new = self.cgf.dK(lb_new)
                                if not np.isnan(x_new):
                                    lb = lb_new
                                    cdf_lb = cdf(t=lb, fillna=np.nan)
                                    continue
                                try:
                                    lb_scaling = next(lb_scalings)
                                except StopIteration:
                                    raise Exception("Could not find valid lb")
                            # find ub through iterative scaling
                            while q > cdf_ub:
                                ub_new = ub / ub_scaling
                                x_new = self.cgf.dK(ub_new)
                                if not np.isnan(x_new):
                                    ub = ub_new
                                    cdf_ub = cdf(t=ub, fillna=np.nan)
                                    continue
                                try:
                                    ub_scaling = next(ub_scalings)
                                except StopIteration:
                                    raise Exception("Could not find valid ub")
                            assert cdf_lb <= q <= cdf_ub
                            kwargs["bracket"] = [lb, ub]
                        try:
                            res = spo.root_scalar(lambda t: cdf(t=t) - q, **kwargs)
                        except Exception:
                            continue
                        if res.converged and np.isclose(cdf(t=res.root), q, atol=ttol):
                            break
                    else:
                        raise Exception("Failed to solve the saddle point equation.")
                t = np.asanyarray(res.root)
            else:
                x0 = np.zeros(q.shape) if t0 is None else np.asanyarray(t0)
                if "method" in kwargs:
                    kwargs["methods"] = [kwargs.pop("method")]
                res = root_with_fallback(
                    lambda t, q=q: cdf(t=t) - q,
                    x0,
                    accept=lambda r: r.success and np.allclose(cdf(t=r.x), q, atol=ttol),
                    **kwargs,
                )
                if res is not None:
                    t = np.asanyarray(res.x)
                else:
                    t = np.asanyarray(
                        [
                            self._ppf_t(
                                qq,
                                t0=None if t0 is None else t0[i],
                                order=order,
                                cdf_kwargs=cdf_kwargs,
                            )
                            for i, qq in enumerate(q)
                        ]
                    )
        return t

    def partial_expectation(
        self,
        x=None,
        t=None,
        tail="lower",
        backend="Martin",
        fillna=np.nan,
        order=1,
        **solver_kwargs,
    ):
        r"""
        Saddle point approximation of the partial expectation
        :math:`G(x)=\mathbb{E}[X 1_{X\leq x}]` (``tail="lower"``) or
        :math:`H(x)=\mathbb{E}[X 1_{X>x}]=\mu-G(x)` (``tail="upper"``), with
        :math:`\mu=K'(0)`.

        The first-order approximation of Martin (2006), Broda and Paolella (2011), (32.19), is

        .. math::
            \hat G(x) = \mu\Phi(w) + \phi(w)\left(\frac{\mu}{w}-\frac{x}{u}\right)
            = \mu \hat F(x) - \phi(w)\frac{x-\mu}{u},

        with :math:`w`, :math:`u` and the Lugannani-Rice cdf :math:`\hat F` as in :meth:`cdf`.
        It is exact for the normal distribution. The second form shows that the only
        singularity at :math:`t=0` is that of the cdf, while :math:`(x-\mu)/u` tends to
        :math:`\sqrt{K''(0)}`. The upper tail uses :math:`1-\hat F(x)` instead of
        :math:`\hat F(x)` and the opposite sign of the second term.

        The approximation of Butler and Wood (2004), Broda and Paolella (2011), (32.20),
        ``backend="BW"``, adds a correction:

        .. math::
            \tilde G(x) = \hat G(x) + \phi(w)\left(\frac{x-\mu}{w^3} - \frac{1}{tu}\right),

        and :math:`\tilde H(x) = \hat H(x) - \phi(w)(\ldots)` for the upper tail, Kwok and
        Zheng (2018), (5.22c). Formally it is of first order as well, but it is often as
        accurate as the second-order approximation, see Broda and Paolella (2011), Section
        32.6. Its correction has a finite limit at :math:`t=0` that depends on the fourth
        cumulant, :math:`\sqrt{K''(0)}(\rho_4-\rho_3^2)/24`. So near :math:`t=0` it is
        interpolated by the quartic through this limit and the values at :math:`t=\pm h,\pm 2h`,
        with :math:`h` given by ``_pe_singular_width`` in standardized units. The fourth
        cumulant comes from :meth:`UnivariateCumulantGeneratingFunction.d4K`; if it cannot be
        computed, the cubic through the four values is used.

        With ``order=2``, a second-order approximation. Write
        :math:`G(x)=\mu F(x)+\int_{-\infty}^x(y-\mu)f(y)\,dy`. The cdf becomes the
        second-order cdf :math:`\hat F_2` of :meth:`cdf`. The integral is the inversion
        integral of :math:`g(s)e^{K(s)-sx}` with :math:`g(s)=(K'(s)-\mu)/s`, which has no
        pole at :math:`s=0`, so the second-order saddle point expansion applies directly:

        .. math::
            \hat G_2(x) = \mu\hat F_2(x) - \frac{\phi(w)}{\sqrt{K''(t)}}\left(
            g(1+\kappa) + \frac{g'K'''(t)}{2K''(t)^2} - \frac{g''}{2K''(t)}\right),

        with :math:`g`, :math:`g'`, :math:`g''` at :math:`t`, and
        :math:`\kappa=\rho_4/8-5\rho_3^2/24` as in :meth:`pdf`. Keeping only :math:`g`, and
        :math:`\hat F` for :math:`\hat F_2`, gives (32.19). It is exact for the normal
        distribution, and at :math:`t=0` it coincides with the Butler-Wood approximation.
        The bracket cancels as :math:`1/t^3` close to :math:`t=0`, where it tends to
        :math:`K''(0)(1+(\rho_3^2-\rho_4)/24)`, so it is interpolated by a quartic there, as
        the Butler-Wood correction. This form is derived here and checked against the exact
        gamma result, for which it cuts the error of the upper tail more than tenfold in the
        far tail. It equals, term by term, the second-order approximation of Martin (2006)
        that Broda and Paolella (2009) summarize, as stated by Kim and Kim (2015), (6):

        .. math::
            \mathbb{E}[X 1_{X\geq x}] \approx \mu\bar\Phi(w) + \phi(w)\left(\frac{x}{u}
            - \frac{\mu}{w} + \frac{\mu}{w^3} - \frac{x}{u^3} - \frac{x\rho_3}{2u^2}
            + \frac{x\kappa}{u} + \frac{1}{tu}\right),

        which the tests check. Kwok and Zheng (2018), (5.22b), presumably the same formula,
        was not available to us.

        Parameters
        ----------
        x : array_like, optional (either x or t must be provided)
            The values at which to evaluate the partial expectation.
        t : array_like, optional (either x or t must be provided)
            Solution of the saddle point equation. If not provided, it will be computed using
            numerical root finding.
        tail : str, optional
            ``"lower"`` (default) for :math:`\mathbb{E}[X 1_{X\leq x}]`, ``"upper"`` for
            :math:`\mathbb{E}[X 1_{X>x}]`. The upper tail is computed directly, without
            cancellation in :math:`\mu-G(x)` far in the right tail.
        backend : str, optional
            ``"Martin"`` (default) for (32.19), ``"BW"`` for the Butler and Wood (2004)
            version (32.20).
        fillna : float, optional
            The value to replace NaNs with.
        order : int, optional
            1 (default), or 2 for the second-order approximation above. Order 2 requires
            ``backend="Martin"``.
        **solver_kwargs
            Passed on to the solver of the saddle point equation.

        Returns
        -------
        float or array_like
            The approximate partial expectation, of the container type of ``x``.

        Notes
        -----
        Only continuous variables are supported. Kwok and Zheng (2018), Section 5.2.3, apply
        the continuous formulas to lattice valued portfolio losses with good results.

        Summaries of (32.19) circulate with errors: we found it given as
        :math:`\mu\Phi(w)+\phi(w)(w-x)/u`, :math:`\mu\Phi(w)+\phi(w)(w/u-\mu/u)` and
        :math:`\mu\Phi(w)+\phi(w)(w\mu/u-x/u)`, and the exact formula (32.18) with
        :math:`M'(0)/(2\pi)` instead of :math:`M'(0)/2`. None of these reduce to the exact
        normal result. Broda and Paolella (2011), p. 960, print both correctly. The form used
        here agrees with Kwok and Zheng (2018), (5.22a), and is exact for the normal
        distribution, which the tests check.

        References
        ----------
        [1] Martin (2006) - The saddlepoint method and portfolio optionalities. Risk Magazine.

        [2] Butler, Wood (2004) - Saddlepoint approximation for moment generating functions of
            truncated random variables. The Annals of Statistics.

        [3] Broda, Paolella (2011) - Saddlepoint approximations: a review and some new
            applications. Handbook of Computational Statistics, Section 32.3.

        [4] Kwok, Zheng (2018) - Saddlepoint Approximation Methods in Financial Engineering,
            Section 5.2.1.

        [5] Broda, Paolella (2009) - Saddlepoint approximation of expected shortfall for
            transformed means. Also UvA Econometrics Discussion Paper 2010/08.

        [6] Daniels (1987) - Tail probability approximations

        [7] Kim, Kim (2015) - Saddlepoint methods for conditional expectations with
            applications to risk management. arXiv:1510.01858.
        """
        assert x is not None or t is not None
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be either 'lower' or 'upper'")
        _check_pe_options(backend, order)
        if x is None:
            x = self.cgf.dK(t)
        elif t is None:
            t = self._dK_inv(x, **solver_kwargs)
        wrapper = PandasWrapper(x)
        y = self._partial_expectation(np.asanyarray(x), np.asanyarray(t), tail, backend, order)
        y = np.where(np.isnan(y), fillna, y)
        return y.tolist() if y.ndim == 0 else wrapper.wrap(y)

    def _partial_expectation(self, x, t, tail="lower", backend="Martin", order=1):
        x, t = np.asanyarray(x), np.asanyarray(t)
        mu = self.cgf.dK0
        sign = 1 if tail == "lower" else -1
        _, retval = self._tilted_tail_expectation(x, t, self._own_tilted_mean, tail, order)
        retval = retval[..., 0]
        if backend == "BW":

            def w_of(x, t):
                with np.errstate(divide="ignore", invalid="ignore"):
                    return np.sign(t) * np.sqrt(np.maximum(2 * (t * x - self.cgf.K(t)), 0))

            def correction(x, t):
                with np.errstate(divide="ignore", invalid="ignore"):
                    return (x - mu) / w_of(x, t) ** 3 - 1 / (t * self._lattice_u(t))

            c = self._interpolate_near_zero_poly(correction, x, t, self._bw_limit())
            with np.errstate(invalid="ignore"):
                retval = retval + sign * sps.norm.pdf(w_of(x, t)) * c
        return retval

    @property
    def _own_tilted_mean(self):
        r"""
        The tilted mean :math:`K'(s)` of the variable itself and its derivatives
        :math:`K''`, :math:`K'''`, :math:`K''''`, as one column each, see
        :meth:`_tilted_tail_expectation`.
        """

        def column(f):
            return lambda s: np.asarray(f(s), dtype=float)[..., None]

        return [column(f) for f in (self.cgf.dK, self.cgf.d2K, self.cgf.d3K, self.cgf.d4K)]

    def _tilted_tail_expectation(
        self, x, t, tilted, tail="upper", order=1, delta=None, correction=2
    ):
        r"""
        Tail probability :math:`P(X\in A)` and the tail expectations
        :math:`\mathbb{E}[Y_j1_{X\in A}]`, with :math:`A=\{X\geq x\}` (``tail="upper"``) or
        :math:`\{X\leq x\}` (``"lower"``), at the saddle points ``t``, from the tilted means
        :math:`g_j(s)=\mathbb{E}[Y_je^{sX}]/\mathbb{E}[e^{sX}]`, see
        :meth:`es_contributions`.

        ``tilted`` is a list of callables, the tilted means and their derivatives in
        :math:`s`: ``tilted[k](s)`` returns :math:`g^{(k)}(s)` of shape ``s.shape + (m,)``
        for ``k = 0, 1`` and, at order 2, ``k = 2``. An optional ``tilted[3]`` gives
        :math:`g'''(0)` for the limit at :math:`s=0` of order 2; otherwise it is a central
        difference of ``tilted[2]``.

        With :math:`\mu_j=g_j(0)`, :math:`\mathbb{E}[Y_j1_{X\geq x}]=\mu_jP(X\geq x)
        +\frac{1}{2\pi i}\int H_j(s)e^{K(s)-sx}ds`, with amplitude
        :math:`H_j(s)=(g_j(s)-\mu_j)A(s)` and :math:`A(s)=1/s`, or the lattice amplitude of
        :meth:`_tail_amplitude`. :math:`H_j` has no pole, so the saddle point expansion
        gives :math:`\phi(w)R_j` with :math:`R_j=H_j/\sqrt{K''}` at order 1 and

        .. math::
            R_j = \Big(H_j(1+\kappa)+\frac{\rho_3H_j'}{2\sqrt{K''}}
            -\frac{H_j''}{2K''}\Big)\Big/\sqrt{K''}

        at order 2, Kim and Kim (2015), (17) and (21). The lower tail flips the sign of the
        integral. For a lattice, ``x`` is where the saddle point is solved, shifted by the
        continuity correction as in :meth:`cdf`.

        Returns the probabilities, of the shape of ``t``, and the expectations, of shape
        ``t.shape + (m,)``.
        """
        x, t = np.asanyarray(x, dtype=float), np.asanyarray(t, dtype=float)
        sign = 1 if tail == "lower" else -1
        lattice = {"delta": delta, "correction": correction}
        mu = np.asarray(tilted[0](np.zeros(1)), dtype=float)[0]

        def w_of(x, t):
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.sign(t) * np.sqrt(np.maximum(2 * (t * x - self.cgf.K(t)), 0))

        def prob(x, t):  # Lugannani-Rice cdf or survival function
            w, u = w_of(x, t), self._lattice_u(t, **lattice)
            with np.errstate(divide="ignore", invalid="ignore"):
                return sps.norm.cdf(sign * w) + sign * sps.norm.pdf(w) * (1 / w - 1 / u)

        limit = self._cdf_limit_term(**lattice) / np.sqrt(2 * np.pi)
        p = self._interpolate_cdf_near_zero(prob, x, t, 1 / 2 + sign * limit)
        if order == 2:
            p = p - sign * self._cdf_order2_term(x, t, **lattice)

        def amplitude(t, k):  # H and its first k derivatives
            t = np.asarray(t, dtype=float)
            A = [a[..., None] for a in self._tail_amplitude(t, delta, correction)]
            with np.errstate(invalid="ignore", over="ignore"):
                D = [np.asarray(tilted[0](t), dtype=float) - mu]
                D += [np.asarray(tilted[j](t), dtype=float) for j in range(1, k + 1)]
                H = [D[0] * A[0]]
                if k >= 1:
                    H.append(D[1] * A[0] + D[0] * A[1])
                if k >= 2:
                    H.append(D[2] * A[0] + 2 * D[1] * A[1] + D[0] * A[2])
            return H

        sd0 = np.sqrt(self.cgf.d2K0)
        a1 = np.asarray(tilted[1](np.zeros(1)), dtype=float)[0]
        if order == 1:

            def ratio(x, t):
                (H,) = amplitude(t, 0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    return H / np.sqrt(np.asarray(self.cgf.d2K(t), dtype=float))[..., None]

            r = self._interpolate_cdf_near_zero(ratio, x, t, a1 / sd0)
        else:

            def ratio(x, t):
                H, H1, H2 = amplitude(t, 2)
                d2Kt = np.asarray(self.cgf.d2K(t), dtype=float)[..., None]
                rho3, kappa = (np.asarray(v)[..., None] for v in self._second_order_terms(t))
                with np.errstate(divide="ignore", invalid="ignore"):
                    a = H * (1 + kappa) + rho3 * H1 / (2 * np.sqrt(d2Kt)) - H2 / (2 * d2Kt)
                    return a / np.sqrt(d2Kt)

            r = self._interpolate_near_zero_poly(
                ratio, x, t, self._tilted_ratio_limit(tilted, a1, delta, correction)
            )
        with np.errstate(invalid="ignore"):
            phi = sps.norm.pdf(w_of(x, t))[..., None]
            retval = mu * np.asarray(p)[..., None] - sign * phi * r
        return p, retval

    def _tilted_ratio_limit(self, tilted, a1, delta=None, correction=2):
        r"""
        Limit at :math:`s=0` of the second-order :math:`R_j` of
        :meth:`_tilted_tail_expectation`. With :math:`a_k=g_j^{(k)}(0)` and the amplitude
        :math:`A(s)=1/s+c_0+c_1s+O(s^2)`, :math:`H_j(0)=a_1`, :math:`H_j'(0)=a_2/2+c_0a_1` and
        :math:`H_j''(0)=a_3/3+c_0a_2+2c_1a_1`, so

        .. math::
            R_j(0) = \Big(H_j(0)(1+\kappa_0)+\frac{\rho_3H_j'(0)}{2\sqrt{K''(0)}}
            -\frac{H_j''(0)}{2K''(0)}\Big)\Big/\sqrt{K''(0)}.

        For :math:`g=K'` and :math:`A=1/s` this is
        :math:`\sqrt{K''(0)}(1+(\rho_3^2-\rho_4)/24)`. NaN if the fourth cumulant cannot be
        computed; the caller then interpolates without the limit.
        """
        try:
            d4K0 = self.cgf.d4K0
        except ImportError:  # no analytic derivatives and no numerical backend
            return np.nan
        k2, k3 = self.cgf.d2K0, self.cgf.d3K0
        rho3, rho4 = k3 / np.power(k2, 3 / 2), d4K0 / k2**2
        kappa = rho4 / 8 - 5 * rho3**2 / 24
        zero = np.zeros(1)
        a2 = np.asarray(tilted[2](zero), dtype=float)[0]
        if len(tilted) > 3:
            a3 = np.asarray(tilted[3](zero), dtype=float)[0]
        else:
            h = 1e-3 / np.sqrt(k2)
            g2 = np.asarray(tilted[2](np.array([-h, h])), dtype=float)
            a3 = (g2[1] - g2[0]) / (2 * h)
        if delta is None:
            c0, c1 = 0.0, 0.0
        elif correction == 1:
            c0, c1 = delta / 2, delta**2 / 12
        else:
            c0, c1 = 0.0, -(delta**2) / 24
        H0, H1, H2 = a1, a2 / 2 + c0 * a1, a3 / 3 + c0 * a2 + 2 * c1 * a1
        return (H0 * (1 + kappa) + rho3 * H1 / (2 * np.sqrt(k2)) - H2 / (2 * k2)) / np.sqrt(k2)

    def _bw_limit(self):
        r"""
        Limit at :math:`t=0` of the Butler-Wood correction :math:`(x-\mu)/w^3-1/(tu)`, which
        is :math:`\sqrt{K''(0)}(\rho_4-\rho_3^2)/24` with :math:`\rho_3=K'''(0)/K''(0)^{3/2}`
        and :math:`\rho_4=K''''(0)/K''(0)^2`. NaN if the fourth cumulant cannot be computed.
        """
        try:
            d4K0 = self.cgf.d4K0
        except ImportError:  # no analytic derivatives and no numerical backend
            return np.nan
        d2K0 = self.cgf.d2K0
        rho3 = self.cgf.d3K0 / np.power(d2K0, 3 / 2)
        return np.sqrt(d2K0) * (d4K0 / d2K0**2 - rho3**2) / 24

    def _interpolate_near_zero_poly(self, formula, x, t, limit=None):
        r"""
        Evaluate ``formula(x, t)``, but replace values with :math:`|t|<2h` by the cubic through
        the values at :math:`t=\pm h,\pm 2h`, where :math:`h` is ``_pe_singular_width``, see
        :meth:`_singular_width`. If the limit at :math:`t=0` is given and finite, the quartic
        through it and these four values is used instead.
        """
        retval = formula(x, t)
        h = self._singular_width(self._pe_singular_width)
        # The formula may return a column per quantity, see _tilted_tail_expectation
        t = np.asanyarray(t)
        t = t.reshape(t.shape + (1,) * (np.ndim(retval) - t.ndim))
        near = np.abs(t) < 2 * h
        if np.any(near):
            nodes = np.array([-2.0, -1.0, 1.0, 2.0]) * h
            values = np.asarray(formula(self.cgf.dK(nodes), nodes), dtype=float)
            if limit is not None and np.all(np.isfinite(limit)):
                limit = np.broadcast_to(limit, values.shape[1:])
                nodes = np.append(nodes, 0.0)
                values = np.concatenate([values, limit[None]])
            if np.all(np.isfinite(values)):
                coef = np.polyfit(nodes / h, values, len(nodes) - 1)
            else:
                coef = np.full((len(nodes),) + values.shape[1:], np.nan)
            retval = np.where(near, np.polyval(coef, t / h), retval)
        return retval

    @type_wrapper(xloc=1)
    def expected_shortfall(
        self,
        q,
        tail="upper",
        backend="Martin",
        fillna=np.nan,
        t0=None,
        ttol=1e-4,
        order=1,
        delta=None,
        correction=None,
        **kwargs,
    ):
        r"""
        Saddle point approximation of the expected shortfall at level ``q``.

        For ``tail="upper"`` (default) :math:`X` is a loss, the value-at-risk is the quantile
        :math:`\text{VaR}_q=F^{-1}(q)`, e.g., with :math:`q=0.99`, and

        .. math::
            \text{ES}_q = \mathbb{E}[X\mid X > \text{VaR}_q]
            = \frac{\mathbb{E}[X 1_{X>\text{VaR}_q}]}{1-q},

        Broda and Paolella (2011), (32.67), Kwok and Zheng (2018), (5.19a). For
        ``tail="lower"`` :math:`X` is a return or profit, and
        :math:`\text{ES}_q=\mathbb{E}[X\mid X\leq F^{-1}(q)]`, e.g., with :math:`q=0.01`. The
        quantile is :meth:`ppf`, the tail expectation :meth:`partial_expectation`, both with
        the saddle point of the quantile, so no extra root finding is needed.

        ``backend="Gordy"`` instead writes the tail expectation of a nonnegative loss as a
        tail probability of its size-biased version :math:`\tilde X`, see
        :func:`~spapprox.size_biased`: :math:`\mathbb{E}[X1_{X>x}]=\mu P(\tilde X>x)`, so

        .. math::
            \text{ES}_q = \frac{\mu}{1-q}P(\tilde X>\text{VaR}_q),

        Gordy (2004), Kwok and Zheng (2018), (5.33). The tail probability is the
        Lugannani-Rice cdf of :math:`\tilde X`, at the cost of one more saddle point. Being a
        tail probability, it also works for a lattice loss: with ``delta``, :math:`\text{VaR}_q`
        is the lattice quantile :math:`v` of :meth:`ppf` and the expected shortfall is the
        coherent one of Acerbi and Tasche (2002), Kwok and Zheng (2018), (5.23),

        .. math::
            \text{ES}_q = \frac{\mathbb{E}[X1_{X\geq v}]-v\big(q-P(X<v)\big)}{1-q},
            \qquad \mathbb{E}[X1_{X\geq v}]=\mu P(\tilde X\geq v),

        with both probabilities from the lattice cdf. The correction term removes the part of
        the atom at :math:`v` that lies below level :math:`q`: the expected shortfall runs from
        :math:`\mathbb{E}[X\mid X\geq v]` at :math:`q=P(X<v)` to
        :math:`\mathbb{E}[X\mid X>v]` at :math:`q=P(X\leq v)`. Only for ``tail="upper"``.

        Parameters
        ----------
        q : array_like
            The levels, strictly between 0 and 1.
        tail : str, optional
            ``"upper"`` (default) or ``"lower"``, see above.
        backend : str, optional
            ``"Martin"`` (default) or ``"BW"``, see :meth:`partial_expectation`, or
            ``"Gordy"``, see above.
        fillna : float, optional
            The value to replace NaNs with.
        order : int, optional
            1 (default), or 2 for the second-order partial expectation and quantile, see
            :meth:`partial_expectation` and :meth:`cdf`. Order 2 requires
            ``backend="Martin"`` or ``"Gordy"``.
        delta : float, optional
            Span of a lattice loss, only with ``backend="Gordy"``, see above. The lattice is
            assumed to contain the lower bound of the support, as in :meth:`ppf`.
        correction : int, optional
            Continuity correction of the lattice cdf, only with ``delta``, see :meth:`cdf`.
        t0, ttol, **kwargs
            Passed on to the quantile solver, see :meth:`ppf`.

        Returns
        -------
        float or array_like
            The approximate expected shortfall.

        References
        ----------
        [1] Martin (2006) - The saddlepoint method and portfolio optionalities. Risk Magazine.

        [2] Broda, Paolella (2011) - Saddlepoint approximations: a review and some new
            applications. Handbook of Computational Statistics, Section 32.6.

        [3] Kwok, Zheng (2018) - Saddlepoint Approximation Methods in Financial Engineering,
            Section 5.2.

        [4] Gordy (2004) - Saddlepoint approximation. In: Gundlach, Lehrbass (eds.),
            CreditRisk+ in the Banking Industry.

        [5] Acerbi, Tasche (2002) - On the coherence of expected shortfall. Journal of Banking
            & Finance.
        """
        if not np.all((0 < q) & (q < 1)):
            raise ValueError("q must lie strictly between 0 and 1")
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be either 'lower' or 'upper'")
        if backend == "Gordy":
            if tail != "upper":
                raise ValueError("backend='Gordy' requires tail='upper'")
            _check_order(order)
            return self._expected_shortfall_gordy(
                q, fillna, t0, ttol, order, delta, correction, **kwargs
            )
        if delta is not None or correction is not None:
            raise ValueError("delta and correction require backend='Gordy'")
        _check_pe_options(backend, order)
        t = np.asanyarray(self._ppf_t(q, t0=t0, ttol=ttol, order=order, **kwargs))
        pe = self._partial_expectation(self.cgf.dK(t), t, tail, backend, order)
        y = pe / (1 - q) if tail == "upper" else pe / q
        return np.where(np.isnan(y), fillna, y)

    @property
    def _size_biased_approx(self):
        """The approximation of the size-biased variable, see :func:`~spapprox.size_biased`."""
        if not hasattr(self, "_size_biased_approx_cache"):
            self._size_biased_approx_cache = UnivariateSaddlePointApprox(_size_biased(self.cgf))
        return self._size_biased_approx_cache

    def _expected_shortfall_gordy(self, q, fillna, t0, ttol, order, delta, correction, **kwargs):
        r"""
        Expected shortfall of a nonnegative loss from the tail probability of its size-biased
        version, see :meth:`expected_shortfall`.
        """
        if delta is not None and not delta > 0:
            raise ValueError("delta must be positive")
        correction = _check_correction(correction, delta)
        mu = float(self.cgf.dK0)
        sb = self._size_biased_approx  # raises for a nonpositive mean
        q = np.asanyarray(q, dtype=float)
        with np.errstate(all="ignore"):
            if delta is None:
                t = np.asanyarray(self._ppf_t(q, t0=t0, ttol=ttol, order=order, **kwargs))
                var = np.asanyarray(self.cgf.dK(t), dtype=float)
                tail = np.asanyarray(sb.cdf(x=var, order=order, tail="upper"), dtype=float)
                y = mu * tail / (1 - q)
            else:
                lattice = {"delta": delta, "correction": correction, "order": order}
                var = np.asanyarray(self.ppf(q, t0=t0, ttol=ttol, **lattice, **kwargs))
                below = np.atleast_1d(var - delta)
                # Below the support P(X < v) = 0 and P(X~ >= v) = 1; the cdfs may fail there
                inside = below >= _lower_bound_with_slack(self.support()[0])
                F, tail = np.zeros(below.shape), np.ones(below.shape)
                if np.any(inside):
                    xb = below[inside]
                    F[inside] = np.asanyarray(self.cdf(x=xb, **lattice), dtype=float)
                    sf = sb.cdf(x=xb, tail="upper", **lattice)
                    tail[inside] = np.asanyarray(sf, dtype=float)
                F, tail = F.reshape(np.shape(var)), tail.reshape(np.shape(var))
                y = (mu * tail - var * (q - F)) / (1 - q)
        return np.where(np.isnan(y), fillna, y)


    def var_contributions(
        self, x=None, t=None, tilted_mean=None, order=1, fillna=np.nan, **solver_kwargs
    ):
        r"""
        Saddle point approximation of the VaR contributions :math:`\mathbb{E}[Y_j\mid X=x]`,
        from the tilted means :math:`g_j(s)=\mathbb{E}[Y_je^{sX}]/\mathbb{E}[e^{sX}]` of
        variables :math:`Y_j`, usually the parts of :math:`X=\sum_jY_j`.

        This is :meth:`MultivariateSaddlePointApprox.var_contributions` for models without a
        joint cumulant generating function that we can afford, such as CreditRisk+, see
        :func:`~spapprox.creditrisk_plus_tilted_mean`. At order 1 the contribution is
        :math:`g_j(t)`, at order 2

        .. math::
            g_j + \frac{1}{1+\kappa}\left(\frac{\rho_3g_j'}{2\sqrt{K''}}
            - \frac{g_j''}{2K''}\right),

        at the saddle point :math:`t`, Kim and Kim (2015), (11). If :math:`\sum_jg_j=K'`, the
        contributions add up to :math:`x`. For a lattice :math:`X` the same formulas give
        :math:`\mathbb{E}[Y_j\mid X=x]` at a lattice point :math:`x`, see
        :meth:`MultivariateSaddlePointApprox.var_contributions` for their accuracy.

        Parameters
        ----------
        x : array_like, optional (either x or t must be provided)
            Values of :math:`X`, e.g. its value at risk.
        t : array_like, optional (either x or t must be provided)
            Saddle points, :math:`K'(t)=x`. If not provided, they are computed by root finding.
        tilted_mean : sequence of callable
            :math:`g`, :math:`g'` and, at order 2, :math:`g''`, each mapping an array ``s`` to
            an array of shape ``s.shape + (m,)``, one column per :math:`Y_j`.
        order : int, optional
            1 (default) or 2, see above.
        fillna : float, optional
            The value to replace NaNs with.
        **solver_kwargs
            Passed on to the solver of the saddle point equation.

        Returns
        -------
        numpy.ndarray or pandas.DataFrame
            Shape ``(m,)`` for a scalar ``x`` or ``t``, ``(n, m)`` for ``n`` points, a
            DataFrame with the index of ``x`` (or ``t``) if that is a pandas Series.

        References
        ----------
        [1] Martin, Thompson, Browne (2001) - VAR: who contributes and how much? Risk 14(8).

        [2] Kim, Kim (2015) - Saddlepoint methods for conditional expectations with
            applications to risk management. arXiv:1510.01858, Theorem 3.3.

        [3] Gordy (2002) - Saddlepoint approximation of CreditRisk+. Journal of Banking &
            Finance.
        """
        assert x is not None or t is not None
        _check_order(order)
        tilted = _check_tilted_mean(tilted_mean, order + 1)
        given = x if t is None else t
        if t is None:
            t = self._dK_inv(np.asarray(x, dtype=float), **solver_kwargs)
        s = np.atleast_1d(np.asarray(t, dtype=float))
        return _contributions_output(self._var_contributions(s, tilted, order), given, fillna)

    def _var_contributions(self, s, tilted, order):
        r"""
        :math:`\mathbb{E}[Y_j\mid X=K'(s)]` at the saddle points ``s``, a 1-d array, see
        :meth:`var_contributions`; shape ``(n, m)``.
        """
        g = np.asarray(tilted[0](s), dtype=float)
        if order == 2:
            g1, g2 = (np.asarray(tilted[k](s), dtype=float) for k in (1, 2))
            k2 = np.asarray(self.cgf.d2K(s), dtype=float)[:, None]
            rho3, kappa = (np.asarray(v)[:, None] for v in self._second_order_terms(s))
            with np.errstate(divide="ignore", invalid="ignore"):
                g = g + (rho3 * g1 / (2 * np.sqrt(k2)) - g2 / (2 * k2)) / (1 + kappa)
        return g

    def es_contributions(
        self,
        x=None,
        t=None,
        tilted_mean=None,
        tail="upper",
        order=1,
        backend="Martin",
        delta=None,
        correction=None,
        q=None,
        fillna=np.nan,
        **solver_kwargs,
    ):
        r"""
        Saddle point approximation of the expected shortfall contributions
        :math:`\mathbb{E}[Y_j\mid X\geq x]`, from the tilted means
        :math:`g_j(s)=\mathbb{E}[Y_je^{sX}]/\mathbb{E}[e^{sX}]` of variables :math:`Y_j`,
        usually the parts of :math:`X=\sum_jY_j`.

        ``backend="Martin"`` (default) is
        :meth:`MultivariateSaddlePointApprox.es_contributions`, with :math:`g_j` given instead
        of derived from a joint cumulant generating function, see there for the formulas:
        :math:`\mathbb{E}[Y_j1_{X\geq x}]=\mu_jP(X\geq x)+\frac{1}{2\pi i}\int
        H_j(s)e^{K(s)-sx}ds` with :math:`H_j(s)=(g_j(s)-\mu_j)/s`. If :math:`\sum_jg_j=K'`,
        the contributions add up to :math:`\mathbb{E}[X\mid X\geq x]` exactly. Use it with
        :func:`~spapprox.creditrisk_plus_tilted_mean` for CreditRisk+.

        For a lattice :math:`X` with span ``delta``, :math:`1/s` becomes the lattice amplitude
        :math:`\delta/(1-e^{-s\delta})` (first continuity correction) or
        :math:`\delta/(2\sinh(s\delta/2))` (second), as in the lattice :meth:`cdf`, so that
        :math:`H_j` still has no pole: :math:`P(X\geq x)` and the integral are approximated at
        :math:`x` and :math:`x-\delta/2`. The second-order lattice form is derived here as the
        lattice cdf of order 2 is, and checked against exact CreditRisk+ contributions.

        ``backend="Gordy"`` writes :math:`\mathbb{E}[Y_j1_{X\geq x}]=\mu_j\tilde P_j(X\geq x)`,
        with :math:`\tilde P_j` the measure tilted by :math:`Y_j/\mu_j`, under which :math:`X`
        has cumulant generating function :math:`K(s)+\log g_j(s)-\log\mu_j`. For
        :math:`Y_j=X` this is :func:`~spapprox.size_biased`, and the approach is that of
        ``expected_shortfall(backend="Gordy")``; Gordy (2004) applies it to CreditRisk+
        contributions. Each tail probability is a (lattice) :meth:`cdf`, at the cost of one
        saddle point per variable and point. It needs :math:`Y_j\geq 0` with
        :math:`\mu_j>0`, only does the upper tail, and the contributions add up to
        :math:`\mathbb{E}[X\mid X\geq x]` only approximately.

        With ``q`` instead of ``x``, the contributions are those to the expected shortfall at
        level :math:`q`, at :math:`x=v`, the value at risk of :meth:`ppf`. For a continuous
        :math:`X` that is :math:`\mathbb{E}[Y_j\mid X\geq v]`. For a lattice, they are the
        contributions to the coherent expected shortfall of
        ``expected_shortfall(backend="Gordy", delta=...)``, which splits the atom at
        :math:`v`, Acerbi and Tasche (2002):

        .. math::
            \frac{\mathbb{E}[Y_j1_{X\geq v}]-\mathbb{E}[Y_j\mid X=v]\big(q-P(X<v)\big)}
            {1-q},

        with :math:`\mathbb{E}[Y_j\mid X=v]` from :meth:`var_contributions` at the same order,
        and :math:`P(X<v)` from the same approximation as the tail expectations. For the lower
        tail, :math:`\big(\mathbb{E}[Y_j1_{X\leq v}]-\mathbb{E}[Y_j\mid X=v](P(X\leq v)-q)
        \big)/q`. With ``backend="Martin"`` and :math:`\sum_jg_j=K'` they add up exactly to
        that coherent expected shortfall, with the tail expectation of :math:`X` from the
        same formula; with ``"Gordy"`` approximately to
        ``expected_shortfall(backend="Gordy", delta=...)``.

        Parameters
        ----------
        x : array_like, optional (one of x, t and q must be provided)
            Values of :math:`X`, e.g. its value at risk; lattice points for a lattice.
        t : array_like, optional (one of x, t and q must be provided)
            Saddle points. For a lattice and ``backend="Martin"`` they must solve the saddle
            point equation at the continuity corrected point: :math:`x` (first correction) or
            :math:`x-\delta/2` (second) for the upper tail, :math:`x+\delta` or
            :math:`x+\delta/2` for the lower tail. For ``"Gordy"``, :math:`K'(t)` is taken as
            the lattice point.
        tilted_mean : sequence of callable
            :math:`g`, :math:`g'`, :math:`g''`, optionally :math:`g'''`, each mapping an array
            ``s`` to an array of shape ``s.shape + (m,)``, one column per :math:`Y_j`.
            :math:`g''` is needed at order 2 and for ``"Gordy"``; :math:`g'''` is used, if
            given, for the limit at :math:`t=0` of order 2 and the third derivative of the
            tilted cumulant generating function of ``"Gordy"``.
        tail : str, optional
            ``"upper"`` (default) for :math:`\mathbb{E}[Y_j\mid X\geq x]` or ``"lower"`` for
            :math:`\mathbb{E}[Y_j\mid X\leq x]`.
        order : int, optional
            1 (default) or 2.
        backend : str, optional
            ``"Martin"`` (default) or ``"Gordy"``, see above.
        delta : float, optional
            Span of a lattice :math:`X`. Default ``None``: continuous.
        correction : int, optional
            Continuity correction, 1 or 2 (default), only with ``delta``, see :meth:`cdf`.
        q : array_like, optional
            Levels of the expected shortfall, strictly between 0 and 1, instead of ``x`` or
            ``t``, see above.
        fillna : float, optional
            The value to replace NaNs with.
        **solver_kwargs
            Passed on to the solver of the saddle point equation.

        Returns
        -------
        numpy.ndarray or pandas.DataFrame
            Shape ``(m,)`` for a scalar ``x``, ``t`` or ``q``, ``(n, m)`` for ``n`` points, a
            DataFrame with the index of ``x`` (or ``t``, ``q``) if that is a pandas Series.

        References
        ----------
        [1] Kim, Kim (2015) - Saddlepoint methods for conditional expectations with
            applications to risk management. arXiv:1510.01858, Theorem 3.7.

        [2] Gordy (2004) - Saddlepoint approximation. In: Gundlach, Lehrbass (eds.),
            CreditRisk+ in the Banking Industry.

        [3] Daniels (1987) - Tail probability approximations.

        [4] Kwok, Zheng (2018) - Saddlepoint Approximation Methods in Financial Engineering,
            Section 5.2.2.

        [5] Acerbi, Tasche (2002) - On the coherence of expected shortfall. Journal of Banking
            & Finance.
        """
        if sum(v is not None for v in (x, t, q)) != 1:
            raise ValueError("exactly one of x, t and q must be provided")
        _check_order(order)
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be either 'lower' or 'upper'")
        if backend not in ("Martin", "Gordy"):
            raise ValueError("backend must be either 'Martin' or 'Gordy'")
        if delta is not None and not delta > 0:
            raise ValueError("delta must be positive")
        correction = _check_correction(correction, delta)
        if backend == "Gordy" and tail != "upper":
            raise ValueError("backend='Gordy' requires tail='upper'")
        tilted = _check_tilted_mean(tilted_mean, 3 if backend == "Gordy" else order + 1)
        given = q if q is not None else (x if t is None else t)
        if q is not None:
            levels = np.atleast_1d(np.asarray(q, dtype=float))
            if not np.all((0 < levels) & (levels < 1)):
                raise ValueError("q must lie strictly between 0 and 1")
            lattice = {"order": order}
            if delta is not None:
                lattice.update(delta=delta, correction=correction)
            x = np.atleast_1d(np.asarray(self.ppf(levels, **lattice), dtype=float))
        x, p, num = self._tail_parts(
            x, t, tilted, tail, order, backend, delta, correction, **solver_kwargs
        )
        p = np.asarray(p, dtype=float).reshape(-1, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            if q is None or delta is None:
                c = num / p
            else:
                c = self._coherent_es_contributions(
                    x, levels, p, num, tilted, tail, order, **solver_kwargs
                )
        return _contributions_output(c, given, fillna)

    def _tail_parts(self, x, t, tilted, tail, order, backend, delta, correction, **solver_kwargs):
        r"""
        The points ``x`` (1-d), the tail probabilities :math:`P(X\geq x)` (or
        :math:`\leq x`) and the tail expectations :math:`\mathbb{E}[Y_j1_{X\geq x}]` of
        :meth:`es_contributions`, from ``x`` or the saddle points ``t``; arguments validated.
        With both, ``t`` solves the saddle point equation at the continuity corrected ``x``
        (see ``_saddle_point_offset``) and for ``backend="Gordy"`` starts its searches.
        """
        if backend == "Gordy":
            if x is None:
                x, t = self.cgf.dK(np.asarray(t, dtype=float)), None
            x = np.atleast_1d(np.asarray(x, dtype=float))
            p, num = self._es_contributions_gordy(x, tilted, order, delta, correction, t)
            return x, p, num
        if t is None:
            offset = _saddle_point_offset(tail, delta, correction)
            t = self._dK_inv(np.asarray(x, dtype=float) + offset, **solver_kwargs)
        s = np.atleast_1d(np.asarray(t, dtype=float))
        x = np.atleast_1d(np.asarray(x, dtype=float)) if x is not None else None
        p, num = self._tilted_tail_expectation(
            self.cgf.dK(s), s, tilted, tail, order, delta, correction
        )
        return x, p, num

    def _coherent_es_contributions(self, v, q, p, num, tilted, tail, order, **solver_kwargs):
        r"""
        Contributions to the coherent expected shortfall of a lattice :math:`X` at level
        ``q``, from the value at risk ``v``, the tail probability ``p`` and tail expectations
        ``num`` at ``v``, see :meth:`es_contributions`.
        """
        q = q[:, None]
        # The part of the atom at v that lies on the wrong side of level q
        atom = q - (1 - p) if tail == "upper" else p - q
        s = np.atleast_1d(np.asarray(self._dK_inv(v, **solver_kwargs), dtype=float))
        g = self._var_contributions(s, tilted, order)
        return (num - g * atom) / ((1 - q) if tail == "upper" else q)

    def _es_contributions_gordy(self, x, tilted, order, delta, correction, t=None):
        r"""
        :math:`P(X\geq x)` and :math:`\mathbb{E}[Y_j1_{X\geq x}]=\mu_j\tilde P_j(X\geq x)`,
        see :meth:`es_contributions`, with ``x`` a 1-d array. ``t``, optional, are the saddle
        points of :math:`X` at the continuity corrected points, as for ``backend="Martin"``.
        """
        lattice = {"order": order}
        shift = 0.0
        if delta is not None:
            lattice.update(delta=delta, correction=correction)
            shift = delta if correction == 1 else delta / 2
        below = x - delta if delta is not None else x
        # Below the support all tail probabilities are 1; the cdfs may fail there
        lo = _lower_bound_with_slack(self.support()[0])
        inside = below >= lo if delta is not None else np.ones(x.shape, bool)
        mu = np.asarray(tilted[0](np.zeros(1)), dtype=float)[0]
        tails = np.ones((x.size, mu.size + 1))
        if np.any(inside):
            # The cdf of the lattice solves the saddle point equation at the shifted point;
            # the saddle point of X there starts each root search
            xs = below[inside] + shift
            with np.errstate(all="ignore"):
                if t is None:
                    t0 = np.asarray(self._dK_inv(xs), dtype=float)
                else:
                    t0 = np.atleast_1d(np.asarray(t, dtype=float))[inside]
                sf = self.cdf(t=t0, tail="upper", **lattice)
                tails[inside, -1] = np.asarray(sf, dtype=float)
                for j in range(mu.size):
                    approx = UnivariateSaddlePointApprox(_tilted_size_biased(self.cgf, tilted, j))
                    # The tilted support can start higher: at v_j for an obligor loss v_j D_j
                    ok = below[inside] >= _lower_bound_with_slack(approx.support()[0])
                    if np.any(ok):
                        tj = np.asarray(approx.cgf.dK_inv(xs[ok], t0=t0[ok]), dtype=float)
                        rows = np.flatnonzero(inside)[ok]
                        sf = approx.cdf(t=tj, tail="upper", **lattice)
                        tails[rows, j] = np.asarray(sf, dtype=float)
        return tails[:, -1], mu * tails[:, :-1]

    def support(self):
        r"""
        Lower and upper bound of the support of the random variable, possibly infinite.

        The support is the closure of the range of :math:`K'`, so its bounds are the limits of
        :math:`K'(t)` as :math:`t` tends to the bounds of the domain of :math:`K`. They are
        approximated by stepping :math:`t` geometrically towards each bound: if :math:`K'(t)`
        converges, its limit is returned, otherwise an infinite bound.

        Returns
        -------
        tuple of float
        """
        if not hasattr(self, "_support_cache"):
            self._support_cache = tuple(
                self._support_bound(b, s) for b, s in zip(self._t_domain_bounds(), (-1, 1))
            )
        return self._support_cache

    def _support_bound(self, t_bound, sign, max_iter=60, rtol=1e-10):
        k = np.arange(max_iter)
        if np.isinf(t_bound):
            ts = sign * 2.0**k
        else:
            ts = t_bound * (1 - 2.0 ** (-k))
            # Within about 1e-12 of a finite bound, K'(t) is rounding noise: where the cgf
            # diverges there, its last values can stall and look converged, depending on
            # the machine's rounding (e.g. 1 - b A(t) in CreditRisk+). So stop before.
            ts = ts[np.abs(t_bound - ts) > 1e-12 * max(abs(t_bound), np.finfo(float).tiny)]
        with np.errstate(all="ignore"):
            xs = np.asarray(self.cgf.dK(ts), dtype=float)
            sd = float(np.sqrt(self.cgf.d2K0))
        xs = xs[: np.argmax(np.isnan(xs))] if np.any(np.isnan(xs)) else xs
        if len(xs) < 3 or np.isinf(xs[-1]):
            return sign * np.inf
        d1, d2 = xs[-1] - xs[-2], xs[-2] - xs[-3]
        if np.abs(d1) > rtol * max(sd, np.abs(xs[-1])):
            return sign * np.inf
        # Aitken extrapolation of the (typically geometric) convergence
        limit = xs[-1] - d1**2 / (d1 - d2) if d1 != d2 else xs[-1]
        return 0.0 if np.abs(limit) <= rtol * sd else float(limit)

    def _t_domain_bounds(self):
        """
        Lower and upper bounds of the domain of the cumulant generating function in terms of
        :math:`t`, possibly infinite. Linear inequality constraints are not taken into account.
        """
        domain = self.cgf.domain.mul(1 / self.cgf.scale)
        lower = max(
            (np.nanmax(v) for v in (domain.g, domain.ge) if v is not None), default=-np.inf
        )
        upper = min((np.nanmin(v) for v in (domain.l, domain.le) if v is not None), default=np.inf)
        return lower, upper

    def infer_t_range(self, atol=1e-4, rtol=1e-4, max_iter=500):
        """
        Infers a suitable range for :math:`t` so that it covers roughly the entire probability
        mass.

        The bounds are expanded until the cdf is close to zero (lower bound) or one (upper
        bound). For lattice or bounded-support distributions the saddle point cdf may never
        get there: it can turn around, leave :math:`[0, 1]`, or become ``nan``. Such a step is
        treated as the end of the usable range, and the last valid bound is returned with a
        warning.

        Parameters
        ----------
        atol, rtol : float, optional
            Tolerances for the cdf to be close to 0 and 1.
        max_iter : int, optional
            Maximum number of expansion steps per bound.

        Returns
        -------
        list of float
            The lower and upper bound ``[lb, ub]`` of :math:`t`, with ``lb <= 0 <= ub``.
        """
        lb, ub, _, _ = self._infer_t_range(atol=atol, rtol=rtol, max_iter=max_iter)
        return [lb, ub]

    def _infer_t_range(self, atol=1e-4, rtol=1e-4, max_iter=500):
        """
        Implements :meth:`infer_t_range`, but also returns, per bound, whether the cdf reached
        its target.
        """
        # Determine initial range
        lb = next(-1 * 0.9**i for i in range(10000) if ~np.isnan(self.cgf.dK(-1 * 0.9**i)))
        ub = next(1 * 0.9**i for i in range(10000) if ~np.isnan(self.cgf.dK(1 * 0.9**i)))
        cdf_lb = self.cdf(x=self.cgf.dK(lb), t=lb, fillna=np.nan)
        cdf_ub = self.cdf(x=self.cgf.dK(ub), t=ub, fillna=np.nan)
        if not (lb < ub and 0 <= cdf_lb < cdf_ub <= 1):
            raise ValueError(
                "Could not infer a t range: the cdf is not valid and increasing at the initial "
                f"bounds t={lb}, t={ub} (cdf {cdf_lb}, {cdf_ub})"
            )

        def expand(bound, cdf_bound, target):
            # Expand bound (away from zero) until the cdf is close to target; a step is only
            # accepted if the cdf stays valid and moves towards target
            scalings = (1 - 1 / fib(i) for i in range(3, 100))
            scaling = next(scalings)
            for _ in range(max_iter):
                if np.isclose(cdf_bound, target, atol=atol, rtol=rtol):
                    return bound, True
                new = bound / scaling
                x_new = self.cgf.dK(new)
                if np.isfinite(x_new):
                    cdf_new = self.cdf(x=x_new, t=new, fillna=np.nan)
                    if 0 <= cdf_new <= 1 and abs(cdf_new - target) < abs(cdf_bound - target):
                        bound, cdf_bound = new, cdf_new
                        continue
                try:
                    scaling = next(scalings)
                except StopIteration:
                    break
            warnings.warn(
                f"Could not expand t range until cdf={target}, stopped at t={bound} with "
                f"cdf={cdf_bound}; the saddle point cdf may not reach {target}, e.g., for "
                "lattice or bounded-support distributions",
                RuntimeWarning,
                stacklevel=4,
            )
            return bound, False

        lb, lb_converged = expand(lb, cdf_lb, 0)
        ub, ub_converged = expand(ub, cdf_ub, 1)
        assert lb <= 0 <= ub
        return lb, ub, lb_converged, ub_converged

    def fit_saddle_point_eqn(self, t_range=None, atol=1e-4, rtol=1e-4, num=1000, **solver_kwargs):
        """
        Solve the saddle point equation on a grid over the given range, and use linear
        interpolation, polished by a few Newton steps, to solve the saddle point equation
        from now onwards.

        This speeds up repeated evaluations of :meth:`pdf` and :meth:`cdf` given ``x``.
        Outside the grid, or where Newton's method does not converge, the numerical solver
        is used. :meth:`clear_cache` removes the fit.

        If t_range is not provided, it will be assumed that the cumulant generating
        function is defined in a neighborhood of zero. The range will be computed
        by scaling iteratively, until there is little mass left beyond it, see
        :meth:`infer_t_range`.

        Parameters
        ----------
        t_range : sequence of float, optional
            Lower and upper bound of :math:`t`.
        atol, rtol : float, optional
            Tolerances passed to :meth:`infer_t_range`.
        num : int, optional
            Number of grid points, equally spaced in :math:`x`. Default is 1000.
        **solver_kwargs
            Passed on to the solver of the saddle point equation.
        """
        if t_range is None:
            if hasattr(self, "_t_cache"):
                t_range = [self._t_cache[0], self._t_cache[-1]]
            else:
                t_range = self.infer_t_range(atol=atol, rtol=rtol)
        # Solve saddle point equation
        self._x_cache = np.linspace(*self.cgf.dK(t_range), num=num)
        self._t_cache = self.cgf.dK_inv(self._x_cache, **solver_kwargs)

    def fit_ppf(self, t_range=None, atol=1e-4, rtol=1e-4, num=1000):
        """
        Fit the inverse of the cumulative distribution function using linear interpolation.

        If t_range is not provided, it is taken from a previous fit (of the ppf or the
        saddle point equation), or inferred otherwise.

        After the fit, :meth:`ppf` interpolates. :meth:`clear_cache` removes the fit.

        Parameters
        ----------
        t_range : sequence of float, optional
            Lower and upper bound of :math:`t`.
        atol, rtol : float, optional
            Tolerances passed to :meth:`infer_t_range`.
        num : int, optional
            Number of grid points, equally spaced in :math:`x`. Default is 1000.
        """
        if t_range is None:
            if hasattr(self, "_ppf_t_cache"):
                t_range = [self._ppf_t_cache[0], self._ppf_t_cache[-1]]
            elif hasattr(self, "_t_cache"):
                t_range = [self._t_cache[0], self._t_cache[-1]]
            else:
                t_range = self.infer_t_range(atol=atol, rtol=rtol)
        x_range = np.linspace(*self.cgf.dK(t_range), num=num)
        t = self._dK_inv(x_range)
        self._cdf_cache = self.cdf(x=x_range, t=t)
        self._ppf_t_cache = t

    @type_wrapper(xloc=1)
    def _dK_inv(self, x, **solver_kwargs):
        if hasattr(self, "_x_cache") and hasattr(self, "_t_cache"):
            x = np.asanyarray(x, dtype=float)
            t = np.atleast_1d(
                np.interp(x, self._x_cache, self._t_cache, left=np.nan, right=np.nan)
            )
            xr = np.atleast_1d(x)
            # Linear interpolation is only a first guess: close to the mean, where t is small,
            # the cdf approximations amplify the error in t. Polish it by Newton's method.
            tol = 1e-10 * (1 + np.abs(xr))
            with np.errstate(all="ignore"):
                for _ in range(5):
                    res = np.asarray(self.cgf.dK(t), dtype=float) - xr
                    todo = np.isfinite(res) & (np.abs(res) > tol)
                    if not todo.any():
                        break
                    tn = t[todo] - res[todo] / np.asarray(self.cgf.d2K(t[todo]), dtype=float)
                    ok = np.isfinite(tn) & self.cgf.domain.is_in_domain(tn)
                    t[np.flatnonzero(todo)[ok]] = tn[ok]
                res = np.asarray(self.cgf.dK(t), dtype=float) - xr
            # Outside the fitted grid, or where Newton's method did not converge, fall back to
            # the root solver instead of clamping
            missing = ~(np.abs(res) <= tol)
            if np.any(missing):
                t[missing] = super()._dK_inv(xr[missing], **solver_kwargs)
            return t.reshape(x.shape)
        else:
            return super()._dK_inv(x, **solver_kwargs)


class UnivariateSaddlePointApproxMean(UnivariateSaddlePointApprox):
    r"""
    Given the cumulant generating function of a univariate random variable, this class
    provides the saddle point approximation of the sample mean of the random variable.

    Given :math:`n` i.i.d. random variables :math:`X_1, \ldots, X_n` with
    cumulant generating function :math:`K`, the cumulant generating function
    of the sample mean :math:`\bar{X}` is given by

    .. math::
        K_{\bar{X}}(t) = \sum_{i=1}^n K(t/n) = n K(t/n),

    see :func:`~spapprox.univariate_sample_mean`. The attribute ``cgf`` holds the cgf of
    :math:`\bar X`, so ``pdf``, ``cdf`` and ``ppf`` are those of the sample mean. With the cgf
    of :func:`~spapprox.univariate_empirical` this approximates the bootstrap distribution
    of the mean without resampling (Davison and Hinkley, 1988).

    Parameters
    ----------
    cgf : UnivariateCumulantGeneratingFunction
        The cumulant generating function of the random variable.
    sample_size : int
        The sample size on which the sample mean is to be estimated.
    pdf_normalization : float, optional
        The normalization constant of the probability density function. If not
        provided, it will be computed using numerical integration.

    Examples
    --------
    >>> import spapprox as spa
    >>> approx = spa.UnivariateSaddlePointApproxMean(spa.exponential(), sample_size=10)
    >>> round(approx.cdf(t=0), 4)  # exact: gamma(10, scale=0.1).cdf(1) = 0.5421
    0.5421

    See ``examples/example_parametric_bootstrap.py`` and
    ``examples/example_nonparametric_bootstrap.py``.

    References
    ----------
    [1] Daniels (1954) - Saddlepoint approximations in statistics
    [2] Davison, Hinkley (1988) - Saddlepoint approximations in resampling methods
    [3] Butler (2007) - Saddlepoint Approximations with Applications, Section 3.4
    """

    def __init__(self, cgf, sample_size, pdf_normalization=None):
        assert isinstance(cgf, UnivariateCumulantGeneratingFunction)
        self.sample_size = sample_size
        cgf = univariate_sample_mean(cgf, sample_size)
        super().__init__(cgf, pdf_normalization=pdf_normalization)


class MultivariateSaddlePointApprox(SaddlePointApprox):
    r"""
    Given the cumulant generating function of a random vector, this class
    provides the saddle point approximation of the probability density function,
    of the cumulative distribution function, of marginal distributions, and of
    conditional distributions.

    The multivariate saddle point approximation of the density of a random vector of
    dimension :math:`d` is given by

    .. math::
        f(\mathbf{x}) \approx \frac{1}{(2\pi)^{d/2}\sqrt{\det H}}
        \exp\left(K(\mathbf{t}) - \mathbf{x}\cdot\mathbf{t}\right),

    where :math:`H=K''(\mathbf{t})` is the Hessian matrix of the cumulant generating function,
    and :math:`\mathbf{t}` solves the saddle point equation :math:`K'(\mathbf{t})=\mathbf{x}`.

    The joint cdf :math:`P(\mathbf{X}\leq\mathbf{x})` is available for any dimension with the
    backends ``"Kolassa"`` (Kolassa, 2003; the default) and ``"KL"`` (Kolassa and Li, 2010),
    see :meth:`cdf`. Marginals are obtained by indexing, ``approx[i]`` or
    ``approx[[i, j]]``, and the conditional distribution of one component given the others
    with :meth:`conditional_pdf` and :meth:`conditional_cdf` (Skovgaard, 1987).

    Parameters
    ----------
    cgf : MultivariateCumulantGeneratingFunction
        The cumulant generating function of the random vector.
    pdf_normalization : float, optional
        The normalization constant of the probability density function. If not
        provided, it will be computed using numerical integration.

    Examples
    --------
    >>> import numpy as np
    >>> import spapprox as spa
    >>> cgf = spa.multivariate_norm(loc=np.zeros(3), cov=np.eye(3))
    >>> approx = spa.MultivariateSaddlePointApprox(cgf)
    >>> round(approx.pdf(t=np.zeros(3), normalize_pdf=False), 6)  # (2 pi)^(-3/2)
    0.063494
    >>> approx[0].dim, approx[[0, 1]].dim
    (1, 2)

    See ``examples/example_Kolassa2003.py`` and
    ``examples/example_permutation_two_sample.py``.

    References
    ----------
    [1] Kolassa (2006) - Series approximations in statistics
    [2] DasGupta (2008) - Asymptotic theory of statistics and probability, Chapter 14.9
    [3] Reid (1988) - Saddlepoint methods and statistical inference
    [4] Gatto (2000) - Symbolic computation for approximating distributions of some families of one and two-sample nonparametric test statistics
    [5] Gatto (2019) - Saddlepoint approximations for data in simplices
    [6] Kolassa (2003) - Multivariate saddlepoint tail probability approximations
    [7] Kolassa, Li (2010) - Multivariate saddlepoint approximations in tail probability and
        conditional inference
    [8] Skovgaard (1987) - Saddlepoint expansions for conditional distributions
    [9] Butler (2007) - Saddlepoint Approximations with Applications, Sections 3.1, 4.1
    """

    def __init__(self, cgf, pdf_normalization=None):
        assert isinstance(cgf, MultivariateCumulantGeneratingFunction)
        self.cgf = cgf
        self._pdf_normalization_user = pdf_normalization
        self._pdf_normalization_cache = pdf_normalization

    def __getitem__(self, item):
        r"""
        Saddle point approximation of a marginal distribution.

        The cumulant generating function of the marginal follows by setting the other
        components of :math:`\mathbf{t}` to zero, see [1] Section 6.8.

        Parameters
        ----------
        item : int, list, tuple or slice
            An integer selects a single variable and returns a
            :class:`UnivariateSaddlePointApprox`. A list, tuple or slice selects a
            subvector, in the given order, and returns a
            :class:`BivariateSaddlePointApprox` for two variables, and a
            :class:`MultivariateSaddlePointApprox` otherwise.
        """
        if isinstance(item, slice):
            idx = list(range(self.dim))[item]
        elif isinstance(item, (list, tuple, np.ndarray)):
            idx = [self._normalize_index(i) for i in item]
            if len(set(idx)) != len(idx):
                raise IndexError("Indices must be unique")
        else:
            idx = self._normalize_index(item)
        key = idx if isinstance(idx, int) else tuple(idx)
        if not hasattr(self, "_marginals_cache"):
            self._marginals_cache = {}
        if key not in self._marginals_cache:
            if isinstance(idx, int):
                spa = UnivariateSaddlePointApprox(self.cgf[idx])
            elif len(idx) == 0:
                raise IndexError("Select at least one variable")
            elif len(idx) == 2:
                spa = BivariateSaddlePointApprox(self.cgf[idx])
            else:
                spa = MultivariateSaddlePointApprox(self.cgf[idx])
            self._marginals_cache[key] = spa
        return self._marginals_cache[key]

    def _normalize_index(self, i):
        try:
            i = operator.index(i)
        except TypeError:
            raise TypeError(f"Invalid index {i!r}") from None
        if not -self.dim <= i < self.dim:
            raise IndexError(f"Index {i} out of bounds for dimension {self.dim}")
        return i % self.dim

    # Half-width, in conditional standard deviations of the variable of interest, of the
    # window around the singular point of the conditional cdf in which it is interpolated.
    # The second order terms lose accuracy closer to it than about 2e-2 for large n.
    _conditional_singular_width = 2.5e-2

    def _conditional_inputs(self, x, given, i):
        """Validate the input of the conditional methods, return (i, J, x, given)."""
        i = self._normalize_index(i)
        J = [j for j in range(self.dim) if j != i]
        if not J:
            raise ValueError("Conditioning requires at least a two dimensional distribution")
        x = np.asarray(x, dtype=float)
        given = np.asarray(given, dtype=float)
        if given.ndim == 1:
            if len(given) != len(J):
                raise ValueError(f"given must have {len(J)} components")
            given = np.broadcast_to(given, (x.size, len(J)))
        elif given.ndim == 2 and given.shape == (x.size, len(J)):
            pass
        else:
            raise ValueError(f"given must have shape ({len(J)},) or ({x.size}, {len(J)})")
        return i, J, x, given

    def _resolve_given(self, given, i):
        r"""
        Translate the mapping form ``given={j: x_j}`` of the conditional methods into the
        positional form. Returns ``(approx, i, given)``: ``approx`` is the marginal
        approximation of the variables of interest and the conditioning variables, or
        ``self`` if they are all variables, ``i`` the index (or indices) of the variables of
        interest in it, and ``given`` the conditioning values in increasing order of index,
        shape ``(len(given),)`` or ``(n, len(given))``. Without ``i``, the variables of
        interest are all variables not in ``given``; variables in neither are integrated out.
        """
        values = {}
        for j, v in given.items():
            j = self._normalize_index(j)
            if j in values:
                raise ValueError(f"Variable {j} is given twice")
            values[j] = np.asarray(v, dtype=float)
            if values[j].ndim > 1:
                raise ValueError("Each given value must be a scalar or a vector")
        J = sorted(values)
        if not J:
            raise ValueError("given must name at least one conditioning variable")
        if i is None:
            I = [k for k in range(self.dim) if k not in values]  # noqa: E741
            scalar = len(I) == 1
        else:
            scalar = not isinstance(i, (list, tuple, np.ndarray))
            I = [self._normalize_index(k) for k in ([i] if scalar else i)]  # noqa: E741
        if not I:
            raise ValueError("No variable of interest is left")
        if set(I) & set(J):
            raise ValueError("A variable cannot be both of interest and given")
        cols = [values[j] for j in J]
        if all(c.ndim == 0 for c in cols):
            xJ = np.array(cols)
        else:
            xJ = np.column_stack(np.broadcast_arrays(*cols))
        idx = sorted(I + J)
        approx = self if len(idx) == self.dim else self[idx]
        pos = {k: n for n, k in enumerate(idx)}
        return approx, pos[I[0]] if scalar else [pos[k] for k in I], xJ

    def _conditional_denominator_saddle(self, i, J, xJ, **solver_kwargs):
        """Saddlepoint with component i fixed at zero, solving dK_J = x_J."""
        if len(J) == 1:
            tJ = np.atleast_1d(self.cgf[J[0]].dK_inv(xJ[0], **solver_kwargs))
        else:
            tJ = np.asarray(self.cgf[J].dK_inv(xJ, **solver_kwargs))
        tau0 = np.zeros(self.dim)
        tau0[J] = tJ
        return tau0

    def _conditional_terms(self, xfull, i, J, tau0, return_tau=False, **solver_kwargs):
        r"""
        Return :math:`(\hat w, \hat\tau_i, \hat\sigma)` with
        :math:`\hat\sigma=\sqrt{\det K''(\hat\tau)/\det K_{JJ}''(\tau_0)}`, so that
        :math:`\hat u=\hat\tau_i\hat\sigma`, at ``xfull``, with :math:`\tau_0` the
        denominator saddlepoint. With ``return_tau``, the joint saddle point
        :math:`\hat\tau` as a fourth value.
        """
        tau = np.asarray(self.cgf.dK_inv(xfull, **solver_kwargs), dtype=float)
        with np.errstate(all="ignore"):
            res = np.asarray(self.cgf.dK(tau), dtype=float) - xfull
        # Outside the support, the solver may return a point that is no solution
        if not np.all(np.abs(res) <= 1e-6 * (1 + np.abs(xfull))):
            terms = (np.nan, np.nan, np.nan)
        else:
            terms = self._conditional_terms_at(tau, xfull, i, J, tau0)
        return terms + (tau,) if return_tau else terms

    # Below this smallest eigenvalue of d2K(0)^-1 d2K(tau), the saddlepoint tau is taken to
    # have diverged: x lies on the boundary of the convex hull of the support, where dK is
    # saturated in floating point and the approximation is undefined.
    _boundary_eigenvalue = 1e-12

    def _conditional_terms_at(self, tau, xfull, i, J, tau0):
        """:meth:`_conditional_terms` with the joint saddlepoint ``tau`` at ``xfull`` given."""
        H = np.asarray(self.cgf.d2K(tau))
        if not np.isfinite(H).all():
            return np.nan, np.nan, np.nan
        V = np.asarray(self.cgf.d2K0, dtype=float)
        if np.linalg.eigvals(np.linalg.solve(V, H)).real.min() < self._boundary_eigenvalue:
            return np.nan, np.nan, np.nan
        H0 = np.asarray(self.cgf.d2K(tau0))
        w2 = 2 * (tau @ xfull - self.cgf.K(tau) - tau0 @ xfull + self.cgf.K(tau0))
        sign, logdet = np.linalg.slogdet(H)
        sign0, logdet0 = np.linalg.slogdet(H0[np.ix_(J, J)])
        if not (np.isfinite(w2) and sign > 0 and sign0 > 0):
            return np.nan, np.nan, np.nan
        # Rounding can push w2 slightly below zero close to the singularity
        w = np.sign(tau[i]) * np.sqrt(max(w2, 0.0))
        return w, tau[i], np.exp((logdet - logdet0) / 2)

    def _conditional_invariants(self, t, J=None):
        r"""
        Return :math:`(\rho_4,\rho_{13}^2,\rho_{23}^2)` of Kolassa (1996) of the
        cumulant generating function at ``t``, restricted to the components ``J`` if given.
        The fourth derivative tensor comes from
        :meth:`~spapprox.MultivariateCumulantGeneratingFunction.d4K`.
        """
        H = np.asarray(self.cgf.d2K(t))
        T3 = np.asarray(self.cgf.d3K(t))
        T4 = np.asarray(self.cgf.d4K(t), dtype=float)
        if J is not None:
            H, T3, T4 = H[np.ix_(J, J)], T3[np.ix_(J, J, J)], T4[np.ix_(J, J, J, J)]
        Hi = np.linalg.inv(H)
        rho4 = np.einsum("ijkl,ij,kl->", T4, Hi, Hi)
        rho13 = np.einsum("ijk,lmn,ij,kl,mn->", T3, T3, Hi, Hi, Hi)
        rho23 = np.einsum("ijk,lmn,il,jm,kn->", T3, T3, Hi, Hi, Hi)
        return rho4, rho13, rho23

    def _conditional_density_correction(self, tau, J, tau0):
        r"""
        The factor :math:`1+\hat O-\tilde O` of the second-order :meth:`conditional_pdf`, with
        :math:`O=\rho_4/8-\rho_{13}/8-\rho_{23}/12` of the joint cgf at ``tau`` and of the
        marginal of :math:`X_J` at ``tau0`` (cached per ``tau0``).
        """
        key = (tuple(J), tuple(np.asarray(tau0, dtype=float)))
        cache = self.__dict__.setdefault("_conditional_marginal_correction_cache", {})
        if key not in cache:
            r4, r13, r23 = self._conditional_invariants(tau0, J)
            cache[key] = r4 / 8 - r13 / 8 - r23 / 12
        try:
            r4, r13, r23 = self._conditional_invariants(tau)
        except np.linalg.LinAlgError:
            return np.nan
        return 1 + (r4 / 8 - r13 / 8 - r23 / 12) - cache[key]

    def _conditional_second_order(self, xfull, i, J, tau0, delta=None, **solver_kwargs):
        r"""
        Return :math:`(\hat w, \hat z, c)`, with :math:`c` the bracket of Kolassa (1996),
        Theorem 6.1, eq. (10), so that the survival function is
        :math:`1-\Phi(\hat w)+\phi(\hat w)(\hat w^{-3}-\hat w^{-1}+\hat z^{-1}c)`.
        With a lattice span ``delta``, eq. (11) is used, in which :math:`\hat z` and the last
        two terms of :math:`c` are replaced. :math:`\hat z` carries a factor :math:`1/\delta`
        compared to the paper, which makes the result invariant to rescaling the lattice.
        """
        w, tau_i, sigma = self._conditional_terms(xfull, i, J, tau0, **solver_kwargs)
        if np.isnan(w):
            return np.nan, np.nan, np.nan
        tau = np.asarray(self.cgf.dK_inv(xfull, **solver_kwargs), dtype=float)
        Hi = np.linalg.inv(np.asarray(self.cgf.d2K(tau)))
        T3 = np.asarray(self.cgf.d3K(tau))
        hat = np.array(self._conditional_invariants(tau))
        # The denominator is the density of X_J, so its invariants are those of the marginal
        tilde = np.array(self._conditional_invariants(tau0, J))
        d4, d13, d23 = hat - tilde
        skew = np.einsum("k,ijk,ij->", Hi[i], T3, Hi)
        c = 1 + d4 / 8 - d13 / 8 - d23 / 12
        if delta is None:
            return w, tau_i * sigma, c - skew / (2 * tau_i) - Hi[i, i] / tau_i**2
        coth = 1 / np.tanh(tau_i * delta / 2)
        c = c - delta * skew * coth / 4 - (coth**2 / 4 - 1 / 8) * delta**2 * Hi[i, i]
        return w, 2 * np.sinh(tau_i * delta / 2) / delta * sigma, c

    def conditional_cdf(
        self,
        x,
        given,
        i=None,
        backend=None,
        delta=None,
        fillna=np.nan,
        correction=None,
        **solver_kwargs,
    ):
        r"""
        Saddle point approximation of the conditional cumulative distribution function
        :math:`P(X_i\leq x\mid X_J=x_J)`, with :math:`J` all other components, following
        the double saddlepoint approximation of Skovgaard (1987).

        There are two saddlepoints. The numerator saddlepoint :math:`\hat\tau` solves
        :math:`K'(\hat\tau)=(x, x_J)`. The denominator saddlepoint :math:`\tau_0` solves
        :math:`K_J'(\tau_0)=x_J` with its :math:`i`-th component equal to zero, that is, it
        is the saddlepoint of the marginal of :math:`X_J`. Then, see [1] (32.24)-(32.26)
        and [2] (4.12)-(4.13),

        .. math::
            P(X_i\leq x\mid X_J=x_J) \approx \Phi(\hat w)
            + \phi(\hat w)\left(\frac{1}{\hat w} - \frac{1}{\hat u}\right),

        with

        .. math::
            \hat w = \text{sign}(\hat\tau_i)\sqrt{2\left[\hat\tau^Tx - K(\hat\tau)
            - \tau_0^Tx + K(\tau_0)\right]},\qquad
            \hat u = \hat\tau_i\sqrt{\det K''(\hat\tau) / \det K_{JJ}''(\tau_0)}.

        With ``backend="Kolassa"`` the second order approximation of Kolassa (1996),
        Theorem 6.1, eq. (10), is used instead, which has error :math:`O(N^{-5/2})`
        rather than :math:`O(N^{-3/2})`. In terms of the survival function, with
        :math:`\hat z=\hat u`,

        .. math::
            1-F \approx 1-\Phi(\hat w) + \phi(\hat w)\left[\hat w^{-3} - \hat w^{-1}
            + \hat z^{-1}\left(1 + \tfrac18(\hat\rho_4-\tilde\rho_4)
            - \tfrac18(\hat\rho_{13}^2-\tilde\rho_{13}^2)
            - \tfrac1{12}(\hat\rho_{23}^2-\tilde\rho_{23}^2)
            - \frac{\hat k^{ik}\hat k_{ijk}\hat k^{ij}}{2\hat\tau_i}
            - \frac{\hat k^{ii}}{\hat\tau_i^2}\right)\right],

        where :math:`\hat\rho` are the invariants of the joint cgf at :math:`\hat\tau`,
        :math:`\tilde\rho` those of the marginal cgf of :math:`X_J` at :math:`\tau_0`,
        and :math:`k^{ij}` is the inverse of :math:`K''(\hat\tau)`. It needs the fourth
        derivative tensor of the cgf, :meth:`~spapprox.MultivariateCumulantGeneratingFunction.d4K`:
        exact if the cgf supplies it, as all multivariate factories do, otherwise a finite
        difference of ``d3K``.

        For several variables of interest, ``i=[a, b, ...]``, the lower orthant probability
        :math:`P(X_I\leq x_I\mid X_J=x_J)` is approximated following Kolassa and Li (2010),
        Section 4, see :class:`_ConditionalProfile`, :class:`_ConditionalMultivariateApprox`
        and :class:`_ConditionalBivariateApprox`. The approximation of
        :meth:`MultivariateSaddlePointApprox._kl_cdf` is applied to the profile cumulant
        generating function :math:`M(\tau_I)=\min_{\tau_J}[K(\tau)-\tau_J\cdot x_J]`,
        normalized to :math:`M(0)=0`, with the Jacobian
        :math:`\sqrt{\det K_{JJ}''(\tau_0)/\det K_{JJ}''}` of the conditioning components
        in its first order terms, and with the scalar conditional cdfs above as marginals.
        It reduces to the approximation above for one variable of interest, and is exact for
        the normal distribution. Requires that the saddlepoint equation can be solved at
        :math:`(x_I, x_J)`.

        The approximation is exact for the normal distribution. At :math:`\hat\tau_i=0`
        both :math:`\hat w` and :math:`\hat u` vanish. The singularity is removable, and
        within ``_conditional_singular_width`` conditional standard deviations of this
        point the approximation is replaced by a cubic interpolation.

        Applied to the bootstrap distribution of a vector mean, i.e., to
        :func:`~spapprox.multivariate_sample_mean` of :func:`~spapprox.multivariate_empirical`,
        this approximates the conditional bootstrap distribution
        :math:`P^*(\bar X_i^*\leq x\mid\bar X_J^*=x_J)` without resampling (Booth, Hall and
        Wood, 1992, Section 4). It then approximates the *nonpivotal* conditional bootstrap,
        which estimates the conditional distribution of a statistic with error
        :math:`O_p(n^{-1/2})`. Confidence intervals based on it are first order accurate
        only; the second order (:math:`O_p(n^{-1})`) accuracy of the bootstrap requires a
        Studentized (pivotal) statistic, see [6], Sections 2.4 and 5.1, and
        ``examples/example_bootstrap_conditional.py``.

        Examples
        --------
        The conditional cdf :math:`P(X_1\leq 0.5\mid X_0=1)` of a correlated normal pair, with
        conditional mean :math:`0.8` and variance :math:`0.36`:

        >>> import numpy as np
        >>> import spapprox as spa
        >>> cov = np.array([[1.0, 0.8], [0.8, 1.0]])
        >>> approx = spa.BivariateSaddlePointApprox(spa.multivariate_norm(cov=cov))
        >>> round(approx.conditional_cdf(0.5, given={0: 1.0}), 4)  # Phi(-0.3 / 0.6)
        0.3085

        The positional form ``approx.conditional_cdf(0.5, [1.0], i=1)`` is the same.

        Parameters
        ----------
        x : array_like
            Values of the variable of interest. For :math:`d_0` variables of interest, a
            vector of length :math:`d_0`, or an array of shape ``(n, d_0)``, in the order of
            ``i``.
        given : dict or array_like
            The conditioning variables and their values. Preferably a dict
            ``{index: value}``, e.g., ``given={0: 1.5}`` for :math:`X_0=1.5`; a value is a
            scalar, used for all values of ``x``, or a vector with one entry for each value
            of ``x``. Variables that are neither given nor of interest are integrated out,
            i.e., the approximation is that of the marginal of the variables involved.
            Alternatively, an array with the values of *all* variables other than ``i``, in
            increasing order of their index: a vector, used for all values of ``x``, or an
            array with one row for each value of ``x``.
        i : int or list of int, optional
            Index of the variable of interest, or a list with the indices of several
            variables of interest. Default: with a dict ``given``, all variables that are
            not given; otherwise the first.
        backend : str, optional
            ``"Skovgaard"`` (default, first order) or ``"Kolassa"`` (second order). For two
            or more variables of interest, only ``"KL"`` is available, which is the default.
        delta : float, optional
            Span of the lattice of :math:`X_i`, for a discrete variable of interest. Default
            is ``None``: continuous. Then ``x`` must lie on the lattice, and the second
            continuity correction of [2] (4.17)-(4.18) is used: :math:`P(X_i\leq x)` is
            approximated with the survival function of :math:`X_i\geq x+\delta`, evaluated
            at :math:`x+\delta/2` with :math:`\hat u=2\sinh(\hat\tau_i\delta/2)\hat\sigma/\delta`.
            For ``backend="Kolassa"`` this is eq. (11) of [4]. The conditioning variables
            may be continuous or on a lattice; they are not corrected. For two variables of
            interest, a scalar or the spans of all of them, and eq. (4.8) of [5] is used, at
            :math:`x_I+\delta/2`.
        fillna : float, optional
            The value to replace NaNs with.
        correction : int, optional
            Continuity correction, only with ``delta``: 2 (default) for the second continuity
            correction above, or 1 for the first, [2] (4.15)-(4.16): :math:`P(X_i\leq x)=
            1-P(X_i\geq x+\delta)` is approximated with the numerator saddle point at
            :math:`x+\delta`, without offset, and
            :math:`\hat u=(1-e^{-\hat\tau_i\delta})\hat\sigma/\delta`. Only for one
            variable of interest and ``backend="Skovgaard"``.

        References
        ----------
        [1] Broda and Paolella (2011) - Saddlepoint approximations: a review and some new
            applications, Section 32.4.1
        [2] Butler (2007) - Saddlepoint approximations with applications, Section 4.2.1
        [3] Skovgaard (1987) - Saddlepoint expansions for conditional distributions
        [4] Kolassa (1996) - Higher-order approximations to conditional distribution functions
        [5] Kolassa and Li (2010) - Multivariate saddlepoint approximations in tail
            probability and conditional inference
        [6] Booth, Hall and Wood (1992) - Bootstrap estimation of conditional distributions
        """
        if isinstance(given, Mapping):
            approx, i, given = self._resolve_given(given, i)
            if approx is not self:
                return approx.conditional_cdf(
                    x, given, i, backend, delta, fillna, correction, **solver_kwargs
                )
        i = 0 if i is None else i
        if isinstance(i, (list, tuple, np.ndarray)):
            if len(i) > 1 and _check_correction(correction, delta) == 1:
                raise NotImplementedError("correction=1 requires a single variable of interest")
            return self._conditional_cdf_vector(
                x,
                given,
                i,
                backend=backend,
                delta=delta,
                fillna=fillna,
                correction=correction,
                **solver_kwargs,
            )
        correction = _check_correction(correction, delta)
        backend = "Skovgaard" if backend is None else backend
        if backend not in ("Skovgaard", "Kolassa"):
            raise ValueError(f"Unknown backend {backend!r}, use 'Skovgaard' or 'Kolassa'")
        if backend == "Kolassa" and correction == 1:
            raise NotImplementedError("correction=1 requires backend='Skovgaard'")
        if delta is not None and not delta > 0:
            raise ValueError("delta must be positive")
        wrapper = PandasWrapper(x)
        i, J, x, given = self._conditional_inputs(x, given, i)
        y = np.array(
            [
                self._conditional_cdf_at(
                    xi, xJ, i, J, backend, delta, correction=correction, **solver_kwargs
                )
                for xi, xJ in zip(x.ravel(), given)
            ]
        ).reshape(x.shape)
        y = np.where(np.isnan(y), fillna, y)
        return y.tolist() if y.ndim == 0 else wrapper.wrap(y)

    def _conditional_cdf_vector(
        self, x, given, i, backend=None, delta=None, fillna=np.nan, correction=None, **solver_kwargs
    ):
        """:meth:`conditional_cdf` for a list ``i`` of variables of interest."""
        I = [self._normalize_index(k) for k in i]  # noqa: E741
        if len(set(I)) != len(I):
            raise ValueError("The variables of interest must be distinct")
        if len(I) == 1:
            backend = "Skovgaard" if backend is None else backend
            x = np.asarray(x, dtype=float)
            if x.ndim > 0 and x.shape[-1] == 1:
                x = x[..., 0]
            return self.conditional_cdf(
                x, given, I[0], backend, delta, fillna, correction=correction, **solver_kwargs
            )
        d0 = len(I)
        if backend in (None, "Skovgaard", "KL"):
            backend = "KL"
        else:
            raise ValueError(f"Unknown backend {backend!r} for several variables, use 'KL'")
        J = [j for j in range(self.dim) if j not in I]
        if not J:
            raise ValueError("Conditioning requires at least one conditioning variable")
        if delta is not None:
            delta = np.broadcast_to(np.asarray(delta, dtype=float), (d0,)).copy()
            if not (delta > 0).all():
                raise ValueError("delta must be positive")
        x = np.asarray(x, dtype=float)
        if x.ndim == 0 or x.shape[-1] != d0 or x.ndim > 2:
            raise ValueError(f"x must have shape ({d0},) or (n, {d0})")
        xs = np.atleast_2d(x)
        given = np.asarray(given, dtype=float)
        if given.ndim == 1 and len(given) == len(J):
            given = np.broadcast_to(given, (len(xs), len(J)))
        elif given.shape != (len(xs), len(J)):
            raise ValueError(f"given must have shape ({len(J)},) or ({len(xs)}, {len(J)})")
        y = np.array(
            [
                self._conditional_cdf_vector_at(xI, xJ, I, J, delta, **solver_kwargs)
                for xI, xJ in zip(xs, given)
            ]
        )
        y = np.where(np.isnan(y), fillna, y)
        return y[0].tolist() if x.ndim == 1 else y

    def _conditional_cdf_vector_at(self, xI, xJ, I, J, delta=None, **solver_kwargs):  # noqa: E741
        if not (np.isfinite(xI).all() and np.isfinite(xJ).all()):
            return np.nan
        if delta is not None:
            xI = xI + delta / 2
        tau0 = self._conditional_denominator_saddle(I[0], J, xJ, **solver_kwargs)
        tau0[I] = 0.0
        xfull = np.empty(self.dim)
        xfull[I], xfull[J] = xI, xJ
        t = np.asarray(self.cgf.dK_inv(xfull, **solver_kwargs), dtype=float)[I]
        if np.isnan(t).any():
            return np.nan
        cls = _ConditionalBivariateApprox if len(I) == 2 else _ConditionalMultivariateApprox
        spa = cls(self, I, J, xJ, tau0, delta)
        spa.profile.add_saddle(self.cgf.dK_inv(xfull, **solver_kwargs))
        return spa._kl_cdf(xI, t, **solver_kwargs)

    def _conditional_cdf_at(
        self,
        xi,
        xJ,
        i,
        J,
        backend="Skovgaard",
        delta=None,
        correction=2,
        tau0=None,
        **solver_kwargs,
    ):
        if not (np.isfinite(xi) and np.isfinite(xJ).all()):
            return np.nan
        if delta is not None:
            xi = xi + (delta if correction == 1 else delta / 2)
        if tau0 is None:
            tau0 = self._conditional_denominator_saddle(i, J, xJ, **solver_kwargs)

        def point(x):
            xfull = np.empty(self.dim)
            xfull[i], xfull[J] = x, xJ
            if backend == "Kolassa":
                w, z, c = self._conditional_second_order(xfull, i, J, tau0, delta, **solver_kwargs)
                with np.errstate(divide="ignore", invalid="ignore"):
                    return sps.norm.cdf(w) - sps.norm.pdf(w) * (w**-3 - 1 / w + c / z)
            w, tau_i, sigma = self._conditional_terms(xfull, i, J, tau0, **solver_kwargs)
            if delta is None:
                u = tau_i * sigma
            elif correction == 1:
                u = -np.expm1(-tau_i * delta) / delta * sigma
            else:
                u = 2 * np.sinh(tau_i * delta / 2) / delta * sigma
            with np.errstate(divide="ignore", invalid="ignore"):
                return sps.norm.cdf(w) + sps.norm.pdf(w) * (1 / w - 1 / u)

        # Interpolate near the singular point x_i = K_i'(tau_0), where tau_hat_i = 0
        center = float(self.cgf.dK(tau0)[i])
        H0 = np.asarray(self.cgf.d2K(tau0))
        h = self._conditional_singular_width / np.sqrt(np.linalg.inv(H0)[i, i])
        if abs(xi - center) < h:
            nodes = center + h * np.array([-4.0, -2.0, 2.0, 4.0])
            coef = np.polyfit(nodes - center, [point(v) for v in nodes], deg=3)
            return np.polyval(coef, xi - center)
        return point(xi)

    def conditional_pdf(
        self, x, given, i=None, normalize_pdf=True, fillna=np.nan, order=1, **solver_kwargs
    ):
        r"""
        Saddle point approximation of the conditional probability density function of
        :math:`X_i` given :math:`X_J=x_J`, with :math:`J` all other components. It is the
        ratio of the joint and the marginal saddle point densities, see [1] (4.7) and
        (4.14),

        .. math::
            f(x\mid x_J) \approx \sqrt{\frac{\det K_{JJ}''(\tau_0)}{\det K''(\hat\tau)}}
            \,\phi(\hat w),

        where :math:`\hat\tau`, :math:`\tau_0` and :math:`\hat w` are as in
        :meth:`conditional_cdf`.

        By default, the approximation is normalized to integrate to one over :math:`x`, which
        usually makes it more accurate, see [1] Section 4.1. The integral is computed for
        every distinct :math:`x_J` and cached. It is computed in terms of
        :math:`\tau_i`: for fixed :math:`x_J`, the joint saddlepoint is
        :math:`(\tau_i, \tilde\tau_J(\tau_i))`, with :math:`\tilde\tau_J` the profile of
        :class:`_ConditionalProfile`, at :math:`x=K_i'(\tau_i,\tilde\tau_J(\tau_i))`, and
        :math:`dx/d\tau_i` is the Schur complement
        :math:`K_{ii}''-K_{iJ}''K_{JJ}''^{-1}K_{Ji}''`, so that no saddle point equations
        have to be solved. If the conditional support is bounded, the integrand decays only like
        a power of :math:`\tau_i`; the integral then stops where the Lugannani-Rice estimate of
        the mass beyond is small, and adds that estimate.

        With ``order=2``, the second-order density, [1] (4.8) and (3.37),

        .. math::
            \hat f_2(x\mid x_J) = \hat f(x\mid x_J)\big(1+\hat O-\tilde O\big),
            \qquad O = \frac{\rho_4}{8}-\frac{\rho_{13}}{8}-\frac{\rho_{23}}{12},

        with :math:`\hat O` the correction of the joint density at :math:`\hat\tau`, see
        :meth:`pdf`, and :math:`\tilde O` that of the marginal density of :math:`X_J` at
        :math:`\tau_0`: the ratio of the second-order joint and marginal densities, to
        :math:`O(n^{-2})`. The same bracket appears in the second-order :meth:`conditional_cdf`
        of Kolassa (1996). Normalizing removes much of the first-order error already, as
        :math:`\tilde O` is constant in :math:`x`; what is left is the variation of
        :math:`\hat O` with :math:`x`. It uses
        :meth:`~spapprox.MultivariateCumulantGeneratingFunction.d4K`.

        Parameters
        ----------
        x, given, i, fillna :
            See :meth:`conditional_cdf`. Only a single variable of interest is supported.
        normalize_pdf : bool, optional
            Whether to normalize the density for every value of :math:`x_J`. Default is
            ``True``.
        order : int, optional
            1 (default), or 2 for the second-order density above.

        References
        ----------
        [1] Butler (2007) - Saddlepoint approximations with applications, Sections 3.2 and 4.1

        [2] Kolassa (1996) - Higher-order approximations to conditional distribution
            functions. The Annals of Statistics.
        """
        _check_order(order)
        if isinstance(given, Mapping):
            approx, i, given = self._resolve_given(given, i)
            if approx is not self:
                return approx.conditional_pdf(
                    x, given, i, normalize_pdf, fillna, order, **solver_kwargs
                )
        i = 0 if i is None else i
        if isinstance(i, (list, tuple, np.ndarray)):
            raise ValueError("conditional_pdf needs a single variable of interest")
        wrapper = PandasWrapper(x)
        i, J, x, given = self._conditional_inputs(x, given, i)
        y = np.empty(x.size)
        for k, (xi, xJ) in enumerate(zip(x.ravel(), given)):
            if not (np.isfinite(xi) and np.isfinite(xJ).all()):
                y[k] = np.nan
                continue
            tau0 = self._conditional_denominator_saddle(i, J, xJ, **solver_kwargs)
            xfull = np.empty(self.dim)
            xfull[i], xfull[J] = xi, xJ
            w, _, sigma, tau = self._conditional_terms(
                xfull, i, J, tau0, return_tau=True, **solver_kwargs
            )
            y[k] = sps.norm.pdf(w) / sigma
            if order == 2 and np.isfinite(y[k]):
                y[k] *= self._conditional_density_correction(tau, J, tau0)
            if normalize_pdf and np.isfinite(y[k]):
                y[k] /= self._conditional_pdf_normalization(i, J, xJ, tau0, order=order)
        y = np.where(np.isnan(y), fillna, y).reshape(x.shape)
        return y.tolist() if y.ndim == 0 else wrapper.wrap(y)

    def conditional_ppf(
        self,
        q,
        given,
        i=None,
        backend=None,
        fillna=np.nan,
        xtol=1e-10,
        delta=None,
        correction=None,
        **solver_kwargs,
    ):
        r"""
        Percent point function of the conditional distribution of :math:`X_i` given
        :math:`X_J=x_J`, the inverse of :meth:`conditional_cdf` in :math:`x`.

        The equation :math:`\hat F(x\mid x_J)=q` is solved by Brent's method, for every
        pair of ``q`` and ``given``. The bracket is searched from the singular point
        :math:`K_i'(\tau_0)` of the conditional cdf outwards, in steps of one conditional
        standard deviation :math:`(K''(\tau_0)^{-1})_{ii}^{-1/2}` that double. Every
        evaluation of the cdf solves a saddle point equation, so expect some tens of them per
        quantile.

        With ``delta``, :math:`X_i` lies on a lattice and the quantile is the smallest lattice
        point :math:`x` with :math:`\hat F(x\mid x_J)\geq q`, with :math:`\hat F` the lattice
        :meth:`conditional_cdf`, as :meth:`UnivariateSaddlePointApprox.ppf` does. The lattice
        is assumed to contain the lower bound of the support of the marginal of :math:`X_i` if
        it is finite, else the upper bound if that is finite, else 0. The lattice cdf is NaN
        where its saddle point leaves the conditional support; there it is taken to be 1 above
        the singular point :math:`K_i'(\tau_0)` and 0 below it. The lattice point is then found
        by steps that double from one conditional standard deviation, followed by bisection
        over the lattice, so that a quantile at a bound of the conditional support is found
        as well. With ``correction=1`` the cdf at the lattice point below an upper bound of the
        conditional support needs the saddle point at the bound, so that point is returned for
        every :math:`q` above the cdf at the point below it.

        Parameters
        ----------
        q : array_like
            Probabilities. For 0 and 1, which would be the bounds of the conditional support,
            ``fillna`` is returned.
        given, i, backend :
            See :meth:`conditional_cdf`. Only a single variable of interest is supported.
        fillna : float, optional
            The value returned where no quantile is found.
        xtol : float, optional
            Absolute tolerance on the quantile, for a continuous variable. Default is 1e-10.
        delta : float, optional
            Span of the lattice of :math:`X_i`, for a discrete variable of interest, see above
            and :meth:`conditional_cdf`.
        correction : int, optional
            Continuity correction of the lattice cdf, only with ``delta``, see
            :meth:`conditional_cdf`.
        **solver_kwargs
            Passed on to the solver of the saddle point equations.

        Returns
        -------
        float or array_like
            The approximate conditional quantiles, of the shape of ``q``, or of the number of
            rows of ``given``.

        Examples
        --------
        The conditional median and upper quartile of :math:`X_1` given :math:`X_0=1` for a
        correlated normal pair (conditional mean 0.8, standard deviation 0.6):

        >>> import numpy as np
        >>> import spapprox as spa
        >>> cov = np.array([[1.0, 0.8], [0.8, 1.0]])
        >>> approx = spa.BivariateSaddlePointApprox(spa.multivariate_norm(cov=cov))
        >>> np.round(approx.conditional_ppf([0.5, 0.75], given={0: 1.0}), 4)
        array([0.8   , 1.2047])

        A lattice variable: for independent Poisson counts :math:`N_1` and :math:`N_2` with means
        2 and 3, :math:`N_1` given :math:`N_1+N_2=10` is binomial with 10 trials and success
        probability 0.4, whose 90% quantile is 6:

        >>> cgf = spa.MultivariateCumulantGeneratingFunction.from_univariate(
        ...     spa.poisson(2.0), spa.poisson(3.0)
        ... ).ldot([[1, 0], [1, 1]])
        >>> approx = spa.BivariateSaddlePointApprox(cgf)
        >>> float(approx.conditional_ppf(0.9, given={1: 10.0}, delta=1))
        6.0
        """
        if isinstance(given, Mapping):
            approx, i, given = self._resolve_given(given, i)
            if approx is not self:
                return approx.conditional_ppf(
                    q, given, i, backend, fillna, xtol, delta, correction, **solver_kwargs
                )
        i = 0 if i is None else i
        if isinstance(i, (list, tuple, np.ndarray)):
            raise ValueError("conditional_ppf needs a single variable of interest")
        backend = "Skovgaard" if backend is None else backend
        if backend not in ("Skovgaard", "Kolassa"):
            raise ValueError(f"Unknown backend {backend!r}, use 'Skovgaard' or 'Kolassa'")
        correction = _check_correction(correction, delta)
        if delta is not None and not delta > 0:
            raise ValueError("delta must be positive")
        if backend == "Kolassa" and correction == 1:
            raise NotImplementedError("correction=1 requires backend='Skovgaard'")
        wrapper = PandasWrapper(q)
        q = np.asarray(q, dtype=float)
        given = np.asarray(given, dtype=float)
        if given.ndim == 2 and q.ndim == 0:  # one quantile for every row of given
            q = np.broadcast_to(q, (len(given),))
        if np.any((q < 0) | (q > 1)):
            raise ValueError("q must lie in [0, 1]")
        i, J, q, given = self._conditional_inputs(q, given, i)
        if delta is not None:
            lower, upper = UnivariateSaddlePointApprox(self.cgf[i]).support()
            origin = lower if np.isfinite(lower) else upper if np.isfinite(upper) else 0.0
        y = np.full(q.size, np.nan)
        for k, (qq, xJ) in enumerate(zip(q.ravel(), given)):
            if not (0 < qq < 1 and np.isfinite(xJ).all()):
                continue
            tau0 = self._conditional_denominator_saddle(i, J, xJ, **solver_kwargs)
            H0 = np.asarray(self.cgf.d2K(tau0), dtype=float)
            if not np.isfinite(H0).all():
                continue
            sd = 1 / np.sqrt(np.linalg.inv(H0)[i, i])

            center = float(self.cgf.dK(tau0)[i])
            if delta is not None:

                def G(n, xJ=xJ, tau0=tau0, center=center):
                    v = origin + n * delta
                    F = self._conditional_cdf_at(
                        v, xJ, i, J, backend, delta, correction, tau0=tau0, **solver_kwargs
                    )
                    return F if np.isfinite(F) else float(v > center)

                n0 = int(np.ceil((center - origin) / delta))
                n = _smallest_index_reaching(G, qq, n0, max(1, int(sd / delta)))
                y[k] = origin + n * delta
                continue

            def F(v, xJ=xJ, tau0=tau0):
                return self._conditional_cdf_at(
                    v, xJ, i, J, backend, tau0=tau0, **solver_kwargs
                )

            y[k] = _solve_increasing(F, qq, center, sd, xtol=xtol)
        y = np.where(np.isnan(y), fillna, y).reshape(q.shape)
        return y.tolist() if y.ndim == 0 else wrapper.wrap(y)

    def var_contributions(
        self, x=None, t=None, weights=None, order=1, fillna=np.nan, **solver_kwargs
    ):
        r"""
        Saddle point approximation of the VaR contributions
        :math:`\mathbb{E}[X_i\mid L=x]` of the components of :math:`X` to the portfolio
        :math:`L=w^\top X`.

        Write :math:`K_L(s)=K(sw)` for the cumulant generating function of :math:`L`,
        :math:`s` for its saddle point at :math:`x`, :math:`K_L'(s)=x`, and
        :math:`g_i(s)=\partial_i K(sw)`, so that
        :math:`\mathbb{E}[X_i e^{sL}]/\mathbb{E}[e^{sL}]=g_i(s)`. Then
        :math:`f_L(x)\mathbb{E}[X_i\mid L=x]` is the inversion integral of
        :math:`g_i(s)e^{K_L(s)-sx}`. The first-order approximation of Martin, Thompson and
        Browne (2001) keeps only the leading term,

        .. math::
            \mathbb{E}[X_i\mid L=x] \approx g_i(s),

        the mean of :math:`X_i` under the exponentially tilted distribution. With
        ``order=2``, the second-order expansion of numerator and density, Kim and Kim (2015),
        (11), see also Huang, Oosterlee and van der Weide (2007),

        .. math::
            \mathbb{E}[X_i\mid L=x] \approx g_i + \frac{1}{1+\kappa}\left(
            \frac{\rho_3 g_i'}{2\sqrt{K_L''}} - \frac{g_i''}{2K_L''}\right),

        with :math:`g_i'=(K''(sw)w)_i`, :math:`g_i''=\sum_{jk}K_{ijk}(sw)w_jw_k`, and
        :math:`\rho_3`, :math:`\kappa=\rho_4/8-5\rho_3^2/24` the standardized cumulants of
        :math:`L` at :math:`s`, see :meth:`UnivariateSaddlePointApprox.pdf`. Both orders
        satisfy the Euler allocation exactly, :math:`\sum_i w_i\mathbb{E}[X_i\mid L=x]=x`,
        since :math:`\sum_i w_ig_i=K_L'` and the corrections cancel in the sum. Both are
        exact for a normal vector.

        For a lattice :math:`L`, such as the loss of a credit portfolio, the point
        probability :math:`P(L=x)` and :math:`\mathbb{E}[X_i1_{L=x}]` have the same
        expansions, so the same formulas apply; ``x`` must then lie on the lattice. They need
        many small exposures. For twenty Bernoulli names with unit exposure the largest
        relative error is about 4% at order 1 and 0.1% at order 2, from the mean far into the
        tail. With unequal exposures and a few expected defaults, neither order is reliable
        (errors of 50% and more): which combinations of names can reach :math:`x` then
        decides the contributions, and the smooth saddle point approximation cannot see that.

        For continuous variables order 2 is usually far more accurate; for a gamma plus a
        normal variable, the relative error falls from 13% to 0.6% close to zero, and from
        1.6% to 6e-5 two standard deviations above the mean.

        Parameters
        ----------
        x : array_like, optional (either x or t must be provided)
            Values of the portfolio :math:`L`, e.g. its value at risk.
        t : array_like, optional (either x or t must be provided)
            Saddle points :math:`s` of :math:`L`, :math:`K_L'(s)=x`. If not provided, they are
            computed by numerical root finding.
        weights : array_like, optional
            The portfolio weights :math:`w`, a vector of length ``dim``. Default is all ones,
            the sum of the components.
        order : int, optional
            1 (default) for the first-order approximation, 2 for the second-order one above.
            Order 2 needs the fourth derivative tensor
            :meth:`~spapprox.MultivariateCumulantGeneratingFunction.d4K`, of size
            :math:`d^4` per point.
        fillna : float, optional
            The value to replace NaNs with.
        **solver_kwargs
            Passed on to the solver of the saddle point equation of :math:`L`.

        Returns
        -------
        numpy.ndarray or pandas.DataFrame
            :math:`\mathbb{E}[X_i\mid L=x]`, of shape ``(dim,)`` for a scalar ``x`` or ``t``,
            and ``(n, dim)`` for ``n`` points. A DataFrame with the index of ``x`` (or ``t``)
            if that is a pandas Series.

        References
        ----------
        [1] Martin, Thompson, Browne (2001) - VAR: who contributes and how much? Risk 14(8).

        [2] Huang, Oosterlee, van der Weide (2007) - Higher-order saddlepoint approximations
            in the Vasicek portfolio credit loss model. Journal of Computational Finance.

        [3] Kim, Kim (2015) - Saddlepoint methods for conditional expectations with
            applications to risk management. arXiv:1510.01858, Theorem 3.3.

        [4] Tasche (2008) - Capital allocation to business units and sub-portfolios: the
            Euler principle.
        """
        assert x is not None or t is not None
        _check_order(order)
        w = self._check_weights(weights)
        given = x if t is None else t
        index = given.index if isinstance(given, pd.Series) else None
        if t is None:
            L = self.cgf.ldot(w)
            t = L.dK_inv(np.asarray(x, dtype=float), **solver_kwargs)
        s = np.asarray(t, dtype=float)
        scalar = s.ndim == 0
        s = np.atleast_1d(s)
        T = s[:, None] * w[None, :]

        def tensor(f, rank):  # derivative of K at the points T, shape (n,) + (dim,) * rank
            return np.asarray(f(T), dtype=float).reshape((len(s),) + (self.dim,) * rank)

        g = tensor(self.cgf.dK, 1)
        if order == 2:
            g1 = np.einsum("nij,j->ni", tensor(self.cgf.d2K, 2), w)
            g2 = np.einsum("nijk,j,k->ni", tensor(self.cgf.d3K, 3), w, w)
            T4 = tensor(self.cgf.d4K, 4)
            k2 = g1 @ w
            k3 = g2 @ w
            k4 = np.einsum("nijkl,i,j,k,l->n", T4, w, w, w, w)
            with np.errstate(divide="ignore", invalid="ignore"):
                rho3 = k3 / np.power(k2, 3 / 2)
                kappa = k4 / k2**2 / 8 - 5 * rho3**2 / 24
                correction = rho3[:, None] * g1 / (2 * np.sqrt(k2)[:, None]) - g2 / (
                    2 * k2[:, None]
                )
                g = g + correction / (1 + kappa)[:, None]
        g = np.where(np.isnan(g), fillna, g)
        if scalar:
            return g[0]
        if index is not None:
            return pd.DataFrame(g, index=index)
        return g

    def es_contributions(
        self,
        x=None,
        t=None,
        weights=None,
        tail="upper",
        order=1,
        backend="Martin",
        delta=None,
        correction=None,
        q=None,
        fillna=np.nan,
        **solver_kwargs,
    ):
        r"""
        Saddle point approximation of the expected shortfall contributions
        :math:`\mathbb{E}[X_i\mid L\geq x]` of the components of :math:`X` to the portfolio
        :math:`L=w^\top X`.

        Write :math:`K_L(s)=K(sw)` for the cumulant generating function of :math:`L`,
        :math:`t` for its saddle point at :math:`x`, :math:`K_L'(t)=x`, and
        :math:`g_i(s)=\partial_iK(sw)` for the tilted mean of :math:`X_i`, as in
        :meth:`var_contributions`, with :math:`g_i(0)=\mu_i=\mathbb{E}[X_i]`. Then

        .. math::
            \mathbb{E}[X_i1_{L\geq x}] = \mu_iP(L\geq x)
            + \frac{1}{2\pi i}\int\frac{g_i(s)-\mu_i}{s}e^{K_L(s)-sx}\,ds,

        and the integrand has no pole at :math:`s=0`. The first-order saddle point
        approximation of the integral gives

        .. math::
            \mathbb{E}[X_i\mid L\geq x] \approx \mu_i
            + \frac{\phi(w)}{\hat P(L\geq x)}\,\frac{g_i(t)-\mu_i}{t\sqrt{K_L''(t)}},

        with :math:`w` and the Lugannani-Rice tail probability :math:`\hat P` of
        :meth:`UnivariateSaddlePointApprox.cdf`. With ``order=2``, the second-order expansion
        of Kim and Kim (2015), (17) and (21): with :math:`G_i(s)=(g_i(s)-\mu_i)/s`,

        .. math::
            \mathbb{E}[X_i\mid L\geq x] \approx \mu_i + \frac{\phi(w)}{\hat P_2(L\geq x)}
            \frac{1}{\sqrt{K_L''}}\left(G_i(1+\kappa) + \frac{\rho_3G_i'}{2\sqrt{K_L''}}
            - \frac{G_i''}{2K_L''}\right),

        at :math:`t`, with :math:`\rho_3`, :math:`\kappa=\rho_4/8-5\rho_3^2/24` the
        standardized cumulants of :math:`L` at :math:`t`, and the second-order tail
        probability :math:`\hat P_2` of :meth:`UnivariateSaddlePointApprox.cdf`. This is the
        second-order partial expectation of :meth:`UnivariateSaddlePointApprox.partial_expectation`
        with :math:`K_L'` replaced by :math:`g_i`. Close to :math:`t=0` the formulas cancel,
        and they are interpolated as the partial expectation is; at :math:`t=0` the first-order
        term tends to :math:`\mathrm{Cov}(X_i,L)/\mathrm{sd}(L)`.

        Both orders satisfy the Euler allocation exactly,
        :math:`\sum_iw_i\mathbb{E}[X_i\mid L\geq x]=\mathbb{E}[L\mid L\geq x]`, since the
        formulas are linear in :math:`g_i` and :math:`\sum_iw_ig_i=K_L'`. At
        :math:`x=\text{VaR}_q` the sum is
        :meth:`UnivariateSaddlePointApprox.expected_shortfall` of :math:`L` at the same order.
        Both are exact for a normal vector, where
        :math:`\mathbb{E}[X_i\mid L\geq x]=\mu_i+\mathrm{Cov}(X_i,L)\phi(w)/(\mathrm{sd}(L)
        (1-\Phi(w)))`. For a gamma plus a normal variable the relative error falls from
        about 1.7% at order 1 to below 2e-4 at order 2.

        For a lattice :math:`L` (``delta``) and for Gordy's form (``backend="Gordy"``), see
        :meth:`UnivariateSaddlePointApprox.es_contributions`, which this method calls with
        the tilted means :math:`g_i`.

        Parameters
        ----------
        x : array_like, optional (one of x, t and q must be provided)
            Values of the portfolio :math:`L`, e.g. its value at risk.
        t : array_like, optional (one of x, t and q must be provided)
            Saddle points :math:`t` of :math:`L`, :math:`K_L'(t)=x`. If not provided, they are
            computed by numerical root finding.
        weights : array_like, optional
            The portfolio weights :math:`w`, a vector of length ``dim``. Default is all ones,
            the sum of the components.
        tail : str, optional
            ``"upper"`` (default) for :math:`\mathbb{E}[X_i\mid L\geq x]`, when :math:`L` is a
            loss, or ``"lower"`` for :math:`\mathbb{E}[X_i\mid L\leq x]`, when it is a return.
        order : int, optional
            1 (default) or 2, see above. Order 2 needs
            :meth:`~spapprox.MultivariateCumulantGeneratingFunction.d3K` and the fourth
            cumulant of :math:`L`, but not the fourth derivative tensor of :math:`K`.
        backend : str, optional
            ``"Martin"`` (default) for the formulas above, or ``"Gordy"``, see
            :meth:`UnivariateSaddlePointApprox.es_contributions`.
        delta, correction : optional
            Span and continuity correction of a lattice :math:`L`, see
            :meth:`UnivariateSaddlePointApprox.es_contributions`.
        q : array_like, optional
            Levels of the expected shortfall of :math:`L`, instead of ``x`` or ``t``; for a
            lattice the contributions to the coherent expected shortfall, see
            :meth:`UnivariateSaddlePointApprox.es_contributions`.
        fillna : float, optional
            The value to replace NaNs with.
        **solver_kwargs
            Passed on to the solver of the saddle point equation of :math:`L`.

        Returns
        -------
        numpy.ndarray or pandas.DataFrame
            The contributions, of shape ``(dim,)`` for a scalar ``x`` or ``t``, and
            ``(n, dim)`` for ``n`` points. A DataFrame with the index of ``x`` (or ``t``) if
            that is a pandas Series.

        References
        ----------
        [1] Kim, Kim (2015) - Saddlepoint methods for conditional expectations with
            applications to risk management. arXiv:1510.01858, Theorem 3.7.

        [2] Martin (2006) - The saddlepoint method and portfolio optionalities. Risk Magazine.

        [3] Tasche (2008) - Capital allocation to business units and sub-portfolios: the
            Euler principle.
        """
        w = self._check_weights(weights)
        return self._portfolio_approx(w).es_contributions(
            x=x,
            t=t,
            tilted_mean=self._tilted_mean(w),
            tail=tail,
            order=order,
            backend=backend,
            delta=delta,
            correction=correction,
            q=q,
            fillna=fillna,
            **solver_kwargs,
        )

    def _check_weights(self, weights):
        w = np.ones(self.dim) if weights is None else np.asarray(weights, dtype=float)
        if w.shape != (self.dim,):
            raise ValueError(f"weights must be a vector of length {self.dim}")
        return w

    def _portfolio_approx(self, w):
        r"""The approximation of the portfolio :math:`L=w^\top X`, cached per ``w``."""
        if not hasattr(self, "_portfolio_approx_cache"):
            self._portfolio_approx_cache = {}
        key = tuple(w)
        if key not in self._portfolio_approx_cache:
            self._portfolio_approx_cache[key] = UnivariateSaddlePointApprox(self.cgf.ldot(w))
        return self._portfolio_approx_cache[key]

    def _tilted_mean(self, w):
        r"""
        The tilted means :math:`g(s)=K'(sw)` of the components and their first two
        derivatives in :math:`s`, :math:`K''(sw)w` and :math:`K'''(sw)[w,w]`, as callables
        returning shape ``s.shape + (dim,)``, see
        :meth:`UnivariateSaddlePointApprox._tilted_tail_expectation`.
        """
        d = self.dim

        def derivative(f, rank):
            def g(s):
                s = np.asarray(s, dtype=float)
                T = s.reshape(-1)[:, None] * w[None, :]
                D = np.asarray(f(T), dtype=float).reshape((T.shape[0],) + (d,) * rank)
                for _ in range(rank - 1):
                    D = D @ w
                return D.reshape(s.shape + (d,))

            return g

        return [
            derivative(self.cgf.dK, 1),
            derivative(self.cgf.d2K, 2),
            derivative(self.cgf.d3K, 3),
        ]

    def _conditional_pdf_normalization(self, i, J, xJ, tau0, max_steps=30, order=1):
        r"""
        Integral over :math:`x` of the unnormalized :meth:`conditional_pdf` at ``xJ``, of order
        ``order``, see there. The integral is split at points :math:`\tau_i` stepping away from
        zero, in units of the conditional standard deviation of the saddle point, first linearly
        and then geometrically, until the integrand is negligible, the Lugannani-Rice estimate of
        the mass beyond is small, or the boundary of the domain is reached, which is then
        located by bisection. The estimate of the mass beyond is added.

        If the support of :math:`X_i` given :math:`x_J` is bounded, the integrand decays only
        like a power of :math:`\tau_i`, so the steps go far out, and the mass beyond the last
        one is not negligible. There, :math:`K''` is close to singular, and the second-order
        correction is computed from terms that nearly cancel. Beyond eight steps it is therefore
        held at its value at eight steps; it varies slowly, and little mass lies that far out.
        """
        key = (i, tuple(np.asarray(xJ, dtype=float)), order)
        if not hasattr(self, "_conditional_pdf_normalization_cache"):
            self._conditional_pdf_normalization_cache = {}
        if key in self._conditional_pdf_normalization_cache:
            return self._conditional_pdf_normalization_cache[key]
        profile = _ConditionalProfile(self.cgf, [i], J, xJ, tau0)

        def integrand(ti):
            tau = profile.saddle([ti])
            if np.isnan(tau).any():
                return np.nan
            xfull = np.asarray(self.cgf.dK(tau), dtype=float)
            w, _, sigma = self._conditional_terms_at(tau, xfull, i, J, tau0)
            H = np.asarray(self.cgf.d2K(tau))
            schur = H[i, i] - H[i, J] @ np.linalg.solve(H[np.ix_(J, J)], H[J, i])
            val = sps.norm.pdf(w) / sigma * schur
            if order == 2 and np.isfinite(val):
                val *= correction(ti, tau)
            return val if np.isfinite(val) else np.nan

        held = {}

        def correction(ti, tau):
            if abs(ti) <= 8 * step:
                return self._conditional_density_correction(tau, J, tau0)
            edge = np.sign(ti) * 8 * step
            if edge not in held:
                held[edge] = self._conditional_density_correction(profile.saddle([edge]), J, tau0)
            return held[edge]

        def tail(ti):
            # Lugannani-Rice mass of the unnormalized density beyond x(ti), away from zero
            tau = profile.saddle([ti])
            if np.isnan(tau).any():
                return np.nan
            xfull = np.asarray(self.cgf.dK(tau), dtype=float)
            w, u, sigma = self._conditional_terms_at(tau, xfull, i, J, tau0)
            w, u = abs(w), abs(u * sigma)
            return sps.norm.sf(w) + sps.norm.pdf(w) * (1 / u - 1 / w) if w > 0 else np.nan

        H0 = np.asarray(self.cgf.d2K(tau0))
        v0 = H0[i, i] - H0[i, J] @ np.linalg.solve(H0[np.ix_(J, J)], H0[J, i])
        step = 1 / np.sqrt(v0)
        # Steps of two cover the bulk, geometric ones the tails, which decay slowly in tau_i
        # when the support of X_i is bounded: then the integrand falls like a power of tau_i,
        # so the steps stop once the tail mass is small, and that mass is added. Away from
        # zero, the pieces are integrated in log(|tau_i|), in which a power is smooth
        offsets = np.concatenate([[2, 4, 6, 8], 8 * 4.0 ** np.arange(1, max_steps)])
        peak = integrand(0.0)
        # The integral is of the order peak * step
        tol = 1e-8 * peak * step
        val = 0.0
        for sign in (-1, 1):
            inside = 0.0
            for k in offsets:
                outside = sign * k * step
                f = integrand(outside)
                if np.isnan(f):
                    # Locate the boundary of the domain of the profile
                    a, b = inside, outside
                    for _ in range(40):
                        mid = (a + b) / 2
                        if np.isnan(integrand(mid)):
                            b = mid
                        else:
                            a = mid
                    outside, f = a, 0.0
                if inside == 0:
                    lo, hi = sorted([inside, outside])
                    piece = quad(lambda ti: np.nan_to_num(integrand(ti)), lo, hi, limit=200)
                else:
                    lo, hi = np.log(abs(inside)), np.log(abs(outside))
                    piece = quad(
                        lambda v: np.nan_to_num(integrand(sign * np.exp(v))) * np.exp(v),
                        lo,
                        hi,
                        limit=200,
                    )
                val += piece[0]
                inside = outside
                rest = tail(outside)
                if f < 1e-14 * peak or rest < tol:
                    val += rest if np.isfinite(rest) else 0.0
                    break
        self._conditional_pdf_normalization_cache[key] = val
        return val

    @type_wrapper(xloc=1)
    def _spapprox_pdf(self, x, t, fillna=np.nan):
        t = np.asanyarray(t)
        detd2Kt = np.linalg.det(self.cgf.d2K(t, fillna=fillna))
        with np.errstate(divide="ignore"):
            retval = np.where(
                ~np.isclose(detd2Kt, 0) & ~np.isnan(detd2Kt),
                np.exp(self.cgf.K(t) - np.multiply(t, x).sum(axis=-1))
                / np.power(2 * np.pi, self.dim / 2)
                / np.sqrt(detd2Kt),
                fillna,
            )
        return np.where(np.isnan(retval), fillna, retval)

    @property
    def _pdf_normalization(self):
        if not hasattr(self, "_pdf_normalization_cache") or self._pdf_normalization_cache is None:
            self._pdf_normalization_cache = self._integrate_pdf(order=1)
        return self._pdf_normalization_cache

    @property
    def _pdf_normalization_order2(self):
        """
        Integral of the unnormalized second-order pdf, see :meth:`pdf`.
        """
        if not hasattr(self, "_pdf_normalization_order2_cache"):
            self._pdf_normalization_order2_cache = self._integrate_pdf(order=2)
        return self._pdf_normalization_order2_cache

    def _integrate_pdf(self, order=1):
        r"""
        Integral of the unnormalized pdf of the given order, over ``t``, with Jacobian
        :math:`\det K''(t)`.
        """
        tranges = self.infer_t_ranges()
        val = nquad(
            lambda *args: (
                self.pdf(t=args[: self.dim], normalize_pdf=False, fillna=0, order=order)
                * np.linalg.det(self.cgf.d2K(args[: self.dim], fillna=0))
            ),
            tranges,
        )[0]
        assert not np.isnan(val) and np.isfinite(val), (
            "Failed to compute pdf normalization, value is equals NaN or Infinite"
        )
        return val

    def _second_order_correction(self, t):
        r"""
        The second-order correction :math:`\rho_4/8-\rho_{13}/8-\rho_{23}/12` of the density at
        the saddle point(s) ``t``, see :meth:`pdf`: one value for a point of shape ``(dim,)``,
        an array of length ``n`` for points of shape ``(n, dim)``. NaN where :math:`K''(t)` is
        not finite and invertible.
        """
        t = np.asarray(t, dtype=float)
        single = t.ndim == 1
        T = np.atleast_2d(t)
        n, d = T.shape

        def tensor(f, rank):
            return np.asarray(f(T), dtype=float).reshape((n,) + (d,) * rank)

        K2 = tensor(self.cgf.d2K, 2)
        retval = np.full(n, np.nan)
        with np.errstate(invalid="ignore"):
            ok = np.all(np.isfinite(K2), axis=(1, 2))
            ok[ok] = np.linalg.det(K2[ok]) > 0
        if np.any(ok):
            Kinv = np.linalg.inv(K2[ok])
            K3 = tensor(self.cgf.d3K, 3)[ok]
            K4 = tensor(self.cgf.d4K, 4)[ok]
            rho4 = np.einsum("nijkl,nij,nkl->n", K4, Kinv, Kinv, optimize=True)
            a = np.einsum("nijk,nij->nk", K3, Kinv)
            rho13 = np.einsum("nk,nkl,nl->n", a, Kinv, a)
            raised = np.einsum("nijp,nil,njm,npo->nlmo", K3, Kinv, Kinv, Kinv, optimize=True)
            rho23 = np.einsum("nlmo,nlmo->n", raised, K3)
            retval[ok] = rho4 / 8 - rho13 / 8 - rho23 / 12
        return retval[0] if single else retval

    def pdf(self, x=None, t=None, normalize_pdf=True, fillna=np.nan, order=1, **solver_kwargs):
        r"""
        Saddle point approximation of the probability density function, see
        :meth:`SaddlePointApprox.pdf`,

        .. math::
            \hat f(x) = \frac{\exp\left(K(t) - t^\top x\right)}{(2\pi)^{d/2}
            \sqrt{\det K''(t)}},

        where :math:`t` solves the saddle point equation :math:`K'(t)=x`.

        With ``order=2``, the second-order approximation of Butler (2007), (3.37)-(3.38),
        McCullagh (1987), Section 6.3,

        .. math::
            \hat f_2(x) = \hat f(x)\left(1 + \frac{\rho_4}{8} - \frac{\rho_{13}}{8}
            - \frac{\rho_{23}}{12}\right),

        with the invariants of the tilted cumulants at the saddle point :math:`t`,

        .. math::
            \rho_4 = K_{ijkl}K^{ij}K^{kl},\quad
            \rho_{13} = K_{ijk}K_{lmn}K^{ij}K^{kl}K^{mn},\quad
            \rho_{23} = K_{ijk}K_{lmn}K^{il}K^{jm}K^{kn},

        summed over repeated indices, where :math:`K^{ij}` is the inverse of :math:`K''(t)`.
        In one dimension this is the univariate second-order density, and for independent
        components the corrections add. The correction is invariant under invertible linear
        maps of :math:`X`. It uses
        :meth:`~spapprox.MultivariateCumulantGeneratingFunction.d4K`, of size :math:`d^4`
        per point.

        Parameters
        ----------
        normalize_pdf : bool, optional
            Whether to normalize the density by integrating it. Default is ``True``. The
            second-order density has a normalization of its own; ``pdf_normalization`` of the
            constructor is the one of the first-order density.
        order : int, optional
            1 (default) for the saddle point density, 2 for the second-order density above.

        For the other parameters see :meth:`SaddlePointApprox.pdf`.

        Returns
        -------
        float or array_like
            The approximate density.

        References
        ----------
        [1] Butler (2007) - Saddlepoint Approximations with Applications, Section 3.2

        [2] McCullagh (1987) - Tensor Methods in Statistics, Section 6.3

        [3] Kim, Kim (2015) - Saddlepoint methods for conditional expectations with
            applications to risk management. arXiv:1510.01858, (5).
        """
        _check_order(order)
        if order == 1:
            return super().pdf(
                x=x, t=t, normalize_pdf=normalize_pdf, fillna=fillna, **solver_kwargs
            )
        assert x is not None or t is not None
        if x is None:
            x = self.cgf.dK(t)
        elif t is None:
            t = self._dK_inv(x, **solver_kwargs)
        wrapper = PandasWrapper(x)
        x, t = np.asanyarray(x), np.asanyarray(t)
        with np.errstate(invalid="ignore"):
            y = np.asanyarray(self._spapprox_pdf(x, t)) * (1 + self._second_order_correction(t))
        if normalize_pdf:
            y = y / self._pdf_normalization_order2
        y = np.where(np.isnan(y), fillna, y)
        return y.tolist() if y.ndim == 0 else wrapper.wrap(y)

    @property
    def dim(self):
        """
        Dimension of the random vector, that of the cgf.
        """
        return self.cgf.dim

    def fit_saddle_point_eqn(self, t_ranges=None, atol=1e-4, rtol=1e-4, num=1000, **solver_kwargs):
        """
        Solve the saddle point equation on a tensor grid of :math:`x` values, and use linear
        interpolation, polished by a few Newton steps, to solve the saddle point equation
        from now onwards. Outside the grid, or where this does not converge, the numerical
        solver is used. :meth:`clear_cache` removes the fit.

        The grid has ``num`` equidistant points per component, spanning the image of
        ``t_ranges[j]`` under the derivative of the marginal cgf of component :math:`j`. If
        ``t_ranges`` is not provided, the grid of a previous fit is reused, or the ranges
        are inferred from the marginals, see :meth:`infer_t_ranges`.

        Parameters
        ----------
        t_ranges : array_like, optional
            Ranges of :math:`t` per component, of shape ``(dim, 2)``.
        atol, rtol : float, optional
            Tolerances for inferring ``t_ranges``.
        num : int, optional
            Number of grid points per component. Default is 1000; note that the grid has
            ``num ** dim`` points, so use a much smaller value for :math:`d>2`.
        **solver_kwargs
            Passed on to the solver of the saddle point equation.
        """
        if t_ranges is None and hasattr(self, "_x_cache"):
            self._x_cache = [np.linspace(xa[0], xa[-1], num=num) for xa in self._x_cache]
        else:
            self._x_cache = self._x_axes(t_ranges, num, atol=atol, rtol=rtol)
        xir = np.vstack([xi.ravel() for xi in np.meshgrid(*self._x_cache, indexing="ij")]).T
        with np.errstate(all="ignore"):
            t = np.asarray(self.cgf.dK_inv(xir, **solver_kwargs), dtype=float)
            # Outside the support, the solver may return a point that is no solution
            ok = np.all(np.abs(self.cgf.dK(t) - xir) <= 1e-6 * (1 + np.abs(xir)), axis=-1)
        t[~ok] = np.nan
        self._t_cache = t.reshape(*[num] * self.dim, self.dim)
        self._interp_cache = RegularGridInterpolator(
            self._x_cache, self._t_cache, bounds_error=False, fill_value=np.nan
        )

    @type_wrapper(xloc=1)
    def _dK_inv(self, x, **solver_kwargs):
        if not hasattr(self, "_interp_cache"):
            return super()._dK_inv(x, **solver_kwargs)
        x = np.asanyarray(x, dtype=float)
        xr = x.reshape(-1, self.dim)
        t = np.asarray(self._interp_cache(xr), dtype=float)
        # Linear interpolation is only a first guess: the cdf approximations break down when
        # x is not the gradient at t, see TODO item 60. Polish it by Newton's method.
        tol = 1e-6 * (1 + np.abs(xr))
        with np.errstate(all="ignore"):
            for _ in range(5):
                res = np.asarray(self.cgf.dK(t), dtype=float).reshape(xr.shape) - xr
                todo = np.isfinite(res).all(axis=-1) & ~np.all(np.abs(res) <= tol, axis=-1)
                if not todo.any():
                    break
                H = np.asarray(self.cgf.d2K(t[todo]), dtype=float).reshape(-1, self.dim, self.dim)
                step = np.linalg.solve(H, res[todo][..., None])[..., 0]
                tn = t[todo] - step
                ok = np.isfinite(tn).all(axis=-1) & self.cgf.domain.is_in_domain(tn)
                t[np.flatnonzero(todo)[ok]] = tn[ok]
            res = np.asarray(self.cgf.dK(t), dtype=float).reshape(xr.shape) - xr
        # Outside the grid, next to grid points without a solution, or where Newton's method
        # did not converge, solve directly
        missing = ~np.all(np.abs(res) <= tol, axis=-1)
        if missing.any():
            t0 = np.where(np.isfinite(t[missing]), t[missing], 0.0)
            t[missing] = np.reshape(
                self.cgf.dK_inv(xr[missing], t0=t0, **solver_kwargs), (-1, self.dim)
            )
        return t.reshape(x.shape)

    def _x_axes(self, t_ranges, num, atol=1e-4, rtol=1e-4):
        """
        Equidistant grid of ``num`` points per component, spanning the image of
        ``t_ranges[j]`` under the derivative of the marginal cumulant generating function of
        component ``j``. Unlike the joint derivative at the corners of the box ``t_ranges``,
        this stays within the domain.
        """
        if t_ranges is None:
            t_ranges = self.infer_t_ranges(atol=atol, rtol=rtol)
        axes = []
        for j, tr in enumerate(t_ranges):
            xr = np.sort(np.asarray(self.cgf[j].dK(np.asarray(tr, dtype=float)), dtype=float))
            if not (np.all(np.isfinite(xr)) and xr[0] < xr[1]):
                raise ValueError(f"Invalid range for component {j}: {xr}")
            axes.append(np.linspace(xr[0], xr[1], num=num))
        return axes

    def _memoized(self, key, fn):
        """
        Evaluate ``fn()``, memoized by ``key`` while :meth:`fit_cdf` tabulates the cdf, so
        that quantities depending on a few coordinates only, such as marginal saddlepoints,
        are computed once per grid line.
        """
        memo = getattr(self, "_fit_memo", None)
        if memo is None:
            return fn()
        if key not in memo:
            memo[key] = fn()
        return memo[key]

    def infer_t_ranges(self, atol=1e-4, rtol=1e-4):
        """
        Infers suitable ranges for :math:`t` per component so that they cover roughly the
        entire probability mass. The ranges are inferred from the univariate marginals, see
        :meth:`UnivariateSaddlePointApprox.infer_t_range`.

        Parameters
        ----------
        atol, rtol : float, optional
            Tolerances for the marginal cdfs to be close to 0 and 1.

        Returns
        -------
        list of list of float
            The ranges ``[lb, ub]`` per component.
        """
        return [
            UnivariateSaddlePointApprox(self.cgf[i]).infer_t_range(atol=atol, rtol=rtol)
            for i in range(self.dim)
        ]

    # Map of the cdf backends to the methods that evaluate them at a single point
    _cdf_backends = {"Kolassa": "_kolassa_cdf", "KL": "_kl_cdf"}
    _cdf_default_backend = "Kolassa"
    # Lattice spans of the components, see _LatticeMultivariateApprox; None for continuous
    delta = None

    def cdf(
        self,
        x=None,
        t=None,
        fillna=np.nan,
        backend=None,
        delta=None,
        tail="lower",
        order=1,
        **solver_kwargs,
    ):
        r"""
        Saddle point approximation of the cumulative distribution function, or of the upper
        orthant probability.

        Parameters
        ----------
        x : array_like, optional (either x or t must be provided)
            The values at which to evaluate the cumulative distribution function. The
            last axis indexes the components.
        t : array_like, optional (either x or t must be provided)
            Solution of the saddle point equation. If not provided, it will be
            computed using numerical root finding.
        fillna : float, optional
            The value to replace NaNs with.
        backend : str, optional
            'Kolassa' (default) for the approximation of Kolassa (2003), see
            :meth:`_kolassa_cdf`, which has error :math:`O(n^{-1})`, but not uniformly
            relative, or 'KL' for the approximation of Kolassa and Li (2010), see
            :meth:`_kl_cdf`, which has relative error :math:`O(n^{-1})` in the tails too,
            but is much more expensive (about a second per point for :math:`d=3`).
        delta : float or array_like, optional
            Spans of the lattices on which the components lie, a scalar or one per
            component, for the continuity correction of Kolassa (2003) eq. (13), or of
            Kolassa and Li (2010), Section 3, for ``backend='KL'``. ``None`` or 0 entries
            mark continuous components, so that lattice and continuous components may be
            mixed (for ``backend='KL'`` only in :class:`BivariateSaddlePointApprox`; in more
            dimensions all spans must then be positive). The approximation is evaluated at
            :math:`\mathbf{x}+\delta/2`, ``x`` should lie on the lattice. If only ``t`` is
            given, it is used to compute ``x``, and the saddle point equation is solved at
            :math:`\mathbf{x}+\delta/2`. The table of :meth:`fit_cdf` is used if it was
            fitted with the same ``backend`` and ``delta``.

            A continuous component should have a bounded density given the lattice
            components. A sum :math:`N+G` of a lattice variable :math:`N` and an independent
            continuous :math:`G` is continuous, but a component fixed by the lattice ones,
            e.g. :math:`0.7N`, lies on a lattice with span :math:`0.7\delta_N`. If :math:`G`
            is small compared with the span :math:`\delta` of :math:`N`, the continuous
            approximation of :math:`N+G` is poor: it ignores the saddlepoints
            :math:`\tau+2\pi ik/\delta`, :math:`k\neq0`, of the inversion integral, with
            relative weight :math:`|M_G(\tau+2\pi i/\delta)/M_G(\tau)|`, i.e.,
            :math:`\exp(-2\pi^2\sigma^2/\delta^2)` for a normal :math:`G` with standard
            deviation :math:`\sigma`. As a rule of thumb, treating :math:`N+G` as continuous
            is fine for :math:`\sigma\gtrsim\delta/2`, and the lattice correction is closer
            for :math:`\sigma\lesssim\delta/4`. For a lattice variable of interest given
            other variables, see :meth:`conditional_cdf`.
        tail : str, optional
            ``"lower"`` (default) for :math:`P(\mathbf{X}\leq\mathbf{x})`, or ``"upper"`` for
            the upper orthant probability :math:`P(\mathbf{X}\geq\mathbf{x})`, see
            :meth:`_upper_orthant`.
        order : int, optional
            1 (default), or 2 with ``backend="Kolassa"``: the second-order expansion of Broda
            and Kan, Theorem 1, relative error :math:`O(n^{-2})` instead of :math:`O(n^{-1})`,
            of which ``backend="Kolassa"`` is the first-order term. It sums Hermite-weighted
            normal orthant integrals with the coefficients of
            :math:`\exp(\theta_3+\theta_4+\theta_5)`, the whitened Taylor terms of the cgf
            at the saddle point, see :func:`spapprox.mvn._orthant_expansion`; the fifth
            derivatives come from differences of
            :meth:`~spapprox.MultivariateCumulantGeneratingFunction.d4K`. In up to three
            dimensions, with the inclusion-exclusion of ``backend="Kolassa"`` for negative
            saddle point components. With ``delta``, the lattice factor of Kolassa (2003) eq.
            (13) is expanded along, see :func:`spapprox.mvn._orthant_expansion`; for a
            bivariate Poisson that is 10 to 300 times more accurate than order 1. In a bivariate
            common component model of chi-squares at correlation 0.8 and 0.95 it is 10 to 500
            times more accurate than order 1 (0.05-0.5% against 2-5%). The table of
            :meth:`fit_cdf` is not used.

        **solver_kwargs
            Passed on to the solver of the saddle point equation.

        Returns
        -------
        float or array_like
            The approximate :math:`P(\mathbf{X}\leq\mathbf{x})`, or
            :math:`P(\mathbf{X}\geq\mathbf{x})` for ``tail="upper"``, a scalar for a single
            point.

        Notes
        -----
        After :meth:`fit_cdf`, points within the fitted grid are interpolated from the
        table, unless another ``backend`` is requested.

        See ``examples/example_Kolassa2003.py``.

        References
        ----------
        [1] Kolassa (2003) - Multivariate saddlepoint tail probability approximations
        [2] Kolassa, Li (2010) - Multivariate saddlepoint approximations in tail probability
            and conditional inference
        """
        assert x is not None or t is not None
        if tail == "upper":
            return self._upper_orthant(
                x=x,
                t=t,
                fillna=fillna,
                backend=backend,
                delta=delta,
                order=order,
                **solver_kwargs,
            )
        if tail != "lower":
            raise ValueError("tail must be either 'lower' or 'upper'")
        backend = self._check_cdf_backend(backend)
        delta = self._lattice_spans(delta, backend)
        if order != 1:
            self._check_cdf_order(order, backend, delta)
            solver_kwargs = {**solver_kwargs, "order": order}
        if x is None:
            x = self.cgf.dK(t)
        if delta is not None:
            # t solves the saddle point equation at x, not at the continuity corrected point
            t = None
        wrapper = PandasWrapper(x)
        x = np.asanyarray(x, dtype=float)
        if order == 1 and self._uses_cdf_table(backend, delta):
            y = self._fitted_cdf(x, t, **solver_kwargs)
        else:
            y = self._direct_cdf(x, t, backend, delta, **solver_kwargs)
        y = np.where(np.isnan(np.asanyarray(y)), fillna, y)
        return y.tolist() if y.ndim == 0 else wrapper.wrap(y)

    # Backends of cdf that support lattice spans delta
    _lattice_backends = ("Kolassa", "KL")

    @staticmethod
    def _check_cdf_order(order, backend, delta):
        """Validate ``order`` of :meth:`cdf`: 2 only with ``backend="Kolassa"``."""
        if order not in (1, 2):
            raise ValueError("order must be 1 or 2")
        if backend != "Kolassa":
            raise ValueError("order=2 requires backend='Kolassa'")

    def _upper_orthant(self, x=None, t=None, **kwargs):
        r"""
        Upper orthant probability :math:`P(\mathbf{X}\geq\mathbf{x})`, as the lower orthant
        probability :math:`P(-\mathbf{X}\leq-\mathbf{x})` of :math:`-\mathbf{X}`, whose cgf is
        :math:`K(-\mathbf{s})` with saddle point :math:`-\mathbf{t}`. Every backend of
        :meth:`cdf` approximates a tail probability directly, which keeps its relative accuracy
        far in the upper tail; inclusion-exclusion over lower orthants would cancel badly
        there. For a lattice, :math:`-\mathbf{x}` lies on the lattice of
        :math:`-\mathbf{X}`, with the same spans, so ``delta`` carries over. ``kwargs`` are
        passed on to :meth:`cdf`.
        """
        if not hasattr(self, "_negated_cache"):
            cls = (
                BivariateSaddlePointApprox
                if isinstance(self, BivariateSaddlePointApprox)
                else MultivariateSaddlePointApprox
            )
            self._negated_cache = cls(self.cgf.ldot(-np.eye(self.dim)))
        return self._negated_cache.cdf(x=_negate(x), t=_negate(t), **kwargs)

    def ppf(self, q, loc=None, scale=None, backend=None, fillna=np.nan, xtol=1e-10, **kwargs):
        r"""
        Equicoordinate percent point function: the point :math:`\mathbf{x}=\mathbf{a}+c\,
        \mathbf{b}` on the line through ``loc`` :math:`\mathbf{a}` in the direction ``scale``
        :math:`\mathbf{b}` at which the joint cdf equals :math:`q`,

        .. math::
            P(\mathbf{X}\leq\mathbf{a}+c\,\mathbf{b}) = q.

        With the defaults :math:`\mathbf{a}=\mathbf{0}` and :math:`\mathbf{b}=\mathbf{1}`,
        :math:`c` is the equicoordinate quantile, as in ``qmvnorm`` of the R package
        ``mvtnorm``: :math:`P(X_1\leq c,\ldots,X_d\leq c)=q`. For components on different
        scales, pass their means and standard deviations, so that :math:`c` is in standard
        units. Quantiles of a single component are those of its marginal,
        ``approx[i].ppf(q)``.

        The equation is solved for :math:`c` by Brent's method, with the bracket searched
        outwards from the median of :math:`(K'(\mathbf{0})-\mathbf{a})/\mathbf{b}`, see
        :meth:`conditional_ppf`. Every evaluation of :meth:`cdf` solves a saddle point
        equation, unless :meth:`fit_cdf` was called.

        Parameters
        ----------
        q : array_like
            Probabilities. For 0 and 1, ``fillna`` is returned.
        loc, scale : array_like, optional
            The vectors :math:`\mathbf{a}` and :math:`\mathbf{b}`, the latter with positive
            components. Default is zeros and ones.
        backend : str, optional
            Backend of :meth:`cdf`.
        fillna : float, optional
            The value returned where no quantile is found.
        xtol : float, optional
            Absolute tolerance on :math:`c`. Default is 1e-10.
        **kwargs
            Passed on to :meth:`cdf`, e.g., ``delta``.

        Returns
        -------
        numpy.ndarray
            The points :math:`\mathbf{a}+c\,\mathbf{b}`, of shape ``q.shape + (d,)``.

        Examples
        --------
        >>> import numpy as np
        >>> import spapprox as spa
        >>> cov = np.array([[1.0, 0.5], [0.5, 1.0]])
        >>> approx = spa.BivariateSaddlePointApprox(spa.multivariate_norm(cov=cov))
        >>> x = approx.ppf(0.5)
        >>> round(approx.cdf(x=x), 6)
        0.5
        """
        if kwargs.get("tail", "lower") != "lower":
            raise ValueError("ppf inverts the lower orthant cdf, tail must be 'lower'")
        d = self.dim
        a = np.zeros(d) if loc is None else np.broadcast_to(np.asarray(loc, float), (d,))
        b = np.ones(d) if scale is None else np.broadcast_to(np.asarray(scale, float), (d,))
        if not np.all(b > 0):
            raise ValueError("scale must be positive")
        q = np.asarray(q, dtype=float)
        if np.any((q < 0) | (q > 1)):
            raise ValueError("q must lie in [0, 1]")
        mean = np.asarray(self.cgf.dK0, dtype=float)
        sd = np.sqrt(np.diag(np.atleast_2d(self.cgf.d2K0)))
        c0 = float(np.median((mean - a) / b))
        step = float(np.max(sd / b))

        def F(c):
            with np.errstate(all="ignore"):
                return float(self.cdf(x=a + c * b, backend=backend, **kwargs))

        c = np.full(q.size, np.nan)
        for k, qq in enumerate(q.ravel()):
            if 0 < qq < 1:
                c[k] = _solve_increasing(F, qq, c0, step, xtol=xtol)
        x = a + c.reshape(q.shape + (1,)) * b
        return np.where(np.isnan(x), fillna, x)

    def _check_cdf_backend(self, backend):
        """The cdf ``backend``, the default one if ``None``, validated."""
        backend = self._cdf_default_backend if backend is None else backend
        if backend not in self._cdf_backends:
            raise ValueError(f"backend must be one of {list(self._cdf_backends)}")
        return backend

    def _lattice_spans(self, delta, backend):
        """
        The lattice spans ``delta`` of :meth:`cdf` as an array, see :func:`_parse_delta`, or
        ``None`` if all components are continuous.
        """
        if delta is None:
            return None
        delta = _parse_delta(delta, self.dim)
        if not delta.any():
            return None
        if backend not in self._lattice_backends:
            raise NotImplementedError(
                "delta: the lattice cdf is only implemented for backend in "
                f"{self._lattice_backends}"
            )
        return delta

    def _cdf_evaluator(self, backend, delta):
        """
        How :meth:`cdf` evaluates the approximation: the offset of the point at which the
        saddle point equation is solved, the object whose ``_spapprox_cdf`` is evaluated
        there, and extra keyword arguments for it.
        """
        if delta is None:
            return 0.0, self, {}
        if backend == "KL":
            if not (delta > 0).all():
                raise NotImplementedError(
                    "delta: mixed lattice and continuous components are only implemented for "
                    "backend='Kolassa' in more than two dimensions"
                )
            return delta / 2, self._lattice(delta), {}
        return delta / 2, self, {"delta": delta}

    def _uses_cdf_table(self, backend, delta):
        """Whether :meth:`cdf` interpolates the table of :meth:`fit_cdf`."""
        if getattr(self, "_cdf_backend_cache", None) != backend:
            return False
        fitted = getattr(self, "_cdf_delta_cache", None)
        return (fitted is None and delta is None) or (
            fitted is not None and delta is not None and np.array_equal(fitted, delta)
        )

    def _direct_cdf(self, x, t, backend, delta, **solver_kwargs):
        """:meth:`cdf` at the points ``x`` without the table of :meth:`fit_cdf`."""
        offset, obj, kwargs = self._cdf_evaluator(backend, delta)
        if delta is not None:
            if x.shape[-1:] != (self.dim,):
                raise ValueError(f"{self.dim} dimensional vector expected")
            x = x + offset
        order = solver_kwargs.pop("order", 1)
        t = self._dK_inv(x, **solver_kwargs) if t is None else t
        t = np.asanyarray(t, dtype=float).reshape(x.shape)
        if order != 1:
            kwargs = {**kwargs, "order": order}
        return obj._spapprox_cdf(x, t, backend=backend, **kwargs, **solver_kwargs)

    def _fitted_cdf(self, x, t=None, **solver_kwargs):
        """
        The cdf interpolated from the table of :meth:`fit_cdf`, evaluated directly outside
        the grid.
        """
        if x.shape[-1] != self.dim:
            raise ValueError(f"{self.dim} dimensional vector expected")
        pts = x.reshape(-1, self.dim)
        axes = self._cdf_axes_cache
        inside = np.all(
            [(pts[:, j] >= ax[0]) & (pts[:, j] <= ax[-1]) for j, ax in enumerate(axes)], axis=0
        )
        y = np.full(len(pts), np.nan)
        if inside.any():
            y[inside] = self._cdf_interp_cache(pts[inside])
        if not inside.all():
            out = pts[~inside]
            tt = None
            if t is not None:
                tt = np.asanyarray(t, dtype=float).reshape(-1, self.dim)[~inside]
            delta = getattr(self, "_cdf_delta_cache", None)
            y[~inside] = self._direct_cdf(out, tt, self._cdf_backend_cache, delta, **solver_kwargs)
        return y.reshape(x.shape[:-1])

    def _spapprox_cdf(self, x, t, backend="Kolassa", **solver_kwargs):
        # Handle vectorized evaluation
        if t.ndim > 1:
            return np.asanyarray(
                [
                    self._spapprox_cdf(xx, tt, backend=backend, **solver_kwargs)
                    for xx, tt in zip(x, t)
                ]
            )
        if t.ndim != 1 or x.ndim != 1 or len(t) != self.dim or len(x) != self.dim:
            raise ValueError(f"{self.dim} dimensional vector expected")
        return getattr(self, self._cdf_backends[backend])(x, t, **solver_kwargs)

    def _kl_cdf(self, x, t, **solver_kwargs):
        r"""
        Saddle point approximation of the cumulative distribution function in any
        dimension, following Kolassa and Li (2010).

        This is the Lugannani-Rice type approximation of [1], Sections 2 and 3, which the
        paper states for general :math:`d` but works out for :math:`d=2` only. It agrees
        with :meth:`BivariateSaddlePointApprox._kl_cdf` for :math:`d=2`. The derivation for
        general :math:`d` is in ``docs/multivariate_cdf_plan.md``, Phase B, and the
        implementation in :mod:`spapprox.kl`. In short, with the variables in a given order,
        the inversion integral of the orthant probability
        :math:`P(X_j\geq x_j,\ j=1,\ldots,d)`, :math:`\hat\tau>0`, is transformed to nested
        signed roots :math:`w_k` of the profiled exponent, one variable at a time, and

        .. math::
            P \approx \sum_{P\subseteq\{1,\ldots,d\}} N_P\,a_P,

        where :math:`N_P` is a Gaussian integral of :math:`\exp(-w^Tw/2)` over the
        components in :math:`P`, at the saddlepoint in the others, and :math:`a_P` collects
        the differences between the transformed integrand and its leading behaviour in the
        components outside :math:`P`, as nested divided differences over the nested
        minimizers. :math:`N_{\{1,\ldots,d\}}a_{\{1,\ldots,d\}}` is the term
        :math:`I^\emptyset` of [1], including the cubic correction from the nested roots,
        see :func:`spapprox.mvn._kolassa_orthant`, and the other terms are the :math:`I^P`
        of [1].

        The approximation of an orthant with some :math:`\hat\tau_j<0` follows by reflection
        and inclusion-exclusion, as for :meth:`_kolassa_cdf`, with the one dimensional
        problems approximated by the Lugannani-Rice formula, see
        :meth:`UnivariateSaddlePointApprox.cdf`. The orthant approximation depends on the
        order of the variables. It is blended over the :math:`d!` orders with weights that
        are invariant under relabeling and continuous, and that put the variables with
        small :math:`|\hat\tau_j|\sigma_j` first. For :math:`d=2`, the weight of the order
        :math:`(1,2)` is :math:`z_2^2/(z_1^2+z_2^2)`, :math:`z_j=\hat\tau_j\sigma_j`, and for
        general :math:`d` the first variable :math:`j` is picked with probability
        proportional to :math:`\prod_{k\neq j}z_k^2`, and the remaining ones recursively.
        Near :math:`\hat\tau_j=0`, where the terms have removable singularities, the orthant
        approximation of each order is interpolated, as in the bivariate case. The
        approximation is continuous across the hyperplanes :math:`\hat\tau_j=0`, but where
        two or more components of :math:`\hat\tau` vanish, the limit depends on the
        direction of approach, as it does for :math:`d=2` at :math:`\hat\tau=0`, by an amount
        of order :math:`n^{-1}`.

        The approximation is exact for the normal distribution, factorizes for independent
        components, and has relative error :math:`O(n^{-1})`, also in the tails. It costs
        :math:`d!` orders of :math:`2^d` terms each, about a second per point for
        :math:`d=3`. If a nested minimizer of an order lies outside the domain of the
        cumulant generating function, that order is left out of the blend; if all orders
        are, the result is NaN.

        Parameters
        ----------
        x : array_like
            The point at which to evaluate the cumulative distribution function.
        t : array_like
            The solution of the saddle point equation at ``x``.

        References
        ----------
        [1] Kolassa, J., & Li, J. (2010). Multivariate saddlepoint approximations in tail
            probability and conditional inference. Bernoulli, 16(4), 1191-1207.

        [2] Kolassa (2003) - Multivariate saddlepoint tail probability approximations.
        """
        return _kl_cdf_general(
            self.cgf,
            x,
            t,
            lambda i, xi, ti: self._kl_marginal_cdf(i, xi, ti, **solver_kwargs),
            weight=self._kl_weight,
            rho=self._rho,
        )

    def _lattice(self, delta):
        """The lattice version of the approximation with spans ``delta``, cached."""
        if not hasattr(self, "_lattice_cache"):
            self._lattice_cache = {}
        key = tuple(float(d) for d in delta)
        if key not in self._lattice_cache:
            self._lattice_cache[key] = _LatticeMultivariateApprox(self.cgf, key)
        return self._lattice_cache[key]

    def _rho(self, tau, k):
        r"""
        :math:`\tau` for continuous variables, and :math:`2\sinh(\tau\delta_k/2)/\delta_k` for
        a lattice with span :math:`\delta_k`, Kolassa and Li (2010), Section 3.
        """
        if self.delta is None or self.delta[k] == 0:
            return tau
        return 2 * np.sinh(tau * self.delta[k] / 2) / self.delta[k]

    def _kl_marginal_cdf(self, i, x, t, **solver_kwargs):
        """
        Marginal cdf of variable ``i`` used in the inclusion-exclusion of :meth:`_kl_cdf`. For
        a lattice, ``x`` is the continuity corrected point.
        """
        if self.delta is None or self.delta[i] == 0:
            return self[i].cdf(x=x, t=t, **solver_kwargs)
        d = self.delta[i]
        return self[i].cdf(x=x - d / 2, delta=d, **solver_kwargs)

    def _kl_weight(self, t):
        r"""
        Weight of the integrand of :meth:`_kl_cdf` at the unreflected point ``t``, relative to
        :math:`1/\prod_j\tau_j`: 1 in the unconditional case, the weight :math:`r` of
        :class:`_ConditionalProfile` in the conditional case.
        """
        return 1.0

    def _kolassa_cdf(self, x, t, delta=None, order=1, **solver_kwargs):
        r"""
        Saddle point approximation of the cumulative distribution function in any
        dimension, following Kolassa (2003).

        For a subvector :math:`\mathbf{X}_A`, :math:`A\subseteq\{1,\ldots,d\}`, and signs
        :math:`\sigma\in\{-1,1\}^A`, let

        .. math::
            P_A^\sigma = P\left(\sigma_j X_j \geq \sigma_j x_j,\ j\in A\right),

        so that :math:`F(\mathbf{x}) = P_{\{1,\ldots,d\}}^{(-1,\ldots,-1)}`. The random
        vector :math:`(\sigma_jX_j)_{j\in A}` has cumulant generating function
        :math:`K_A(\sigma\odot\tau)`, with :math:`K_A` the cumulant generating
        function of the marginal :math:`\mathbf{X}_A`, and saddlepoint
        :math:`\sigma\odot\hat\tau_A`, where :math:`\hat\tau_A` is the saddlepoint of
        :math:`\mathbf{X}_A` at :math:`\mathbf{x}_A`. If all components of
        :math:`\sigma\odot\hat\tau_A` are non-negative, :math:`P_A^\sigma` is
        approximated by eq. (5) of [1], see :func:`spapprox.mvn._kolassa_orthant`.
        Otherwise, pick the first :math:`j` with :math:`\sigma_j\hat\tau_{A,j}<0`, and
        use (see the text after eq. (13) of [1])

        .. math::
            P_A^\sigma = P_{A\setminus\{j\}}^{\sigma_{-j}} - P_A^{\sigma'},

        where :math:`\sigma'` equals :math:`\sigma` with :math:`\sigma_j` flipped, and
        :math:`P_\emptyset = 1`. The second term has one negative saddlepoint component
        fewer, and the first one is a lower dimensional problem with its own
        saddlepoint, so that the recursion terminates. It visits at most :math:`3^d`
        subproblems, and solves at most :math:`2^d-2` additional saddlepoint
        equations.

        Unlike the plan of using the Lugannani-Rice formula for the one-dimensional
        problems, eq. (5) is used in every dimension, including one. If
        :math:`\hat\tau_{A,j}=0`, the marginal saddlepoint of
        :math:`\mathbf{X}_{A\setminus\{j\}}` equals :math:`\hat\tau_{A,-j}`, and the
        two orthant approximations on either side of :math:`x_j` add up exactly to the
        approximation of :math:`P_{A\setminus\{j\}}^{\sigma_{-j}}`. Hence, the
        approximation is continuous across the hyperplanes :math:`\hat\tau_j=0`, which
        would not hold with Lugannani-Rice in the one-dimensional problems. Moreover,
        the approximation is exact for the normal distribution, does not depend on the
        order of the variables, and has no singularities, so that no interpolation is
        needed near :math:`\hat\tau_j=0`. Its error is :math:`O(n^{-1})`, but not
        uniformly relative, so that the relative accuracy far in the tails is poor.

        The normal orthant probabilities and their derivatives are evaluated with
        relative accuracy, see :func:`spapprox.mvn._mvn_logtail`. This is important,
        as eq. (5) multiplies them by the potentially huge factor
        :math:`\exp(\hat\tau^T K''(\hat\tau)\hat\tau/2)`.

        For lattice components, the orthant approximations use eq. (13) of [1] instead,
        evaluated at the continuity corrected point. The recursion is unchanged: in
        corrected coordinates, :math:`P(X_j\geq k)` and :math:`P(X_j\leq k-\delta_j)` have
        the same corrected point :math:`k-\delta_j/2`. The lattice terms vanish at
        :math:`\hat\tau_j=0`, so that the approximation is still continuous there.

        Parameters
        ----------
        x : array_like
            A single point at which to evaluate the cumulative distribution function,
            continuity corrected for lattice components.
        t : array_like
            Solution of the saddle point equation at ``x``.
        delta : array_like, optional
            Lattice spans, 0 for continuous components, see :meth:`cdf`.

        References
        ----------
        [1] Kolassa (2003) - Multivariate saddlepoint tail probability approximations
        """
        d = self.dim
        x, t = np.asarray(x, dtype=float), np.asarray(t, dtype=float)
        if not (np.isfinite(x).all() and np.isfinite(t).all()):
            return np.nan
        saddles = {tuple(range(d)): t}
        cache = {}

        def saddle(A):
            if A not in saddles:
                if len(A) == 1:
                    j = A[0]
                    tj = self._memoized(
                        ("saddle", A, x[j]), lambda: self.cgf[j].dK_inv(x[j], **solver_kwargs)
                    )
                    saddles[A] = np.atleast_1d(tj)
                else:
                    saddles[A] = self._memoized(
                        ("saddle", A, tuple(x[list(A)])),
                        lambda: np.asarray(self[list(A)].cgf.dK_inv(x[list(A)], **solver_kwargs)),
                    )
            return saddles[A]

        def orthant(A, sg):
            idx = list(A)
            tau = saddle(A)
            te = np.zeros(d)
            te[idx] = tau
            k2 = self.cgf.d2K(te)[np.ix_(idx, idx)] * np.outer(sg, sg)
            k3 = self.cgf.d3K(te)[np.ix_(idx, idx, idx)] * np.einsum("i,j,k->ijk", sg, sg, sg)
            dA = None if delta is None else delta[idx]
            if order == 2:
                tensors = [k2, k3] + self._orthant_tensors_45(te, idx, sg)
                K, tx = self.cgf.K(te), tau @ x[idx]
                return _orthant_expansion(K, tensors, sg * tau, tx, 2, delta=dA)
            return _kolassa_orthant(self.cgf.K(te), k2, k3, sg * tau, tau @ x[idx], delta=dA)

        def tail(A, sg):
            if not A:
                return 1.0
            key = (A, tuple(sg))
            if key not in cache:
                tau = saddle(A)
                if np.isnan(tau).any():
                    cache[key] = np.nan
                    return np.nan
                neg = np.flatnonzero(sg * tau < 0)
                if len(neg) == 0:
                    cache[key] = orthant(A, sg)
                else:
                    j = neg[0]
                    flipped = sg.copy()
                    flipped[j] *= -1
                    cache[key] = tail(A[:j] + A[j + 1 :], np.delete(sg, j)) - tail(A, flipped)
            return cache[key]

        return tail(tuple(range(d)), -np.ones(d))

    def _orthant_tensors_45(self, te, idx, sg):
        r"""
        The fourth and fifth derivative tensors of :math:`K` at ``te``, restricted to the
        components ``idx`` and with their signs ``sg``, for
        :func:`spapprox.mvn._orthant_expansion` of order 2. The fifth comes from five-point
        central differences of :meth:`~spapprox.MultivariateCumulantGeneratingFunction.d4K`
        along each component, with steps :math:`h` and :math:`h/2`,
        :math:`h=10^{-2}/\max_j\sqrt{K''_{jj}}`, combined by Richardson extrapolation. Against
        saddlepoint-expansions (Taylor-mode automatic differentiation) the orthant
        probability then agrees to about :math:`10^{-9}` relative, also close to a domain
        bound.
        """
        k = len(idx)

        def d4(s):
            return np.asarray(self.cgf.d4K(s), dtype=float)

        D4 = d4(te)
        h = 1e-2 / np.sqrt(np.diag(np.asarray(self.cgf.d2K(te), dtype=float))[idx]).max()
        D5 = np.empty(D4.shape + (k,))
        for c, j in enumerate(idx):
            e = np.zeros(self.dim)
            e[j] = 1.0

            def diff(h):  # five-point central difference, error O(h^4)
                return (
                    -d4(te + 2 * h * e) + 8 * d4(te + h * e) - 8 * d4(te - h * e)
                    + d4(te - 2 * h * e)
                ) / (12 * h)

            # Richardson: cancel the h^4 term
            D5[..., c] = (16 * diff(h / 2) - diff(h)) / 15
        ix4 = np.ix_(idx, idx, idx, idx)
        s4 = np.einsum("i,j,k,l->ijkl", sg, sg, sg, sg)
        s5 = np.einsum("ijkl,m->ijklm", s4, sg)
        return [D4[ix4] * s4, D5[ix4 + (slice(None),)] * s5]

    def fit_cdf(
        self,
        t_ranges=None,
        atol=1e-4,
        rtol=1e-4,
        num=None,
        backend=None,
        method="pchip",
        delta=None,
        **solver_kwargs,
    ):
        r"""
        Tabulate the cumulative distribution function on a tensor grid, and interpolate it
        from now onwards, see :meth:`cdf`.

        The grid has ``num`` equidistant points per component, spanning the image of
        ``t_ranges[j]`` under the derivative of the marginal cumulant generating function of
        component :math:`j`. If ``t_ranges`` is not provided, it is inferred from the
        marginals, see :meth:`infer_t_ranges`. By default, ``num`` is such that the grid has
        about 2500 points.

        The saddle point equations are solved along the grid, starting from the solutions
        at neighbouring grid points. Saddlepoints of marginals, which depend on a few
        coordinates only, are computed once per grid line. Where the approximation is not
        defined, e.g., outside a non-rectangular support, where the evaluation fails, or
        where it falls outside :math:`[0,1]`, the table is filled with the largest value at
        the neighbouring grid points below, or zero, so that it stays monotone. The table is
        interpolated by ``method``, and the cdf is evaluated directly outside the grid.

        Parameters
        ----------
        t_ranges : array_like, optional
            Ranges of :math:`t` per component, of shape ``(dim, 2)``.
        atol, rtol : float, optional
            Tolerances for inferring ``t_ranges``.
        num : int, optional
            Number of grid points per component.
        backend : str, optional
            The cdf backend to tabulate, the default backend of :meth:`cdf` if not provided.
        method : str, optional
            Interpolation method of :class:`scipy.interpolate.RegularGridInterpolator`. The
            default 'pchip', monotone cubic interpolation along each axis, is about ten times
            more accurate than 'linear' for the default grid, but slower to evaluate, about
            0.5 ms per point. 'cubic' is more accurate still, but can overshoot.
        delta : float or array_like, optional
            Lattice spans, see :meth:`cdf`. The table holds what ``cdf(x, delta=delta)``
            returns, i.e., the continuity corrected approximation, with the saddle point
            equations solved at the shifted grid points. As a function of :math:`\mathbf{x}`,
            this is smooth, and its values at the lattice points are the approximations of the
            cdf, so it is tabulated on the same grid as in the continuous case and
            interpolated. Hence, the interpolation error is that of the continuous case, and
            the grid needs no knowledge of the origin of the lattice, which ``delta`` does not
            determine. Between lattice points, the interpolated smooth function is returned,
            as by :meth:`cdf`, not the step function: floor ``x`` to the lattice for the latter.
            The table is only used by :meth:`cdf` for the same ``backend`` and ``delta``.
        """
        backend = self._check_cdf_backend(backend)
        delta = self._lattice_spans(delta, backend)
        offset, obj, kwargs = self._cdf_evaluator(backend, delta)
        d = self.dim
        num = max(int(round(2500 ** (1 / d))), 2) if num is None else int(num)
        axes = self._x_axes(t_ranges, num, atol=atol, rtol=rtol)
        # The saddle point equations are solved at the continuity corrected grid
        saxes = [ax + o for ax, o in zip(axes, np.broadcast_to(offset, (d,)))]
        shape = (num,) * d
        T = self._grid_saddles(saxes, **solver_kwargs)
        marginal = [self._axis_saddles(j, ax, **solver_kwargs) for j, ax in enumerate(saxes)]
        targets = obj._fit_memo_targets(backend)
        F = np.full(shape, np.nan)
        try:
            for target, perm in targets:
                target._fit_memo = {
                    ("saddle", (k,), x): tm
                    for k, j in enumerate(perm)
                    for x, tm in zip(saxes[j], marginal[j])
                    if np.isfinite(tm)
                }
            for idx in np.ndindex(shape):
                if np.isfinite(T[idx]).all():
                    x = np.array([ax[i] for ax, i in zip(saxes, idx)])
                    try:
                        F[idx] = obj._spapprox_cdf(
                            x, T[idx], backend=backend, **kwargs, **solver_kwargs
                        )
                    except Exception:
                        pass  # left NaN and filled below
        finally:
            for target, _ in targets:
                target._fit_memo = None
        F[(F < -1e-3) | (F > 1 + 1e-3)] = np.nan
        for idx in np.ndindex(shape):
            if np.isnan(F[idx]):
                below = [F[idx[:k] + (idx[k] - 1,) + idx[k + 1 :]] for k in range(d) if idx[k] > 0]
                F[idx] = max(below, default=0.0)
        F = np.clip(F, 0, 1)
        self._cdf_axes_cache, self._cdf_grid_cache = axes, F
        self._cdf_interp_cache = RegularGridInterpolator(axes, F, method=method)
        self._cdf_backend_cache = backend
        self._cdf_delta_cache = delta

    def _grid_saddles(self, axes, **solver_kwargs):
        """
        Solutions of the saddle point equation on the tensor grid ``axes``, of shape
        ``(num, ..., num, dim)``, NaN where no solution is found. Each point starts from the
        solutions at its neighbours below, and from zero.
        """
        d, shape = self.dim, tuple(len(ax) for ax in axes)
        kwargs = {"method": "hybr", **solver_kwargs}
        T = np.full(shape + (d,), np.nan)
        for idx in np.ndindex(shape):
            x = np.array([ax[i] for ax, i in zip(axes, idx)])
            starts = [T[idx[:k] + (idx[k] - 1,) + idx[k + 1 :]] for k in range(d) if idx[k] > 0]
            starts = [t0 for t0 in starts if np.isfinite(t0).all()] + [None]
            for t0 in starts:
                try:
                    with np.errstate(all="ignore"):
                        t = np.asarray(self.cgf.dK_inv(x, t0=t0, **kwargs), dtype=float)
                        ok = np.all(np.abs(self.cgf.dK(t) - x) <= 1e-6 * (1 + np.abs(x)))
                except Exception:
                    continue
                # Outside the support, the solver may return a point that is no solution
                if np.isfinite(t).all() and ok:
                    T[idx] = t
                    break
        return T

    def _axis_saddles(self, j, ax, **solver_kwargs):
        """
        Saddlepoints of the marginal of component ``j`` at the points ``ax``, solved outward
        from the mean, each starting from the previous solution. NaN where it fails.
        """
        cgf = self.cgf[j]
        tm = np.full(len(ax), np.nan)
        k0 = int(np.argmin(np.abs(ax - cgf.dK0)))
        for order in (range(k0, len(ax)), range(k0, -1, -1)):
            t0 = 0.0
            for k in order:
                try:
                    tm[k] = cgf.dK_inv(ax[k], t0=t0, **solver_kwargs)
                    t0 = tm[k]
                except Exception:
                    pass
        return tm

    def _fit_memo_targets(self, backend):
        """
        Objects whose computations are memoized while fitting the cdf, with, per object,
        the original component of each of its components.
        """
        return [(self, list(range(self.dim)))]


class BivariateSaddlePointApprox(MultivariateSaddlePointApprox):
    r"""
    Given the cumulant generating function of a bivariate random variable, this class
    provides the saddle point approximation of the probability density function and of
    the cumulative distribution function. It extends
    :class:`MultivariateSaddlePointApprox` with bivariate cdf backends.

    The bivariate saddle point approximation is given by

    .. math::
        f(\mathbf{x}) \approx \frac{1}{2\pi\sqrt{\det H}}
        \exp\left(K(\mathbf{\tilde t}) - \mathbf{x}\cdot\mathbf{\tilde t}\right)

    where :math:`\mathbf{x} = \left[x,y\right]`,
    :math:`H` is the Hessian matrix of the cumulant generating function,
    and :math:`\mathbf{\tilde t}= \left[\tilde s,\tilde t\right]` solves
    the saddle point equation :math:`K'(\mathbf{\tilde t})=\mathbf{x}`.

    The cumulative distribution function, see :meth:`cdf`, is approximated by the method
    of [6] by default (``backend="KL"``), by the method of [3] as outlined in [4] Section
    5.2 (``backend="Wang"``), or by the method of [8] (``backend="Kolassa"``).

    Parameters
    ----------
    cgf : MultivariateCumulantGeneratingFunction
        The cumulant generating function of the random vector, of dimension 2.
    pdf_normalization : float, optional
        The normalization constant of the probability density function. If not
        provided, it will be computed using numerical integration.

    Examples
    --------
    >>> import numpy as np
    >>> import spapprox as spa
    >>> approx = spa.BivariateSaddlePointApprox(spa.bivariate_gamma(a=[1, 1, 1]))
    >>> x = np.array([2.0, 2.0])
    >>> round(approx.cdf(x=x, backend="Wang"), 3)
    0.423

    See ``examples/example_Wang1990.py`` and ``examples/example_Kolassa2003.py``.

    References
    ----------
    [1] Broda, Paolella (2011) - Saddlepoint approximations - a review

    [2] Butler, R. W. (2007). Saddlepoint approximations with applications.

    [3] Wang (1990) - Saddlepoint approximations for bivariate distributions

    [4] Paolella (2007) - Intermediate Probability

    [5] Kolassa (2006) - Serie approximations in statistics

    [6] Kolassa, Li (2010) - Multivariate saddlepoint approximations in tail probability
    and conditional inference

    [7] Li (2009) - Saddlepoint approximation, PhD thesis, Rutgers University

    [8] Kolassa (2003) - Multivariate saddlepoint tail probability approximations

    """

    _cdf_backends = {"KL": "_kl_cdf", "Wang": "_wang_cdf", "Kolassa": "_kolassa_cdf"}
    _cdf_default_backend = "KL"

    def cdf(
        self,
        x=None,
        t=None,
        fillna=np.nan,
        backend=None,
        delta=None,
        tail="lower",
        order=1,
        **solver_kwargs,
    ):
        r"""
        Saddle point approximation of the cumulative distribution function in
        the bivariate case, or of the upper orthant probability.

        Parameters
        ----------
        x : array_like, optional (either x or t must be provided)
            The values at which to evaluate the cumulative distribution function.
        t : array_like, optional (either x or t must be provided)
            Solution of the saddle point equation. If not provided, it will be
            computed using numerical root finding.
        fillna : float, optional
            The value to replace NaNs with.
        backend : str, optional
            Either 'KL' for the approximation of Kolassa and Li (2010), see
            :meth:`_kl_cdf`, which has relative error :math:`O(n^{-1})`, 'Wang' for
            the approximation of Wang (1990), see :meth:`_wang_cdf`, which converges
            more slowly when the components are dependent, or 'Kolassa' for the
            approximation of Kolassa (2003), see :meth:`_kolassa_cdf`, which has
            error :math:`O(n^{-1})`, but not uniformly relative.
        delta : float or array_like, optional
            Spans of the lattices on which the components lie, a scalar or one per
            component. ``None`` or 0 entries mark continuous components, so that lattice and
            continuous components may be mixed, see
            :meth:`MultivariateSaddlePointApprox.cdf` for when a component may be treated as
            continuous. ``x`` should lie on the lattice. If only ``t`` is given, it is used to
            compute ``x``. The continuity correction depends on the backend:

            - 'KL': Kolassa and Li (2010), Section 3. The approximation of :meth:`_kl_cdf` is
              evaluated at :math:`\mathbf{x}+\delta/2`, with :math:`\tau_j` replaced by
              :math:`2\sinh(\tau_j\delta_j/2)/\delta_j` in the factors of :math:`I^{\{1\}}`,
              :math:`I^{\{2\}}` and :math:`I^{\{1,2\}}`, and with the lattice corrected
              marginal cdfs, see :meth:`UnivariateSaddlePointApprox.cdf`. Continuous
              components keep :math:`\tau_j`, no offset, and the Lugannani-Rice marginal.
            - 'Wang': Wang (1990), Theorems 2 and 3, see :meth:`_wang_cdf`. The formula is
              evaluated at :math:`\mathbf{x}+\delta`, with :math:`t_j` replaced by
              :math:`(1-e^{-t_j\delta_j})/\delta_j` in the factors :math:`1/w-1/u`, as the
              first continuity correction (``correction=1``) of the univariate cdf.
            - 'Kolassa': Kolassa (2003) eq. (13), see
              :meth:`MultivariateSaddlePointApprox.cdf`.

            In all cases, the saddle point equation is solved at the shifted point.
        tail : str, optional
            ``"lower"`` (default) or ``"upper"`` for :math:`P(\mathbf{X}\geq\mathbf{x})`,
            see :meth:`MultivariateSaddlePointApprox.cdf`.
        order : int, optional
            1 (default), or 2 with ``backend="Kolassa"``, the second-order expansion of Broda
            and Kan, see :meth:`MultivariateSaddlePointApprox.cdf`.

        Notes
        -----
        After :meth:`fit_cdf`, points within the fitted grid are interpolated from the
        table, if ``backend`` and ``delta`` are those of the table.

        References
        ----------
        [1] Kolassa, Li (2010) - Multivariate saddlepoint approximations in tail probability
        and conditional inference

        [2] Wang (1990) - Saddlepoint approximations for bivariate distributions

        [3] Kolassa (2003) - Multivariate saddlepoint tail probability approximations
        """
        return super().cdf(
            x=x,
            t=t,
            fillna=fillna,
            backend=backend,
            delta=delta,
            tail=tail,
            order=order,
            **solver_kwargs,
        )

    _lattice_backends = ("KL", "Wang", "Kolassa")

    def _cdf_evaluator(self, backend, delta):
        if delta is None or backend == "Kolassa":
            return super()._cdf_evaluator(backend, delta)
        return (delta / 2 if backend == "KL" else delta), self._lattice(delta), {}

    def _lattice(self, delta):
        """The lattice version of the approximation with spans ``delta``, cached."""
        if not hasattr(self, "_lattice_cache"):
            self._lattice_cache = {}
        key = tuple(float(d) for d in delta)
        if key not in self._lattice_cache:
            self._lattice_cache[key] = _LatticeBivariateApprox(self.cgf, key)
        return self._lattice_cache[key]

    def _wang_rho(self, t, k):
        r"""
        :math:`t` for continuous variables, and :math:`(1-e^{-t\delta_k})/\delta_k` for a lattice
        with span :math:`\delta_k`, Wang (1990), Theorems 2 and 3.
        """
        if self.delta is None or self.delta[k] == 0:
            return t
        return -np.expm1(-t * self.delta[k]) / self.delta[k]

    def _wang_cdf(self, x, t, **solver_kwargs):
        r"""
        Saddle point approximation of the cumulative distribution function in
        the bivariate case.

        The approximation is given by

        .. math::
            F(\mathbf{x}) \approx \Phi_2(\mathbf{\tilde x}, \rho)
            + \Phi(\tilde w) n + \Phi(w) \tilde n + n \tilde n,

        where vectors are denoted in bold and have components as follows:

        .. math::
            \mathbf{x} = \left[x,y\right],\\
            \mathbf{t} = \left[s, t\right],\\
            \mathbf{\tilde x} = \left[\tilde x,\tilde y\right],\\
            \mathbf{\tilde t_0} = \left[0,\tilde t\right],\\
            \mathbf{s_0} = \left[s,0\right],\\
            \mathbf{t_0} = \left[0,t\right].

        And where,

        .. math::
            \tilde x = \text{sign}(\tilde t) \sqrt{2(\mathbf{\tilde t_0}\cdot \mathbf{x}
                                                         - K(\mathbf{\tilde t_0}))},\\
            \tilde w = \text{sign}(t) \sqrt{2\left(K(\mathbf{s_0}) - K(\mathbf{t}) +
                                                     \mathbf{t_0}\cdot\mathbf{x}\right)},\\
            w = \text{sign}(s) \sqrt{2}
                       \sqrt{\mathbf{t}\cdot\mathbf{x}
                        - \mathbf{\tilde t_0}\cdot\mathbf{x}
                        + K(\mathbf{\tilde t_0}) - K(\mathbf{t})},\\
            b = \frac{\tilde w - \tilde x}{w},\\
            \tilde y = \frac{w - b \tilde x}{\sqrt{1+b^2}},\\
            \rho = \frac{-b}{\sqrt{1+b^2}},\\
            n = \phi(w)\left(\frac{1}{w}-\frac{1}{u}\right),\\
            \tilde n = \phi(\tilde x)\left(\frac{1}{\tilde w}-\frac{1}{\tilde u}\right),\\
            u = s \sqrt{\frac{\text{det} K''(\mathbf{t})}{K''_{tt}(\mathbf{t})}},\\
            \tilde u = t \sqrt{K''_{tt}(\mathbf{t})}

        and :math:`\mathbf{t}=[s,t]` is found by solving the saddle point equation

        .. math::
           \nabla K(\mathbf{t}) = \mathbf{x},

        And, :math:`\mathbf{\tilde t_0}=[0,\tilde t]` is found by solving a second saddlepoint
        equation:

        .. math::
            \partial_{t} K(\mathbf{\tilde t_0}) = y.

        We follow the approach as outlined in [4] Section 5.2, with simplified notation.
        The :math:`w_0` in their formula for :math:`\tilde n_0` (their notation), which is
        not defined there, is :math:`\tilde w_0`, as in [3] eq. (25).

        The formula is not symmetric in the two variables: above, the inner integral is
        over :math:`y` (the second variable). As in [3] Section 5 and [4] Remark (a), the
        order of integration is chosen per point: we integrate first over the variable for
        which :math:`\tilde w` is smaller. That is, the formula above is used if
        :math:`\tilde w` above is not larger than its counterpart with the roles of the
        variables reversed (see below), and the reversed formula is used otherwise. With the
        wrong order, the approximation error can be an order of magnitude larger, e.g.,
        under strong dependence.

        There are several cases that lead to singularities.
        First, following [4], if :math:`t=0` and :math:`s\neq0`, then :math:`\tilde n` should be replaced
        by its limiting value

        .. math::
            \tilde n = \frac{\phi(\tilde x)}{6}\frac{K_{ttt}(\mathbf{s_0})}{K_{tt}(\mathbf{s_0})^{3/2}}.

        Second, following [4], if :math:`s=0` and :math:`t\neq0`, then we reverse the role of :math:`X`
        and :math:`Y`, to reduce it to the first case. The reversed formula, which is also
        used by the order rule above, is obtained by swapping the roles of
        :math:`s` and :math:`t`, :math:`\tilde s` and :math:`\tilde t`, :math:`x` and :math:`y`,
        :math:`\tilde x` and :math:`\tilde y`, and :math:`\mathbf{s_0}` and :math:`\mathbf{t_0}`.
        This leads to

        .. math::
            \tilde y = \text{sign}(\tilde s) \sqrt{2(\mathbf{\tilde s_0}\cdot \mathbf{x}
                                                         - K(\mathbf{\tilde s_0}))},\\
            \tilde w = \text{sign}(s) \sqrt{2\left(K(\mathbf{t_0}) - K(\mathbf{t}) +
                                                     \mathbf{s_0}\cdot\mathbf{x}\right)},\\
            w = \text{sign}(t) \sqrt{2}
                       \sqrt{\mathbf{t}\cdot\mathbf{x}
                        - \mathbf{\tilde s_0}\cdot\mathbf{x}
                        + K(\mathbf{\tilde s_0}) - K(\mathbf{t})},\\
            \tilde x = \frac{w - b \tilde y}{\sqrt{1+b^2}},\\
            u = t \sqrt{\frac{\text{det} K''(\mathbf{t})}{K''_{ss}(\mathbf{t})}},\\
            \tilde u = s \sqrt{K''_{ss}(\mathbf{t})},

        And, where :math:`b`, :math:`\rho`, :math:`n`, and :math:`\tilde n` are as above
        Additionally, we introduce :math:`\mathbf{\tilde s_0}=[\tilde s,0]` as the solution of the alternative
        second saddepoint equation:

        .. math::
            \partial_{s} K(\mathbf{\tilde s_0}) = x.

        The limits above are only used when a component of :math:`\mathbf{t}` is exactly
        zero. Close to zero, the formulas suffer from catastrophic cancellation in the
        terms :math:`1/w - 1/u` and :math:`1/\tilde w - 1/\tilde u`; the roundoff error
        grows roughly like :math:`|t_j|^{-3}`. Therefore, the following is done, which goes
        beyond [3] and [4]. Let

        .. math::
            h_j = \frac{\delta}{\sqrt{K''_{jj}(\mathbf{0})}}, \quad j=1,2,

        where :math:`\delta` is ``_cdf_singular_width`` (0.01 by default), i.e., the
        width is fixed in standardized units. For every component with
        :math:`|t_j| < h_j`, the approximation is replaced by quadratic Lagrange
        interpolation in that component through the nodes :math:`t_j \in \{-h_j, 0, h_j\}`.
        If both components are near zero, a tensor product of these interpolations is
        used, so that 9 nodes are evaluated. At the nodes, the formula is evaluated
        directly, using the exact limits above for nodes on an axis. If only one component
        is near zero, all nodes integrate first over that variable, so that the
        interpolated function is smooth and has a closed-form limit on the axis. The interpolation
        error is :math:`O(h^3)`.

        At the double singularity :math:`\mathbf{t}=\mathbf{0}` no closed-form limit is
        available. Instead, let :math:`A(h)` denote the average of the approximation at
        the four points :math:`(\pm h_1, 0)` and :math:`(0, \pm h_2)`, which are evaluated
        using the exact one-component limits. By symmetry, the odd-order terms cancel, so
        that :math:`A(h) = F(\mathbf{0}) + c h^2 + O(h^4)`. The value at the origin is then
        obtained by Richardson extrapolation:

        .. math::
            F(\mathbf{0}) \approx \frac{4 A(h) - A(2h)}{3},

        which has error :math:`O(h^4)`.

        For components on a lattice with span :math:`\delta_j`, see :meth:`cdf`, [3]
        Theorems 2 and 3 replace :math:`s` in :math:`u`, resp. :math:`t` in
        :math:`\tilde u`, by :math:`(1-e^{-s\delta_j})/\delta_j`, without an offset. The
        kernel :math:`1/(1-e^{-t})` of [3] eq. (28) is that of an upper tail, as in the first
        continuity correction of Daniels (1987), so the formula at :math:`\mathbf{x}+\delta`
        approximates :math:`F(\mathbf{x})` for :math:`\mathbf{x}` on the lattice. The exact
        limit of :math:`\tilde n` at :math:`\tilde t=0` gets the extra term
        :math:`-\phi(\tilde x)\delta_j/(2\sqrt{K_{tt}(\mathbf{s_0})})`, as
        :math:`1/\rho(t) = 1/t + \delta/2 + O(t)`. The review of Alhejaili and AlGhamedi
        (2025), eq. (22)-(23), has :math:`1-e^{t}`, which, evaluated at :math:`\mathbf{x}`
        itself, is the reflected (lower tail) version. It is less accurate, e.g., for two
        independent Poissons with means 3 and 4 up to 32% off against 0.24% for the version
        above, and it fails at the lower boundary of the support. With independent
        components, the approximation is the product of the univariate first continuity
        corrections. Under dependence, it is less accurate than :meth:`_kl_cdf`.

        Parameters
        ----------
        x : array_like
            A single point at which to evaluate the cumulative distribution function.
        t : array_like
            Solution of the saddle point equation at ``x``.
        """
        h = self._cdf_singular_width / np.sqrt(np.diag(self.cgf.d2K0))
        near = np.abs(t) < h
        if not near.any():
            return self._bivariate_formula(x, t, **solver_kwargs)
        # Close to a single axis, integrate first over the variable whose saddlepoint
        # component is near zero, so that every interpolation node uses the same formula
        # and the node on the axis has a closed-form limit.
        inner = None if near.all() else int(np.flatnonzero(near)[0])
        nodes, weights = [], []
        for tj, hj, nj in zip(t, h, near):
            if nj:
                nodes.append(np.array([-hj, 0.0, hj]))
                # Quadratic Lagrange basis polynomials for the nodes -h, 0, h
                weights.append(
                    np.array([tj * (tj - hj) / 2, hj**2 - tj**2, tj * (tj + hj) / 2]) / hj**2
                )
            else:
                nodes.append(np.array([tj]))
                weights.append(np.ones(1))
        vals = np.array(
            [
                [
                    self._bivariate_formula_at(np.array([a, b]), h, inner, **solver_kwargs)
                    for b in nodes[1]
                ]
                for a in nodes[0]
            ]
        )
        return weights[0] @ vals @ weights[1]

    def _bivariate_formula_at(self, t, h, inner=None, **solver_kwargs):
        if np.all(t == 0):
            # No closed form for the double singularity: extrapolate the averages over
            # the neighbouring points on the axes, A(h) = F(0) + c h^2 + O(h^4).
            def axis_mean(hh):
                pts = [[hh[0], 0], [-hh[0], 0], [0, hh[1]], [0, -hh[1]]]
                return np.mean([self._bivariate_formula_at(np.array(p), h) for p in pts])

            return (4 * axis_mean(h) - axis_mean(2 * h)) / 3
        return self._bivariate_formula(self.cgf.dK(t), t, inner=inner, **solver_kwargs)

    def _inner_w0(self, x, t, inner):
        """
        The quantity :math:`\\tilde w_0` of :meth:`_spapprox_cdf` when integrating first
        over the variable with index ``inner``.
        """
        t_outer = t.copy()
        t_outer[inner] = 0
        return _signed_root(
            np.sign(t[inner]), 2 * (self.cgf.K(t_outer) - self.cgf.K(t) + t[inner] * x[inner])
        )

    def _bivariate_formula(self, x, t, inner=None, **solver_kwargs):
        """
        Direct evaluation of the formula documented in :meth:`_spapprox_cdf` for a
        single point, using the exact limit when the inner component of ``t`` is 0.

        ``inner`` is the index of the variable that is integrated over first. If it is
        not given, it is chosen by the rule of [3]: the order with the smaller
        :math:`\\tilde w_0` is used.
        """
        if t[0] == 0:
            # The formula is singular when the outer component is zero
            inner = 0
        elif t[1] == 0:
            inner = 1
        elif inner is None:
            inner = 1 if self._inner_w0(x, t, 1) <= self._inner_w0(x, t, 0) else 0
        outer = 1 - inner
        t_outer = t.copy()
        t_outer[inner] = 0
        # Note, slicing a component of a cgf sets the other variables to zero
        ti = self._memoized(
            ("saddle", (inner,), x[inner]),
            lambda: self.cgf[inner].dK_inv(x[inner], **solver_kwargs),
        )
        ti0 = np.zeros(2)
        ti0[inner] = ti
        # Calculate components
        x1 = _signed_root(np.sign(ti), 2 * (ti * x[inner] - self.cgf.K(ti0)))
        tw = self._inner_w0(x, t, inner)
        w = _signed_root(
            np.sign(t[outer]), 2 * (np.dot(t - ti0, x) + self.cgf.K(ti0) - self.cgf.K(t))
        )
        b = (tw - x1) / w
        y1 = (w - b * x1) / np.sqrt(1 + np.square(b))
        tx = np.array([x1, y1])
        rho = -b / np.sqrt(1 + np.square(b))
        d2K = self.cgf.d2K(t)
        u = self._wang_rho(t[outer], outer) * np.sqrt(np.linalg.det(d2K) / d2K[inner, inner])
        tu = self._wang_rho(t[inner], inner) * np.sqrt(d2K[inner, inner])
        n = sps.norm.pdf(w) * (1 / w - 1 / u)
        assert np.isfinite(n), "Something is wrong"
        if t[inner] != 0:
            tn = sps.norm.pdf(x1) * (1 / tw - 1 / tu)
        else:
            d3K = self.cgf.d3K(t_outer)[..., inner, inner, inner]
            d2K_outer = self.cgf.d2K(t_outer)[..., inner, inner]
            tn = sps.norm.pdf(x1) / 6 * (d3K / d2K_outer ** (3 / 2))
            if self.delta is not None:
                # 1 / rho(t) = 1 / t + delta / 2 + O(t), see _cdf_limit_term
                tn -= sps.norm.pdf(x1) * self.delta[inner] / 2 / np.sqrt(d2K_outer)
        # Put everything together
        retval = _bvn_cdf(tx, rho)
        retval += sps.norm.cdf(tw) * n + sps.norm.cdf(w) * tn + n * tn
        return retval

    def _kl_cdf(self, x, t, **solver_kwargs):
        r"""
        Saddle point approximation of the cumulative distribution function in the
        bivariate case, following Kolassa and Li [6] and Li [7] Chapter 3.

        The approximation is for an upper orthant probability, and has relative error
        :math:`O(n^{-1})` uniformly, also when the components are dependent. We
        evaluate it for the orthant in which both saddlepoint components are positive,
        so that the orthant probability is small, and obtain the cdf by
        inclusion-exclusion. Let :math:`\sigma_j=\text{sign}(t_j)` (1 if :math:`t_j=0`),
        and let :math:`J = P(\sigma_1 X_1 \geq \sigma_1 x_1, \sigma_2 X_2 \geq \sigma_2 x_2)`
        which is approximated by applying the upper tail approximation to the random
        vector with cumulant generating function :math:`K^*(\tau)=K(\sigma\odot\tau)`.
        Then

        .. math::
            F(\mathbf{x}) =
            \begin{cases}
                J & \text{if } \sigma=(-1,-1),\\
                F_1(x_1) - J & \text{if } \sigma=(-1,1),\\
                F_2(x_2) - J & \text{if } \sigma=(1,-1),\\
                F_1(x_1) + F_2(x_2) - 1 + J & \text{if } \sigma=(1,1),
            \end{cases}

        where the marginal cdfs :math:`F_j` are approximated by the Lugannani-Rice
        formula. Without the reflection, the approximation breaks down when the orthant
        probability is close to one.

        In the remainder, :math:`K` denotes the reflected :math:`K^*`, and the reflected
        point and saddlepoint are denoted by :math:`\mathbf{x}` and :math:`\hat\tau`.
        Following [6], define

        .. math::
            \hat w_2 = \text{sign}(\tilde\tau_2)\sqrt{2(\tilde\tau_2 x_2 - K(0, \tilde\tau_2))},\\
            \hat w_1 = \text{sign}(\hat\tau_1)\sqrt{2(\hat\tau\cdot\mathbf{x} - K(\hat\tau)
                - \tilde\tau_2 x_2 + K(0, \tilde\tau_2))},\\
            \check w_2 = \hat w_2 - \text{sign}(\hat\tau_2)\sqrt{2(\hat\tau\cdot\mathbf{x}
                - K(\hat\tau) - \hat\tau_1 x_1 + K(\hat\tau_1, 0))},

        where :math:`\tilde\tau_2` solves the marginal saddlepoint equation
        :math:`\partial_2 K(0, \tilde\tau_2) = x_2`. In the parametrization of [6], the
        pole :math:`\tau_2=0` is at :math:`w_2=\tilde w_2(w_1)`, with
        :math:`\check w_2=\tilde w_2(\hat w_1)`. Let :math:`c = \tilde w_2'(\hat w_1)`
        and :math:`d = \tilde w_2''(\hat w_1)`, which are computed analytically from the
        derivatives of :math:`K` up to third order at :math:`\hat\tau` (see
        :meth:`_kl_tail`). Furthermore, let

        .. math::
            \hat{\mathbf{u}} = (\hat w_1, \hat w_2 - \check w_2), \quad
            A = \begin{bmatrix} 1 + c^2 & c \\ c & 1\end{bmatrix}, \quad
            \mathbf{b} = A\hat{\mathbf{u}},\quad
            C = \exp\left(-\tfrac{1}{2}(\hat w_1^2 + \hat w_2^2)
                + \tfrac{1}{2}\hat{\mathbf{u}}^T A \hat{\mathbf{u}}\right),

        and let :math:`T(\mathbf{b})=P(\mathbf{Z}\geq \mathbf{b})` with
        :math:`\mathbf{Z}\sim N(0, A)`. Then :math:`J\approx I^\emptyset + I^{\{1\}}
        + I^{\{2\}} + I^{\{1,2\}}`, with

        .. math::
            I^\emptyset = C\left(T - \frac{d}{6}\left[3c(\partial_1+\hat u_1)^3
                + 3(\partial_1+\hat u_1)^2(\partial_2+\hat u_2)\right]T\right),\\
            I^{\{1\}} = -C\left(\frac{1}{\hat\tau_1 \sqrt{K_{11}-K_{12}^2/K_{22}}}
                - \frac{1}{\hat w_1}\right)\partial_1 T,\\
            I^{\{2\}} = f_2\bar\Phi(\hat w_1)\phi(\hat w_2),\quad
                f_2 = \frac{1}{\tilde\tau_2\sqrt{K_{22}(0, \tilde\tau_2)}}
                - \frac{1}{\hat w_2},\\
            I^{\{1,2\}} = \left(\frac{1}{\hat\tau_1\sqrt{K_{11}-K_{12}^2/K_{22}}}
                \left[\frac{1}{\hat\tau_2\sqrt{K_{22}}} - \frac{1}{\hat w_2-\check w_2}
                \right] - \frac{f_2}{\hat w_1}\right)\phi(\hat w_1)\phi(\hat w_2),

        where the second derivatives in :math:`I^{\{1\}}` and :math:`I^{\{1,2\}}` are
        evaluated at :math:`\hat\tau`, and the derivatives of :math:`T` are with respect to
        :math:`\mathbf{b}`. In the conditional case, the weight :math:`r` of
        :class:`_ConditionalBivariateApprox` multiplies the first terms of the factors, at
        :math:`(\hat\tau_1, 0)` in :math:`I^{\{1\}}`, :math:`(0,\tilde\tau_2)` in
        :math:`I^{\{2\}}`, and at :math:`\hat\tau`, resp. :math:`(\hat\tau_1, 0)`, in
        :math:`I^{\{1,2\}}`.

        [6] omits :math:`I^{\{1,2\}}`, as each absorbed pole contributes a relative error
        of :math:`O(n^{-1/2})`. That holds for normal deviations only: at a fixed large
        deviation point, :math:`\phi(\hat w_j)` and :math:`\bar\Phi(\hat w_j)` are of the
        same order, and without it the relative error does not vanish. For independent
        components, the approximation with :math:`I^{\{1,2\}}` is the product of the
        Lugannani-Rice marginal tails. :math:`I^{\{1,2\}}` above consists of two parts.
        The first is the leading term of the integral of :math:`H^{\{1,2\}}` in the notation
        of [6], :math:`\phi(\hat w_1)\phi(\hat w_2)H^{\{1,2\}}(\hat\tau)/
        (\hat w_1(\hat w_2-\check w_2))`. The second is the remainder of :math:`I^{\{2\}}`:
        [6] evaluates the analytic factor :math:`h_2(\mathbf{w})=H^{\{2\}}/
        (w_2-\tilde w_2(w_1))` at :math:`w_1=0`, where it equals :math:`f_2`, but
        :math:`\tau_2` depends on both :math:`w_1` and :math:`w_2`, and the remainder
        :math:`(h_2(\hat{\mathbf w}) - h_2(0,\hat w_2))/w_1` is of the same order as
        :math:`I^{\{1,2\}}`; for independent components it vanishes. In the sum, the terms
        with :math:`G(0,\hat\tau_2)` cancel. The cubic correction in :math:`I^\emptyset` is not given in
        [6] and [7], which refer to [8]. It follows by expanding the exponent
        up to third order around :math:`\hat{\mathbf{u}}`: only :math:`\tilde w_2` is
        not quadratic, so the only non-zero third derivatives are
        :math:`g_{111}=3cd` and :math:`g_{112}=d`. The resulting Gaussian integrals are
        obtained by applying :math:`-\partial_{b_j} - \hat u_j` to :math:`T`. Without
        this term, the relative error is :math:`O(n^{-1/2})`.

        The approximation is not symmetric in the two variables. Moreover, with the
        reflection, it is discontinuous across the axis :math:`t_2=0`: at
        :math:`\hat\tau_2=0`, the sum of the two reflected orthant approximations
        :math:`I^\emptyset + I^{\{1\}} + I^{\{2\}}` differs from the Lugannani-Rice
        approximation of the marginal tail of :math:`X_1` by :math:`O(n^{-1})`. Across the
        axis :math:`t_1=0`, it is continuous, as :math:`\hat w_2` is the signed root of the
        marginal of :math:`X_2`. Therefore, going beyond [6], we use a weighted average
        of the approximations :math:`F_{12}` and :math:`F_{21}` with the variables in
        either order:

        .. math::
            F(\mathbf{x}) \approx \frac{z_2^2}{z_1^2+z_2^2}F_{12}(\mathbf{x})
                + \frac{z_1^2}{z_1^2+z_2^2}F_{21}(\mathbf{x}),
                \quad z_j = t_j\sqrt{K''_{jj}(\mathbf{0})},

        which is continuous, and does not depend on the order of the variables. The
        accuracy is the same as for either order.

        :math:`F_{12}` evaluates :math:`K` at :math:`(t_1,0)` and :math:`F_{21}` at
        :math:`(0,t_2)`, where :math:`K` can be infinite although it is finite at :math:`t`,
        e.g., for a compound sum with a negative binomial count. Then the other order is used
        alone; if neither exists the result is NaN.

        The formulas are singular when a component of :math:`\hat\tau` is zero, and
        :math:`I^{\{2\}}` is singular when :math:`\tilde\tau_2=0`. Close to these
        singularities, the formulas suffer from catastrophic cancellation, as in
        :meth:`_wang_cdf`. Let :math:`h_j` be as in :meth:`_wang_cdf`. For every
        component with :math:`|t_j| < h_j`, :math:`J` is replaced by cubic Lagrange
        interpolation in that component through the nodes
        :math:`t_j\in\{-2h_j,-h_j,h_j,2h_j\}`, with a tensor product if both components
        are close to zero. The orientation :math:`\sigma` is kept fixed across the
        nodes. Similarly, if :math:`|\tilde\tau_2| < h_2`, the first factor of
        :math:`I^{\{2\}}` is interpolated in :math:`\tilde\tau_2`.

        Parameters
        ----------
        x : array_like
            A single point at which to evaluate the cumulative distribution function.
        t : array_like
            Solution of the saddle point equation at ``x``.
        """
        z2 = np.square(t) * np.diag(self.cgf.d2K0)
        w = z2[1] / z2.sum() if z2.sum() > 0 else 0.5
        vals, weights = [], []
        if w > 0:
            vals.append(self._kl_cdf_ordered(x, t, **solver_kwargs))
            weights.append(w)
        if w < 1:
            vals.append(self._kl_swapped()._kl_cdf_ordered(x[::-1], t[::-1], **solver_kwargs))
            weights.append(1 - w)
        # An order that needs K outside its domain is NaN: leave it out
        ok = ~np.isnan(vals)
        if not ok.any():
            return np.nan
        return sum(v * wt for v, wt, o in zip(vals, weights, ok) if o) / (
            1.0 if ok.all() else sum(wt for wt, o in zip(weights, ok) if o)
        )

    def _kl_swapped(self):
        """The approximation with the two variables in reverse order."""
        if not hasattr(self, "_swapped_cache"):
            self._swapped_cache = self[[1, 0]]
        return self._swapped_cache

    def _fit_memo_targets(self, backend):
        targets = super()._fit_memo_targets(backend)
        return targets + [(self._kl_swapped(), [1, 0])] if backend == "KL" else targets

    def _kl_first_factor(self, t, ts0, e1, w1h):
        r"""
        The factor :math:`1/(\hat\tau_1\sqrt{K_{11}-K_{12}^2/K_{22}}) - 1/\hat w_1` of
        :math:`I^{\{1\}}` in :meth:`_kl_cdf`, with ``ts0`` the reflected
        :math:`\hat\tau_1`, ``e1`` the square root and ``t`` the unreflected saddlepoint.
        For a lattice, :math:`\hat\tau_1` is replaced by :meth:`_rho`.
        """
        r = self._kl_weight(np.array([t[0], 0.0]))
        return r / (self._rho(ts0, 0) * e1) - 1 / w1h

    def _kl_cdf_ordered(self, x, t, **solver_kwargs):
        """
        The approximation of :meth:`_kl_cdf` with the variables in the given order.
        """
        h = self._cdf_singular_width / np.sqrt(np.diag(self.cgf.d2K0))
        sg = np.where(t < 0, -1.0, 1.0)
        tm = [
            self._memoized(
                ("saddle", (i,), x[i]), lambda i=i: self.cgf[i].dK_inv(x[i], **solver_kwargs)
            )
            for i in range(2)
        ]
        F = [
            self._memoized(
                ("marginal_cdf", i, x[i]),
                lambda i=i: self._kl_marginal_cdf(i, x[i], tm[i], **solver_kwargs),
            )
            for i in range(2)
        ]
        near = np.abs(t) < h
        if not near.any():
            J = self._kl_tail(x, t, sg, tm[1], h[1])
        else:
            nodes, weights = [], []
            for tj, hj, nj in zip(t, h, near):
                if nj:
                    nodes.append(np.array([-2, -1, 1, 2]) * hj)
                    weights.append(_lagrange_weights(nodes[-1], tj))
                else:
                    nodes.append(np.array([tj]))
                    weights.append(np.ones(1))
            vals = np.empty((len(nodes[0]), len(nodes[1])))
            for i, a in enumerate(nodes[0]):
                for j, b in enumerate(nodes[1]):
                    p = np.array([a, b])
                    xp = self.cgf.dK(p)
                    ttp = self.cgf[1].dK_inv(xp[1], t0=tm[1], **solver_kwargs)
                    vals[i, j] = self._kl_tail(xp, p, sg, ttp, h[1])
            J = weights[0] @ vals @ weights[1]
        if sg[0] < 0 and sg[1] < 0:
            return J
        elif sg[0] < 0:
            return F[0] - J
        elif sg[1] < 0:
            return F[1] - J
        return F[0] + F[1] - 1 + J

    def _kl_marginal_factor(self, tt):
        r"""
        The factor :math:`1/(\tilde\tau_2\sqrt{K_{22}(0,\tilde\tau_2)}) - 1/\hat w_2` of
        :math:`I^{\{2\}}` in :meth:`_kl_cdf`, in the original (unreflected) coordinates.
        For a lattice, :math:`\tilde\tau_2` is replaced by :meth:`_rho`.
        """
        t0 = np.array([0.0, tt])
        w = _signed_root(np.sign(tt), 2 * (tt * self.cgf.dK(t0)[1] - self.cgf.K(t0)))
        u = self._rho(tt, 1) * np.sqrt(self.cgf.d2K(t0)[1, 1]) / self._kl_weight(t0)
        return 1 / u - 1 / w

    def _kl_tail(self, x, t, sg, tt, h2):
        r"""
        Approximation of :math:`P(\sigma_1 X_1 \geq \sigma_1 x_1, \sigma_2 X_2 \geq
        \sigma_2 x_2)` of :meth:`_kl_cdf` for a single point, where ``tt`` is the
        marginal saddlepoint of :math:`X_2` and ``h2`` the width used to interpolate the
        factor of :math:`I^{\{2\}}` when ``tt`` is close to zero.

        The derivatives of :math:`\tilde w_2` are obtained as follows. Parametrize the
        curve :math:`(\tau_1, \tilde\tau_2(\tau_1))`, with :math:`\tilde\tau_2(\tau_1)`
        the minimizer of :math:`K(\tau_1, \tau_2) - \tau_2 x_2`, by :math:`\tau_1`. Let
        :math:`e = w_1 - \hat w_1` and :math:`f = \tilde w_2 - \hat w_2` along this curve.
        Then :math:`\frac12 e^2 = L(\hat\tau_1) - L(\tau_1)` and
        :math:`\frac12 f^2 = D(\tau_1)`, with
        :math:`L(\tau_1)= \tau_1 x_1 + \tilde\tau_2 x_2 - K(\tau_1, \tilde\tau_2)` and
        :math:`D(\tau_1) = \tilde\tau_2 x_2 - K(\tau_1, \tilde\tau_2) + K(\tau_1, 0)`.
        Implicit differentiation at :math:`\hat\tau_1` gives

        .. math::
            e' = \sqrt{S},\quad e'' = \frac{S'}{3e'},\quad
            f' = \frac{K_1(\hat\tau_1, 0) - x_1}{f},\quad
            f'' = \frac{K_{11}(\hat\tau_1, 0) - S - f'^2}{f},

        where :math:`S = K_{11} - K_{12}^2/K_{22}` and :math:`S'` is its derivative along
        the curve, which involves the third derivatives of :math:`K`. Finally,
        :math:`\tilde w_2' = f'/e'` and :math:`\tilde w_2'' = (f''e' - f'e'')/e'^3`.
        """
        K, dK, d2K, d3K = self.cgf.K, self.cgf.dK, self.cgf.d2K, self.cgf.d3K
        ts = sg * t
        t10 = np.array([t[0], 0.0])
        t02 = np.array([0.0, tt])
        Lh = np.dot(t, x) - K(t)
        m2 = tt * x[1] - K(t02)
        w2h = _signed_root(sg[1] * np.sign(tt), 2 * m2)
        w1h = _signed_root(np.sign(ts[0]), 2 * (Lh - m2))
        w2c = w2h - _signed_root(np.sign(ts[1]), 2 * (Lh - t[0] * x[0] + K(t10)))
        # Derivatives of the reflected cumulant generating function
        k2 = d2K(t) * np.outer(sg, sg)
        k3 = d3K(t) * np.einsum("i,j,k->ijk", sg, sg, sg)
        r = k2[0, 1] / k2[1, 1]
        S = k2[0, 0] - r * k2[0, 1]
        dS = (k3[0, 0, 0] - 2 * r * k3[0, 0, 1] + r**2 * k3[0, 1, 1]) - r * (
            k3[0, 0, 1] - 2 * r * k3[0, 1, 1] + r**2 * k3[1, 1, 1]
        )
        e1 = np.sqrt(S)
        e2 = dS / (3 * e1)
        f = w2c - w2h
        f1 = sg[0] * (dK(t10)[0] - x[0]) / f
        f2 = (d2K(t10)[0, 0] - S - f1**2) / f
        c = f1 / e1
        d = (f2 * e1 - f1 * e2) / e1**3
        # Leading term and its cubic correction
        u = np.array([w1h, w2h - w2c])
        A = np.array([[1 + c**2, c], [c, 1.0]])
        b = A @ u
        if not (np.isfinite(b).all() and np.isfinite(c)):
            # K is infinite at (t_1, 0), see _kl_cdf; scipy's bivariate normal raises on NaN
            return np.nan
        # C T is moderate, but C may overflow while T underflows, so C scales the tail in
        # log-space
        logC = -(w1h**2 + w2h**2) / 2 + u @ A @ u / 2
        T, T1, T2, T11, T12, T111, T112 = _bvn_tail_derivatives(b, c, logscale=logC)
        D111 = T111 + 3 * u[0] * T11 + 3 * u[0] ** 2 * T1 + u[0] ** 3 * T
        D112 = (
            T112 + 2 * u[0] * T12 + u[0] ** 2 * T2 + u[1] * (T11 + 2 * u[0] * T1 + u[0] ** 2 * T)
        )
        I0 = T - d / 6 * (3 * c * D111 + 3 * D112)
        I1 = -self._kl_first_factor(t, ts[0], e1, w1h) * T1
        if np.abs(tt) >= h2:
            fac = self._kl_marginal_factor(tt)
        else:
            nodes = np.array([-2, -1, 1, 2]) * h2
            fac = _lagrange_weights(nodes, tt) @ [self._kl_marginal_factor(n) for n in nodes]
        I2 = sg[1] * fac * sps.norm.sf(w1h) * sps.norm.pdf(w2h)
        # I^{1,2} plus the remainder of I^{2}, see the docstring of _kl_cdf
        I12 = (
            self._kl_weight(t)
            / (self._rho(ts[0], 0) * e1 * self._rho(ts[1], 1) * np.sqrt(k2[1, 1]))
            - self._kl_weight(t10) / (self._rho(ts[0], 0) * e1 * (w2h - w2c))
            - sg[1] * fac / w1h
        ) * (sps.norm.pdf(w1h) * sps.norm.pdf(w2h))
        return I0 + I1 + I2 + I12

    def _dK_inv(self, x, **solver_kwargs):
        # TODO: implement multivariate interpolation with radial basis functions or something like that
        return super()._dK_inv(x, **solver_kwargs)


def _check_pe_options(backend, order):
    """Validate the ``backend`` and ``order`` arguments of the partial expectation."""
    if backend not in ("Martin", "BW"):
        raise ValueError("backend must be either 'Martin' or 'BW'")
    _check_order(order)
    if order == 2 and backend != "Martin":
        raise ValueError("order=2 requires backend='Martin'")


def _lower_bound_with_slack(lo, rtol=1e-9):
    """A numerically estimated lower bound of a support, lowered by a relative ``rtol``: the
    estimate can land just above the true bound (5.000000000000001 for 5), which would put a
    point at the bound outside the support."""
    return lo - rtol * max(1.0, abs(lo)) if np.isfinite(lo) else lo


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


def _negate(v):
    """``-v`` for an array-like ``v``, keeping pandas containers; ``None`` stays ``None``."""
    if v is None or isinstance(v, (np.ndarray, pd.Series, pd.DataFrame)):
        return v if v is None else -v
    return -np.asarray(v, dtype=float)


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


def _smallest_index_reaching(G, q, n0, step, max_iter=64):
    r"""
    The smallest integer :math:`n` with :math:`G(n)\geq q`, for a nondecreasing :math:`G` on
    the integers, such as a cdf on a lattice. The search starts at ``n0`` and brackets the
    answer by steps that double from ``step``, then bisects. Returns NaN if no bracket is
    found within ``max_iter`` doublings.
    """
    if G(n0) >= q:
        hi = n0  # G(hi) >= q; find lo below with G(lo) < q
        for _ in range(max_iter):
            lo = hi - step
            if G(lo) < q:
                break
            hi, step = lo, 2 * step
        else:
            return np.nan
    else:
        lo = n0  # G(lo) < q; find hi above with G(hi) >= q
        for _ in range(max_iter):
            hi = lo + step
            if G(hi) >= q:
                break
            lo, step = hi, 2 * step
        else:
            return np.nan
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if G(mid) >= q else (mid, hi)
    return hi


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


def _second_order_terms(d2Kt, d3Kt, d4Kt):
    r""":math:`\rho_3` and :math:`\kappa=\rho_4/8-5\rho_3^2/24` from the derivatives."""
    with np.errstate(divide="ignore", invalid="ignore"):
        rho3 = d3Kt / np.power(d2Kt, 3 / 2)
        rho4 = d4Kt / np.square(d2Kt)
    return rho3, rho4 / 8 - 5 * np.square(rho3) / 24


def _cdf_order2_term(x, t, Kt, d2Kt, d3Kt, d4Kt, delta=None, correction=2):
    r"""
    The term :math:`\phi(w)B` of the second-order Lugannani-Rice cdf, see
    :meth:`UnivariateSaddlePointApprox._cdf_order2_term`, from the derivatives at the saddle
    point. Elementwise; singular at :math:`t=0`.
    """
    rho3, kappa = _second_order_terms(d2Kt, d3Kt, d4Kt)
    G, G1, G2 = UnivariateSaddlePointApprox._tail_amplitude(t, delta, correction)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        w = np.sign(t) * np.sqrt(np.maximum(2 * (t * x - Kt), 0))
        bracket = (
            kappa * G / np.sqrt(d2Kt)
            + rho3 * G1 / (2 * d2Kt)
            - G2 / (2 * np.power(d2Kt, 3 / 2))
            + 1 / w**3
        )
        return sps.norm.pdf(w) * bracket


def _signed_root(sign, arg):
    r"""
    :math:`\text{sign}\cdot\sqrt{\text{arg}}` for an ``arg`` that is nonnegative in exact
    arithmetic, such as :math:`2(tx - K(t))`, but can be slightly negative due to roundoff when
    :math:`t` is close to zero.
    """
    return sign * np.sqrt(np.maximum(arg, 0))


def _vectorize_points(f, shape=()):
    """Apply ``f``, defined for a single point, to an array of points in the last axis."""

    def g(t):
        t = np.asarray(t, dtype=float)
        if t.ndim == 1:
            return f(t)
        out = np.array([f(tt) for tt in t.reshape(-1, t.shape[-1])])
        return out.reshape(t.shape[:-1] + shape)

    return g


class _ConditionalProfile:
    r"""
    Profile of the cumulant generating function :math:`K` of :math:`X=(X_I, X_J)` over the
    components :math:`J`, for the distribution of :math:`X_I` given :math:`X_J=x_J`:

    .. math::
        M(\tau_I) = \min_{\tau_J}\left[K(\tau_I,\tau_J)-\tau_J\cdot x_J\right]
            - \min_{\tau_J}\left[K(0,\tau_J)-\tau_J\cdot x_J\right],

    with minimizer :math:`\tilde\tau_J(\tau_I)`, so that :math:`M(0)=0`. By the implicit
    function theorem, :math:`M'=K_I`, :math:`M''` is the Schur complement
    :math:`K_{II}-K_{IJ}K_{JJ}^{-1}K_{JI}` and :math:`M'''=K'''[V,V,V]`, with
    :math:`V_I=1` and :math:`V_J=-K_{JJ}^{-1}K_{JI}`, all evaluated at
    :math:`(\tau_I,\tilde\tau_J(\tau_I))`.

    The nested signed roots of Kolassa and Li (2010) for the components :math:`I` in the
    conditional case are those of :math:`M`, as the nested minimizers range over all
    components after the fixed ones, :math:`J` included. The Jacobian of the components
    :math:`J` in their Lemma 4.1 is the weight :math:`r(\tau_I)=\sqrt{\det K_{JJ}(\tau_0)/
    \det K_{JJ}(\tau_I,\tilde\tau_J(\tau_I))}`, with :math:`r(0)=1`, where :math:`\tau_0`
    is the saddlepoint of the marginal of :math:`X_J`. Thus, the conditional distribution is
    approximated as the distribution with cumulant generating function :math:`M`, with the
    factor :math:`r` in the inversion integrand.
    """

    def __init__(self, cgf, I, J, xJ, tau0):  # noqa: E741
        self.cgf = cgf
        self.I, self.J = list(I), list(J)
        self.xJ = np.asarray(xJ, dtype=float)
        self.tau0 = np.asarray(tau0, dtype=float)
        self._saddles = {}
        # The last full saddlepoint found, and K'' there; replaced, never changed in place
        self._start = self.tau0
        self._start_H = self._H = None
        self.c0 = self.cgf.K(self.tau0) - self.tau0[self.J] @ self.xJ
        H0 = np.asarray(self.cgf.d2K(self.tau0))
        self.logdet0 = np.linalg.slogdet(H0[np.ix_(self.J, self.J)])[1]

    def _objective(self, tau):
        return self.cgf.K(tau) - tau[self.J] @ self.xJ

    def saddle(self, tI):
        """Full saddlepoint :math:`(\\tau_I,\\tilde\\tau_J(\\tau_I))`, NaN if not found."""
        tI = np.asarray(tI, dtype=float)
        key = tuple(tI)
        if key not in self._saddles:
            tau = self._solve(tI, self._predict(tI, self._start, self._start_H))
            if np.isnan(tau).any():
                tau = self._continuation(tI, self._start, self._start_H)
            if np.isnan(tau).any() and self._start is not self.tau0:
                tau = self._continuation(tI, self.tau0)
            if not np.isnan(tau).any():
                self._start, self._start_H = tau, self._H
            self._saddles[key] = tau
        return self._saddles[key]

    def _predict(self, tI, base, H=None):
        r"""
        Start for :math:`\tilde\tau_J(\tau_I)` on the tangent of the profile at the known
        solution ``base``, :math:`\tilde\tau_J+V_J\Delta\tau_I`. Near a bound of the support,
        where the profile runs along the edge of the domain of :math:`K`, Newton's method from
        ``base`` itself needs a number of steps that grows with :math:`\Delta\tau_I`. ``H``
        is :math:`K''` at ``base``, if known.
        """
        if H is None:
            H = np.asarray(self.cgf.d2K(base), dtype=float)
        if not np.isfinite(H).all():
            return base[self.J]
        try:
            V = self._tangent(H)
        except np.linalg.LinAlgError:
            return base[self.J]
        return base[self.J] + V[self.J] @ (tI - base[self.I])

    def add_saddle(self, tau):
        """Register a known full saddlepoint, with :math:`K_J'(\tau)=x_J`."""
        tau = np.asarray(tau, dtype=float)
        self._saddles[tuple(tau[self.I])] = tau

    def _continuation(self, tI, base, H=None, max_halvings=10):
        """Solve along the straight path to :math:`\tau_I` from the known solution ``base``."""
        s, tau, step = 0.0, base, 0.25
        tI0 = base[self.I]
        while s < 1:
            target = tI0 + min(s + step, 1.0) * (tI - tI0)
            new = self._solve(target, self._predict(target, tau, H))
            if np.isnan(new).any():
                new = self._solve(target, tau[self.J])
            if np.isnan(new).any():
                step /= 2
                if step < 0.25 / 2**max_halvings:
                    return new
                continue
            s, tau, H, step = min(s + step, 1.0), new, self._H, 2 * step
        return tau

    def _solve(self, tI, start, max_iter=100):
        J = self.J
        tau = np.empty(self.cgf.dim)
        tau[self.I] = tI
        tau[J] = start
        f = self._objective(tau)
        tol = 1e-12 * (1 + np.max(np.abs(self.xJ)))
        for _ in range(max_iter):
            if not np.isfinite(f):
                break
            g = np.asarray(self.cgf.dK(tau))[J] - self.xJ
            H = np.asarray(self.cgf.d2K(tau))
            # Rounding tau to machine precision moves the gradient by about |K''| eps |tau|,
            # which exceeds tol far out in a tail, e.g. near a bound of the support
            noise = 64 * np.finfo(float).eps * np.max(np.abs(tau)) * np.max(np.abs(H[J]))
            if np.max(np.abs(g)) < max(tol, noise):
                self._H = H  # K'' at the solution, for the next prediction
                return tau
            H = H[np.ix_(J, J)]
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            s = 1.0
            while s > 1e-12:
                new = tau.copy()
                new[J] -= s * step
                fn = self._objective(new)
                if np.isfinite(fn) and fn <= f - 1e-4 * s * (g @ step) + 1e-14 * (1 + abs(f)):
                    break
                s /= 2
            else:
                break
            tau, f = new, fn
        return np.full(self.cgf.dim, np.nan)

    def K(self, tI):
        tau = self.saddle(tI)
        return self._objective(tau) - self.c0

    def dK(self, tI):
        return np.asarray(self.cgf.dK(self.saddle(tI)), dtype=float)[self.I]

    def _tangent(self, H):
        I, J = self.I, self.J  # noqa: E741
        V = np.zeros((self.cgf.dim, len(I)))
        V[I] = np.eye(len(I))
        V[J] = -np.linalg.solve(H[np.ix_(J, J)], H[np.ix_(J, I)])
        return V

    def d2K(self, tI):
        tau = self.saddle(tI)
        if np.isnan(tau).any():
            return np.full((len(self.I),) * 2, np.nan)
        H = np.asarray(self.cgf.d2K(tau), dtype=float)
        V = self._tangent(H)
        return V.T @ H @ V

    def d3K(self, tI):
        tau = self.saddle(tI)
        if np.isnan(tau).any():
            return np.full((len(self.I),) * 3, np.nan)
        H = np.asarray(self.cgf.d2K(tau), dtype=float)
        V = self._tangent(H)
        T3 = np.asarray(self.cgf.d3K(tau), dtype=float)
        return np.einsum("pqr,pa,qb,rc->abc", T3, V, V, V)

    def r(self, tI):
        tau = self.saddle(tI)
        if np.isnan(tau).any():
            return np.nan
        H = np.asarray(self.cgf.d2K(tau), dtype=float)
        sign, logdet = np.linalg.slogdet(H[np.ix_(self.J, self.J)])
        return np.exp((self.logdet0 - logdet) / 2) if sign > 0 else np.nan

    def as_cgf(self):
        d0 = len(self.I)
        zero = np.zeros(d0)
        return MultivariateCumulantGeneratingFunction(
            K=_vectorize_points(self.K),
            dK=_vectorize_points(self.dK, (d0,)),
            d2K=_vectorize_points(self.d2K, (d0, d0)),
            d3K=_vectorize_points(self.d3K, (d0, d0, d0)),
            dim=d0,
            dK0=self.dK(zero),
            d2K0=self.d2K(zero),
            d3K0=self.d3K(zero),
            domain=Domain(dim=d0),
        )


class _LatticeMultivariateApprox(MultivariateSaddlePointApprox):
    r"""
    The approximation of :meth:`MultivariateSaddlePointApprox._kl_cdf` for components on
    lattices with spans ``delta``, Kolassa and Li (2010), Section 3. It should be evaluated at
    the continuity corrected point :math:`\mathbf{x}+\delta/2`, see
    :meth:`MultivariateSaddlePointApprox.cdf`.
    """

    def __init__(self, cgf, delta):
        super().__init__(cgf)
        self.delta = np.asarray(delta, dtype=float)


class _LatticeBivariateApprox(BivariateSaddlePointApprox):
    r"""
    The approximations of :meth:`BivariateSaddlePointApprox._kl_cdf` and
    :meth:`BivariateSaddlePointApprox._wang_cdf` for components on lattices with spans
    ``delta``, 0 for continuous components, Kolassa and Li (2010), Section 3, resp. Wang
    (1990), Theorems 2 and 3. They should be evaluated at the continuity corrected point
    :math:`\mathbf{x}+\delta/2`, resp. :math:`\mathbf{x}+\delta`, see
    :meth:`BivariateSaddlePointApprox.cdf`.
    """

    def __init__(self, cgf, delta):
        super().__init__(cgf)
        self.delta = np.asarray(delta, dtype=float)

    def _kl_swapped(self):
        if not hasattr(self, "_swapped_cache"):
            self._swapped_cache = _LatticeBivariateApprox(self[[1, 0]].cgf, self.delta[::-1])
        return self._swapped_cache


class _ConditionalMultivariateApprox(MultivariateSaddlePointApprox):
    r"""
    Approximation of the conditional distribution of :math:`X_I` given :math:`X_J=x_J` by
    the approximation of Kolassa and Li (2010) applied to the profile :math:`M` of
    :class:`_ConditionalProfile`, Section 4 of their paper, here for any number of variables
    of interest, see :meth:`MultivariateSaddlePointApprox._kl_cdf`. Compared to the
    unconditional case, the weight :math:`r` of the profile enters the inversion integrand,
    and the marginal cdfs in the inclusion-exclusion are the conditional cdfs of
    :math:`X_{I_k}` given :math:`X_J`. For a lattice with spans ``delta``, :math:`\tau_k` in
    the factors :math:`1/\tau_k` is replaced by :math:`2\sinh(\tau_k\delta_k/2)/\delta_k`,
    eq. (4.8), and the approximation should be evaluated at the continuity corrected point
    :math:`x_I+\delta/2`.
    """

    def __init__(self, parent, I, J, xJ, tau0, delta=None):  # noqa: E741
        self.profile = _ConditionalProfile(parent.cgf, I, J, xJ, tau0)
        super().__init__(self.profile.as_cgf())
        self.parent, self.I, self.J = parent, list(I), list(J)
        self.xJ, self.tau0 = np.asarray(xJ, dtype=float), np.asarray(tau0, dtype=float)
        self.delta = None if delta is None else np.asarray(delta, dtype=float)

    def _kl_marginal_cdf(self, i, x, t, **solver_kwargs):
        spa = self.parent[[self.I[i]] + self.J]
        if self.delta is None:
            return spa.conditional_cdf(x, self.xJ, i=0, **solver_kwargs)
        d = self.delta[i]
        return spa.conditional_cdf(x - d / 2, self.xJ, i=0, delta=d, **solver_kwargs)

    def _kl_weight(self, t):
        return self.profile.r(t)


class _ConditionalBivariateApprox(_ConditionalMultivariateApprox, BivariateSaddlePointApprox):
    r"""
    :class:`_ConditionalMultivariateApprox` for two variables of interest, with the
    bivariate approximation of :meth:`BivariateSaddlePointApprox._kl_cdf`, which is
    equivalent, but faster.
    """

    def _kl_swapped(self):
        if not hasattr(self, "_swapped_cache"):
            delta = None if self.delta is None else self.delta[::-1]
            self._swapped_cache = _ConditionalBivariateApprox(
                self.parent, self.I[::-1], self.J, self.xJ, self.tau0, delta
            )
        return self._swapped_cache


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
        return cls(cgf, given=given, **kwargs)

    def _spa(self, c):
        if self.given is None:
            if not isinstance(c, UnivariateCumulantGeneratingFunction):
                raise TypeError("Without given, cgf(tau) must be univariate")
            return UnivariateSaddlePointApprox(c)
        if not (isinstance(c, MultivariateCumulantGeneratingFunction) and c.dim == 2):
            raise TypeError("With given, cgf(tau) must be bivariate: (T_1, S(tau))")
        return BivariateSaddlePointApprox(c)

    def _cdf_at(self, tau, **solver_kwargs):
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
        if self.given is None:
            p = spa.cdf(x=x, **kw, **solver_kwargs)
        else:
            p = spa.conditional_cdf(x=x, given=[self.given], i=1, **kw, **solver_kwargs)
        return p if self.decreasing else 1 - p

    def cdf(self, tau, fillna=np.nan, interpolate=False, **solver_kwargs):
        r"""
        Saddle point approximation of :math:`P(\hat\tau\leq\tau)`.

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
        """
        wrapper = PandasWrapper(tau)
        tau = np.asarray(tau, dtype=float)
        flat = tau.ravel()
        y = np.full(flat.shape, np.nan)
        inside = np.zeros(flat.shape, dtype=bool)
        if interpolate:
            grid, F = self._fitted()
            inside = (flat >= grid[0]) & (flat <= grid[-1])
            y[inside] = np.interp(flat[inside], grid, F)
        y[~inside] = [self._cdf_at(t, **solver_kwargs) for t in flat[~inside]]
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
        retval = abs(self._tilted_jacobian(tau, c, s)) * density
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
        as an array of shape ``(n, p, p)``. By default, central differences of ``psi``.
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
        return np.where((sign > 0) & np.isfinite(f), f, 0.0), exponent, s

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
    def _tau_scale(self):
        """Standard deviations of the normal approximation at the observed estimate."""
        if not hasattr(self, "_tau_scale_cache"):
            tau = self.tau_hat
            p = len(tau)
            H = self._gradient_jacobian(tau, np.arange(p), 1e-5 * np.maximum(1.0, np.abs(tau)))
            if H is None:
                raise ValueError("The density is not defined around the observed estimate")
            self._tau_scale_cache = np.sqrt(np.diag(np.linalg.inv(H)))
        return self._tau_scale_cache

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
        or its maximum to lie far from ``center``, it starts again with a better step and
        center.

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
            parts, top, sides = [], 0.0, [1, -1]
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
        spline = CubicSpline(b, f).antiderivative()
        return float(spline(b[-1]) - spline(b[0])), mode, sd / 10, b, s, E[top]

    def _integrated_at(self, j, tau_j, max_step=0.5):
        r"""
        Unnormalized marginal density of :math:`\tau_j`, by integrating the joint density over
        the other component numerically, see :meth:`_integrate_row`. Only for :math:`p=2`.

        Continues from the nearest value of :math:`\tau_j` computed before, the observed estimate
        at first, in steps of at most ``max_step`` standard deviations, or 5% of the distance to
        the observed estimate: that row gives the center, the step and the starting values. It
        uses no derivatives of the density, so kinks in :math:`\psi` do no harm.
        """
        tau_hat = self.tau_hat
        if len(tau_hat) != 2:
            raise NotImplementedError('backend="integrate" needs p = 2; use "laplace" or "grid"')
        rows = self.__dict__.setdefault("_rows_cache", {}).setdefault(j, {})
        if not rows:
            dim = 2 if self.given is None else 3
            rows[tau_hat[j]] = self._integrate_row(
                j,
                tau_hat[j],
                tau_hat[1 - j],
                self._tau_scale[1 - j] / 10,
                lambda b: np.tile(self._start(dim), (len(b), 1)),
            )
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
                t = tau_j if near else t + np.sign(tau_j - t) * step
                _, center, h, b, s, E = row

                def start(b_new, b=b, s=s):
                    return np.stack([np.interp(b_new, b, v) for v in s.T], axis=1)

                row = rows[t] = self._integrate_row(j, t, center, h, start, E)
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

    def _laplace_temme_cdf(self, j, tau_j):
        """Temme's approximation of the cdf of :math:`\\tau_j` at a scalar."""
        center, scale = self.tau_hat[j], self._tau_scale[j]
        if abs(tau_j - center) < 1e-2 * scale:
            # w and u vanish at the observed estimate: interpolate linearly across it
            a, b = center - 1e-2 * scale, center + 1e-2 * scale
            Fa, Fb = self._laplace_temme_cdf(j, a), self._laplace_temme_cdf(j, b)
            return Fa + (Fb - Fa) * (tau_j - a) / (b - a)
        _, w, u = self._laplace_at(j, tau_j)
        if not np.isfinite(u) or u == 0:
            return np.nan
        return sps.norm.cdf(w) + sps.norm.pdf(w) * (1 / w - 1 / u)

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

    def marginal_cdf(self, j, tau_j, backend="grid"):
        r"""
        Cumulative distribution function of the component :math:`\hat\tau_j`.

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

        Returns
        -------
        float or array_like
        """
        self._check_backend(backend, ("grid", "laplace", "integrate", "temme"))
        if backend == "grid":
            ax, f = self._marginal(j)
            F = np.concatenate([[0.0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(ax))])
            return np.interp(tau_j, ax, F / F[-1], left=0.0, right=1.0)
        j = self._component(j)
        t = np.asarray(tau_j, dtype=float)
        if backend != "temme":
            ax, _, _, F = self._marginal_grid(j, backend)
            y = np.clip(F(np.clip(t, ax[0], ax[-1])), 0.0, 1.0)
        else:
            y = np.array([self._laplace_temme_cdf(j, float(v)) for v in t.ravel()])
            y = y.reshape(t.shape)
            # Outside the support of the approximation
            y = np.where(np.isnan(y), (t > self.tau_hat[j]).astype(float), y)
        return float(y) if y.ndim == 0 else y

    def marginal_ppf(self, j, q, backend="grid"):
        r"""
        Inverse of :meth:`marginal_cdf`, with the same ``backend``.
        """
        self._check_backend(backend, ("grid", "laplace", "integrate", "temme"))
        q = np.asarray(q, dtype=float)
        if np.any((q < 0) | (q > 1)):
            raise ValueError("q must lie in [0, 1]")
        if backend == "grid":
            ax, _ = self._marginal(j)
            F = self.marginal_cdf(j, ax)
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
        y = np.array([self._invert(F, qq, j, lo, hi) for qq in q.ravel()]).reshape(q.shape)
        return float(y) if y.ndim == 0 else y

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


class _StudentizedSaddlePointApprox:
    r"""
    Shared interface of the studentized bootstrap approximations: the distribution of
    :math:`Z^*` is the marginal of the first component of ``self.approx``, a
    :class:`MultivariateEstimatingEquationSaddlePointApprox`, and the bootstrap-t interval is
    :math:`[\hat\theta-\text{se}\,z^*_{1-\alpha/2},\hat\theta-\text{se}\,z^*_{\alpha/2}]`
    with ``estimate`` :math:`\hat\theta` and ``se`` as set by the subclass.
    """

    _backends = ("temme", "laplace", "integrate")
    _pdf_backend = "laplace"
    _cdf_backend = "temme"

    def pdf(self, z, backend=None):
        r"""
        Density of :math:`Z^*`.

        Parameters
        ----------
        z : array_like
        backend : {"laplace", "integrate"}, optional
            See :meth:`MultivariateEstimatingEquationSaddlePointApprox.marginal_pdf`. The
            default depends on the class.
        """
        backend = self._pdf_backend if backend is None else backend
        self.approx._check_backend(backend, ("laplace", "integrate"))
        return self.approx.marginal_pdf(0, z, backend=backend)

    def cdf(self, z, backend=None):
        r"""
        Cumulative distribution function of :math:`Z^*`.

        Parameters
        ----------
        z : array_like
        backend : {"temme", "laplace", "integrate"}, optional
            See :meth:`MultivariateEstimatingEquationSaddlePointApprox.marginal_cdf`. The
            default depends on the class.
        """
        backend = self._cdf_backend if backend is None else backend
        self.approx._check_backend(backend, self._backends)
        return self.approx.marginal_cdf(0, z, backend=backend)

    def ppf(self, q, backend=None):
        r"""
        Quantiles of :math:`Z^*`, the inverse of :meth:`cdf`, with the same ``backend``.
        """
        backend = self._cdf_backend if backend is None else backend
        self.approx._check_backend(backend, self._backends)
        return self.approx.marginal_ppf(0, q, backend=backend)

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
    :math:`\sqrt{n-1}\,Z^*`.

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

    Notes
    -----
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
    """

    def __init__(self, x):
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
    :math:`\hat\theta`; it is a lattice variable. As Davison and Hinkley [2] (Example 9.20) and
    Kuonen [1] (6.4.3) do for proposal 2, it is fixed at its observed value :math:`nc` in the
    resamples, here for all three scales. With :math:`A=n^{-1}\sum_i\psi_k^2(e_i)` (:math:`A=
    \gamma` for proposal 2), :math:`Z^*=z` then means :math:`\hat\theta^*=\hat\theta+z\sigma^*
    \sqrt{A^*}/(c\sqrt n)`, and :math:`z` and a nuisance statistic solve two estimating
    equations in

    .. math::
        e_i=\frac{x_i-\hat\theta}{\sigma}-\frac{z\sqrt A}{c\sqrt n},\qquad
        \psi(x_i;z,\cdot)=\begin{pmatrix}\psi_k(e_i)\\\psi_k^2(e_i)-A\end{pmatrix},

    with nuisance :math:`\sigma` for proposal 2 (and :math:`A=\gamma`), and :math:`A` for a
    fixed scale. Their joint density follows from
    :class:`MultivariateEstimatingEquationSaddlePointApprox`.

    Parameters
    ----------
    x : array_like
        The sample, one-dimensional.
    k : float, optional
        Huber's tuning constant, default 1.345.
    scale : {"proposal2", "mad"} or float, optional
        The scale, see above. Default ``"proposal2"``.

    Notes
    -----
    The approximation targets :math:`Z^*` with the count fixed, which differs from the full
    bootstrap :math:`Z^*` by the variation of the count. In Kuonen's data sets (EMT6, copper,
    Michelson) the saddle point cdf errs by at most 0.011 against Monte Carlo bootstraps of
    the statistic with the count fixed, but the quantiles of the two statistics differ by up
    to 20% in the tails.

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

    def __init__(self, x, k=1.345, scale="proposal2"):
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or len(x) < 3:
            raise ValueError("x must be a one-dimensional sample of at least three values")
        if not k > 0:
            raise ValueError("k must be positive")
        self.x, self.n, self.k = x, len(x), float(k)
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
        self._shift = np.sqrt(self.A) / (self.c * np.sqrt(self.n))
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
    def _estimate_proposal2(x, k, gamma, tol=1e-12, max_iter=10000):
        """Huber's proposal 2, by his iterations (Huber, 1981, Section 6.7), from the median
        and the MAD."""
        theta = float(np.median(x))
        sigma = float(np.median(np.abs(x - theta)) / sps.norm.ppf(0.75))
        if not sigma > 0:
            sigma = float(x.std())
        if not sigma > 0:
            raise ValueError("x must contain at least two distinct values")
        for _ in range(max_iter):
            e = (x - theta) / sigma
            new_sigma = sigma * np.sqrt(np.mean(np.clip(e, -k, k) ** 2) / gamma)
            e = (x - theta) / new_sigma
            count = np.sum(np.abs(e) < k)
            if count == 0:
                raise ValueError("No observation lies within k scale units of the estimate")
            step = new_sigma * np.sum(np.clip(e, -k, k)) / count
            theta += step
            done = abs(step) < tol * new_sigma and abs(new_sigma - sigma) < tol * sigma
            sigma = new_sigma
            if done:
                return theta, sigma
        raise RuntimeError("Huber's proposal 2 did not converge")

    def _residuals(self, x, tau):
        z, nuisance = tau[..., :1], tau[..., 1:]
        if self.proposal2:
            return (x - self.theta) / nuisance - z * self._shift
        return (x - self.theta) / self.sigma - z * np.sqrt(nuisance) / (self.c * np.sqrt(self.n))

    def _psi(self, x, tau):
        p = np.clip(self._residuals(x, tau), -self.k, self.k)
        A = self.gamma if self.proposal2 else tau[..., 1:]
        return np.stack([p, p**2 - A], axis=-1)

    def _dpsi(self, x, tau):
        z, nuisance = tau[..., :1], tau[..., 1:]
        e = self._residuals(x, tau)
        p, dp = np.clip(e, -self.k, self.k), (np.abs(e) < self.k).astype(float)
        if self.proposal2:
            de_dz = np.full_like(e, -self._shift)
            de_dn = -(x - self.theta) / nuisance**2
        else:
            de_dz = np.full_like(e, -np.sqrt(nuisance) / (self.c * np.sqrt(self.n)))
            de_dn = -z / (2 * self.c * np.sqrt(self.n * nuisance))
        d = np.empty(e.shape + (2, 2))
        d[..., 0, 0] = dp * de_dz
        d[..., 0, 1] = dp * de_dn
        d[..., 1, 0] = 2 * p * dp * de_dz
        d[..., 1, 1] = 2 * p * dp * de_dn - (0.0 if self.proposal2 else 1.0)
        return d


def _increasing_root(f, x0=0.0, max_doublings=64):
    r"""
    Root of an increasing function ``f``, such as the derivative :math:`K'` of a convex cgf
    along a line, or ``nan`` if there is none.

    The bracket is expanded from ``x0`` by doubling steps. ``f`` returns ``nan`` outside the
    domain of the cgf; the boundary is then located by bisection. If ``f`` keeps its sign up
    to the boundary of the domain, or for ``max_doublings`` doublings, there is no root, e.g.,
    because zero lies outside the support. This is much cheaper than failing in a general root
    finder.
    """
    fa = float(f(x0))
    if not np.isfinite(fa):
        return np.nan
    if fa == 0:
        return float(x0)
    direction = 1.0 if fa < 0 else -1.0
    a, step = float(x0), 1.0
    for _ in range(max_doublings):
        b = x0 + direction * step
        fb = float(f(b))
        if not np.isfinite(fb):
            break
        if np.sign(fb) != np.sign(fa):
            return spo.brentq(f, min(a, b), max(a, b), xtol=1e-14, rtol=1e-14)
        a, fa, step = b, fb, 2 * step
    else:
        return np.nan
    # The domain ends between a (finite) and b (nan): bisect for a sign change before it
    for _ in range(200):
        m = 0.5 * (a + b)
        if m in (a, b):
            break
        fm = float(f(m))
        if not np.isfinite(fm):
            b = m
        elif np.sign(fm) != np.sign(fa):
            return spo.brentq(f, min(a, m), max(a, m), xtol=1e-14, rtol=1e-14)
        else:
            a, fa = m, fm
    return np.nan


class RatioSaddlePointApprox:
    r"""
    Saddle point approximation of the distribution of a ratio :math:`R=X/Y`, from the joint
    cgf :math:`K(s,t)=\log\mathbb{E}\exp(sX+tY)`, also when the denominator :math:`Y` takes
    both signs (the Fieller-Creasy setting), following Broda and Kan (2016).

    With :math:`W=X-rY`, the cdf follows from the identity, [1] Lemma 2,

    .. math::
        P(R<r) = P(W<0) + P(Y<0) - 2P(W<0,Y<0),

    where :math:`(W,Y)` is the linear map :math:`\begin{pmatrix}1&-r\\0&1\end{pmatrix}` of
    :math:`(X,Y)`. The univariate probabilities use :meth:`UnivariateSaddlePointApprox.cdf`
    and the bivariate one :meth:`BivariateSaddlePointApprox.cdf`, which together give
    Theorem 5 of [1] (with Lugannani-Rice instead of Robinson (1982) for the univariate
    terms). The saddle point of :math:`(W,Y)` at :math:`(0,0)` is
    :math:`(\hat s,\hat t+r\hat s)`, where the outer saddle point :math:`(\hat s,\hat t)`
    solves :math:`K'(\hat s,\hat t)=0` and does not depend on :math:`r`.

    The density is [1] Theorem 3, eq. (17),

    .. math::
        f(r) \approx \phi(\tilde w_0)\,\tilde g_0\left[1-2\left\{\Phi(\hat w)
        +\frac{\phi(\hat w)}{\hat w}\right\}\right],\qquad
        \tilde g_0 = \frac{K_2(\tilde s_0,-r\tilde s_0)}
        {\sqrt{c_r^\top K''(\tilde s_0,-r\tilde s_0)c_r}},

    with :math:`c_r=(1,-r)^\top`, the inner saddle point :math:`\tilde s_0` of :math:`W` at
    zero, :math:`c_r^\top K'(\tilde s_0,-r\tilde s_0)=0`,
    :math:`\tilde w_0=\mathrm{sgn}(\tilde s_0)\sqrt{-2K(\tilde s_0,-r\tilde s_0)}` and
    :math:`\hat w=\mathrm{sgn}(\hat t+r\hat s)
    \sqrt{-2\{K(\hat s,\hat t)-K(\tilde s_0,-r\tilde s_0)\}}`. The factor in front of the
    brackets is the density of Daniels (1954), valid for a positive denominator; the brackets
    correct for :math:`P(Y<0)>0`. At :math:`r_0=-\hat t/\hat s`, where :math:`\hat w=0`, the
    limit [1] eq. (18) is used, and for zero means, :math:`\hat s=\hat t=0`, eq. (19), the
    density of a ratio of correlated normals. Both the cdf and the density are exact if
    :math:`(X,Y)` is jointly normal.

    For a ratio of means :math:`\bar X/\bar Y` of :math:`n` i.i.d. copies, pass the cgf of
    the means, e.g., :func:`multivariate_sample_mean`; the formulas above then contain
    :math:`n` implicitly.

    **Definite pairs.** If some :math:`X-\beta Y` has one sign almost surely, i.e.,
    :math:`P(X-\beta Y<0)=\delta\in\{0,1\}`, then :math:`K` has no minimum and the outer
    saddle point does not exist. Then [1] Lemma 1 gives

    .. math::
        P(R<r) = 2\delta H(r-\beta) + (1-2\delta)\left\{P(Y<0)+\mathrm{sgn}(r-\beta)P(W<0)
        \right\},

    with :math:`H` the Heaviside function, and the density is the absolute value of the one
    of Daniels (1954). A positive denominator is the case :math:`\beta=\infty`,
    :math:`\delta=1`. Bootstrap data :math:`(x_i,y_i)` form a definite pair if the origin
    lies outside the interior of their convex hull.

    Parameters
    ----------
    cgf : MultivariateCumulantGeneratingFunction
        The bivariate cgf of :math:`(X,Y)`, numerator first.
    definite_pair : tuple of float, optional
        :math:`(\beta,\delta)` for a definite pair, :math:`P(X-\beta Y<0)=\delta`, with
        :math:`\delta\in\{0,1\}` and :math:`\beta` real or :math:`\pm\infty`, e.g.,
        ``(np.inf, 1)`` for a positive denominator. Required when the outer saddle point
        does not exist. Default is ``None``.

    Notes
    -----
    For a positive denominator, :class:`EstimatingEquationSaddlePointApprox` with
    :math:`S(r)=X-rY` gives the same cdf, and the same density up to normalization.

    See ``examples/example_ratio.py``.

    References
    ----------
    [1] Broda, Kan (2016) - On distributions of ratios
    [2] Daniels (1954) - Saddlepoint approximations in statistics
    [3] Kolassa (2003) - Multivariate saddlepoint tail probability approximations
    """

    def __init__(self, cgf, definite_pair=None):
        if not (isinstance(cgf, MultivariateCumulantGeneratingFunction) and cgf.dim == 2):
            raise TypeError("cgf must be the bivariate cgf of (X, Y)")
        if definite_pair is not None:
            beta, delta = definite_pair
            beta = float(beta)
            if np.isnan(beta):
                raise ValueError("beta must be a real number or +-inf")
            if delta not in (0, 1):
                raise ValueError("delta must be 0 or 1")
            definite_pair = (beta, int(delta))
        self.cgf = cgf
        self.definite_pair = definite_pair

    @classmethod
    def from_quadratic_forms(cls, A, B, mu=None, cov=None, b=None, c=None, **kwargs):
        r"""
        Approximation for a ratio of quadratic forms in normal variables,

        .. math::
            R = \frac{x^TAx+b_1^Tx+c_1}{x^TBx+b_2^Tx+c_2}, \qquad x\sim N(\mu,\Sigma),

        with the joint cgf of :func:`multivariate_quadratic_form`. If the denominator has one
        sign, ``definite_pair`` is set to ``(np.inf, 1)`` (positive) or ``(np.inf, 0)``
        (negative), unless given. In the standardized form of :func:`quadratic_form`,
        :math:`Q_2=w^T\tilde Bw+a^Tw+\gamma`, the denominator is nonnegative if and only if
        :math:`\tilde B` is positive semidefinite, :math:`a` lies in its range and
        :math:`\gamma-a^T\tilde B^+a/4\geq 0`, the minimum of :math:`Q_2`.

        Examples are the Durbin-Watson statistic and serial correlation coefficients
        (positive denominators), and the instrumental variables estimator
        :math:`\sum_iz_iy_i/\sum_iz_ix_i` with a random instrument (a denominator of either
        sign), see ``examples/example_ratio_quadratic_forms.py``.

        Parameters
        ----------
        A, B : array_like
            Square matrices of the numerator and the denominator.
        mu, cov : array_like, optional
            Mean and covariance matrix of :math:`x`, see :func:`multivariate_quadratic_form`.
        b : array_like, optional
            The vectors :math:`(b_1, b_2)` of the linear terms, shape ``(2, n)``.
        c : array_like, optional
            The constants :math:`(c_1, c_2)`.
        **kwargs
            Passed on to the constructor, e.g., ``definite_pair``.
        """
        AB = np.stack([np.asanyarray(A, dtype=float), np.asanyarray(B, dtype=float)])
        cgf = multivariate_quadratic_form(AB, mu=mu, cov=cov, b=b, c=c)
        if "definite_pair" not in kwargs:
            sign = cls._quadratic_form_sign(AB, mu, cov, b, np.zeros(2) if c is None else c)
            kwargs["definite_pair"] = None if sign == 0 else (np.inf, 1 if sign > 0 else 0)
        return cls(cgf, **kwargs)

    @classmethod
    def from_sample(cls, x, y, sample_size=None, **kwargs):
        r"""
        Approximation for the bootstrap distribution of the ratio of means
        :math:`\bar x^*/\bar y^*`, the ratio of the means of ``sample_size`` draws with
        replacement from the pairs :math:`(x_i,y_i)`, with the cgf
        :func:`multivariate_sample_mean` of :func:`multivariate_empirical`.

        Unless given, ``definite_pair`` is detected from the data by
        :meth:`definite_pair_of_sample`: the bootstrap means form a definite pair if and only
        if the data do.

        Parameters
        ----------
        x, y : array_like
            The numerators and denominators of the pairs.
        sample_size : int, optional
            The number of draws. Default is the number of pairs.
        **kwargs
            Passed on to the constructor, e.g., ``definite_pair``.

        Examples
        --------
        The sleep data of Cushny and Peebles (1905), with :math:`x_i\leq y_i` for all
        :math:`i`:

        >>> import spapprox as spa
        >>> y = [1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4]
        >>> x = [0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0]
        >>> approx = spa.RatioSaddlePointApprox.from_sample(x, y)
        >>> approx.definite_pair[1]
        1
        """
        data = np.column_stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])
        n = len(data) if sample_size is None else sample_size
        cgf = multivariate_sample_mean(multivariate_empirical(data), n)
        if "definite_pair" not in kwargs:
            kwargs["definite_pair"] = cls.definite_pair_of_sample(data[:, 0], data[:, 1])
        return cls(cgf, **kwargs)

    @staticmethod
    def definite_pair_of_sample(x, y, atol=1e-12):
        r"""
        Detect whether the pairs :math:`(x_i,y_i)` form a definite pair, and if so return
        :math:`(\beta,\delta)` with :math:`x_i-\beta y_i` of one sign for all :math:`i`, as
        ``definite_pair`` of :class:`RatioSaddlePointApprox` expects; otherwise ``None``.

        The pairs form a definite pair if and only if they lie in a closed half-plane through
        the origin, i.e., if the origin lies outside the interior of their convex hull. In
        two dimensions this needs no linear program: sort the angles of the points around
        the origin. They lie in a half-plane if and only if the largest gap between
        consecutive angles is at least :math:`\pi`. The normal :math:`(a,b)` pointing away
        from the middle of that gap gives :math:`ax_i+by_i\geq 0`, so
        :math:`\beta=-b/a` and :math:`\delta=0` if :math:`a>0`, and :math:`\delta=1` if
        :math:`a<0`. If :math:`a=0`, the denominators have one sign: :math:`\beta=\infty`,
        with :math:`\delta=1` for positive and :math:`\delta=0` for negative ones. For a
        gap larger than :math:`\pi`, every :math:`x_i-\beta y_i` is nonzero.

        Parameters
        ----------
        x, y : array_like
            The numerators and denominators of the pairs.
        atol : float, optional
            Points closer to the origin than this are ignored, and a gap counts as
            :math:`\pi` within this tolerance. Default is 1e-12.

        Returns
        -------
        tuple or None
            :math:`(\beta,\delta)`, or ``None`` if the pairs are not a definite pair.

        References
        ----------
        [1] Broda, Kan (2016) - On distributions of ratios, Lemma 1
        """
        x, y = np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
        if x.shape != y.shape:
            raise ValueError("x and y must have the same length")
        keep = np.hypot(x, y) > atol
        if not keep.any():
            return None
        angles = np.sort(np.arctan2(y[keep], x[keep]))
        gaps = np.diff(np.append(angles, angles[0] + 2 * np.pi))
        k = int(np.argmax(gaps))
        if gaps[k] < np.pi - atol:
            return None
        # The middle of the empty gap; the points lie around the opposite direction
        mid = angles[k] + gaps[k] / 2
        a, b = -np.cos(mid), -np.sin(mid)
        if abs(a) <= atol * abs(b):
            return (np.inf, 1 if b > 0 else 0)
        return (float(-b / a), 0 if a > 0 else 1)

    @staticmethod
    def _quadratic_form_sign(AB, mu, cov, b, c, rtol=1e-10):
        r"""
        1 if the denominator :math:`Q_2` of :meth:`from_quadratic_forms` is nonnegative almost
        surely, -1 if it is nonpositive, 0 otherwise.
        """
        At, a, gamma = _rotate_quadratic_forms(AB, mu, cov, b, c)
        for sign in (1, -1):
            Bt, at, g = sign * At[1], sign * a[1], sign * gamma[1]
            lam, P = np.linalg.eigh(Bt)
            tol = rtol * max(np.max(np.abs(lam), initial=0), np.max(np.abs(at), initial=0), 1)
            if lam.min(initial=0) < -tol:
                continue
            coef = P.T @ at
            pos = lam > tol
            if np.any(np.abs(coef[~pos]) > tol):
                continue  # a linear term outside the range of B: unbounded below
            if g - np.sum(coef[pos] ** 2 / lam[pos]) / 4 >= -tol:
                return sign
        return 0

    @property
    def _outer(self):
        r"""The outer saddle point :math:`(\hat s,\hat t)`, solving :math:`K'(\hat s,\hat t)=0`."""
        if not hasattr(self, "_outer_cache"):
            with np.errstate(all="ignore"):
                st = np.asarray(self.cgf.dK_inv(np.zeros(2)), dtype=float)
            if not np.all(np.isfinite(st)):
                st = None
                if self.definite_pair is None:
                    raise ValueError(
                        "The saddle point equation K'(s, t) = 0 has no solution, so (X, Y) is "
                        "a definite pair: some X - beta Y has one sign almost surely. Pass "
                        "definite_pair=(beta, delta) with delta = P(X - beta Y < 0) in {0, 1}, "
                        "e.g., (np.inf, 1) for a positive denominator. For data (x_i, y_i) "
                        "this happens if the origin lies outside the interior of their convex "
                        "hull; RatioSaddlePointApprox.from_sample or definite_pair_of_sample "
                        "detect it."
                    )
            self._outer_cache = st
        return self._outer_cache

    @staticmethod
    def _transform(r):
        return np.array([[1.0, -r], [0.0, 1.0]])

    def _inner(self, r):
        r"""
        The cgf of :math:`W=X-rY` and its saddle point :math:`\tilde s_0` at zero, ``nan`` if
        zero lies outside the support of :math:`W`.
        """
        W = self.cgf.ldot(np.array([1.0, -r]))
        with np.errstate(all="ignore"):
            s0 = _increasing_root(lambda s: W.dK(s, fillna=np.nan))
        return W, s0

    def _prob_W_negative(self, W, s0, backend):
        if np.isfinite(s0):
            return float(UnivariateSaddlePointApprox(W).cdf(t=s0, backend=backend))
        # Zero lies outside the support of W, so W has the sign of its mean
        return 1.0 if W.dK0 < 0 else 0.0

    def _prob_Y_negative(self, backend):
        key = f"_prob_Y_negative_{backend}_cache"
        if not hasattr(self, key):
            if self.definite_pair is not None and np.isinf(self.definite_pair[0]):
                # P(X - beta Y < 0) = delta for beta = +inf means P(Y > 0) = delta
                beta, delta = self.definite_pair
                p = 1.0 - delta if beta > 0 else float(delta)
            else:
                Y = self.cgf.ldot(np.array([0.0, 1.0]))
                with np.errstate(all="ignore"):
                    t0 = _increasing_root(lambda t: Y.dK(t, fillna=np.nan))
                if np.isfinite(t0):
                    p = float(UnivariateSaddlePointApprox(Y).cdf(t=t0, backend=backend))
                else:
                    p = 1.0 if Y.dK0 < 0 else 0.0
            setattr(self, key, p)
        return getattr(self, key)

    def _cdf_at(self, r, backend, univariate_backend, **solver_kwargs):
        if np.isnan(r):
            return np.nan
        if np.isinf(r):
            return 1.0 if r > 0 else 0.0
        W, s0 = self._inner(r)
        pW = self._prob_W_negative(W, s0, univariate_backend)
        pY = self._prob_Y_negative(univariate_backend)
        if self.definite_pair is not None:
            beta, delta = self.definite_pair
            return 2 * delta * np.heaviside(r - beta, 0.5) + (1 - 2 * delta) * (
                pY + np.sign(r - beta) * pW
            )
        sh, th = self._outer
        WY = BivariateSaddlePointApprox(self.cgf.ldot(self._transform(r)))
        pWY = WY.cdf(t=np.array([sh, th + r * sh]), backend=backend, **solver_kwargs)
        return pW + pY - 2 * float(pWY)

    def cdf(self, r, backend="Kolassa", univariate_backend="LR", fillna=np.nan, **solver_kwargs):
        r"""
        Saddle point approximation of :math:`P(R<r)`.

        Parameters
        ----------
        r : array_like
            Values of the ratio.
        backend : str, optional
            Backend of :meth:`BivariateSaddlePointApprox.cdf` for :math:`P(W<0,Y<0)`:
            'Kolassa' (default, as in [1] Theorem 5), 'KL' or 'Wang'. Not used for a definite
            pair. 'KL' and 'Wang' also evaluate the cgf of :math:`(W,Y)` at the projections
            :math:`(\hat s,0)` and :math:`(0,\hat t+r\hat s)` of its saddle point, which may
            lie outside the domain of a cgf with a bounded domain, e.g., of quadratic forms:
            then they return NaN, while 'Kolassa' only needs the saddle point itself.
        univariate_backend : str, optional
            Backend of :meth:`UnivariateSaddlePointApprox.cdf` for :math:`P(W<0)` and
            :math:`P(Y<0)`: 'LR' (default) or 'BN'.
        fillna : float, optional
            The value to replace NaNs with.
        **solver_kwargs
            Passed on to :meth:`BivariateSaddlePointApprox.cdf`.
        """
        wrapper = PandasWrapper(r)
        r = np.asarray(r, dtype=float)
        y = np.array(
            [self._cdf_at(rr, backend, univariate_backend, **solver_kwargs) for rr in r.ravel()],
            dtype=float,
        ).reshape(r.shape)
        y = np.where(np.isnan(y), fillna, y)
        return y.tolist() if y.ndim == 0 else wrapper.wrap(y)

    #: Below this value of :math:`|\hat w|` the limit (18) replaces (17), which suffers from
    #: cancellation in :math:`K(\hat s,\hat t)-K(\tilde s_0,-r\tilde s_0)` there
    _singularity_tol = 1e-5

    def _pdf_at(self, r):
        if not np.isfinite(r):
            return 0.0 if np.isinf(r) else np.nan
        W, s0 = self._inner(r)
        if not np.isfinite(s0):
            # Outside the support of R (or no solution for a non-definite pair)
            return 0.0 if self.definite_pair is not None else np.nan
        c = np.array([1.0, -r])
        st0 = s0 * c
        K0 = float(W.K(s0))
        w0 = np.sign(s0) * np.sqrt(max(-2.0 * K0, 0.0))
        g0 = float(self.cgf.dK(st0)[1]) / np.sqrt(float(W.d2K(s0)))
        daniels = sps.norm.pdf(w0) * g0
        if self.definite_pair is not None:
            return abs(daniels)
        sh, th = self._outer
        if max(abs(sh), abs(th)) == 0 or np.allclose(self.cgf.dK0, 0):
            # Zero means, eq. (19): the density of a ratio of correlated normals
            S = np.asarray(self.cgf.d2K0, dtype=float)
            return np.sqrt(np.linalg.det(S)) / (np.pi * (c @ S @ c))
        Khat = float(self.cgf.K(np.array([sh, th])))
        w = np.sign(th + r * sh) * np.sqrt(max(-2.0 * (Khat - K0), 0.0))
        if abs(w) < self._singularity_tol:
            # Removable singularity at r0 = -t^/s^, eq. (18)
            H = np.asarray(self.cgf.d2K(np.array([sh, th])), dtype=float)
            return np.sqrt(2 / np.pi) * sps.norm.pdf(w0) * np.sqrt(np.linalg.det(H)) / (c @ H @ c)
        return daniels * (1.0 - 2.0 * (sps.norm.cdf(w) + sps.norm.pdf(w) / w))

    def pdf(self, r, normalize_pdf=False, fillna=np.nan):
        r"""
        Saddle point approximation of the density of :math:`R`.

        Parameters
        ----------
        r : array_like
            Values of the ratio.
        normalize_pdf : bool, optional
            Whether to normalize the density to integrate to one over the real line, by
            numerical integration. Default is ``False``, as in [1]: the density is exact for
            normal :math:`(X,Y)`.
        fillna : float, optional
            The value to replace NaNs with.
        """
        wrapper = PandasWrapper(r)
        r = np.asarray(r, dtype=float)
        with np.errstate(all="ignore"):
            y = np.array([self._pdf_at(rr) for rr in r.ravel()], dtype=float).reshape(r.shape)
        if normalize_pdf:
            y = y / self._pdf_normalization
        y = np.where(np.isnan(y), fillna, y)
        return y.tolist() if y.ndim == 0 else wrapper.wrap(y)

    @property
    def _pdf_normalization(self):
        if not hasattr(self, "_pdf_normalization_cache"):
            with np.errstate(all="ignore"):
                val, _ = quad(lambda r: np.nan_to_num(self._pdf_at(r)), -np.inf, np.inf, limit=200)
            self._pdf_normalization_cache = val
        return self._pdf_normalization_cache

    def _center(self):
        # Ratio of the means, or 0 if the denominator has mean zero
        mx, my = np.asarray(self.cgf.dK0, dtype=float)
        return mx / my if my != 0 and np.isfinite(mx / my) else 0.0

    def ppf(self, q, bracket=None, backend="Kolassa", univariate_backend="LR", fillna=np.nan):
        r"""
        Inverse of :meth:`cdf`, by Brent's method.

        Parameters
        ----------
        q : array_like
            Probabilities.
        bracket : tuple of float, optional
            Interval of :math:`r` containing the quantiles. By default, an interval around
            the ratio of the means is widened until it does.
        backend, univariate_backend : str, optional
            As in :meth:`cdf`.
        fillna : float, optional
            The value to replace NaNs with.
        """
        wrapper = PandasWrapper(q)
        q = np.asarray(q, dtype=float)
        if np.any((q < 0) | (q > 1)):
            raise ValueError("q must lie in [0, 1]")

        def F(r):
            return self._cdf_at(r, backend, univariate_backend)

        y = np.full(q.size, np.nan)
        for k, qq in enumerate(q.ravel()):
            if bracket is not None:
                a, b = float(bracket[0]), float(bracket[1])
            else:
                c = self._center()
                a, b, width = c, c, 1.0 + abs(c)
                for _ in range(64):
                    a, b = c - width, c + width
                    if F(a) < qq < F(b):
                        break
                    width *= 2
            fa, fb = F(a) - qq, F(b) - qq
            if np.isfinite(fa) and np.isfinite(fb) and fa * fb < 0:
                y[k] = spo.brentq(lambda r: F(r) - qq, a, b, xtol=1e-10)
        y = np.where(np.isnan(y), fillna, y).reshape(q.shape)
        return y.tolist() if y.ndim == 0 else wrapper.wrap(y)

    def clear_cache(self):
        """
        Clear the outer saddle point, :math:`P(Y<0)` and the pdf normalization.
        """
        for attr in [k for k in vars(self) if k.endswith("_cache")]:
            delattr(self, attr)


class MarginalSaddlePointApprox:
    r"""
    Saddle point approximation of the marginal distribution of :math:`Y_1`, where
    :math:`X=g(Y)` for a bijection :math:`g` and a bivariate :math:`X` with cumulant generating
    function :math:`K`; Daniels and Young (1991), Broda and Paolella (2011), (32.29)-(32.30).

    :math:`Y_1` itself need not have a moment generating function. Example: Student's t,
    :math:`Y_1=X_1/\sqrt{X_2/k}` with :math:`X_1` normal and :math:`X_2` chi-square, and
    :math:`g(y)=(y_1y_2,ky_2^2)`. For each :math:`y_1` the saddle point :math:`\hat t` and
    :math:`\hat y_2` solve

    .. math::
        K'(\hat t) = g(\hat y), \qquad \hat t^\top\nabla_{y_2}g(\hat y) = 0,
        \qquad \hat y = (y_1, \hat y_2),

    and the density and distribution function are

    .. math::
        \hat f(y_1) = \frac{\phi(w)}{u}, \qquad
        \hat F(y_1) = \Phi(w) + \phi(w)\Big(\frac1w-\frac du\Big),

    with :math:`w=\operatorname{sgn}(y_1-\alpha)\sqrt{2(\hat t^\top g(\hat y)-K(\hat t))}`,
    :math:`\alpha` the first component of :math:`g^{-1}(K'(0))`,
    :math:`d=(\hat t^\top\nabla_{y_1}g(\hat y))^{-1}` and

    .. math::
        u = \frac{\sqrt{\det K''(\hat t)\,\big(\nabla_{y_2}g^\top K''(\hat t)^{-1}
        \nabla_{y_2}g+\hat t^\top\nabla^2_{y_2}g\big)}}{|\det\partial g/\partial y|}.

    The equations are solved by continuation: from :math:`\alpha`, where :math:`\hat t=0`,
    outwards through the sorted points, each solution starting the next, with smaller steps
    where a step fails. At :math:`y_1=\alpha` the cdf formula has a removable singularity; it
    is interpolated across it.

    For Student's t the renormalized density is exact; for the noncentral t, scipy's ``nct``,
    the renormalized density is within 0.5% and the cdf within 7e-4. See
    ``examples/example_noncentral_t.py``.

    Parameters
    ----------
    cgf : MultivariateCumulantGeneratingFunction
        The cgf :math:`K` of :math:`X`, of dimension 2.
    g : callable
        :math:`g(y)`, mapping an array of shape ``(2,)`` to one of shape ``(2,)``.
    g_inv : callable
        :math:`g^{-1}(x)`, the same way; used once, for :math:`\alpha` and the start of the
        continuation.
    dg : callable, optional
        The Jacobian :math:`\partial g/\partial y` at :math:`y`, shape ``(2, 2)``, column
        :math:`j` the derivative in :math:`y_j`. By default, central differences of ``g``.
    d2g : callable, optional
        :math:`\partial^2g/\partial y_2^2` at :math:`y`, shape ``(2,)``. By default, central
        differences of ``g``.
    support : tuple of float, optional
        The support of :math:`Y_1`, for normalizing the density. Default the real line.

    Examples
    --------
    Student's t with five degrees of freedom; the density is exact after normalizing:

    >>> import numpy as np
    >>> import spapprox as spa
    >>> k = 5
    >>> X = spa.MultivariateCumulantGeneratingFunction.from_univariate(spa.norm(), spa.chi2(k))
    >>> approx = spa.MarginalSaddlePointApprox(
    ...     X,
    ...     g=lambda y: np.array([y[0] * y[1], k * y[1] ** 2]),
    ...     g_inv=lambda x: np.array([x[0] / np.sqrt(x[1] / k), np.sqrt(x[1] / k)]),
    ... )
    >>> import scipy.stats as sps
    >>> y = np.array([0.0, 1.0, 3.0])
    >>> np.round(approx.pdf(y, normalize_pdf=True) / sps.t(k).pdf(y), 6)
    array([1., 1., 1.])

    References
    ----------
    [1] Daniels, Young (1991) - Saddlepoint approximation for the studentized mean, with an
        application to the bootstrap. Biometrika 78(1).

    [2] Broda, Paolella (2011) - Saddlepoint approximations: a review and some new
        applications. Handbook of Computational Statistics, Section 32.4.3.

    [3] DiCiccio, Martin (1991) - Approximations of marginal tail probabilities for a class of
        smooth functions with applications to Bayesian and conditional inference. Biometrika.
    """

    def __init__(self, cgf, g, g_inv, dg=None, d2g=None, support=(-np.inf, np.inf)):
        if not isinstance(cgf, MultivariateCumulantGeneratingFunction) or cgf.dim != 2:
            raise TypeError(
                "cgf should be a MultivariateCumulantGeneratingFunction of dimension 2"
            )
        self.cgf, self.g, self.support = cgf, g, tuple(support)
        self.dg = dg if dg is not None else self._numerical_dg
        self.d2g = d2g if d2g is not None else self._numerical_d2g
        y0 = np.asarray(g_inv(np.asarray(cgf.dK0, dtype=float)), dtype=float)
        if y0.shape != (2,) or not np.all(np.isfinite(y0)):
            raise ValueError("g_inv(K'(0)) should be a finite vector of length 2")
        self.alpha = float(y0[0])
        # Solved points (y_1, (t_1, t_2, y_2)), starting with alpha, where t = 0
        self._solved_y, self._solved_z = [self.alpha], [np.r_[0.0, 0.0, y0[1]]]

    def _numerical_dg(self, y):
        h = 1e-6 * (1 + np.abs(y))
        cols = [
            (self.g(y + h[j] * e) - self.g(y - h[j] * e)) / (2 * h[j])
            for j, e in enumerate(np.eye(2))
        ]
        return np.column_stack(cols)

    def _numerical_d2g(self, y):
        h = 1e-4 * (1 + abs(y[1]))
        e = np.array([0.0, h])
        return (self.g(y + e) - 2 * self.g(y) + self.g(y - e)) / h**2

    def _solve(self, y1, z0):
        """The saddle point ``(t_1, t_2, y_2)`` at ``y1``, starting at ``z0``; None if it fails."""
        K = self.cgf

        def F(z):
            t, y = z[:2], np.array([y1, z[2]])
            return np.r_[np.asarray(K.dK(t), dtype=float) - self.g(y), t @ self.dg(y)[:, 1]]

        res = root_with_fallback(F, z0, methods=("hybr", "lm"), atol=1e-10, tol=1e-12)
        return None if res is None else res.x

    def _path(self, y1):
        """Saddle points at the 1-d ``y1``, by continuation from alpha outwards; NaN rows where
        the continuation fails."""
        out = np.full((y1.size, 3), np.nan)
        known = np.array(self._solved_y)
        for side in (1, -1):
            idx = np.flatnonzero(side * (y1 - self.alpha) >= 0)
            if idx.size == 0:
                continue
            idx = idx[np.argsort(side * y1[idx])]
            # Start at the solved point closest to the first target, between it and alpha
            between = (side * (known - self.alpha) >= 0) & (side * (known - y1[idx[0]]) <= 0)
            j = np.flatnonzero(between)[np.argmax(side * known[between])]
            prev_y, z = known[j], self._solved_z[j]
            for i in idx:
                target, ok = y1[i], True
                while prev_y != target and ok:
                    step = target - prev_y
                    for _ in range(40):
                        znew = self._solve(prev_y + step, z)
                        if znew is not None and np.isfinite(znew).all():
                            break
                        step /= 2
                    else:
                        ok = False
                        break
                    prev_y, z = prev_y + step, znew
                if ok:
                    out[i] = z
                    if len(self._solved_y) < 10000:
                        self._solved_y.append(float(target))
                        self._solved_z.append(z)
        return out

    def _terms(self, y1):
        """``w``, ``u`` and ``d`` at the 1-d ``y1``."""
        z = self._path(y1)
        w, u, d = (np.full(y1.size, np.nan) for _ in range(3))
        for i, (yy, zi) in enumerate(zip(y1, z)):
            if not np.all(np.isfinite(zi)):
                continue
            t, y = zi[:2], np.array([yy, zi[2]])
            J, K2 = self.dg(y), np.asarray(self.cgf.d2K(t), dtype=float)
            b = J[:, 1]
            r = t @ self.g(y) - float(self.cgf.K(t))
            with np.errstate(invalid="ignore", divide="ignore"):
                w[i] = np.sign(yy - self.alpha) * np.sqrt(max(2 * r, 0.0))
                inner = b @ np.linalg.solve(K2, b) + t @ self.d2g(y)
                u[i] = np.sqrt(np.linalg.det(K2) * inner) / abs(np.linalg.det(J))
                d[i] = 1 / (t @ J[:, 0])
        return w, u, d

    def pdf(self, y1, normalize_pdf=False, fillna=np.nan):
        r"""
        The marginal density :math:`\hat f(y_1)=\phi(w)/u`, see the class.

        Parameters
        ----------
        y1 : array_like
            Points at which to evaluate.
        normalize_pdf : bool, optional
            Divide by the integral of the density over ``support``, computed once.
        fillna : float, optional
            The value to replace NaNs with.
        """
        wrapper = PandasWrapper(y1)
        y = np.atleast_1d(np.asarray(y1, dtype=float))
        w, u, _ = self._terms(y.reshape(-1))
        f = sps.norm.pdf(w) / u
        if normalize_pdf:
            f = f / self._normalization
        f = np.where(np.isnan(f), fillna, f).reshape(y.shape)
        return float(f[0]) if np.ndim(y1) == 0 else wrapper.wrap(f)

    @property
    def _normalization(self):
        if not hasattr(self, "_normalization_cache"):
            lo, hi = self.support

            def f(v):
                return float(self.pdf(v))

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                total = (
                    quad(f, lo, self.alpha, limit=200)[0] + quad(f, self.alpha, hi, limit=200)[0]
                )
            self._normalization_cache = total
        return self._normalization_cache

    def cdf(self, y1, fillna=np.nan):
        r"""
        The marginal distribution function
        :math:`\hat F(y_1)=\Phi(w)+\phi(w)(1/w-d/u)`, see the class. Within a small distance
        of :math:`\alpha` it is interpolated linearly across the removable singularity.

        Parameters
        ----------
        y1 : array_like
            Points at which to evaluate.
        fillna : float, optional
            The value to replace NaNs with.
        """
        wrapper = PandasWrapper(y1)
        y = np.atleast_1d(np.asarray(y1, dtype=float)).reshape(-1)
        h = 1e-3 * (1 + abs(self.alpha))
        near = np.abs(y - self.alpha) < h
        pts = np.r_[np.where(near, self.alpha + h, y), self.alpha - h, self.alpha + h]
        w, u, d = self._terms(pts)
        with np.errstate(divide="ignore", invalid="ignore"):
            F = sps.norm.cdf(w) + sps.norm.pdf(w) * (1 / w - d / u)
        lo, hi = F[-2], F[-1]
        F = F[:-2]
        F[near] = lo + (hi - lo) * (y[near] - (self.alpha - h)) / (2 * h)
        F = np.where(np.isnan(F), fillna, F).reshape(np.shape(np.atleast_1d(y1)))
        return float(F[0]) if np.ndim(y1) == 0 else wrapper.wrap(F)

    def ppf(self, q, xtol=1e-10):
        r"""
        Inverse of :meth:`cdf`, by Brent's method on a bracket widened from :math:`\alpha`.

        Parameters
        ----------
        q : array_like
            Probabilities, in :math:`(0, 1)`.
        xtol : float, optional
            Absolute tolerance on the quantile.
        """
        wrapper = PandasWrapper(q)
        qa = np.atleast_1d(np.asarray(q, dtype=float))
        if np.any((qa <= 0) | (qa >= 1)):
            raise ValueError("q must lie in (0, 1)")
        out = np.full(qa.shape, np.nan)
        for k, qq in enumerate(qa.reshape(-1)):
            a = b = self.alpha
            fa = fb = self.cdf(self.alpha)
            for i in range(60):
                if fa < qq <= fb:
                    break
                if fa >= qq:
                    a = self.alpha - 2.0**i
                    fa = self.cdf(a)
                if fb < qq:
                    b = self.alpha + 2.0**i
                    fb = self.cdf(b)
            if np.isfinite(fa) and np.isfinite(fb) and fa < qq <= fb:
                out.reshape(-1)[k] = spo.brentq(lambda v: self.cdf(v) - qq, a, b, xtol=xtol)
        return float(out[0]) if np.ndim(q) == 0 else wrapper.wrap(out)


class MixtureSaddlePointApprox:
    r"""
    Saddle point approximation of a finite mixture, by mixing the approximations of the
    components:

    .. math::
        F(x) = \sum_i p_i \hat F_i(x) + \sum_j q_j 1_{a_j\le x},
        \qquad f(x) = \sum_i p_i \hat f_i(x),

    with :math:`\hat F_i`, :math:`\hat f_i` the saddle point approximations of the
    components and :math:`q_j` point masses (atoms) at :math:`a_j`. Each component has its own
    saddle point, so unlike the approximation of the mixture cgf (:func:`~spapprox.mixture`)
    this keeps all modes of a multimodal density.

    The second use is a compound sum :math:`S=Y_1+\cdots+Y_N` whose count can be zero:
    :meth:`from_compound` gives
    :math:`P(S\le x)=p_0 1_{0\le x}+(1-p_0)\hat F_{S|N>0}(x)` with :math:`p_0=P(N=0)`, so the
    atom at zero is not smeared out.

    Outside the support of a component, estimated as the range of :math:`K'` over the domain,
    the component is not evaluated: its cdf is 0 below and 1 above, its density 0.

    Only ``x`` is accepted, not the saddle point ``t``: every component has its own.

    Parameters
    ----------
    components : sequence
        Components, each a :class:`UnivariateSaddlePointApprox` or a
        :class:`~spapprox.UnivariateCumulantGeneratingFunction`, which is wrapped in one.
    weights : array_like
        Their probabilities :math:`p_i`, positive.
    atoms : dict, optional
        Point masses ``{a_j: q_j}``, positive. Weights and atom masses sum to one.

    Examples
    --------
    Two well separated normals, where the approximation of the mixture cgf fails:

    >>> import spapprox as spa
    >>> approx = spa.MixtureSaddlePointApprox([spa.norm(loc=-3), spa.norm(loc=3)], [0.5, 0.5])
    >>> round(float(approx.pdf(0.0)), 6)  # exact 0.004432
    0.004432

    Compound Poisson-gamma aggregate losses, with the atom :math:`P(S=0)=e^{-1}`:

    >>> approx = spa.MixtureSaddlePointApprox.from_compound(
    ...     spa.poisson(1), spa.gamma(a=2, scale=3)
    ... )
    >>> round(float(approx.cdf(0.0)), 4)
    0.3679

    See ``examples/example_compound_poisson.py`` and ``examples/example_mixture.py``.

    References
    ----------
    [1] Kuonen (2000) - Saddlepoint approximations in resampling methods, Section 5.2
    [2] Gatto (2020) - The stability of the probability of ruin, eq. (7)
    """

    def __init__(self, components, weights, atoms=None):
        comps = []
        for c in components:
            if isinstance(c, UnivariateCumulantGeneratingFunction):
                c = UnivariateSaddlePointApprox(c)
            elif not isinstance(c, UnivariateSaddlePointApprox):
                raise TypeError(
                    "Components should be UnivariateSaddlePointApprox or "
                    "UnivariateCumulantGeneratingFunction"
                )
            comps.append(c)
        weights = np.asarray(weights, dtype=float).reshape(-1)
        if weights.shape != (len(comps),):
            raise ValueError("There should be one weight per component")
        atoms = {} if atoms is None else {float(a): float(q) for a, q in dict(atoms).items()}
        masses = np.r_[weights, list(atoms.values())]
        if masses.size == 0:
            raise ValueError("A mixture needs at least one component or atom")
        if not np.all(np.isfinite(masses)) or np.any(masses <= 0):
            raise ValueError("Weights and atom masses should be positive")
        if not np.isclose(masses.sum(), 1, rtol=0, atol=1e-8):
            raise ValueError("Weights and atom masses should sum to one")
        self.components = comps
        self.weights = weights
        self.atoms = atoms

    @classmethod
    def from_compound(cls, count, severity, p0=None):
        r"""
        The compound sum :math:`S=Y_1+\cdots+Y_N`, split at :math:`N=0`:
        an atom :math:`p_0=P(N=0)` at 0 and the component :math:`S\mid N>0`, see
        :func:`~spapprox.compound` with ``given_positive=True``. If :math:`p_0=0`, the single
        component :math:`S`.

        Parameters
        ----------
        count, severity : UnivariateCumulantGeneratingFunction
            The cgfs of :math:`N` and of a single term :math:`Y`.
        p0 : float, optional
            :math:`P(N=0)`. By default :math:`\lim_{u\to-\infty}e^{K_N(u)}`.

        Returns
        -------
        MixtureSaddlePointApprox
        """
        p0 = _count_p0(count) if p0 is None else float(p0)
        if not 0 <= p0 < 1:
            raise ValueError(f"P(N = 0) should be in [0, 1), got {p0}")
        if p0 == 0:
            return cls([_compound(count, severity)], [1.0])
        positive = _compound(count, severity, given_positive=True, p0=p0)
        return cls([positive], [1 - p0], atoms={0.0: p0})

    @classmethod
    def from_bootstrap_outlier(cls, x, outlier=None, tail_tol=1e-10):
        r"""
        The bootstrap distribution of the mean of a sample with one outlier :math:`x_j`, split
        by the number of times :math:`r` the outlier is resampled (Kuonen, 2001, section 5.2).

        The resample count :math:`f_j^*` of :math:`x_j` is :math:`\text{Binom}(n, 1/n)`. Given
        :math:`f_j^*=r`, the other :math:`n-r` draws are i.i.d. from the remaining :math:`n-1`
        points, with empirical cgf :math:`K_{-j}`, so the mean has cgf
        :math:`K_r(t)=rx_jt/n+(n-r)K_{-j}(t/n)` and

        .. math::
            P(\bar X^*\le x) = \sum_{r=0}^{n}\binom{n}{r}\frac{(n-1)^{n-r}}{n^n}\hat F_r(x),

        with :math:`\hat F_r` the saddle point approximation of :math:`K_r`. For :math:`r=n`
        the mean is :math:`x_j`, an atom of mass :math:`n^{-n}`.

        The plain approximation, of :math:`nK(t/n)` with :math:`K` the empirical cgf of the
        whole sample, is unimodal; with an outlier the bootstrap distribution has a bump for
        each :math:`r`. Kuonen's rule of thumb: the plain approximation fails when the outlier
        lies beyond about 3 interquartile ranges from the quartiles. For the Daniels and Young
        (1991) data the mixture is 10 to 100 times closer to the exact bootstrap cdf.

        Parameters
        ----------
        x : array_like
            The sample, one-dimensional, at least 3 points.
        outlier : int, optional
            The index :math:`j` of the outlier. By default the point farthest from the median.
        tail_tol : float, optional
            Keep :math:`r` up to the first with :math:`P(f_j^*>r)<` ``tail_tol``, and
            renormalize the weights. Default ``1e-10``, which keeps all :math:`r` for
            :math:`n\le10` and about 12 components for any larger :math:`n`; ``0`` keeps all.

        Returns
        -------
        MixtureSaddlePointApprox
            The approximation of the bootstrap distribution of the mean.

        Examples
        --------
        >>> import spapprox as spa
        >>> x = [-0.4621, -0.4608, -0.4492, -0.3830, -0.3109, -0.2282, -0.0896, 0.0927,
        ...      0.2183, 2.0723]
        >>> approx = spa.MixtureSaddlePointApprox.from_bootstrap_outlier(x)
        >>> round(float(approx.cdf(-0.2)), 3)  # exact 0.232, plain approximation 0.208
        0.232

        See ``examples/example_bootstrap_outlier.py``.

        References
        ----------
        [1] Kuonen (2001) - Computer-intensive statistical methods: saddlepoint approximations
            with applications in bootstrap and robust inference, EPFL thesis 2449, section 5.2
        [2] Daniels, Young (1991) - Saddlepoint approximation for the studentized mean, with an
            application to the bootstrap
        """
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or x.size < 3:
            raise ValueError("x should be one-dimensional with at least 3 points")
        if not np.all(np.isfinite(x)):
            raise ValueError("x should be finite")
        n = x.size
        if outlier is None:
            j = int(np.argmax(np.abs(x - np.median(x))))
        else:
            if isinstance(outlier, bool) or not isinstance(outlier, (int, np.integer)):
                raise ValueError("outlier should be an integer index")
            if not -n <= outlier < n:
                raise ValueError(f"outlier index {outlier} out of range for {n} points")
            j = int(outlier) % n
        if not 0 <= tail_tol < 1:
            raise ValueError("tail_tol should be in [0, 1)")
        xj, rest = x[j], np.delete(x, j)
        r = np.arange(n + 1)
        pmf = sps.binom.pmf(r, n, 1 / n)
        r_max = n if tail_tol == 0 else int(np.argmax(sps.binom.sf(r, n, 1 / n) < tail_tol))
        pmf = pmf[: r_max + 1] / pmf[: r_max + 1].sum()
        K_rest = univariate_empirical(rest)
        components = [
            univariate_sample_mean(K_rest, n - k) * ((n - k) / n) + k * xj / n
            for k in range(min(r_max, n - 1) + 1)
        ]
        atoms = {float(xj): float(pmf[n])} if r_max == n else None
        return cls(components, pmf[: len(components)], atoms=atoms)

    @classmethod
    def from_gaussian_copula(
        cls, exposures, pd, loadings, factor_corr=None, nodes=None, prune=1e-14
    ):
        r"""
        The loss :math:`L=\sum_iv_iD_i` of a credit portfolio in the Gaussian copula default
        model, as a mixture over the systematic factors.

        Obligor :math:`i` defaults when its credit variable
        :math:`Y_i=\gamma_iZ_i+\sum_mw_{im}X_m` crosses a threshold, with independent standard
        normal :math:`Z_i` and systematic factors :math:`X\sim N(0,\Omega)`, and
        :math:`\gamma_i^2=1-w_i^\top\Omega w_i`, so that :math:`Y_i` is standard normal. Given
        :math:`X=x` the defaults are independent with probabilities

        .. math::
            p_i(x) = \Phi\Big(\frac{\Phi^{-1}(p_i)+w_i^\top x}{\gamma_i}\Big),

        Kwok and Zheng (2018), (5.14) and (5.35), and the conditional loss is
        :func:`~spapprox.bernoulli_portfolio`. Averaging over quadrature nodes :math:`x_k` of
        the factors with weights :math:`p_k`, (5.37), the loss is the mixture of these
        conditional losses. The VaR and ES contributions of the obligors, (5.40) and (5.42)
        (Huang et al., 2007), follow from :meth:`var_contributions` and
        :meth:`es_contributions`, whose tilted means
        (:func:`~spapprox.bernoulli_portfolio_tilted_mean`) are stored on the mixture as
        ``tilted_mean``.

        The nodes are a tensor grid of Gauss-Hermite nodes, one rule per factor, transformed
        to :math:`N(0,\Omega)` by a Cholesky factor. Nodes with a relative weight below
        ``prune`` are dropped. For more than three factors pass nodes of your own, e.g., quasi
        Monte Carlo points with equal weights.

        Parameters
        ----------
        exposures : array_like
            The exposures :math:`v_i>0`, shape ``(n,)``.
        pd : array_like
            The unconditional default probabilities :math:`p_i\in[0,1]`, shape ``(n,)``.
        loadings : array_like
            The factor loadings :math:`w_{im}`, shape ``(n, M)``, or ``(n,)`` for one factor,
            with :math:`w_i^\top\Omega w_i<1`.
        factor_corr : array_like, optional
            The correlation matrix :math:`\Omega` of the factors, shape ``(M, M)``. Default:
            independent factors.
        nodes : int or tuple, optional
            The number of Gauss-Hermite nodes per factor, default 64, 24 and 12 for one, two
            and three factors; or a pair ``(points, weights)`` of points of the standard
            normal factors, shape ``(K, M)`` (before the correlation is applied), and positive
            weights, shape ``(K,)``.
        prune : float, optional
            Nodes whose weight is below ``prune`` times the total weight are dropped, and the
            weights renormalized. Default 1e-14.

        Returns
        -------
        MixtureSaddlePointApprox
            The mixture, with attributes ``tilted_mean`` (one tuple per node),
            ``factor_nodes`` (the nodes :math:`x_k`, shape ``(K, M)``) and
            ``conditional_pd`` (the :math:`p_i(x_k)`, shape ``(K, n)``).

        Examples
        --------
        Two sectors of ten obligors, each loading on its own factor, the factors correlated:

        >>> import numpy as np
        >>> import spapprox as spa
        >>> W = np.kron(np.eye(2), np.full((10, 1), 0.5))
        >>> approx = spa.MixtureSaddlePointApprox.from_gaussian_copula(
        ...     np.ones(20), np.full(20, 0.02), W, factor_corr=[[1, 0.3], [0.3, 1]]
        ... )
        >>> round(approx.mean, 6)  # sum_i v_i p_i
        0.4
        >>> float(approx.ppf(0.99, delta=1))  # exact 3
        3.0

        See ``examples/example_gaussian_copula.py``.

        References
        ----------
        [1] Kwok, Zheng (2018) - Saddlepoint Approximation Methods in Financial Engineering,
            Sections 5.1.2 and 5.2.3

        [2] Huang, Oosterlee, van der Weide (2007) - Higher-order saddlepoint approximations
            in the Vasicek portfolio credit loss model. Journal of Computational Finance.

        [3] Li (2000) - On default correlation: a copula function approach. Journal of Fixed
            Income.
        """
        v, p = _bernoulli_portfolio_inputs(exposures, pd)
        W = np.asarray(loadings, dtype=float)
        W = W.reshape(-1, 1) if W.ndim == 1 else W
        if W.ndim != 2 or W.shape[0] != v.size:
            raise ValueError(f"loadings should have shape ({v.size}, M)")
        M = W.shape[1]
        omega = np.eye(M) if factor_corr is None else np.asarray(factor_corr, dtype=float)
        if omega.shape != (M, M) or not np.allclose(omega, omega.T):
            raise ValueError(f"factor_corr should be a symmetric matrix of shape ({M}, {M})")
        if not np.allclose(np.diag(omega), 1):
            raise ValueError("factor_corr should have a unit diagonal")
        try:
            chol = np.linalg.cholesky(omega)
        except np.linalg.LinAlgError:
            raise ValueError("factor_corr should be positive definite") from None
        gamma2 = 1 - np.einsum("im,mk,ik->i", W, omega, W)
        if not np.all(gamma2 > 0):
            raise ValueError("The systematic variance w_i' Omega w_i should be below one")
        if nodes is None:
            if M > 3:
                raise ValueError("Pass nodes for more than three factors")
            nodes = {1: 64, 2: 24, 3: 12}[M]
        if isinstance(nodes, (int, np.integer)):
            z, wz = np.polynomial.hermite_e.hermegauss(int(nodes))
            points = np.array(list(itertools.product(z, repeat=M)))
            weights = np.prod(list(itertools.product(wz, repeat=M)), axis=1)
        else:
            points, weights = (np.asarray(a, dtype=float) for a in nodes)
            points = points.reshape(-1, 1) if points.ndim == 1 else points
            if points.shape[1] != M or weights.shape != (points.shape[0],):
                raise ValueError(f"nodes should be points of shape (K, {M}) and K weights")
            if not np.all(weights > 0):
                raise ValueError("The weights of the nodes should be positive")
        weights = weights / weights.sum()
        keep = weights > prune
        points, weights = points[keep], weights[keep] / weights[keep].sum()
        x = points @ chol.T
        with np.errstate(divide="ignore"):
            pz = sps.norm.cdf((sps.norm.ppf(p) + x @ W.T) / np.sqrt(gamma2))
        mix = cls([bernoulli_portfolio(v, pk) for pk in pz], weights)
        mix.tilted_mean = [bernoulli_portfolio_tilted_mean(v, pk) for pk in pz]
        mix.factor_nodes, mix.conditional_pd = x, pz
        mix._bernoulli_exposures = v
        # All components share their exposures: solve their saddle points in one go
        mix._batch_saddle_points = functools.partial(_bernoulli_portfolio_saddle_points, v, pz)
        mix._seed_supports(_bernoulli_portfolio_support(v, pz))
        mix._batch_derivatives = functools.partial(_bernoulli_portfolio_derivatives, v, pz)
        mix._batch_size_biased = lambda keep: (
            functools.partial(_bernoulli_portfolio_saddle_points, v, pz[keep], size_biased=True),
            functools.partial(_bernoulli_portfolio_support, v, pz[keep], size_biased=True),
        )
        return mix

    def _seed_supports(self, supports):
        """Store the exact supports ``(lo, hi)`` of the components, for :meth:`_support`."""
        for c, lo, hi in zip(self.components, *supports):
            c._mixture_support_cache = (float(lo), float(hi))

    @classmethod
    def from_vasicek(cls, exposures, pd, rho, nodes=64, prune=1e-14):
        r"""
        The loss of a credit portfolio in the Vasicek one-factor model: obligor :math:`i`
        defaults when :math:`\sqrt{\rho_i}X+\sqrt{1-\rho_i}Z_i<\Phi^{-1}(p_i)`, with asset
        correlation :math:`\rho_i`. This is :meth:`from_gaussian_copula` with the loadings
        :math:`\sqrt{\rho_i}`; see there.

        Parameters
        ----------
        exposures, pd
            As for :meth:`from_gaussian_copula`.
        rho : float or array_like
            The asset correlations :math:`\rho_i\in[0,1)`, a scalar or shape ``(n,)``.
        nodes, prune
            As for :meth:`from_gaussian_copula`.

        Examples
        --------
        Kwok and Zheng (2018), Table 5.1:

        >>> import numpy as np
        >>> import spapprox as spa
        >>> v = np.repeat([1, 4, 9, 16, 25], 20)
        >>> approx = spa.MixtureSaddlePointApprox.from_vasicek(v, np.full(100, 0.01), 0.5)
        >>> float(approx.ppf(0.99, delta=1))  # Kwok and Zheng: 194.47, continuous
        195.0
        """
        v, p = _bernoulli_portfolio_inputs(exposures, pd)
        rho = np.broadcast_to(np.asarray(rho, dtype=float), v.shape)
        if not np.all((rho >= 0) & (rho < 1)):
            raise ValueError("rho should lie in [0, 1)")
        return cls.from_gaussian_copula(v, p, np.sqrt(rho), nodes=nodes, prune=prune)

    @staticmethod
    def _support(c):
        r"""
        Estimated support ``(lo, hi)`` of a component: :math:`K'(t)` at the ends of the domain,
        or at :math:`t=\pm10^6/\sigma` where the domain is unbounded. Cached on the component.
        """
        if hasattr(c, "_mixture_support_cache"):
            return c._mixture_support_cache
        cgf = c.cgf
        dom = cgf.domain.mul(1 / cgf.scale)
        sd = float(np.sqrt(cgf.d2K0))
        ends = []
        for side, bounds in ((-1, (dom.g, dom.ge)), (1, (dom.l, dom.le))):
            b = [float(v) for v in bounds if v is not None and np.isfinite(v)]
            if b:
                t = max(b) if side < 0 else min(b)
                t = t - side * 1e-9 * max(1.0, abs(t))
            else:
                t = side * 1e6 / sd
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                v = float(cgf.dK(t))
            ends.append(v if np.isfinite(v) else side * np.inf)
        if not ends[0] <= float(cgf.dK0) <= ends[1]:
            ends = [-np.inf, np.inf]  # implausible estimate: evaluate everywhere
        c._mixture_support_cache = tuple(ends)
        return c._mixture_support_cache

    def _mix(self, x, method, below, above, **kwargs):
        """
        ``sum_i p_i component_i.method(x)``, with ``below``/``above`` (scalars, or callables of
        the component) outside the support of a component.
        """
        flat = x.reshape(-1)
        total = np.zeros(flat.shape)
        # The saddle points, warm started across the components; the lattice cdf solves the
        # saddle point equation at the continuity corrected point
        offset = 0.0
        if method == "cdf" and kwargs.get("delta") is not None:
            offset = _saddle_point_offset("lower", kwargs["delta"], kwargs.get("correction") or 2)
        saddle_points = self._component_saddle_points(flat + offset)
        batched = self._batched_cdf(saddle_points, **kwargs) if method == "cdf" else None
        for k, (p, c, tk) in enumerate(zip(self.weights, self.components, saddle_points)):
            lo, hi = self._support(c)
            b = below(c) if callable(below) else below
            a = above(c) if callable(above) else above
            # At a bound of the support there is no saddle point: the value is the limit there
            val = np.where(flat <= lo, b, a).astype(float)
            inside = (flat >= lo) & (flat <= hi)
            by_t = inside & np.isfinite(tk)
            by_x = inside & ~by_t & (flat > lo) & (flat < hi)  # where the solver failed
            if batched is not None:
                done = by_t & np.isfinite(batched[k])
                val[done] = batched[k][done]
                by_t = by_t & ~done
            if np.any(by_t):
                v = getattr(c, method)(t=tk[by_t], **kwargs)
                val[by_t] = np.asarray(v, dtype=float).reshape(-1)
            if np.any(by_x):
                v = getattr(c, method)(x=flat[by_x], **kwargs)
                val[by_x] = np.asarray(v, dtype=float).reshape(-1)
            total += p * val
        return total.reshape(x.shape)

    def _batched_cdf(
        self, saddle_points, order=1, delta=None, correction=None, derivatives=None, **kwargs
    ):
        r"""
        The Lugannani-Rice cdfs of all components at their saddle points at once, shape
        ``(components, points)``, for a mixture whose components share their structure, from
        ``_batch_derivatives`` (the Bernoulli portfolios of :meth:`from_gaussian_copula`).
        It is what each component's ``cdf(t=...)`` computes (also with ``tail="upper"``), the
        interpolation around
        :math:`t=0` included (:meth:`UnivariateSaddlePointApprox._interpolate_cdf_near_zero`
        and, for order 2, :meth:`UnivariateSaddlePointApprox._interpolate_near_zero_poly`),
        but for all components in one go. ``None`` for other options (e.g.,
        ``backend="BN"``) or without ``_batch_derivatives``. ``derivatives`` replaces
        ``_batch_derivatives``, for other cgfs of the same structure, see
        :meth:`_batched_gordy_parts`.
        """
        if derivatives is None:
            derivatives = getattr(self, "_batch_derivatives", None)
        if derivatives is None or kwargs.get("backend", "LR") != "LR":
            return None
        if set(kwargs) - {"backend", "tail"} or order not in (1, 2):
            return None
        tail = kwargs.get("tail", "lower")
        correction = _check_correction(correction, delta)
        T = np.asarray(saddle_points, dtype=float)
        lattice = (delta, correction)

        def lr(t):
            Kt, X, d2Kt, _, _ = derivatives(t)
            return _lugannani_rice(X, t, Kt, d2Kt, *lattice, tail)

        def term(t):
            Kt, X, d2Kt, d3Kt, d4Kt = derivatives(t)
            return _cdf_order2_term(X, t, Kt, d2Kt, d3Kt, d4Kt, *lattice)

        with np.errstate(all="ignore"):
            _, _, d2K0, d3K0, _ = (d[:, 0] for d in derivatives(np.zeros((T.shape[0], 1))))
            rho3 = d3K0 / np.power(d2K0, 3 / 2)
            UA = UnivariateSaddlePointApprox

            def width(w):  # as UnivariateSaddlePointApprox._singular_width
                return (w / np.sqrt(d2K0) / np.maximum(1.0, np.abs(rho3)))[:, None]

            # Order 1: the quadratic through t = -h, 0 (the limit), h
            h = width(UA._cdf_singular_width)
            limit = rho3 / 6
            if delta is not None and correction == 1:
                limit = limit - delta / 2 / np.sqrt(d2K0)
            limit = (1 / 2 + limit / np.sqrt(2 * np.pi))[:, None]
            if tail == "upper":
                limit = 1 - limit
            fm, fp = (lr(s * h) for s in (-1, 1))
            quad = limit + (fp - fm) / (2 * h) * T + (fp - 2 * limit + fm) / (2 * h**2) * T**2
            y = np.where(np.abs(T) < h, quad, lr(T))
            if order == 2:
                # the cubic through t = -2h, -h, h, 2h
                h = width(UA._pe_singular_width)
                nodes = np.array([-2.0, -1.0, 1.0, 2.0])
                values = np.concatenate([term(s * h) for s in nodes], axis=1)
                coef = np.polyfit(nodes, values.T, 3)
                coef[:, ~np.all(np.isfinite(values), axis=1)] = np.nan
                s = T / h
                cubic = ((coef[0][:, None] * s + coef[1][:, None]) * s + coef[2][:, None]) * s
                cubic = cubic + coef[3][:, None]
                sign = 1 if tail == "lower" else -1
                y = y - sign * np.where(np.abs(T) < 2 * h, cubic, term(T))
        return y

    @staticmethod
    def _out(y, wrapper, fillna):
        y = np.where(np.isnan(y), fillna, y)
        return float(y) if y.ndim == 0 else wrapper.wrap(y)

    def pdf(self, x, normalize_pdf=True, fillna=np.nan, **solver_kwargs):
        r"""
        Density of the continuous part, :math:`\sum_ip_i\hat f_i(x)`; atoms are left out.

        Parameters
        ----------
        x : array_like
            Points at which to evaluate.
        normalize_pdf : bool, optional
            Normalize each component's density, see :meth:`UnivariateSaddlePointApprox.pdf`.
        fillna : float, optional
            The value to replace NaNs with.
        **solver_kwargs
            Passed on to the components' ``pdf``.
        """
        wrapper = PandasWrapper(x)
        x = np.asarray(x, dtype=float)
        y = self._mix(x, "pdf", 0.0, 0.0, normalize_pdf=normalize_pdf, **solver_kwargs)
        return self._out(y, wrapper, fillna)

    def cdf(self, x, fillna=np.nan, tail="lower", **kwargs):
        r"""
        :math:`\sum_ip_i\hat F_i(x)+\sum_jq_j1_{a_j\le x}`, or for ``tail="upper"`` the
        survival function :math:`\sum_ip_i\hat S_i(x)+\sum_jq_j1_{a_j>x}`, with
        :math:`\hat S_i` the components' upper tails, see
        :meth:`UnivariateSaddlePointApprox.cdf`. Computed directly, without subtracting from
        one, it keeps its relative accuracy far in the upper tail, where one minus the cdf is
        lost to rounding below about 1e-16.

        Parameters
        ----------
        x : array_like
            Points at which to evaluate.
        fillna : float, optional
            The value to replace NaNs with.
        tail : str, optional
            ``"lower"`` (default) for :math:`P(X\leq x)`, or ``"upper"`` for :math:`P(X>x)`.
        **kwargs
            Passed on to the components' ``cdf``, e.g., ``backend``, ``order`` or ``delta``.
        """
        if tail not in ("lower", "upper"):
            raise ValueError("tail should be 'lower' or 'upper'")
        wrapper = PandasWrapper(x)
        x = np.asarray(x, dtype=float)
        if tail == "lower":
            y = self._mix(x, "cdf", 0.0, 1.0, **kwargs)
        else:
            y = self._mix(x, "cdf", 1.0, 0.0, tail="upper", **kwargs)
        for a, q in self.atoms.items():
            y = y + q * ((x >= a) if tail == "lower" else (x < a))
        return self._out(y, wrapper, fillna)

    @property
    def mean(self):
        """The mean, from the components' cumulants and the atoms."""
        return float(
            sum(p * c.cgf.dK0 for p, c in zip(self.weights, self.components))
            + sum(a * q for a, q in self.atoms.items())
        )

    @property
    def variance(self):
        """The variance, by the law of total variance."""
        second = sum(
            p * (c.cgf.d2K0 + c.cgf.dK0**2) for p, c in zip(self.weights, self.components)
        ) + sum(a**2 * q for a, q in self.atoms.items())
        return float(second - self.mean**2)

    def ppf(self, q, fillna=np.nan, xtol=1e-10, delta=None, correction=None, **kwargs):
        r"""
        Inverse of :meth:`cdf`, by Brent's method on a bracket that is widened from the mean
        in steps of the standard deviation. Inside the jump of an atom the quantile is the
        atom.

        With ``delta``, the smallest lattice point :math:`v` with :math:`F(v)\geq q` under the
        lattice :meth:`cdf`, as :meth:`UnivariateSaddlePointApprox.ppf` does. The lattice is
        anchored at the smallest finite lower bound of the supports of the components (and
        the atoms); the search starts from the continuous quantile.

        Parameters
        ----------
        q : array_like
            Probabilities, in :math:`(0, 1)`.
        fillna : float, optional
            The value to replace NaNs with.
        xtol : float, optional
            Absolute tolerance on the quantile.
        delta : float, optional
            Span of a lattice, see above.
        correction : int, optional
            Continuity correction of the lattice cdf, only with ``delta``.
        **kwargs
            Passed on to :meth:`cdf`.
        """
        wrapper = PandasWrapper(q)
        q = np.asarray(q, dtype=float)
        if np.any((q <= 0) | (q >= 1)):
            raise ValueError("q must lie in (0, 1)")
        if delta is not None:
            y = self._lattice_ppf(q.reshape(-1), xtol, delta, correction, **kwargs)
            return self._out(y.reshape(q.shape), wrapper, fillna)
        if correction is not None:
            raise ValueError("correction requires delta")

        def F(x):
            return float(self.cdf(x, **kwargs))

        c, width = self.mean, np.sqrt(max(self.variance, 0.0)) or 1.0
        y = np.full(q.size, np.nan)
        for k, qq in enumerate(q.reshape(-1)):
            a, b, fa, fb = c, c, F(c), F(c)
            for i in range(64):
                if fa < qq <= fb:
                    break
                if fa >= qq:
                    a = c - width * 2**i
                    fa = F(a)
                if fb < qq:
                    b = c + width * 2**i
                    fb = F(b)
            if not (np.isfinite(fa) and np.isfinite(fb) and fa < qq <= fb):
                continue
            if fb == qq:
                y[k] = b
            else:
                y[k] = spo.brentq(lambda x: F(x) - qq, a, b, xtol=xtol)
        return self._out(y.reshape(q.shape), wrapper, fillna)

    def _lattice_ppf(self, q, xtol, delta, correction, max_steps=100000, **kwargs):
        """The lattice quantiles of :meth:`ppf` at the 1-d ``q``."""
        if not delta > 0:
            raise ValueError("delta must be positive")
        a = self._lattice_anchor()
        lattice = {"delta": delta, "correction": correction, **kwargs}

        def F(x):
            return float(self.cdf(x, **lattice))

        # The continuous quantile only starts the search: a fraction of the span is enough
        y = np.asarray(self.ppf(q, xtol=max(xtol, delta / 4), **kwargs), dtype=float)
        out = np.full(q.shape, np.nan)
        for k, (qq, x) in enumerate(zip(q, y)):
            if not np.isfinite(x):
                continue
            v = a + delta * max(np.ceil((x - a) / delta - 1e-9), 0)
            for _ in range(max_steps):
                if F(v) >= qq:
                    break
                v += delta
            for _ in range(max_steps):
                if v - delta < a - delta / 2 or F(v - delta) < qq:
                    break
                v -= delta
            out[k] = v
        return out

    def partial_expectation(self, x, tail="lower", fillna=np.nan, **kwargs):
        r"""
        :math:`\mathbb{E}[X1_{X\le x}]` (``tail="lower"``) or :math:`\mathbb{E}[X1_{X>x}]`
        (``tail="upper"``), the components' partial expectations, see
        :meth:`UnivariateSaddlePointApprox.partial_expectation`, mixed, plus the atoms.

        Parameters
        ----------
        x : array_like
            Points at which to evaluate.
        tail : str, optional
            ``"lower"`` (default) or ``"upper"``.
        fillna : float, optional
            The value to replace NaNs with.
        **kwargs
            Passed on to the components' ``partial_expectation``, e.g., ``backend``.
        """
        if tail not in ("lower", "upper"):
            raise ValueError("tail should be 'lower' or 'upper'")
        wrapper = PandasWrapper(x)
        x = np.asarray(x, dtype=float)

        def mean(c):
            return float(c.cgf.dK0)

        below, above = (0.0, mean) if tail == "lower" else (mean, 0.0)
        y = self._mix(x, "partial_expectation", below, above, tail=tail, **kwargs)
        for a, q in self.atoms.items():
            y = y + a * q * ((x >= a) if tail == "lower" else (x < a))
        return self._out(y, wrapper, fillna)

    def expected_shortfall(
        self,
        q,
        tail="upper",
        backend="Martin",
        order=1,
        fillna=np.nan,
        delta=None,
        correction=None,
        **kwargs,
    ):
        r"""
        Expected shortfall at level ``q``, with :math:`v=F^{-1}(q)` from :meth:`ppf`. To allow
        for atoms (Acerbi and Tasche, 2002),

        .. math::
            \text{ES}_q = \frac{\mathbb{E}[X1_{X>v}] + v(F(v)-q)}{1-q}

        for ``tail="upper"``, and
        :math:`\text{ES}_q=(\mathbb{E}[X1_{X\le v}]-v(F(v)-q))/q` for ``tail="lower"``. Without
        an atom at :math:`v`, :math:`F(v)=q` and these are the usual tail means.

        ``backend="Gordy"`` takes the tail mean of a nonnegative loss from the tail
        probability of its size-biased version :math:`\tilde X`,
        :math:`\mathbb{E}[X1_{X>x}]=\mu P(\tilde X>x)`, as
        :meth:`UnivariateSaddlePointApprox.expected_shortfall` does. The size-biased version
        of the mixture is the mixture of the size-biased components (and atoms), with weights
        :math:`p_i\mu_i/\mu`. Being a tail probability, it also works for a lattice loss: with
        ``delta``, :math:`v` is the lattice quantile of :meth:`ppf` and the expected shortfall
        is the coherent one, Kwok and Zheng (2018), (5.23),

        .. math::
            \text{ES}_q = \frac{\mu P(\tilde X\geq v)-v\big(q-P(X<v)\big)}{1-q},

        with both probabilities from the lattice :meth:`cdf`. It equals the sum of the
        coherent contributions of :meth:`es_contributions` with ``q`` and ``delta``.

        Parameters
        ----------
        q : array_like
            The levels, in :math:`(0, 1)`.
        tail : str, optional
            ``"upper"`` (default, :math:`X` a loss) or ``"lower"``.
        backend : str, optional
            ``"Martin"`` (default) or ``"BW"``, for the partial expectation, see
            :meth:`UnivariateSaddlePointApprox.partial_expectation`, or ``"Gordy"``, see above.
        order : int, optional
            1 (default) or 2, for the quantile and the partial expectation. The second order
            is often much more accurate in the tail: for compound Poisson-gamma losses with
            mean count 1, about 0.5% against 3% for the first.
        fillna : float, optional
            The value to replace NaNs with.
        delta : float, optional
            Span of a lattice loss, only with ``backend="Gordy"``, see above and :meth:`ppf`.
        correction : int, optional
            Continuity correction of the lattice cdf, only with ``delta``.
        **kwargs
            Passed on to :meth:`ppf` and :meth:`cdf`.

        References
        ----------
        [1] Acerbi, Tasche (2002) - On the coherence of expected shortfall

        [2] Gordy (2004) - Saddlepoint approximation. In: Gundlach, Lehrbass (eds.),
            CreditRisk+ in the Banking Industry.

        [3] Kwok, Zheng (2018) - Saddlepoint Approximation Methods in Financial Engineering,
            Section 5.2.
        """
        if tail not in ("lower", "upper"):
            raise ValueError("tail should be 'lower' or 'upper'")
        if (delta is not None or correction is not None) and backend != "Gordy":
            raise ValueError("delta and correction require backend='Gordy'")
        wrapper = PandasWrapper(q)
        qa = np.asarray(q, dtype=float)
        if backend == "Gordy":
            if tail != "upper":
                raise ValueError("backend='Gordy' requires tail='upper'")
            y = self._expected_shortfall_gordy(qa, order, delta, correction, **kwargs)
            return self._out(np.asarray(y), wrapper, fillna)
        v = np.asarray(self.ppf(qa, order=order, **kwargs), dtype=float)
        F = np.asarray(self.cdf(v, order=order, **kwargs), dtype=float)
        pe = self.partial_expectation(v, tail=tail, backend=backend, order=order)
        pe = np.asarray(pe, dtype=float)
        if tail == "upper":
            y = (pe + v * (F - qa)) / (1 - qa)
        else:
            y = (pe - v * (F - qa)) / qa
        return self._out(np.asarray(y), wrapper, fillna)

    def _expected_shortfall_gordy(self, q, order, delta, correction, **kwargs):
        """The expected shortfall of :meth:`expected_shortfall` with ``backend="Gordy"``."""
        mu, sb = self.mean, self._size_biased_mixture
        if delta is None:
            v = np.asarray(self.ppf(q, order=order, **kwargs), dtype=float)
            F = np.asarray(self.cdf(v, order=order, **kwargs), dtype=float)
            upper = mu * np.asarray(sb.cdf(v, order=order, tail="upper", **kwargs), dtype=float)
            return (upper + v * (F - q)) / (1 - q)
        lattice = {"delta": delta, "correction": correction, "order": order, **kwargs}
        v = np.asarray(self.ppf(q, **lattice), dtype=float)
        below = np.atleast_1d(v - delta)
        # Below the support P(X < v) = 0 and P(X~ >= v) = 1; the cdfs need not be defined there
        inside = below >= self._lattice_anchor()
        F, tail = np.zeros(below.shape), np.ones(below.shape)
        if np.any(inside):
            F[inside] = np.asarray(self.cdf(below[inside], **lattice), dtype=float).reshape(-1)
            sb_sf = sb.cdf(below[inside], tail="upper", **lattice)
            tail[inside] = np.asarray(sb_sf, dtype=float).reshape(-1)
        F, tail = F.reshape(v.shape), tail.reshape(v.shape)
        return (mu * tail - v * (q - F)) / (1 - q)

    @property
    def _size_biased_mixture(self):
        r"""
        The size-biased version of a nonnegative mixture, see :func:`~spapprox.size_biased`:
        the mixture of the size-biased components and atoms, with weights
        :math:`p_i\mu_i/\mu`. Components and atoms with mean zero drop out.
        """
        if hasattr(self, "_size_biased_mixture_cache"):
            return self._size_biased_mixture_cache
        mu = self.mean
        means = np.array([float(c.cgf.dK0) for c in self.components])
        if not mu > 0 or np.any(means < 0) or any(a < 0 for a in self.atoms):
            raise ValueError("backend='Gordy' requires a nonnegative loss with a positive mean")
        keep = np.flatnonzero(means > 0)
        sb = MixtureSaddlePointApprox(
            [self.components[k]._size_biased_approx for k in keep],
            self.weights[keep] * means[keep] / mu,
            atoms={a: q * a / mu for a, q in self.atoms.items() if a > 0},
        )
        if hasattr(self, "_batch_size_biased"):
            sb._batch_saddle_points, supports = self._batch_size_biased(keep)
            sb._seed_supports(supports())
        self._size_biased_mixture_cache = sb
        return sb

    def _lattice_anchor(self):
        """The smallest finite lower bound of the supports of the components and atoms."""
        bounds = [self._support(c)[0] for c in self.components] + list(self.atoms)
        bounds = [b for b in bounds if np.isfinite(b)]
        if not bounds:
            raise ValueError("A lattice needs a component or atom with a finite lower bound")
        return min(bounds)

    def _component_saddle_points(self, points, **solver_kwargs):
        r"""
        The saddle points of every component at ``points`` (1-d), NaN outside its support.

        Far from its mean a component's root search from :math:`t=0` can take seconds, e.g., at
        the outer nodes of a factor. The saddle point moves smoothly with the component,
        though: so the components are solved in the order of their means, from the one closest
        to the points outwards, each search starting at the saddle point of its neighbour.
        """
        if hasattr(self, "_batch_saddle_points") and not solver_kwargs:
            return self._batched_component_saddle_points(points)
        means = np.array([float(c.cgf.dK0) for c in self.components])
        rank = np.argsort(means)
        start = int(np.argmin(np.abs(means[rank] - np.median(points))))
        ts = [None] * len(self.components)
        for path in (rank[start:], rank[: start + 1][::-1]):
            prev = None
            for k in path:
                c = self.components[k]
                if ts[k] is None:
                    lo, hi = self._support(c)
                    t = np.full(points.shape, np.nan)
                    inside = (points > lo) & (points < hi)
                    if np.any(inside):
                        t0 = None if prev is None else np.nan_to_num(prev[inside])
                        t[inside] = np.asarray(
                            c._dK_inv(points[inside], t0=t0, **solver_kwargs), dtype=float
                        ).reshape(-1)
                    ts[k] = t
                prev = ts[k]
        return ts

    def _batched_component_saddle_points(self, points):
        r"""
        :meth:`_component_saddle_points` from the batched solver ``_batch_saddle_points`` of a
        mixture whose components share their structure, e.g., the Bernoulli portfolios of
        :meth:`from_gaussian_copula`. Points it leaves unsolved inside the support of a
        component go to that component's own solver.
        """
        with np.errstate(all="ignore"):
            T = np.asarray(self._batch_saddle_points(points), dtype=float)
        ts = []
        for c, t in zip(self.components, T):
            lo, hi = self._support(c)
            inside = (points > lo) & (points < hi)
            t = np.where(inside, t, np.nan)
            missing = inside & np.isnan(t)
            if np.any(missing):
                t[missing] = np.asarray(c._dK_inv(points[missing]), dtype=float).reshape(-1)
            ts.append(t)
        return ts

    def _batched_gordy_parts(self, xs, order, delta, correction, max_entries=4_000_000):
        r"""
        The parts of :meth:`es_contributions` with ``backend="Gordy"`` for all components at
        once, for the Bernoulli portfolios of :meth:`from_gaussian_copula`: the tail
        probabilities :math:`P_k(L\geq x)`, shape ``(components, points)``, the tail
        expectations :math:`\mathbb{E}_k[v_iD_i1_{L\geq x}]=v_ip_{ki}\tilde P_{ki}(L\geq x)`,
        shape ``(components, points, obligors)``, and where all of these came out, shape
        ``(components, points)`` (elsewhere the caller takes the component's own path).
        ``None`` for other mixtures.

        Under the measure tilted by :math:`v_iD_i`, obligor :math:`i` defaults for sure and the
        others as before, so :math:`\tilde P_{ki}` is the tail of the Bernoulli portfolio
        with :math:`p_{ki}` set to 1. All these portfolios share their exposures, so their
        saddle points and Lugannani-Rice tails come from the batched solver and
        :meth:`_batched_cdf`, in blocks of at most ``max_entries`` default probabilities.
        This is what the components' ``_es_contributions_gordy`` computes, one solve per
        component and obligor, except that the fourth derivative is exact here (for
        ``order=2``).
        """
        v = getattr(self, "_bernoulli_exposures", None)
        if v is None:
            return None
        pz = self.conditional_pd
        nk, n = pz.shape
        lattice = {"order": order, "tail": "upper"}
        if delta is not None:
            lattice.update(delta=delta, correction=correction)
        below = xs - delta if delta is not None else xs
        shift = 0.0 if delta is None else (delta if correction == 1 else delta / 2)
        points = below + shift

        def tails(pd):  # P(L >= x) of the portfolios with default probabilities pd
            lo = _bernoulli_portfolio_support(v, pd)[0]
            with np.errstate(all="ignore"):
                T = _bernoulli_portfolio_saddle_points(v, pd, points)
                derivatives = functools.partial(_bernoulli_portfolio_derivatives, v, pd)
                y = self._batched_cdf(T, derivatives=derivatives, **lattice)
            # Below the support the tail is 1; points the solver left unsolved stay NaN
            return np.where(below[None, :] < lo[:, None], 1.0, y)

        p = tails(pz)
        num = np.empty((nk, xs.size, n))
        block = max(1, max_entries // max(1, nk * n))
        for start in range(0, n, block):
            obligors = np.arange(start, min(n, start + block))
            pd = np.repeat(pz[None], obligors.size, axis=0)
            pd[np.arange(obligors.size), :, obligors] = 1.0
            sb = tails(pd.reshape(-1, n)).reshape(obligors.size, nk, xs.size)
            num[:, :, obligors] = np.moveaxis(sb, 0, -1)
        num *= (v * pz)[:, None, :]
        return p, num, np.isfinite(p) & np.all(np.isfinite(num), axis=-1)

    def _check_contribution_inputs(self, tilted_mean, needed):
        """Validate the per-component tilted means of the contributions; no atoms allowed."""
        if self.atoms:
            raise ValueError("Contributions need a mixture without atoms")
        if tilted_mean is None:
            tilted_mean = getattr(self, "tilted_mean", None)
        if tilted_mean is None or len(tilted_mean) != len(self.components):
            raise ValueError("tilted_mean should hold one sequence per component")
        return [_check_tilted_mean(tm, needed) for tm in tilted_mean]

    def var_contributions(
        self,
        x,
        tilted_mean=None,
        order=1,
        normalize_pdf=False,
        delta=None,
        fillna=np.nan,
        **solver_kwargs,
    ):
        r"""
        Saddle point approximation of the VaR contributions :math:`\mathbb{E}[Y_j\mid X=x]`
        in a mixture, e.g., a conditionally independent model averaged over its factor.

        With component densities :math:`\hat f_k` and contributions
        :math:`\hat c_{jk}(x)=\mathbb{E}_k[Y_j\mid X=x]` from
        :meth:`UnivariateSaddlePointApprox.var_contributions`, each at its own saddle point,

        .. math::
            \mathbb{E}[Y_j\mid X=x]
            = \frac{\sum_kp_k\hat f_k(x)\hat c_{jk}(x)}{\sum_kp_k\hat f_k(x)}.

        In the Vasicek model, given the factor :math:`Z=z` the obligors default independently,
        so the conditional loss has an affordable cumulant generating function and tilted
        means; with Gauss-Hermite nodes :math:`z_k` and weights :math:`p_k` the mixture is the
        loss, and the contributions average numerator and density over the factor (Huang et
        al., 2007). See ``examples/example_credit_portfolio_es.py``.

        Parameters
        ----------
        x : array_like
            Values of :math:`X`, e.g., its value at risk.
        tilted_mean : sequence, optional
            One sequence of callables per component: the tilted means :math:`g_{jk}(s)` of
            :math:`Y_j` under component :math:`k`, and their derivatives, as for
            :meth:`UnivariateSaddlePointApprox.var_contributions`. Default: the attribute
            ``tilted_mean`` of the mixture, as set by :meth:`from_gaussian_copula`.
        order : int, optional
            1 (default) or 2, for the contributions and the densities.
        normalize_pdf : bool, optional
            Normalize the component densities, see :meth:`UnivariateSaddlePointApprox.pdf`.
            Default ``False``: normalizing integrates every density, which is slow and fails
            for some lattice components.
        delta : float, optional
            Span of a lattice :math:`X`: the densities become probabilities.
        fillna : float, optional
            The value to replace NaNs with.
        **solver_kwargs
            Passed on to the components' saddle point solvers.

        Returns
        -------
        numpy.ndarray or pandas.DataFrame
            Shape ``(m,)`` for a scalar ``x``, ``(n, m)`` for ``n`` points, a DataFrame with
            the index of ``x`` if that is a pandas Series.

        References
        ----------
        [1] Huang, Oosterlee, van der Weide (2007) - Higher-order saddlepoint approximations
            in the Vasicek portfolio credit loss model. Journal of Computational Finance.

        [2] Martin, Thompson, Browne (2001) - VAR: who contributes and how much? Risk 14(8).
        """
        _check_order(order)
        tilted = self._check_contribution_inputs(tilted_mean, order + 1)
        xs = np.atleast_1d(np.asarray(x, dtype=float))
        c = self._var_contributions(xs, tilted, order, normalize_pdf, delta, **solver_kwargs)
        return _contributions_output(c, x, fillna)

    def _var_contributions(self, xs, tilted, order, normalize_pdf, delta, **solver_kwargs):
        """:meth:`var_contributions` at the 1-d ``xs``, shape ``(n, m)``; inputs validated."""
        num, den = 0.0, np.zeros(xs.shape)
        saddle_points = self._component_saddle_points(xs, **solver_kwargs)
        for w, c, tm, tk in zip(self.weights, self.components, tilted, saddle_points):
            inside = ~np.isnan(tk)  # the density vanishes outside the support
            if not np.any(inside):
                continue
            t = tk[inside]
            f = np.asarray(
                c.pdf(t=t, normalize_pdf=normalize_pdf, delta=delta, order=order), dtype=float
            ).reshape(-1)
            g = c._var_contributions(t, tm, order)
            part = np.zeros((xs.size, g.shape[1]))
            part[inside] = w * f[:, None] * g
            num = num + part
            den[inside] += w * f
        if np.isscalar(num):
            raise ValueError("x lies outside the support of every component")
        with np.errstate(divide="ignore", invalid="ignore"):
            return num / den[:, None]

    def es_contributions(
        self,
        x=None,
        tilted_mean=None,
        tail="upper",
        order=1,
        backend="Martin",
        delta=None,
        correction=None,
        q=None,
        fillna=np.nan,
        **solver_kwargs,
    ):
        r"""
        Saddle point approximation of the expected shortfall contributions
        :math:`\mathbb{E}[Y_j\mid X\geq x]` in a mixture, e.g., a conditionally independent
        model averaged over its factor.

        With the components' tail probabilities :math:`\hat P_k(X\geq x)` and tail
        expectations :math:`\hat E_k[Y_j1_{X\geq x}]`, as in
        :meth:`UnivariateSaddlePointApprox.es_contributions` (both backends, lattice or not),

        .. math::
            \mathbb{E}[Y_j\mid X\geq x]
            = \frac{\sum_kp_k\hat E_k[Y_j1_{X\geq x}]}{\sum_kp_k\hat P_k(X\geq x)},

        and likewise for the lower tail. Below the support of a component its upper tail
        probability is 1 and its tail expectation the mean :math:`g_{jk}(0)`; above, both are 0.
        If the tilted means of each component add up to its :math:`K'`, the contributions add
        up to :math:`\mathbb{E}[X\mid X\geq x]` with the Martin backend.

        Parameters
        ----------
        x : array_like, optional (either x or q must be provided)
            Values of :math:`X`, e.g., its value at risk; lattice points for a lattice.
        tilted_mean : sequence, optional
            One sequence of callables per component, see :meth:`var_contributions`.
        tail, order, backend, delta, correction
            See :meth:`UnivariateSaddlePointApprox.es_contributions`.
        q : array_like, optional
            Levels of the expected shortfall instead of ``x``: the contributions at the value
            at risk :math:`v` of :meth:`ppf`. With ``delta``, :math:`v` is the lattice value at
            risk and the contributions are those to the coherent expected shortfall, which
            splits the atom at :math:`v`, see
            :meth:`UnivariateSaddlePointApprox.es_contributions`:
            :math:`(\mathbb{E}[Y_j1_{X\geq v}]-\mathbb{E}[Y_j\mid X=v](q-P(X<v)))/(1-q)`, with
            the mixture VaR contributions of :meth:`var_contributions`.
        fillna : float, optional
            The value to replace NaNs with.
        **solver_kwargs
            Passed on to the components' saddle point solvers.

        Returns
        -------
        numpy.ndarray or pandas.DataFrame
            Shape ``(m,)`` for a scalar ``x`` or ``q``, ``(n, m)`` for ``n`` points, a
            DataFrame with the index of ``x`` (or ``q``) if that is a pandas Series.

        References
        ----------
        [1] Huang, Oosterlee, van der Weide (2007) - Higher-order saddlepoint approximations
            in the Vasicek portfolio credit loss model. Journal of Computational Finance.

        [2] Kim, Kim (2015) - Saddlepoint methods for conditional expectations with
            applications to risk management. arXiv:1510.01858.
        """
        if (x is None) == (q is None):
            raise ValueError("exactly one of x and q must be provided")
        _check_order(order)
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be either 'lower' or 'upper'")
        if backend not in ("Martin", "Gordy"):
            raise ValueError("backend must be either 'Martin' or 'Gordy'")
        if backend == "Gordy" and tail != "upper":
            raise ValueError("backend='Gordy' requires tail='upper'")
        if delta is not None and not delta > 0:
            raise ValueError("delta must be positive")
        correction = _check_correction(correction, delta)
        tilted = self._check_contribution_inputs(
            tilted_mean, 3 if backend == "Gordy" else order + 1
        )
        given = x
        if q is not None:
            given = q
            levels = np.atleast_1d(np.asarray(q, dtype=float))
            lattice = {} if delta is None else {"delta": delta, "correction": correction}
            x = np.asarray(self.ppf(levels, order=order, **lattice), dtype=float)
        xs = np.atleast_1d(np.asarray(x, dtype=float))
        offset = _saddle_point_offset(tail, delta, correction)
        saddle_points = self._component_saddle_points(xs + offset, **solver_kwargs)
        batched = None
        if backend == "Gordy" and tilted_mean is None and not solver_kwargs:
            batched = self._batched_gordy_parts(xs, order, delta, correction)
        parts, masses = [], []
        for k, (w, c, tm, tk) in enumerate(
            zip(self.weights, self.components, tilted, saddle_points)
        ):
            lo, hi = self._support(c)
            mu = np.asarray(tm[0](np.zeros(1)), dtype=float)[0]
            below = (xs <= lo) if delta is not None else (xs < lo)
            above = xs > hi if delta is not None else xs >= hi
            inside = ~below & ~above
            # Outside the support the tail is all or nothing
            all_in = below if tail == "upper" else above
            p = all_in.astype(float)
            part = all_in[:, None] * mu[None, :]
            rest = inside
            if batched is not None:
                # The batched values where they came out, the component's own path elsewhere
                good = inside & batched[2][k]
                p[good], part[good] = batched[0][k][good], batched[1][k][good]
                rest = inside & ~good
            if np.any(rest):
                args = (tm, tail, order, backend, delta, correction)
                tin = tk[rest]
                tin = None if np.any(np.isnan(tin)) else tin  # e.g. a shifted point outside
                _, pk, nk = c._tail_parts(xs[rest], tin, *args, **solver_kwargs)
                p[rest] = np.asarray(pk, dtype=float).reshape(-1)
                part[rest] = nk
            parts.append(w * part)
            masses.append(w * p)
        den = np.sum(masses, axis=0)
        num = 0.0
        for part, mass in zip(parts, masses):
            # A component without tail mass, e.g., a far node of the factor, adds nothing;
            # there its root searches may fail
            negligible = (mass <= 1e-14 * den)[:, None] & np.isnan(part)
            num = num + np.where(negligible, 0.0, part)
        with np.errstate(divide="ignore", invalid="ignore"):
            if q is None or delta is None:
                c = num / den[:, None]
            else:
                # The coherent contributions: split the atom at the value at risk
                g = self._var_contributions(xs, tilted, order, False, delta, **solver_kwargs)
                lv, P = levels[:, None], den[:, None]
                if tail == "upper":
                    c = (num - g * (lv - (1 - P))) / (1 - lv)
                else:
                    c = (num - g * (P - lv)) / lv
        return _contributions_output(c, given, fillna)


class MultivariateMixtureSaddlePointApprox:
    r"""
    Saddle point approximation of a finite mixture of random vectors, by mixing the joint
    approximations of the components. The multivariate version of
    :class:`MixtureSaddlePointApprox`.

    In component :math:`i`, some coordinates :math:`D_i` can be fixed at known values
    :math:`v_i`, and the others, :math:`C_i`, are a random vector with a joint saddle point
    approximation:

    .. math::
        P(X\le x) = \sum_ip_i 1\{v_i\le x_{D_i}\}\hat F_i(x_{C_i})
        + \sum_jq_j1\{a_j\le x\},

    with point masses (atoms) :math:`q_j` at the points :math:`a_j`, where all coordinates are
    fixed.

    The main use is a vector of compound sums :math:`S_j=Y_{j1}+\cdots+Y_{jN_j}`, e.g., the
    losses of several lines of business. With few expected claims, :math:`S_j=0` has a
    positive probability, which the joint approximation of :func:`~spapprox.compound` smears
    out. :meth:`from_compound` splits by the set of lines that have claims.

    Only ``x`` is accepted, not the saddle point ``t``: every component has its own.

    Parameters
    ----------
    components : sequence
        Components, each a :class:`MultivariateSaddlePointApprox` or a
        :class:`~spapprox.MultivariateCumulantGeneratingFunction`, which is wrapped in one
        (in a :class:`BivariateSaddlePointApprox` for two dimensions). A component with one
        coordinate that is not fixed is univariate.
    weights : array_like
        Their probabilities :math:`p_i`, positive.
    atoms : dict, optional
        Point masses ``{a_j: q_j}``, with the points as tuples. Weights and atom masses sum to
        one.
    fixed : sequence of dict, optional
        For every component the fixed coordinates, ``{index: value}``; the component describes
        the other coordinates, in increasing order. By default no coordinate is fixed.

    Examples
    --------
    Two regimes for a pair of returns:

    >>> import spapprox as spa
    >>> calm = spa.multivariate_norm(loc=[1.0, 1.0], scale=[1.0, 1.0])
    >>> crisis = spa.multivariate_norm(loc=[-4.0, -4.0], scale=[3.0, 3.0])
    >>> approx = spa.MultivariateMixtureSaddlePointApprox([calm, crisis], [0.8, 0.2])
    >>> round(approx.cdf([-2.0, -2.0]), 4)  # exact 0.1118
    0.1118

    Two lines of business with on average 0.5 common claims, 1 of the first line only and 0.7
    of the second line only:

    >>> approx = spa.MultivariateMixtureSaddlePointApprox.from_compound(
    ...     spa.bivariate_poisson(mu=[0.5, 1, 0.7]), [spa.gamma(a=2), spa.exponential(scale=3)]
    ... )
    >>> round(approx.cdf([0, 0]), 4)  # no claims at all, exp(-2.2)
    0.1108
    >>> round(approx[0].cdf(0), 4)  # no claims in the first line, exp(-1.5)
    0.2231

    See ``examples/example_lines_of_business_atoms.py``.
    """

    def __init__(self, components, weights, atoms=None, fixed=None):
        components = list(components)
        fixed = [{} for _ in components] if fixed is None else [dict(f) for f in fixed]
        if len(fixed) != len(components):
            raise ValueError("There should be one dict of fixed coordinates per component")
        atoms = {} if atoms is None else dict(atoms)
        atoms = {tuple(float(v) for v in np.ravel(a)): float(q) for a, q in atoms.items()}
        weights = np.asarray(weights, dtype=float).reshape(-1)
        if weights.shape != (len(components),):
            raise ValueError("There should be one weight per component")
        masses = np.r_[weights, list(atoms.values())]
        if masses.size == 0:
            raise ValueError("A mixture needs at least one component or atom")
        if not np.all(np.isfinite(masses)) or np.any(masses <= 0):
            raise ValueError("Weights and atom masses should be positive")
        if not np.isclose(masses.sum(), 1, rtol=0, atol=1e-8):
            raise ValueError("Weights and atom masses should sum to one")
        components = [self._as_approx(c) for c in components]
        dims = {c.dim + len(f) for c, f in zip(components, fixed)} | {len(a) for a in atoms}
        if len(dims) > 1:
            raise ValueError(f"Components and atoms should have the same dimension, got {dims}")
        self._dim = dims.pop()
        if self._dim < 2:
            raise ValueError("Use MixtureSaddlePointApprox for one dimension")
        for f in fixed:
            if not all(isinstance(i, (int, np.integer)) and 0 <= i < self._dim for i in f):
                raise ValueError(f"Fixed coordinates should lie in 0, ..., {self._dim - 1}")
        self.components = components
        self.weights = weights
        self.atoms = atoms
        self.fixed = [{int(i): float(f[i]) for i in sorted(f)} for f in fixed]

    @staticmethod
    def _as_approx(c):
        """Wrap a cgf in the approximation class of its dimension."""
        if isinstance(c, (UnivariateSaddlePointApprox, MultivariateSaddlePointApprox)):
            return c
        if isinstance(c, UnivariateCumulantGeneratingFunction):
            return UnivariateSaddlePointApprox(c)
        if isinstance(c, MultivariateCumulantGeneratingFunction):
            if c.dim == 1:
                return UnivariateSaddlePointApprox(c[0])
            return (BivariateSaddlePointApprox if c.dim == 2 else MultivariateSaddlePointApprox)(c)
        raise TypeError("Components should be saddle point approximations or cgfs")

    @classmethod
    def from_compound(cls, count, severity, prune=1e-10):
        r"""
        The vector of compound sums of :func:`~spapprox.compound`, with its atoms split off.

        * *Vector count*, one severity per line, :math:`S_j=\sum_{k\le N_j}Y_{jk}`: one
          component for every set :math:`A` of lines that can have claims while the others
          have none, with weight :math:`P(N_A>0,N_{A^c}=0)`. There :math:`S_j=0` for
          :math:`j\notin A`, and :math:`S_A` has the joint cgf of the compound sum with the
          count :math:`N_A\mid N_A>0,N_{A^c}=0`. The moment generating function of that count
          follows by inclusion-exclusion over the limits :math:`u_j\to-\infty` of
          :math:`K_N(u)`, which leave only :math:`N_j=0`:

          .. math::
              E\big[e^{\langle u,N_A\rangle}1\{N_A>0,N_{A^c}=0\}\big]
              = \sum_{B\subseteq A}(-1)^{|A\setminus B|}e^{K_N(u_B,-\infty)}.

          There are up to :math:`2^d-1` components for :math:`d` lines, with up to :math:`2^d`
          terms each, so this is meant for a few lines.
        * *Univariate count*, vector severity, :math:`S=\sum_{k\le N}Y_k`: an atom
          :math:`P(N=0)` at the origin and the component :math:`S\mid N>0`.

        The severities should have no atom at zero themselves.

        Parameters
        ----------
        count : MultivariateCumulantGeneratingFunction or UnivariateCumulantGeneratingFunction
            The cgf of the count(s), with values in :math:`\{0,1,\ldots\}`.
        severity : list or MultivariateCumulantGeneratingFunction
            One univariate severity per line for a vector count, or the cgf of a random vector
            for a univariate count.
        prune : float, optional
            Sets of lines (and the atom at the origin) with a probability up to ``prune`` are
            left out, and the weights scaled to sum to one. Default 1e-10.

        Returns
        -------
        MultivariateMixtureSaddlePointApprox
        """
        if not 0 <= prune < 1:
            raise ValueError("prune should be in [0, 1)")
        if isinstance(count, UnivariateCumulantGeneratingFunction):
            if not isinstance(severity, MultivariateCumulantGeneratingFunction):
                raise TypeError("With a univariate count, the severity should be multivariate")
            p0 = _count_p0(count)
            if p0 <= prune:
                return cls([_compound(count, severity)], [1.0])
            positive = _compound(count, severity, given_positive=True, p0=p0)
            return cls([positive], [1 - p0], atoms={(0.0,) * severity.dim: p0})
        _compound(count, severity)  # validates the input
        d = count.dim
        p0, cells = _count_cells(count, prune=prune)
        components, weights, fixed = [], [], []
        for A, p, cgf in cells:
            y = [severity[j] for j in A]
            components.append(_compound(cgf, y[0] if len(A) == 1 else y))
            weights.append(p)
            fixed.append({j: 0.0 for j in range(d) if j not in A})
        return cls(components, weights, atoms={(0.0,) * d: p0} if p0 > 0 else None, fixed=fixed)

    @property
    def dim(self):
        """The dimension of the random vector."""
        return self._dim

    def _free(self, k):
        """The coordinates that component ``k`` describes, those that are not fixed."""
        return [j for j in range(self._dim) if j not in self.fixed[k]]

    def _points(self, x):
        """``x`` as an array of shape ``(n, dim)``, and the shape of the output."""
        x = np.asarray(x, dtype=float)
        if x.ndim == 0 or x.shape[-1] != self._dim:
            raise ValueError(f"The last axis of x should have length {self._dim}")
        return x.reshape(-1, self._dim), x.shape[:-1]

    @staticmethod
    def _out(y, shape, x, fillna):
        """Reshape the values at the points ``x``, as a Series for a DataFrame ``x``."""
        y = np.where(np.isnan(y), fillna, y).reshape(shape)
        if y.ndim == 0:
            return float(y)
        return pd.Series(y, index=x.index) if isinstance(x, pd.DataFrame) else y

    @staticmethod
    def _supports(c):
        """
        Estimated supports ``(lo, hi)`` of the coordinates of a component, two arrays, see
        :meth:`MixtureSaddlePointApprox._support`.
        """
        marginals = [c] if c.dim == 1 else [c[j] for j in range(c.dim)]
        return np.array([MixtureSaddlePointApprox._support(m) for m in marginals]).T

    def pdf(self, x, normalize_pdf=True, fillna=np.nan, **kwargs):
        r"""
        Density of the part of the distribution without fixed coordinates,
        :math:`\sum_ip_i\hat f_i(x)` over the components with :math:`D_i=\emptyset`. The other
        components and the atoms have no joint density; use :attr:`components` and
        :attr:`fixed` for the densities on the faces where some coordinates are fixed.

        Parameters
        ----------
        x : array_like
            Points at which to evaluate; the last axis indexes the coordinates.
        normalize_pdf : bool, optional
            Normalize each component's density by numerical integration, see
            :meth:`MultivariateSaddlePointApprox.pdf`. Slow the first time.
        fillna : float, optional
            The value to replace NaNs with.
        **kwargs
            Passed on to the components' ``pdf``, e.g., ``order``.
        """
        pts, shape = self._points(x)
        y = np.zeros(len(pts))
        for p, c, f in zip(self.weights, self.components, self.fixed):
            if f:
                continue
            lo, hi = self._supports(c)
            inside = ~np.any((pts <= lo) | (pts >= hi), axis=1)  # also NaN points
            if np.any(inside):
                val = c.pdf(x=pts[inside], normalize_pdf=normalize_pdf, **kwargs)
                y[inside] += p * np.asarray(val, dtype=float).reshape(-1)
        return self._out(y, shape, x, fillna)

    def cdf(
        self, x, fillna=np.nan, backend=None, delta=None, tail="lower", order=1, **solver_kwargs
    ):
        r"""
        The joint cdf :math:`P(X\le x)`, see the class docstring, or the upper orthant
        probability :math:`P(X\ge x)` for ``tail="upper"``.

        A coordinate of :math:`x` above the support of a component does not restrict it, so
        that the joint cdf of the other coordinates is used there; below the support the
        component contributes nothing. Infinite coordinates are allowed.

        Parameters
        ----------
        x : array_like
            Points at which to evaluate; the last axis indexes the coordinates.
        fillna : float, optional
            The value to replace NaNs with.
        backend : str, optional
            Backend for the components in two or more dimensions, see
            :meth:`MultivariateSaddlePointApprox.cdf` and
            :meth:`BivariateSaddlePointApprox.cdf`. Default: theirs, ``"KL"`` in two dimensions
            and ``"Kolassa"`` in more. Univariate components use Lugannani-Rice.
        delta : float or array_like, optional
            Spans of the lattices on which the coordinates lie, see
            :meth:`MultivariateSaddlePointApprox.cdf`.
        tail : str, optional
            ``"lower"`` (default) or ``"upper"``.
        order : int, optional
            1 (default), or 2 for the second-order approximations, for which components in two
            or more dimensions need ``backend="Kolassa"``.
        **solver_kwargs
            Passed on to the solver of the saddle point equation.
        """
        if tail not in ("lower", "upper"):
            raise ValueError("tail should be 'lower' or 'upper'")
        pts, shape = self._points(x)
        delta = _parse_delta(delta, self._dim)
        delta = np.zeros(self._dim) if delta is None else delta
        kwargs = {"tail": tail, "order": order, **solver_kwargs}
        y = np.zeros(len(pts))

        def holds(v, pts):  # whether the point v lies in the orthants
            return np.all(v <= pts if tail == "lower" else v >= pts, axis=-1)

        for k, (p, c, f) in enumerate(zip(self.weights, self.components, self.fixed)):
            free = self._free(k)
            active = holds(list(f.values()), pts[:, list(f)])
            y[active] += p * self._component_cdf(
                c, pts[np.ix_(active, free)], delta[free], backend, **kwargs
            )
        for a, q in self.atoms.items():
            y += q * holds(a, pts)
        y[np.any(np.isnan(pts), axis=1)] = np.nan
        return self._out(y, shape, x, fillna)

    def _component_cdf(self, c, x, delta, backend, tail, **kwargs):
        """The orthant probabilities of one component at the points ``x``, shape ``(n, dim)``."""
        lo, hi = self._supports(c)
        # Between the lattice points, where the saddle point is
        mid = x + delta / 2 if tail == "lower" else x - delta / 2
        below, above = mid <= lo, mid >= hi
        empty, unrestricted = (below, above) if tail == "lower" else (above, below)
        y = np.where(np.any(np.isnan(x), axis=1), np.nan, 1.0)
        y[np.any(empty, axis=1)] = 0.0
        for pattern in itertools.product([False, True], repeat=c.dim):
            idx = [j for j, skip in enumerate(pattern) if not skip]
            rows = (y == 1.0) & np.all(unrestricted == np.array(pattern), axis=1)
            if not idx or not np.any(rows):
                continue
            xs, dl = x[np.ix_(rows, idx)], delta[idx]
            if len(idx) == 1:
                m = c if c.dim == 1 else c[idx[0]]
                d = float(dl[0]) or None
                # The univariate upper tail is P(X > x), not P(X >= x)
                xs = xs[:, 0] - (dl[0] if tail == "upper" else 0.0)
                val = m.cdf(x=xs, delta=d, tail=tail, **kwargs)
            else:
                m = c if len(idx) == c.dim else c[idx]
                d = dl if np.any(dl > 0) else None
                val = m.cdf(x=xs, delta=d, tail=tail, backend=backend, **kwargs)
            y[rows] = np.asarray(val, dtype=float).reshape(-1)
        return y

    @property
    def mean(self):
        """The mean vector, from the components' cumulants, the fixed values and the atoms."""
        return self._moments()[0]

    @property
    def cov(self):
        """The covariance matrix, by the law of total covariance."""
        return self._moments()[1]

    def _moments(self):
        """Mean vector and covariance matrix."""
        d = self._dim
        parts = [(q, np.array(a), np.zeros((d, d))) for a, q in self.atoms.items()]
        for k, (p, c, f) in enumerate(zip(self.weights, self.components, self.fixed)):
            free = self._free(k)
            m, V = np.zeros(d), np.zeros((d, d))
            m[list(f)] = list(f.values())
            m[free] = c.cgf.dK0
            V[np.ix_(free, free)] = c.cgf.d2K0
            parts.append((p, m, V))
        mean = sum(p * m for p, m, _ in parts)
        cov = sum(p * (V + np.outer(m - mean, m - mean)) for p, m, V in parts)
        return mean, cov

    def __getitem__(self, item):
        r"""
        Marginal distribution of one or more coordinates, as the mixture of the marginals of
        the components. A component whose selected coordinates are all fixed becomes an atom.

        Parameters
        ----------
        item : int, list, tuple or slice
            An integer gives a :class:`MixtureSaddlePointApprox`, with, e.g.,
            ``expected_shortfall`` and ``ppf``. A list, tuple or slice of at least two
            coordinates gives a :class:`MultivariateMixtureSaddlePointApprox`.
        """
        if isinstance(item, slice):
            item = list(range(self._dim))[item]
        single = not isinstance(item, (list, tuple, np.ndarray))
        idx = []
        for i in [item] if single else item:
            i = operator.index(i)
            if not -self._dim <= i < self._dim:
                raise IndexError(f"Index {i} out of bounds for dimension {self._dim}")
            idx.append(i % self._dim)
        if len(set(idx)) != len(idx):
            raise IndexError("Indices must be unique")
        if not single and len(idx) < 2:
            raise IndexError("Select at least two coordinates, or one with an integer")
        atoms = {}
        for a, q in self.atoms.items():
            key = tuple(a[i] for i in idx)
            atoms[key] = atoms.get(key, 0.0) + q
        components, weights, fixed = [], [], []
        for k, (p, c, f) in enumerate(zip(self.weights, self.components, self.fixed)):
            free = self._free(k)
            sel = [free.index(i) for i in idx if i not in f]
            if not sel:
                key = tuple(f[i] for i in idx)
                atoms[key] = atoms.get(key, 0.0) + p
                continue
            if c.dim > 1 and sel != list(range(c.dim)):
                c = c[sel[0]] if len(sel) == 1 else c[sel]
            components.append(c)
            weights.append(p)
            fixed.append({n: f[i] for n, i in enumerate(idx) if i in f})
        if single:
            return MixtureSaddlePointApprox(
                components, weights, atoms={a: q for (a,), q in atoms.items()}
            )
        return type(self)(components, weights, atoms=atoms, fixed=fixed)

    def ldot(self, w):
        r"""
        The distribution of a portfolio :math:`w^\top X`, as a :class:`MixtureSaddlePointApprox`
        of the approximations of :math:`w^\top X` in each component. E.g., ``ldot([1, 1])`` is
        the total loss of two lines of business, with its quantiles and expected shortfall.

        Parameters
        ----------
        w : array_like
            The weights, a vector of length :attr:`dim`.
        """
        w = np.asarray(w, dtype=float)
        if w.shape != (self._dim,):
            raise ValueError(f"w should be a vector of length {self._dim}")
        atoms, components, weights = {}, [], []
        for a, q in self.atoms.items():
            v = float(w @ np.array(a))
            atoms[v] = atoms.get(v, 0.0) + q
        for k, (p, c, f) in enumerate(zip(self.weights, self.components, self.fixed)):
            v = float(sum(w[i] * vi for i, vi in f.items()))
            wf = w[self._free(k)]
            used = np.flatnonzero(wf)
            if used.size == 0:
                atoms[v] = atoms.get(v, 0.0) + p
                continue
            if c.dim == 1:
                cgf = float(wf[0]) * c.cgf
            elif used.size == 1:
                cgf = float(wf[used[0]]) * c.cgf[int(used[0])]
            else:
                cgf = c.cgf.ldot(wf)
            components.append(cgf + v if v != 0 else cgf)
            weights.append(p)
        return MixtureSaddlePointApprox(components, weights, atoms=atoms)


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
        The Lugannani-Rice cdf at the whitened points ``y``, of shape ``(p,)``.
        """

        def formula(y):
            t, K, H, converged = self._saddle(y[:, None])
            _warn_ees_failures(y[:, None], converged)
            return np.where(
                converged, _lugannani_rice(y, t[:, 0], K, H[:, 0, 0], tail=tail), np.nan
            )

        # Near the mean g(x) = 1 + O((x - mu)^6), so the limit is that of the empirical cgf
        skew = np.mean(self._z**3) if np.isfinite(self.gamma) else 0.0
        h = self._cdf_singular_width / max(1.0, abs(skew))
        near = np.abs(y) < h
        F = np.empty_like(y)
        F[~near] = formula(y[~near])
        if np.any(near):
            limit = skew / (6 * np.sqrt(2 * np.pi)) * (1 if tail == "lower" else -1) + 1 / 2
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

        at the saddle point :math:`t` of :math:`x`, with its limit at the mean.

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


class RuinProbability:
    r"""
    Infinite-horizon ruin probability in the Cramér-Lundberg model, by the saddle point
    approximation of its compound geometric representation.

    An insurer starts with capital :math:`u`, receives premiums at rate :math:`c` and pays
    claims :math:`Y_1,Y_2,\ldots` i.i.d. with distribution :math:`H` and mean :math:`\mu`,
    arriving as a Poisson process with rate :math:`\lambda`. The insurer is ruined if its
    capital ever falls below zero. With the safety loading :math:`\rho=\lambda\mu/c<1`, the
    Pollaczek-Khinchine formula gives

    .. math::
        \psi(u) = P(Z>u), \qquad Z=X_1+\cdots+X_N,

    with :math:`N` geometric, :math:`P(N=n)=(1-\rho)\rho^n`, and :math:`X_k` i.i.d. from the
    equilibrium distribution of the claims, see :func:`~spapprox.equilibrium`. So
    :math:`\psi(0)=\rho`, and for :math:`u>0`

    .. math::
        \psi(u) = \rho\,\big(1-\hat F_{Z|N>0}(u)\big),

    with :math:`\hat F_{Z|N>0}` the saddle point approximation of the compound sum given
    :math:`N>0`, see :func:`~spapprox.compound` with ``given_positive=True``.

    The cgf of :math:`Z` is finite for :math:`t<R`, the adjustment coefficient, the positive
    root of :math:`\lambda(M_Y(R)-1)=cR`. So the approximation decays as
    :math:`e^{-Ru}`, like the exact :math:`\psi`, and unlike the Cramér-Lundberg
    approximation :math:`\psi(u)\approx Ce^{-Ru}`, :meth:`lundberg`, it is also accurate for
    small :math:`u`. Claims without a moment generating function (Pareto, lognormal) have no
    adjustment coefficient and are out of reach.

    **Diffusion.** With ``diffusion`` :math:`\sigma>0` the capital also moves as
    :math:`\sigma W_s`, a Brownian motion. With :math:`\kappa(v)=\lambda(M_Y(v)-1)-cv+
    \sigma^2v^2/2` and :math:`h(v)=\kappa(v)/v`, the maximum :math:`M` of the claim surplus has
    :math:`E[e^{bM}]=h(0)/h(b)` (for :math:`\sigma=0` the compound geometric form above), and
    :math:`\psi(u)=P(M>u)` is the Lugannani-Rice tail of that cgf. There is no atom:
    :math:`\psi(0)=1`, as the Brownian motion crosses zero at once. :math:`R` is the positive
    root of :math:`\kappa`.

    **Finite horizon.** ``psi(u, t)`` is the probability of ruin before time :math:`t`, see
    :meth:`psi`.

    Parameters
    ----------
    claims : UnivariateCumulantGeneratingFunction
        The cgf :math:`K_Y` of a claim size, a nonnegative variable with positive mean.
    intensity : float
        The claim arrival rate :math:`\lambda`, positive.
    premium : float
        The premium rate :math:`c`, with :math:`c>\lambda\mu` (net profit condition).
    diffusion : float, optional
        The volatility :math:`\sigma\ge0` of the Brownian perturbation. Default 0.

    Attributes
    ----------
    rho : float
        :math:`\rho=\lambda\mu/c`, which is :math:`\psi(0)` for :math:`\sigma=0`.
    approx : UnivariateSaddlePointApprox
        The approximation of :math:`Z\mid N>0` (:math:`\sigma=0`) or of :math:`M`
        (:math:`\sigma>0`).

    Examples
    --------
    Exponential claims, for which :math:`\psi(u)=\rho e^{-(1-\rho)u/\mu}`:

    >>> import numpy as np
    >>> import spapprox as spa
    >>> ruin = spa.RuinProbability(spa.exponential(scale=2), intensity=0.7, premium=2)
    >>> float(ruin.rho)
    0.7
    >>> round(float(ruin.adjustment_coefficient), 6)  # (1 - rho) / mu
    0.15
    >>> round(float(ruin.psi(5.0)), 4), round(float(0.7 * np.exp(-0.15 * 5)), 4)
    (0.3296, 0.3307)

    See ``examples/example_ruin_probability.py``.

    References
    ----------
    [1] Asmussen, Albrecher (2010) - Ruin Probabilities, chapters IV and IX
    [2] Gatto (2020) - The stability of the probability of ruin, Stochastic Models 36(1)
    [3] Butler (2007) - Saddlepoint Approximations with Applications
    [4] Gatto, Baumgartner (2016) - Saddlepoint approximations to the probability of ruin in
        finite time for the compound Poisson risk process perturbed by diffusion
    [5] Dufresne, Gerber (1991) - Risk theory for the compound Poisson process that is
        perturbed by diffusion
    """

    def __init__(self, claims, intensity, premium, diffusion=0.0):
        if not isinstance(claims, UnivariateCumulantGeneratingFunction):
            raise TypeError("claims should be a UnivariateCumulantGeneratingFunction")
        intensity, premium, diffusion = float(intensity), float(premium), float(diffusion)
        if not intensity > 0 or not premium > 0:
            raise ValueError("intensity and premium should be positive")
        if not diffusion >= 0:
            raise ValueError("diffusion should be nonnegative")
        mu = float(claims.dK0)
        if not mu > 0:
            raise ValueError(f"The mean claim size should be positive, got {mu}")
        rho = intensity * mu / premium
        if not rho < 1:
            raise ValueError(
                f"Ruin is certain: the net profit condition fails, lambda mu / c = {rho} >= 1"
            )
        self.claims = claims
        self.intensity = intensity
        self.premium = premium
        self.mu = mu
        self.rho = rho
        self.diffusion = diffusion
        self._equilibrium = equilibrium(claims)
        if diffusion > 0:
            cgf = _ruin_maximum_cgf(claims, intensity, premium, diffusion)
        else:
            count = negative_binomial(r=1, p=1 - rho)
            cgf = _compound(count, self._equilibrium, given_positive=True, p0=1 - rho)
        self.approx = UnivariateSaddlePointApprox(cgf)

    def _kappa(self, v, order=0):
        r""":math:`\kappa(v)=\lambda(M_Y(v)-1)-cv+\sigma^2v^2/2` and its derivatives."""
        return _ruin_kappa(self.claims, self.intensity, self.premium, self.diffusion, v, order)

    @property
    def adjustment_coefficient(self):
        r"""
        The adjustment coefficient :math:`R`, the positive root of
        :math:`\kappa(R)=\lambda(M_Y(R)-1)-cR+\sigma^2R^2/2=0`, or ``nan`` if :math:`M_Y` stays
        too small for one to exist. It is the upper bound of the domain of the cgf of
        :math:`Z` (or :math:`M`).
        """
        if not hasattr(self, "_adjustment_coefficient_cache"):
            dom = self.approx.cgf.domain
            R = min((float(b) for b in (dom.l, dom.le) if b is not None), default=np.inf)
            with np.errstate(over="ignore", invalid="ignore"):
                res = float(self._kappa(R)[0])
            if not (np.isfinite(R) and abs(res) <= 1e-6 * self.premium * R):
                R = np.nan
            self._adjustment_coefficient_cache = R
        return self._adjustment_coefficient_cache

    @type_wrapper(xloc=1)
    def psi(self, u, t=None, fillna=np.nan, **kwargs):
        r"""
        Saddle point approximation of the ruin probability :math:`\psi(u)`, or, with ``t``,
        of the probability :math:`\psi(u,t)=P(T\le t)` of ruin before time :math:`t`.

        **Finite horizon** (Gatto and Baumgartner, 2016). Treat the capital as a variable
        :math:`X`: :math:`\nu(ds,dx)=P_x(T\in ds)\,dx` is a joint (defective) distribution of
        :math:`(T,X)`, and :math:`\psi(u,t)=\psi(u)\,P_\nu(T\le t\mid X=u)`, a conditional
        cdf, approximated by Skovgaard's formula,
        :meth:`BivariateSaddlePointApprox.conditional_cdf`. With :math:`r(a)` the smaller root
        of :math:`\kappa(r)=-a`, the fluctuation identity for spectrally negative Lévy
        processes (Kyprianou, 2014, Theorem 8.1) gives the transform

        .. math::
            \int\!\!\int e^{as+bx}\,\nu(ds,dx) = \frac{h[b,r(a)]}{-\kappa[b,r(a)]},

        with :math:`f[b,r]=(f(b)-f(r))/(b-r)` the divided difference, normalized by
        :math:`\int\psi=(\lambda E[Y^2]+\sigma^2)/(2(c-\lambda\mu))`. Its gradient and Hessian
        are analytic; its saddle point minimizes a convex function, by damped Newton steps.

        This is accurate for large capital only, and poor with diffusion. Against the exact
        :math:`\psi(u,t)` for exponential claims (mean 1, :math:`\lambda=0.7`, :math:`c=1`,
        :math:`\sigma=0`), for :math:`t` from 1 to 100, the largest relative errors are:

        ============  ===========  ===========
        :math:`u`     order 1      order 2
        ============  ===========  ===========
        0.5           +19%         -35%
        1             +15%         -22%
        3             +8%          -7%
        10            +4%          -1.8%
        20            +3.2%        -1.0%
        ============  ===========  ===========

        With diffusion (:math:`\lambda=1`, :math:`c=1.1`, :math:`\sigma=0.5`, against Monte
        Carlo) ``order=1`` is 24-34% too high for :math:`u\le3` and 11% at :math:`u=10`;
        ``order=2`` is worse. The difficulty is the time of ruin itself: under :math:`\nu` its
        density is positive at 0 and it has a long tail (its cgf is finite only for
        :math:`a<0.027` against :math:`E[T]=11`, and with diffusion :math:`a<0.0021` against
        :math:`E[T]=121`). About 1.5 s per point.

        Parameters
        ----------
        u : array_like
            Initial capital. :math:`\psi(u)=1` for :math:`u<0`; :math:`\psi(0)=\rho` for
            :math:`\sigma=0` and 1 for :math:`\sigma>0`.
        t : array_like, optional
            Time horizon, broadcast against ``u``. Default ``None``: infinite.
            :math:`\psi(u,t)=0` for :math:`t\le0`. For :math:`u=0` and :math:`\sigma=0` the
            result is NaN.
        fillna : float, optional
            Replaces NaNs, see :meth:`UnivariateSaddlePointApprox.cdf`.
        **kwargs
            Passed to :meth:`UnivariateSaddlePointApprox.cdf`, e.g., ``backend`` or ``order``.
            With ``t``, only ``order``: 2 uses the second-order conditional approximation of
            Kolassa (1996), ``backend="Kolassa"``, with third and fourth derivatives by
            differences of the analytic Hessian.

        Returns
        -------
        array_like
            :math:`\psi(u)` or :math:`\psi(u,t)`.

        Examples
        --------
        >>> import spapprox as spa
        >>> ruin = spa.RuinProbability(spa.exponential(), intensity=0.7, premium=1)
        >>> round(float(ruin.psi(10.0, t=30.0)), 4)  # exact 0.0240
        0.0247

        References
        ----------
        [1] Gatto, Baumgartner (2016) - Saddlepoint approximations to the probability of ruin
            in finite time for the compound Poisson risk process perturbed by diffusion
        [2] Kyprianou (2014) - Fluctuations of Lévy Processes with Applications, Theorem 8.1
        [3] Asmussen, Albrecher (2010) - Ruin Probabilities, chapter V
        [4] Kolassa (1996) - Higher-order approximations to conditional distribution functions
        """
        if t is not None:
            return self._psi_finite(u, t, fillna=fillna, **kwargs)
        u = np.asarray(u, dtype=float)
        at0 = 1.0 if self.diffusion > 0 else self.rho
        out = np.where(u < 0, 1.0, at0)
        pos = u > 0
        if np.any(pos):
            F = np.asarray(self.approx.cdf(x=u[pos], fillna=fillna, **kwargs), dtype=float)
            out[pos] = (1.0 if self.diffusion > 0 else self.rho) * (1 - F)
        return out

    def _psi_finite(self, u, t, fillna=np.nan, order=1):
        r""":meth:`psi` with a finite horizon ``t``."""
        _check_order(order)
        u, t = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(t, dtype=float))
        out = np.where(u < 0, 1.0, np.nan)
        out = np.where((u >= 0) & (t <= 0), 0.0, out)
        if self.diffusion > 0:
            out = np.where((u == 0) & (t > 0), 1.0, out)
        todo = (u > 0) & (t > 0)
        if np.any(todo):
            if not hasattr(self, "_time_approx_cache"):
                cgf, _ = _ruin_time_cgf(self.claims, self.intensity, self.premium, self.diffusion)
                self._time_approx_cache = BivariateSaddlePointApprox(cgf)
            approx = self._time_approx_cache
            backend = "Kolassa" if order == 2 else "Skovgaard"
            psi_u = np.asarray(self.psi(u[todo], order=order), dtype=float)
            cond = np.array(
                [
                    approx.conditional_cdf(float(tt), given={1: float(uu)}, backend=backend)
                    for uu, tt in zip(u[todo], t[todo])
                ],
                dtype=float,
            )
            out = out.copy()
            out[todo] = psi_u * np.clip(cond, 0.0, 1.0)
        return np.where(np.isnan(out), fillna, out)

    @type_wrapper(xloc=1)
    def lundberg(self, u):
        r"""
        The Cramér-Lundberg approximation :math:`\psi(u)\approx Ce^{-Ru}`, with
        :math:`R` the :attr:`adjustment_coefficient` and

        .. math::
            C = \frac{c-\lambda\mu}{\kappa'(R)}, \qquad
            \kappa'(R) = \lambda M_Y'(R)-c+\sigma^2R,

        Asmussen and Albrecher (2010), chapter IV, from the pole of :math:`E[e^{bM}]` at
        :math:`R`. Exact for exponential claims without diffusion, where :math:`C=\rho`;
        otherwise accurate only for large :math:`u`.

        Parameters
        ----------
        u : array_like
            Initial capital.

        Returns
        -------
        array_like
            :math:`Ce^{-Ru}`.
        """
        return self.lundberg_constant * np.exp(-self.adjustment_coefficient * np.asarray(u))

    @property
    def lundberg_constant(self):
        r"""The constant :math:`C` of the Cramér-Lundberg approximation, see :meth:`lundberg`."""
        R = self.adjustment_coefficient
        return (self.premium - self.intensity * self.mu) / float(self._kappa(R, 1)[1])

    _sensitivity_singular_width = 0.02

    def sensitivity(self, u, x=None, cgf=None, order=1):
        r"""
        Sensitivity of the ruin probability to the claim distribution: the Gâteaux derivative

        .. math::
            \dot\psi(u) = \frac{\partial}{\partial\varepsilon}\psi_\varepsilon(u)
            \Big|_{\varepsilon=0}, \qquad H_\varepsilon=(1-\varepsilon)H+\varepsilon G,

        of the saddle point approximation :meth:`psi`, where :math:`G` is the point mass at the
        claim size :math:`x` (Gatto's probability of ruin stability) or any other claim
        distribution. A large value flags claim sizes the ruin probability is fragile to.

        With :math:`A(t)=\lambda(M_Y(t)-1)/(ct)=\rho M_e(t)`, the cgf of :math:`Z\mid N>0` is
        :math:`K(t)=\log\frac{1-\rho}{\rho}+\log A-\log(1-A)`, and :math:`A` and :math:`\rho`
        are linear in :math:`\varepsilon`. So, with :math:`D=A_G-A_H` and
        :math:`\dot\rho=\lambda(\mu_G-\mu_H)/c`,

        .. math::
            \dot K(t) = -\frac{\dot\rho}{\rho(1-\rho)} + D\Big(\frac{1}{A}+\frac{1}{1-A}\Big).

        Then :math:`\psi=\rho Q`, with :math:`Q` the Lugannani-Rice tail at the saddle point
        :math:`t`, :math:`K'(t)=u`, and :math:`\dot\psi=\dot\rho Q+\rho\dot Q`, with

        .. math::
            \dot Q = \phi(w)\Big(\dot w\Big(\frac{1}{w^2}-\frac{w}{s}\Big)
            - \frac{\dot s}{s^2}\Big),\quad \dot w=-\frac{\dot K(t)}{w},\quad
            \dot t=-\frac{\dot K'(t)}{K''(t)},\quad
            \dot s=\dot t\sqrt{K''}+\frac{t(K'''\dot t+\dot K'')}{2\sqrt{K''}},

        :math:`w=\mathrm{sign}(t)\sqrt{2(tu-K(t))}` and :math:`s=t\sqrt{K''(t)}`. This is the
        exact derivative of the approximation. Close to :math:`t=0`, where :math:`u` is near
        the mean of :math:`Z\mid N>0`, it cancels and is interpolated by a cubic in :math:`t`.

        With ``order=2`` it is the derivative of ``psi(u, order=2)``, by a second-order forward
        difference in :math:`\varepsilon` with step :math:`10^{-4}` (relative error about
        :math:`10^{-6}`): differentiating the second-order term exactly would need
        :math:`K^{(5)}`. It builds two extra :class:`RuinProbability` objects per distinct
        claim size ``x``, so it is slower. Against the exact derivative for hyperexponential
        claims it is within 1%, where ``order=1`` is within 2% and drifts as :math:`u` grows.

        For :math:`u=0`, :math:`\dot\psi=\dot\rho`; for :math:`u<0`, 0. If the saddle point
        lies beyond the domain of :math:`G`'s cgf, :math:`G` moves the adjustment coefficient
        itself, and the result is ``inf`` (``order=1`` only).

        Parameters
        ----------
        u : array_like
            Initial capital.
        x : array_like, optional
            Claim size(s) at which the point mass is added, positive; broadcast against
            ``u``. Give either ``x`` or ``cgf``.
        cgf : UnivariateCumulantGeneratingFunction, optional
            The cgf of the direction :math:`G`, a nonnegative claim distribution with positive
            mean.
        order : int, optional
            1 (default), or 2 for the derivative of the second-order approximation, see above.

        Returns
        -------
        array_like
            :math:`\dot\psi(u)`.

        Examples
        --------
        Exponential claims with mean 2. Extra mass at the mean claim size makes claims less
        spread out and lowers the ruin probability at capital 5; extra mass at size 10 raises
        it:

        >>> import spapprox as spa
        >>> ruin = spa.RuinProbability(spa.exponential(scale=2), intensity=1, premium=2.5)
        >>> [round(float(ruin.sensitivity(5.0, x=x)), 3) for x in (2.0, 10.0)]
        [-0.134, 7.582]

        See ``examples/example_ruin_probability.py``.

        References
        ----------
        [1] Gatto (2020) - The stability of the probability of ruin, Stochastic Models 36(1),
            Theorem 3.6
        """
        if self.diffusion > 0:
            raise NotImplementedError("The sensitivity is not implemented with diffusion")
        if (x is None) == (cgf is None):
            raise ValueError("Give either x or cgf")
        _check_order(order)
        wrapper = PandasWrapper(u)
        u = np.asarray(u, dtype=float)
        if x is not None:
            x = np.asarray(x, dtype=float)
            if not np.all(x > 0):
                raise ValueError("Claim sizes x should be positive")
            u, x = np.broadcast_arrays(u, x)
            mu_g = x
        else:
            if not isinstance(cgf, UnivariateCumulantGeneratingFunction):
                raise TypeError("cgf should be a UnivariateCumulantGeneratingFunction")
            mu_g = np.full(u.shape, float(cgf.dK0))
            direction = equilibrium(cgf)
        rho_dot = self.intensity * (mu_g - self.mu) / self.premium
        out = np.where(u < 0, 0.0, rho_dot).astype(float)
        pos = u > 0
        if np.any(pos) and order == 2:
            out[pos] = self._sensitivity_order2(u[pos], None if x is None else x[pos], cgf)
        elif np.any(pos):
            if x is not None:
                xp = x[pos]

                def a_g(t):
                    return self._A_terms_point_mass(xp, t)

            else:

                def a_g(t):
                    return self._A_terms(direction, mu_g[pos], t)

            out[pos] = self._sensitivity_pos(u[pos], rho_dot[pos], a_g)
        return out.tolist() if out.ndim == 0 else wrapper.wrap(out)

    _sensitivity_step = 1e-4

    def _sensitivity_order2(self, u, x, cgf):
        r"""
        :meth:`sensitivity` with ``order=2``: the second-order forward difference
        :math:`(-3\psi_0+4\psi_\varepsilon-\psi_{2\varepsilon})/(2\varepsilon)` of
        ``psi(u, order=2)`` for the claims :math:`(1-\varepsilon)H+\varepsilon G`, one
        :math:`G` per distinct ``x``.
        """
        eps = self._sensitivity_step
        f0 = np.asarray(self.psi(u, order=2), dtype=float)
        out = np.empty(u.shape)
        if x is None:
            groups = [(np.ones(u.shape, dtype=bool), cgf)]
        else:
            groups = [(x == xv, _point_mass(xv)) for xv in np.unique(x)]
        for mask, direction in groups:
            f = []
            for e in (eps, 2 * eps):
                claims = mixture([self.claims, direction], [1 - e, e])
                ruin = RuinProbability(claims, intensity=self.intensity, premium=self.premium)
                f.append(np.asarray(ruin.psi(u[mask], order=2), dtype=float))
            out[mask] = (-3 * f0[mask] + 4 * f[0] - f[1]) / (2 * eps)
        return out

    def _sensitivity_pos(self, u, rho_dot, a_g):
        """:meth:`sensitivity` for a flat array of positive ``u``."""
        uniq, inv = np.unique(u, return_inverse=True)
        t = np.asarray(self.approx.cgf.dK_inv(uniq), dtype=float).reshape(-1)[inv.reshape(-1)]
        res = self._psi_dot(t, rho_dot, a_g)
        h = self._sensitivity_singular_width / np.sqrt(float(self.approx.cgf.d2K0))
        near = np.abs(t) < 2 * h
        if np.any(near):
            # cubic in t through the saddle points -2h, -h, h, 2h
            nodes = np.array([-2.0, -1.0, 1.0, 2.0]) * h
            vals = [self._psi_dot(np.full(t.shape, nd), rho_dot, a_g)[near] for nd in nodes]
            tn = t[near]
            interp = 0.0
            for j, nj in enumerate(nodes):
                lj = np.prod([(tn - nk) / (nj - nk) for k, nk in enumerate(nodes) if k != j], 0)
                interp = interp + lj * vals[j]
            res[near] = interp
        return res

    def _A_terms(self, eq, mu, t):
        r"""
        :math:`A=\lambda(M(t)-1)/(ct)=\rho e^{K_e(t)}` and its first two derivatives, for a
        claim distribution with mean ``mu`` and equilibrium cgf ``eq``.
        """
        k1, k2 = np.asarray(eq.dK(t), dtype=float), np.asarray(eq.d2K(t), dtype=float)
        A = self.intensity * mu / self.premium * np.exp(np.asarray(eq.K(t), dtype=float))
        return A, A * k1, A * (k2 + k1**2)

    def _A_terms_point_mass(self, x, t):
        r"""
        :math:`A=\lambda(e^{xt}-1)/(ct)=\lambda xg(xt)/c`, :math:`g(z)=(e^z-1)/z`, and its first
        two derivatives, for the point mass at ``x``. Series for :math:`|z|<0.5`.
        """
        z = x * t
        small = np.abs(z) < 0.5
        zs = np.where(small, z, 0.0)
        n = np.arange(25)
        fact = np.cumprod(np.r_[1.0, n[1:]])
        powers = zs[..., None] ** n / fact
        g = [np.sum(powers / (n + k + 1), axis=-1) for k in range(3)]
        zl = np.where(small, 1.0, z)
        with np.errstate(over="ignore", invalid="ignore"):
            e, em1 = np.exp(zl), np.expm1(zl)
            gl = [
                em1 / zl,
                (zl * e - em1) / zl**2,
                (zl**2 * e - 2 * zl * e + 2 * em1) / zl**3,
            ]
        g = [np.where(small, gs, glk) for gs, glk in zip(g, gl)]
        c = self.intensity / self.premium
        return c * x * g[0], c * x**2 * g[1], c * x**3 * g[2]

    def _psi_dot(self, t, rho_dot, a_g):
        r""":math:`\dot\psi` at the saddle points ``t``, see :meth:`sensitivity`."""
        cgf, rho = self.approx.cgf, self.rho
        u = np.asarray(cgf.dK(t), dtype=float)
        K = np.asarray(cgf.K(t), dtype=float)
        K2 = np.asarray(cgf.d2K(t), dtype=float)
        K3 = np.asarray(cgf.d3K(t), dtype=float)
        A, A1, A2 = self._A_terms(self._equilibrium, self.mu, t)
        B, B1, B2 = a_g(t)
        D, D1, D2 = B - A, B1 - A1, B2 - A2
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            L = 1 / A + 1 / (1 - A)
            LA = -1 / A**2 + 1 / (1 - A) ** 2
            LAA = 2 / A**3 + 2 / (1 - A) ** 3
            Kd = -rho_dot / (rho * (1 - rho)) + D * L
            Kd1 = D1 * L + D * LA * A1
            Kd2 = D2 * L + 2 * D1 * LA * A1 + D * (LAA * A1**2 + LA * A2)
            w = np.sign(t) * np.sqrt(2 * np.maximum(t * u - K, 0))
            s = t * np.sqrt(K2)
            w_dot = -Kd / w
            t_dot = -Kd1 / K2
            s_dot = t_dot * np.sqrt(K2) + t * (K3 * t_dot + Kd2) / (2 * np.sqrt(K2))
            Q = sps.norm.sf(w) + sps.norm.pdf(w) * (1 / s - 1 / w)
            Q_dot = sps.norm.pdf(w) * (w_dot * (1 / w**2 - w / s) - s_dot / s**2)
            out = rho_dot * Q + rho * Q_dot
        return np.where(np.isnan(B) & (t > 0), np.inf, out)


def _point_mass(x):
    """Cumulant generating function :math:`K(t)=xt` of the point mass at ``x``."""
    x = float(x)

    def zero(t):
        return np.zeros(np.shape(t))

    return UnivariateCumulantGeneratingFunction(
        K=lambda t: x * np.asarray(t, dtype=float),
        dK=lambda t: x + zero(t),
        d2K=zero,
        d3K=zero,
        d4K=zero,
    )
