"""Saddle point approximations of the distribution of a random variable."""

import warnings

import numpy as np
import scipy.optimize as spo
import scipy.stats as sps
from scipy.integrate import quad
from scipy.special import erfcx

from ..cgf_base import _size_biased, _tilted_size_biased
from ..cgfs import UnivariateCumulantGeneratingFunction, univariate_sample_mean
from ..util import PandasWrapper, fib, root_with_fallback, type_wrapper
from .base import (
    SaddlePointApprox,
    _barndorff_nielsen,
    _bound_by_atoms,
    _chernoff_cap,
    _check_correction,
    _check_order,
    _check_tilted_mean,
    _contributions_output,
    _lattice_u,
    _lr_too_small,
    _lugannani_rice,
    _nonnormal_base,
    _order2_unreliable,
    _normal_base,
    _normal_base_limit,
    _replace_too_small,
    _saddle_point_offset,
)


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

    # The absolute skewness above which the cdf has a nonnormal base by default. Empirical: see
    # docs/nonnormal_base_plan.md
    _skewed_from = 1.5

    def __init__(self, cgf, pdf_normalization=None):
        if not isinstance(cgf, UnivariateCumulantGeneratingFunction):
            raise TypeError("cgf should be a UnivariateCumulantGeneratingFunction")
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

    def _spapprox_logpdf(self, x, t):
        d2Kt = np.asanyarray(self.cgf.d2K(t), dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            logdet = np.where(d2Kt > 0, np.log(2 * np.pi * d2Kt), np.nan)
            return self.cgf.K(t) - t * x - logdet / 2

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
        return _barndorff_nielsen(x, t, self.cgf.K(t), self.cgf.d2K(t), delta, correction, tail)

    def _spapprox_cdf_base(self, x, t, base="auto", delta=None, correction=2, tail="lower"):
        """
        The cdf, or its upper tail, with a nonnormal base, see :func:`_nonnormal_base`. Where
        there is none it has a normal one, see :func:`_normal_base`.
        """

        def cumulants(d2K, d3K, d4K):
            with np.errstate(all="ignore"):
                return d3K / np.power(d2K, 3 / 2), d4K / np.square(d2K)

        def formula(x, t):
            d2Kt = self.cgf.d2K(t)
            d4Kt = self.cgf.d4K(t) if base == "auto" else np.nan
            with np.errstate(all="ignore"):
                w = np.sign(t) * np.sqrt(2 * (t * x - self.cgf.K(t)))
                du = 1 / w - 1 / _lattice_u(t, d2Kt, delta, correction)
            normal = _normal_base(x, t, self.cgf.K(t), d2Kt, delta, correction, tail)
            rhos = cumulants(d2Kt, self.cgf.d3K(t), d4Kt)
            return _nonnormal_base(w, du, *rhos, base, tail, normal)

        du = self._cdf_limit_term(delta, correction)
        d4K0 = self.cgf.d4K0 if base == "auto" else np.nan
        rhos = cumulants(self.cgf.d2K0, self.cgf.d3K0, d4K0)
        limit = _nonnormal_base(0.0, du, *rhos, base, tail, _normal_base_limit(du, tail))
        return self._interpolate_cdf_near_zero(formula, x, t, limit)

    def _default_backend(self, order=1):
        """
        The ``backend`` of :meth:`cdf` and :meth:`ppf` if none is given: ``"auto"`` for a skewed
        variable at order 1, else ``"LR"``. The fourth cumulant must not need numerical
        differentiation of ``K`` itself, which is slow and inaccurate in the tails.
        """
        if order == 2:
            return "LR"
        if not hasattr(self, "_default_backend_cache"):
            rho3 = self.cgf.d3K0 / np.power(self.cgf.d2K0, 3 / 2)
            skewed = abs(rho3) > self._skewed_from and self.cgf._has_analytic_d4K()
            if skewed:
                try:
                    skewed = np.isfinite(self.cgf.d4K0)
                except ImportError:  # a part of the cgf has numerical derivatives
                    skewed = False
            self._default_backend_cache = "auto" if skewed else "LR"
        return self._default_backend_cache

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

        def tail_integrand(s):
            # Over s = t / unit: on an infinite interval the quadrature expects the mass at
            # s of order 1. Numerical derivatives can fail (NaN) close to a domain bound, where
            # the tail mass is negligible anyway, as the cdf already reached 0 (or 1)
            return np.nan_to_num(integrand(s * unit), nan=0.0) * unit

        # The range of t does not depend on the location, but t * loc loses digits for a large t
        approx = self
        if self.cgf.loc != 0:
            approx = UnivariateSaddlePointApprox(self.cgf - self.cgf.loc)
        a, b, a_converged, b_converged = approx._infer_t_range()
        # The mass lies around t=0 on the scale of 1 / standard deviation, but the range can be
        # many orders of magnitude wider, e.g., for a density that is infinite at the end of its
        # support, as of a chi-square with one degree of freedom. A quadrature over all of it
        # misses the mass, so beyond ``wide`` integrate over log|t|.
        unit = 1 / np.sqrt(float(self.cgf.d2K0))
        wide = 32 * unit

        def log_integrand(u, sign):
            with np.errstate(all="ignore"):
                t = sign * np.exp(u)
                # Without the location, as t * loc cancels in the exponent
                Kt, x = self.cgf.K(t, loc=0), self.cgf.dK(t, loc=0)
                if not np.abs(t * x) * np.finfo(float).eps < 1e-6:
                    # Rounding errors dominate the exponent K(t) - t * x
                    return 0.0
                y = np.exp(Kt - t * x) * np.sqrt(self.cgf.d2K(t) / (2 * np.pi)) * abs(t)
                if order == 2:
                    y = y * self._second_order_factor(t)
            return float(np.nan_to_num(y, nan=0.0, posinf=0.0))

        def log_scale(sign, start, stop):
            # Panel by panel until the rest is negligible; |t| stays below the largest float
            u, stop = np.log(start), min(np.log(stop), 700.0)
            val = 0.0
            while u < stop:
                v = min(u + 5, stop)
                panel = quad(log_integrand, u, v, args=(sign,), limit=200)[0]
                val, u = val + panel, v
                if abs(panel) < 1e-12:
                    break
            return val

        lower, upper = self._t_domain_bounds()
        val = quad(integrand, a=max(a, -wide), b=min(b, wide))[0]
        for sign, end, bound, converged in (
            (-1, -a, -lower, a_converged),
            (1, b, upper, b_converged),
        ):
            if end > wide:
                val += log_scale(sign, wide, bound if converged else end)
            elif converged and end < bound:
                val += quad(tail_integrand, *sorted((sign * end / unit, sign * bound / unit)))[0]
        if not np.isfinite(val):
            raise ValueError(
                f"The density cannot be normalized: its integral is {val}. Check that K and its "
                "derivatives are finite on the domain of the cgf, also at t=0, or use "
                "normalize_pdf=False"
            )
        return val

    def _second_order_terms(self, t):
        r"""
        :math:`\rho_3=K'''(t)/K''(t)^{3/2}` and
        :math:`\kappa=\rho_4/8-5\rho_3^2/24`, with :math:`\rho_4=K''''(t)/K''(t)^2`, at the
        saddle point :math:`t`.
        """
        return _second_order_terms(self.cgf.d2K(t), self.cgf.d3K(t), self.cgf.d4K(t))

    def _second_order_factor(self, t, max_ratio=0.5):
        r"""
        The factor :math:`1+\kappa` of the second-order density at the saddle point :math:`t`, but
        1, i.e., the first-order density, where :math:`|\kappa|` exceeds ``max_ratio``, the bound
        of :func:`_order2_unreliable`. Towards an atom at an end of the support :math:`\kappa`
        diverges faster than the density vanishes, with either sign.
        """
        with np.errstate(all="ignore"):
            kappa = self._second_order_terms(t)[1]
            return np.where(np.abs(kappa) > max_ratio, 1.0, 1 + kappa)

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

        The correction only helps while it is small. Where it exceeds 0.5 in absolute value, the
        first-order density is used instead, as in :meth:`cdf`. This happens for a very skewed
        variable, and towards an end of the support that carries an atom, where the correction
        diverges.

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
            The approximate density, or probability mass if ``delta`` is given. At and beyond
            a finite end of the support, see :meth:`support`, there is no saddle point and the
            value is ``fillna``. Towards an end that carries an atom, e.g., the largest
            observation of a :func:`~spapprox.univariate_empirical` cgf, the density grows
            without bound; :meth:`cdf` returns the probability of that atom.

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
        at_end = self._at_support_end(x) if t is None and x is not None else False
        if order == 1:
            y = super().pdf(x=x, t=t, normalize_pdf=normalize_pdf, fillna=fillna, **solver_kwargs)
        else:
            if x is None and t is None:
                raise ValueError("either x or t should be specified")
            if x is None:
                x = self.cgf.dK(t)
            elif t is None:
                t = self._dK_inv(x, **solver_kwargs)
            wrapper = PandasWrapper(x)
            x, t = np.asanyarray(x), np.asanyarray(t)
            y = np.asanyarray(self._spapprox_pdf(x, t)) * self._second_order_factor(t)
            if normalize_pdf:
                y = y / self._pdf_normalization_order2
            y = np.where(np.isnan(y), fillna, y)
            y = y.tolist() if y.ndim == 0 else wrapper.wrap(y)
        if np.any(at_end):
            wrapper = PandasWrapper(x)
            y = np.where(at_end, fillna, np.asanyarray(y))
            y = y.tolist() if y.ndim == 0 else wrapper.wrap(y)
        return y if delta is None else y * delta

    def logpdf(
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
        Logarithm of :meth:`pdf`, or of the probability mass if ``delta`` is given,

        .. math::
            \log\hat f(x) = K(t) - tx - \tfrac12\log\{2\pi K''(t)\},

        computed on the log scale, so it stays finite far in the tails, where :meth:`pdf`
        underflows to 0. Its sum over a sample is the saddle point log-likelihood, which can be
        maximized over the parameters of the cgf. See ``examples/example_likelihood.py``.

        The parameters are those of :meth:`pdf`; ``fillna`` replaces NaNs of the logarithm, also
        at and beyond a finite end of the support. For a likelihood, ``normalize_pdf=False``
        saves an integral per parameter value, and ``order=2`` is much more accurate.

        Returns
        -------
        float or array_like
            The log density or log probability mass, of the container type of ``x``.

        Examples
        --------
        >>> import spapprox as spa
        >>> approx = spa.UnivariateSaddlePointApprox(spa.gamma(a=2))
        >>> float(approx.pdf(1000)), round(float(approx.logpdf(1000)), 3)  # log(1000) - 1000
        (0.0, -993.092)
        """
        if delta is not None and not delta > 0:
            raise ValueError("delta must be positive")
        if normalize_pdf is None:
            normalize_pdf = delta is None
        at_end = self._at_support_end(x) if t is None and x is not None else False
        y = super().logpdf(
            x=x, t=t, normalize_pdf=normalize_pdf, fillna=fillna, order=order, **solver_kwargs
        )
        if np.any(at_end):
            wrapper = PandasWrapper(x)
            y = np.where(at_end, fillna, np.asanyarray(y))
            y = y.tolist() if y.ndim == 0 else wrapper.wrap(y)
        return y if delta is None else y + np.log(delta)

    def cdf(
        self,
        x=None,
        t=None,
        fillna=np.nan,
        backend=None,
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

        This is the tail formula of Barndorff-Nielsen (1986), not his :math:`p^*` formula for the
        density of the maximum likelihood estimator, see Reid (1988).

        Near an end of a bounded support that carries an atom, e.g., the largest value of a
        discrete variable, both approximations diverge. So the tail in the direction of
        :math:`t` is capped at the Chernoff bound :math:`e^{K(t)-tx}`, which holds for every
        variable and tends to the atom. At and beyond the ends of the support, see
        :meth:`support`, the exact probability is returned, e.g., :math:`P(X>x)=0` at the
        largest value. For a lattice (``delta``) this holds for :math:`P(X>x)` at the last
        lattice point but one as well, with either continuity correction. Between the ends the
        cdf is at least the atom at the lower end, and at most one minus that at the upper end.
        Next to an atom, e.g., that at 0 of a :func:`~spapprox.compound_poisson` sum, the capped
        formula has a hump: it rises too fast and comes down again. Where a density reaches the
        atom, the cdf is made increasing, as :meth:`ppf` does, so it is flat across the hump. For
        a discrete variable, or severities with a positive minimum, the hump remains. The cdf
        next to an atom is rough in any case: 0.88 times the exact one at worst for a Poisson sum
        of exponentials with mean count 5. To split the atom off is more accurate, see
        :meth:`MixtureSaddlePointApprox.from_compound`.

        For a very skewed variable the Lugannani-Rice approximation leaves :math:`[0,1]` around
        and above the mean: its limit at :math:`t=0` exceeds 1 for a skewness above 7.52. Far in
        the tail it can also stay within :math:`[0,1]` and yet be far too small, as nearly all of
        it cancels: for an inverse Gaussian variable with a ratio of shape to mean of 0.51 it is
        0.09 times the exact upper tail of 3e-7. So ``backend="auto"`` below is used where the
        Lugannani-Rice approximation leaves :math:`[0,1]`, or gives the tail in the direction of
        :math:`t` less than 0.7 times as much as the Barndorff-Nielsen one for :math:`|w|>1`. The
        result jumps where the formulas change over; ``backend="auto"`` has no such jump.

        Both approximations compare the variable with a normal one. Wood, Booth and Butler (1993)
        replace the normal by another base with the same exponent :math:`w^2/2` and the same
        skewness :math:`\rho_3` at the saddle point. ``backend="chi2"`` has a chi-square base with
        :math:`8/\rho_3^2` degrees of freedom, and is exact for a gamma variable. ``backend="IG"``
        has an inverse Gaussian base and is exact for such a variable. It equals

        .. math::
            P(X>x) \approx \Phi(-w) - \phi(w)\left(\frac{1}{w}-\frac{1}{u}\right)
            + \phi(w)\left(\frac{1}{B}-\frac{\Phi(-B)}{\phi(B)}\right),
            \qquad B=w+\frac{6}{\rho_3},

        for :math:`\rho_3>0`, and exists for :math:`w\rho_3>-3`. For :math:`\rho_3<0` both bases are
        reflected. The wrong one of the two can be several times off. ``backend="auto"`` mixes them
        with weight :math:`6\rho_4/\rho_3^2-9`, clipped to :math:`[0,1]`, on the inverse Gaussian one:
        :math:`\rho_4/\rho_3^2` is 3/2 for every gamma and 5/3 for every inverse Gaussian variable.
        This choice is ours, and it is exact for both. Below 1.45 neither base fits, e.g., for a
        sample with an outlier, where the ratio is about 1 as for a variable with two values, and it
        goes over to a normal base, used below 1.35: ``"LR"``, with the Barndorff-Nielsen
        approximation where that fails as above. It needs
        :meth:`~spapprox.UnivariateCumulantGeneratingFunction.d4K`. Where a base does not exist or
        gives no probability, the other one is used, and else the normal base.

        At order 1 ``"auto"`` is the default for a variable with an absolute skewness above 1.5, and
        ``"LR"`` for others. Of gamma, inverse Gaussian, beta, noncentral chi-square, negative
        binomial, compound Poisson and other variables with a skewness of 2 to 10, it was clearly
        better at about 280 points and clearly worse at 10. The fourth cumulant must not need
        numerical differentiation of ``K`` itself, else the default is ``"LR"`` too.

        Close to :math:`t=0` both approximations suffer from catastrophic cancellation,
        so they are quadratically interpolated between the limit and the values at
        :math:`t=\pm h`, with :math:`h` given by ``_cdf_singular_width`` in
        standardized units :math:`t\sqrt{K''(0)}`.

        With ``order=2``, the second-order Lugannani-Rice approximation of Daniels (1987),
        (4.5)-(4.6), i.e., with his term :math:`b_1`, not his Esscher-type :math:`Q^{(2)}`, (3.11);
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

        The added term only helps while it is small. For a very skewed variable it is not, also
        far from the mean, and the result can be a possible but wrong probability. So the
        first-order approximation is used where the added term exceeds half the probability of
        the smaller tail, where :math:`|\kappa|>1/2`, and where the second-order value is
        negative or above the Chernoff bound. The result jumps where the two change over, and
        the first order is itself rough there: for an inverse Gaussian variable with mean 10 and
        shape 1 the cdf at 50 is 0.994, exact 0.956. :meth:`ppf` inverts the formula without
        these corrections, so do not trust its second-order quantiles for such a variable.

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
            'BN' for Barndorff-Nielsen approximation, or 'chi2', 'IG' or 'auto' for a nonnormal
            base, see above. Default is 'auto' for a skewed variable at order 1, and else 'LR'.
        delta : float, optional
            Span of the lattice, for a discrete random variable. Default is ``None``:
            continuous. Otherwise ``x`` must lie on the lattice and the second continuity
            correction of Daniels (1987), see Butler (2007), Section 1.2.3, is used:
            :math:`P(X\leq x)` is approximated at :math:`x+\delta/2`, using
            :math:`u = 2\sinh(t\delta/2)\sqrt{K''(t)}/\delta`. If only ``t`` is
            given, it must solve the saddle point equation at :math:`x+\delta/2`. For a sample
            mean this is the span of the mean, see :class:`UnivariateSaddlePointApproxMean`.
        correction : int, optional
            Continuity correction for a lattice, only with ``delta``: 2 (default) for the
            second continuity correction above, the one with :math:`2\sinh`, or 1 for the first
            continuity correction, which Wang (1990, resampling analysis) uses as well, of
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
            about 1e-16. For a lattice it is :math:`P(X\geq x+\delta)`, so :math:`P(X\geq x)`
            takes ``x - delta``. The multivariate classes differ: there ``tail="upper"`` is the
            orthant :math:`P(X\geq x)`, with ``x`` included.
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
        [5] Reid (1988) - Saddlepoint methods and statistical inference
        [6] Wang (1990) - Saddlepoint approximations in resampling analysis. Annals of the
            Institute of Statistical Mathematics 42(1)
        [7] Wood, Booth, Butler (1993) - Saddlepoint approximations to the CDF of some statistics
            with nonnormal limit distributions. JASA 88(422)
        """
        if x is None and t is None:
            raise ValueError("either x or t should be specified")
        if delta is not None and not delta > 0:
            raise ValueError("delta must be positive")
        correction = _check_correction(correction, delta)
        _check_order(order)
        if backend is None:
            backend = self._default_backend(order)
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
        x, t = np.asanyarray(x), np.asanyarray(t)
        kwargs = {"delta": delta, "correction": correction, "tail": tail}
        y = self._cdf_formula(x, t, backend=backend, order=order, **kwargs)
        y = self._bound_cdf(y, x, t, order=order, backend=backend, **kwargs)
        if delta is None:
            y = self._flatten_hump(y, x, t, tail, order, backend)
        y = np.where(np.isnan(y), fillna, y)
        return y.tolist() if y.ndim == 0 else wrapper.wrap(y)

    def _cdf_formula(self, x, t, backend="LR", delta=None, correction=2, order=1, tail="lower"):
        """
        The approximation of :meth:`cdf` at the saddle points ``t`` of the (continuity
        corrected) points ``x``, without the bounds of :meth:`_bound_cdf`.
        """
        kwargs = {"delta": delta, "correction": correction}
        if backend == "BN":
            return np.asanyarray(self._spapprox_cdf_BN(x, t, tail=tail, **kwargs))
        if backend in ("chi2", "IG", "auto"):
            return np.asanyarray(self._spapprox_cdf_base(x, t, backend, tail=tail, **kwargs))
        if backend != "LR":
            raise ValueError("backend must be 'LR', 'BN', 'chi2', 'IG' or 'auto'")
        y = np.asanyarray(self._spapprox_cdf_LR(x, t, tail=tail, **kwargs))
        if order == 2:
            term = self._cdf_order2_term(x, t, **kwargs)
            y = y - term if tail == "lower" else y + term
        return y

    def _smooth_cdf(self, t, delta=None, correction=None, **kwargs):
        """
        :meth:`_cdf_formula` as a function of ``t`` alone, for the searches over ``t``: unlike
        :meth:`cdf` it does not jump at the ends of the support, and they recognize the end of
        its usable range by the values it takes there.
        """
        correction = _check_correction(correction, delta)
        x, t = np.asanyarray(self.cgf.dK(t)), np.asanyarray(t)
        y = self._cdf_formula(x, t, delta=delta, correction=correction, **kwargs)
        return y.tolist() if y.ndim == 0 else y

    def _bound_cdf(self, y, x, t, delta=None, correction=2, order=1, tail="lower", backend="LR"):
        r"""
        Correct the approximation ``y`` of :meth:`_cdf_formula` where it breaks down: near and
        beyond the ends of the support, and for a very skewed variable.

        A second-order value is replaced by the first-order one where the second-order term is
        not small, see :func:`_order2_unreliable`.
        First-order values that are far too small in the tail, or outside [0, 1], are
        replaced by those with a nonnormal base, see :func:`_lr_too_small`, and the
        tail in the direction of ``t`` is capped, see :func:`_chernoff_cap`. At and beyond
        an end the probability is exact: 0, 1, or determined by the atom there. For a lattice
        it is also exact one point below the upper end. In between, the atoms bound it.
        """

        def formula(backend):
            return lambda: self._cdf_formula(
                x, t, backend=backend, delta=delta, correction=correction, tail=tail
            )

        Kt = np.asanyarray(self.cgf.K(t))
        first = None
        if order == 2:
            first = formula("LR")()
            kappa = self._second_order_terms(t)[1]
            bad = _order2_unreliable(y, first, x, t, Kt, kappa)
            first = _replace_too_small(first, x, t, Kt, tail, formula("BN"), formula("auto"))
            y = np.where(bad, first, y)
        elif backend == "LR":
            y = _replace_too_small(y, x, t, Kt, tail, formula("BN"), formula("auto"))
        y = _chernoff_cap(y, x, t, Kt, tail, first, formula("auto"))
        # x is where the saddle point equation is solved; the probability is that of X <= point
        point = x if delta is None else x - _saddle_point_offset("lower", delta, correction)
        return self._bound_by_atoms(y, point, tail, delta)

    def _bound_by_atoms(self, y, point, tail="lower", delta=None):
        """
        Correct the probability ``y`` of ``X <= point``, or of ``X > point`` for the upper tail,
        with the atoms at the ends of the support, see :meth:`_bound_cdf`. Also for the cdfs that
        a mixture computes for all its components at once.
        """
        if np.all(np.isinf(self._support_ends())):
            return y
        return _bound_by_atoms(y, point, *self._end_atoms(), tail, delta)

    def _flatten_hump(self, y, x, t, tail="lower", order=1, backend="LR"):
        """
        Make the cdf, or upper tail, ``y`` of :meth:`_bound_cdf` increase (decrease) in ``x`` for
        a variable with an atom at an end of its support and a density next to it, such as a
        compound sum, see :meth:`_density_at_atom`: ``y`` is kept between the neighbouring
        values of :meth:`_increasing_cdf`, which the quantiles invert too. So it is flat across a
        hump, and the same as before elsewhere. A discrete variable is left alone: its cdf can
        have several humps, and the batched cdfs of the mixtures should agree with it.
        """
        if not self._density_at_atom():
            return y
        lo, hi = self._support_ends()
        inside = np.isfinite(y) & np.isfinite(t) & (x > lo) & (x < hi) & ~self._at_support_end(x)
        if not np.any(inside):
            return y
        ts, ys = self._increasing_cdf(tail, order, backend)[:2]
        sign = 1 if tail == "lower" else -1
        ys = np.concatenate([[-np.inf], ys, [np.inf]])
        i = np.searchsorted(ts, np.where(inside, t, 0.0))
        return np.where(inside, sign * np.clip(sign * y, ys[i], ys[i + 1]), y)

    def _density_at_atom(self):
        r"""
        Whether an end of the support has both an atom and a density that reaches it. Then
        :math:`d(t)=K(t)-te-\log P(X=e)` vanishes as a power of :math:`1/|t|`, and every time
        :math:`t` doubles :math:`\log d` falls by the same amount. With a gap next to the atom,
        as for a discrete variable, :math:`d` vanishes exponentially, and the fall doubles.
        """
        if not hasattr(self, "_density_at_atom_cache"):
            lo, hi, p_lo, p_hi = self._end_atoms()
            self._density_at_atom_cache = False
            for end, sign, p in ((lo, -1, p_lo), (hi, 1, p_hi)):
                if not p > 0:
                    continue
                d = self._log_end_bounds(end, sign) - np.log(p)
                # Up to the rounding and the error of log(p)
                d = d[np.logical_and.accumulate(d > 1e-7)]
                falls = -np.diff(np.log(d[-3:]))
                if len(falls) == 2 and falls[1] < 1.5 * falls[0]:
                    self._density_at_atom_cache = True
        return self._density_at_atom_cache

    def _increasing_cdf(self, tail="lower", order=1, backend="LR"):
        """
        A table of the bounded cdf for a variable with an atom at an end of its support: the
        saddle points ``t``, the cdf there made increasing by :meth:`_remove_humps`, and its
        running minimum from above and maximum from below, which differ across a hump. The upper
        tail has a minus sign, so that it increases as well.
        """
        if not hasattr(self, "_bounded_cdf_cache"):
            self._bounded_cdf_cache = {}
        key = tail, order, backend
        if key not in self._bounded_cdf_cache:
            p_lo, p_hi = self._end_atoms()[2:]
            t = self._t_grid(1e6, 400)
            y = self._bounded_cdf(t, tail, order, backend)
            t, y = t[np.isfinite(y)], y[np.isfinite(y)]
            bounds = (p_lo, 1 - p_hi) if tail == "lower" else (p_lo - 1, -p_hi)
            z = np.clip(y, *bounds)
            hump = np.minimum.accumulate(z[::-1])[::-1], np.maximum.accumulate(z)
            self._bounded_cdf_cache[key] = t, self._remove_humps(t, y), *hump
        return self._bounded_cdf_cache[key]

    def _bounded_cdf(self, t, tail="lower", order=1, backend="LR"):
        """
        The cdf with the bounds of :meth:`_bound_cdf`, humps included, at the saddle points
        ``t``. The upper tail has a minus sign, so that it increases in ``t`` too.
        """
        with np.errstate(all="ignore"):
            x, t = np.asanyarray(self.cgf.dK(t)), np.asanyarray(t)
            y = self._cdf_formula(x, t, backend=backend, order=order, tail=tail)
            y = self._bound_cdf(y, x, t, order=order, backend=backend, tail=tail)
        return y if tail == "lower" else -y

    def _support_ends(self):
        """
        :meth:`support`, but with an infinite bound where the domain of ``t`` is bounded: a
        finite limit of :math:`K'` is an end of the support only if ``t`` is unbounded on that
        side, as a bounded variable has a finite :math:`K` there.
        """
        return tuple(
            end if np.isinf(b) else sign * np.inf
            for end, b, sign in zip(self.support(), self._t_domain_bounds(), (-1, 1))
        )

    def _at_support_end(self, x):
        """
        Whether ``x`` is a finite end of the support, up to rounding. The saddle point equation
        has no solution there, but its solver can stop at a large ``|t|`` where :math:`K'(t)`
        equals the end to rounding.
        """
        x = np.asarray(x, dtype=float)
        ends = [end for end in self._support_ends() if np.isfinite(end)]
        return np.any([np.abs(x - end) <= 1e-14 * abs(end) for end in ends], axis=0)

    def _end_atom(self, end, sign, max_iter=60, tol=1e-8):
        r"""
        The probability :math:`P(X=e)` of the finite end :math:`e` of the support, the limit of
        :math:`e^{K(t)-te}` as :math:`t\to\pm\infty` (``sign``); 0 if :math:`K(t)-te` does not
        converge, as for a continuous variable. It can converge slowly, e.g., as :math:`|t|^{-a}`
        for a compound Poisson sum of gamma variables with shape :math:`a`; then the steps shrink
        by a constant factor for a :math:`t` that doubles, and their sum is extrapolated.
        """
        logs = self._log_end_bounds(end, sign, max_iter, tol)
        if len(logs) < 2:
            return 0.0
        limit, step = logs[-1], logs[-1] - logs[-2]
        if abs(step) > tol:
            steps = np.diff(logs[-4:])
            with np.errstate(all="ignore"):
                ratios = steps[1:] / steps[:-1]
            # The steps of a density that is a power of the distance to the end do not shrink
            if len(ratios) < 2 or not 0 < ratios[-1] < 0.9 or abs(ratios[1] - ratios[0]) > 0.01:
                return 0.0
            rest = step * ratios[-1] / (1 - ratios[-1])
            if abs(rest) > 0.1:
                return 0.0
            limit += rest
        return float(np.exp(min(limit, 0.0)))

    def _log_end_bounds(self, end, sign, max_iter=60, tol=1e-8):
        """:math:`K(t)-te` for :meth:`_end_atom`, at a :math:`t` that doubles every step."""
        ts = sign * 2.0 ** np.arange(max_iter) / np.sqrt(float(self.cgf.d2K0))
        # Beyond this t, rounding dominates: of t * end, and of the t * loc inside K(t)
        size = max(abs(end), abs(float(self.cgf.dK0)))
        ts = ts[np.abs(ts) * size * np.finfo(float).eps < tol / 10]
        with np.errstate(all="ignore"):
            logs = np.asarray(self.cgf.K(ts), dtype=float) - ts * end
        return logs if np.all(np.isfinite(logs)) else logs[: np.argmin(np.isfinite(logs))]

    def _end_atoms(self):
        """The ends of the support, see :meth:`_support_ends`, and the probabilities there."""
        if not hasattr(self, "_end_atoms_cache"):
            ends = self._support_ends()
            atoms = (
                self._end_atom(e, s) if np.isfinite(e) else 0.0 for e, s in zip(ends, (-1, 1))
            )
            self._end_atoms_cache = (*ends, *atoms)
        return self._end_atoms_cache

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
        backend=None,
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

        For a very skewed variable the Lugannani-Rice approximation rises above 1 around the
        mean, or even decreases, and its inverse can be far below the quantile. If so, all
        quantiles of the variable are those of the cdf with a nonnormal base, ``backend="auto"`` in
        :meth:`cdf`, whatever the ``order``, and a ``RuntimeWarning`` says that they can be rough.
        They are exact for a gamma and an inverse Gaussian variable. If only the far tail is
        too small, just the quantiles there are those of ``backend="auto"``, as
        in :meth:`cdf`, without a warning; not for ``order=2``.

        A variable with an atom at an end of its support, e.g., the mean of a small sample, has
        that end as the quantile of all levels that the atom covers. The other quantiles invert
        :meth:`cdf` with its bounds. If it passes a level more than once, next to the atom or
        between two peaks of the density, the crossing nearest to the mean is returned, with a
        ``RuntimeWarning``.

        Parameters
        ----------
        q : array_like
            The values at which to evaluate the inverse cumulative distribution function.
        fillna : float, optional
            The value to replace NaNs with.
        t0 : float or array_like, optional
            Starting value(s) of :math:`t` for the root finder. Default is 0.
        ttol : float, optional
            Tolerance on the cdf for accepting a solution, relative to the smaller of ``q`` and
            ``1 - q``. Default is 1e-4.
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
        backend : str, optional
            The cdf that is inverted, see :meth:`cdf`, with the same default: ``"auto"`` for a
            skewed variable at order 1, and else ``"LR"``, with the exceptions above. One that is
            given, other than ``"LR"``, is solved in :math:`\log` scale as for ``tail="upper"``,
            ignores the fit, and does not combine with ``order=2`` or ``delta``.
        **kwargs
            Passed on to the root finder, e.g., ``method``; not with ``tail="upper"``. The
            quantiles of a very skewed variable, and of one with an atom at an end of its
            support, ignore these, ``t0`` and ``ttol``.

        Returns
        -------
        float or array_like
            The approximate quantiles.

        Notes
        -----
        For ``q`` equal to 0 or 1, the lower or upper bound of the support is returned, see
        :meth:`support` (the other way round for ``tail="upper"``).
        """
        if not np.all((0 <= np.asanyarray(q)) & (np.asanyarray(q) <= 1)):
            raise ValueError("q must lie in [0, 1]")
        if delta is not None and not delta > 0:
            raise ValueError("delta must be positive")
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be either 'lower' or 'upper'")
        if backend not in (None, "LR", "BN", "chi2", "IG", "auto"):
            raise ValueError("backend must be 'LR', 'BN', 'chi2', 'IG' or 'auto'")
        if backend not in (None, "LR") and (order != 1 or delta is not None):
            raise ValueError("order=2 and delta require backend='LR'")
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
                    backend=backend,
                    **kwargs,
                )
            return out
        if backend not in (None, "LR"):
            return self.cgf.dK(self._tail_t_of_backend(q, tail, backend))
        if delta is not None:
            return self._lattice_ppf(
                q, delta, correction, t0, ttol, order, tail, base=backend, **kwargs
            )
        if self._ppf_backend(order, base=backend) == "bounded":
            return self._bounded_quantile(q, tail, order, base=backend)[0]
        if tail == "upper":
            return self.cgf.dK(self._isf_t(q, order=order, base=backend))
        t = self._ppf_t(q, t0=t0, ttol=ttol, order=order, base=backend, **kwargs)
        return self.cgf.dK(t)

    def _lattice_ppf(
        self,
        q,
        delta,
        correction,
        t0=None,
        ttol=1e-4,
        order=1,
        tail="lower",
        base=None,
        **kwargs,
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
            x = np.asanyarray(x, dtype=float)
            with np.errstate(all="ignore"):
                y = self.cdf(x=x, order=order, tail=tail, backend=base, **cdf_kwargs)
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
                t = self._isf_t(q[solve], order=order, cdf_kwargs=cdf_kwargs, base=base)
            else:
                if t0 is not None and np.ndim(t0) > 0:
                    t0 = np.atleast_1d(t0)[solve]
                t = self._ppf_t(
                    q[solve],
                    t0=t0,
                    ttol=ttol,
                    order=order,
                    cdf_kwargs=cdf_kwargs,
                    base=base,
                    **kwargs,
                )
            offset = delta if correction == 1 else delta / 2
            xc = np.asanyarray(self.cgf.dK(t), dtype=float) - offset
            x = origin + delta * np.ceil((xc - origin) / delta)
            qs = q[solve]
            x = np.where(short(x, qs), x + delta, x)
            x = np.where(reached(x - delta, qs), x - delta, x)
            out[solve] = x
        return out[0] if scalar else out

    def _t_grid(self, width, num):
        r"""
        Grid of ``num`` points on either side of :math:`t=0`, equally spaced in
        :math:`\log|t|` up to ``width`` standardized units, and towards a bound of the domain.
        """
        scale = 1 / np.sqrt(float(self.cgf.d2K0))
        ts = [np.zeros(1)]
        for bound, sign in zip(self._t_domain_bounds(), (-1, 1)):
            t = scale * np.geomspace(1e-3, width, num=num)
            if np.isfinite(bound):
                b = abs(bound)
                t = np.append(t[t < b / 2], b * (1 - np.geomspace(0.5, 1e-6, num=num)))
            ts.append(sign * t)
        return np.unique(np.concatenate(ts))

    def _cdf_failure(self, delta=None, correction=None, **kwargs):
        r"""
        How far :meth:`_smooth_cdf` is from a distribution function: the most by which it
        decreases in :math:`t` or leaves :math:`[0,1]`, on a grid of saddle points. For a
        lattice only at those of lattice points within the support.
        """
        t = self._t_grid(1e3, 100)
        with np.errstate(all="ignore"):
            if delta is not None:
                lower, upper = self.support()
                x = np.asarray(self.cgf.dK(t), dtype=float)
                x = x - (delta if correction == 1 else delta / 2)
                slack = 1e-9 * delta
                t = t[(x >= lower - slack) & (x <= upper - delta + slack)]
            y = np.asarray(self._smooth_cdf(t, delta=delta, correction=correction, **kwargs))
        y = y[np.isfinite(y)]
        if len(y) == 0:
            return 0.0
        return max(np.max(np.maximum.accumulate(y) - y), np.max(y) - 1, -np.min(y))

    def _ppf_backend(self, order=1, delta=None, correction=None, base=None):
        r"""
        What the quantiles invert: ``"LR"``, ``"auto"``, ``"BN"`` or ``"bounded"``, given the
        ``base``, the backend of :meth:`cdf`: ``"LR"`` or ``None`` for :meth:`_default_backend`.

        Where that is ``"auto"``, it is inverted itself, for a continuous variable with an atom
        with its bounds, ``"bounded"``. The rest of this is for ``"LR"``.

        ``"LR"`` is the formula itself, if it is increasing within :math:`[0,1]`, see
        :meth:`_cdf_failure`.

        For a very skewed variable the Lugannani-Rice formula rises above 1 before or around the
        mean and comes down again, so that it has a root far below the quantile. The
        cdf with a nonnormal base usually is increasing there, ``"auto"``, and else the
        Barndorff-Nielsen formula, ``"BN"``. It is used for all quantiles of
        the variable, as they would not increase in ``q`` if the formula depended on ``q``.

        Near an end of the support with an atom, both formulas turn around, see
        :meth:`_bound_cdf`. Then the quantiles invert the cdf with its bounds, ``"bounded"``, see
        :meth:`_bounded_quantile`. The second-order formula can fail there where the first order
        does not. The two causes are far apart: the Barndorff-Nielsen formula fails by less than
        0.004 for the skewed variables without an atom that were tried, and by more than 0.07 for
        those with one. The lattice cdf is evaluated between the lattice points, away from the
        ends, so with ``delta`` it is ``"LR"`` instead of ``"bounded"``.
        """
        if not hasattr(self, "_ppf_backend_cache"):
            self._ppf_backend_cache = {}
        base = self._default_backend(order) if base is None else base
        key = (order, delta, correction, base)
        if key not in self._ppf_backend_cache and base == "auto":
            atoms = delta is None and any(p > 0 for p in self._end_atoms()[2:])
            self._ppf_backend_cache[key] = "bounded" if atoms else "auto"
        if key not in self._ppf_backend_cache:
            kwargs = {"delta": delta, "correction": correction}
            backend = "LR"
            if self._cdf_failure(order=order, **kwargs) > 1e-4:
                backend = "bounded" if delta is None else "LR"
                # A small atom shows only at a t beyond the grid
                atoms = delta is None and any(p > 0 for p in self._end_atoms()[2:])
                if (
                    not atoms
                    and (order == 1 or self._cdf_failure(**kwargs) > 1e-4)
                    and self._cdf_failure(backend="BN", **kwargs) < 1e-2
                ):
                    increasing = self._cdf_failure(backend="auto", **kwargs) < 1e-2
                    backend = "auto" if increasing else "BN"
            self._ppf_backend_cache[key] = backend
        return self._ppf_backend_cache[key]

    def _remove_humps(self, t, y):
        """
        Make ``y``, a lower tail cdf at the increasing ``t`` (or minus the upper tail, below 0),
        increasing: going away from ``t = 0``, a value is kept until the cdf passes it. If the
        atom of an end covers the mean, its hump does so too, and the start is the other end.
        """
        y = np.array(y, dtype=float)
        n = min(np.searchsorted(t, 0.0), len(t) - 1)
        p_lo, p_hi = self._end_atoms()[2:]
        shift = 1.0 if y[-1] <= 0 else 0.0
        slack = 1e-12  # the cdf is bounded by the atoms, up to rounding
        if p_lo > 0 and y[n] + shift <= p_lo + slack:
            n = len(t) - 1
        elif p_hi > 0 and y[n] + shift >= 1 - p_hi - slack:
            n = 0
        y[n:] = np.maximum.accumulate(y[n:])
        y[: n + 1] = np.minimum.accumulate(y[: n + 1][::-1])[::-1]
        return y

    def _bounded_quantile(self, q, tail="lower", order=1, base=None):
        r"""
        The quantiles :math:`x` and their saddle points :math:`t`, from the cdf with the bounds of
        :meth:`cdf`, for a variable with an atom at an end of its support.

        An end is the quantile of all levels that its atom covers, with :math:`t=\pm\infty`. In
        between, the formula with its bounds can have a hump next to the atom, so that it passes a
        level more than once. The crossing nearest to the mean is taken, see
        :meth:`_remove_humps`, which increases in ``q``. It is found on the grid of
        :meth:`_increasing_cdf`, and refined by Brent's method. The levels of a hump give a warning.
        """
        backend = self._default_backend(order) if base is None else base
        lo, hi, p_lo, p_hi = self._end_atoms()
        sign = 1 if tail == "lower" else -1
        ts, ys, low, high = self._increasing_cdf(tail, order, backend)
        xtol = 1e-15 / np.sqrt(float(self.cgf.d2K0))  # in the unit of t
        q = np.asarray(q, dtype=float)
        level = sign * q.ravel()
        slack = 1e-12  # for the rounding of the atoms
        if tail == "lower":
            at_lo, at_hi = level <= p_lo + slack, level > 1 - p_hi + slack
        else:
            at_lo, at_hi = -level >= 1 - p_lo - slack, -level < p_hi * (1 - slack)
        fitted = tail == "lower" and order == 1 and hasattr(self, "_cdf_cache")
        fitted = fitted and backend == self._default_backend()
        if fitted:
            t = np.interp(level, self._cdf_cache, self._ppf_t_cache)
            t = np.where(at_lo, -np.inf, np.where(at_hi, np.inf, t))
        else:

            def f(t, level):
                return float(self._bounded_cdf(t, tail, order, backend)) - level

            # The first point of the table at or above the level
            i = np.searchsorted(ys, level)
            at_lo, at_hi = at_lo | (i == 0), ~at_lo & (at_hi | (i == len(ys)))
            t = np.where(at_lo, -np.inf, np.inf)
            for j in np.flatnonzero(~at_lo & ~at_hi):
                a, b = ts[i[j] - 1], ts[i[j]]
                t[j] = spo.brentq(f, a, b, args=(level[j],), xtol=xtol, rtol=1e-13)
        inside = np.isfinite(t)
        x = np.where(at_lo, lo, hi)
        x[inside] = self.cgf.dK(t[inside])
        gap = 0.005
        # The levels passed more than once; low and high increase in t
        hump = np.concatenate([[False], (high - low) > 2 * gap, [False]])
        starts, stops = np.flatnonzero(np.diff(hump.astype(int))).reshape(-1, 2).T
        twice = [
            np.any(
                (level[inside] > low[a:b].min() + gap) & (level[inside] < high[a:b].max() - gap)
            )
            for a, b in zip(starts, stops)
        ]
        if np.any(twice):
            warnings.warn(
                "The saddle point cdf passes the level of the quantile more than once, next to an "
                "atom at an end of the support or between two peaks of the density. The quantile "
                "is one of the crossings, and can be far off: the cdf itself is wrong there. If a "
                "few large terms of a sum cause this, condition on them, e.g., with split='auto' in "
                "MixtureSaddlePointApprox.from_gaussian_copula for a loan portfolio",
                RuntimeWarning,
                stacklevel=4,
            )
        return x.reshape(q.shape), t.reshape(q.shape)

    def _warn_rough_quantile(self, **cdf_kwargs):
        """Warn for a variable for which the Lugannani-Rice formula fails."""
        if self._ppf_backend(base="LR", **cdf_kwargs) not in ("BN", "auto"):
            return
        warnings.warn(
            "The variable is so skewed that the Lugannani-Rice cdf is not increasing within "
            "[0, 1]. The quantile inverts a cdf with a nonnormal base instead, which is exact for "
            "gamma and inverse Gaussian variables, but can be only a rough approximation for others",
            RuntimeWarning,
            stacklevel=5,
        )

    def _isf_t(self, q, order=1, cdf_kwargs=None, base=None):
        r"""
        Saddle point :math:`t` of the upper quantile, the solution of
        :math:`\log\hat P(X>K'(t))=\log q`, for ``q`` strictly between 0 and 1, see
        :meth:`ppf`.
        """
        cdf_kwargs = {} if cdf_kwargs is None else cdf_kwargs
        backend = self._ppf_backend(order, base=base, **cdf_kwargs)
        if backend in ("BN", "auto"):
            self._warn_rough_quantile(**cdf_kwargs)
            return self._tail_t_of_backend(q, "upper", backend, **cdf_kwargs)
        t = self._tail_t(
            q, "upper", lambda t: self._smooth_cdf(t, order=order, tail="upper", **cdf_kwargs)
        )
        return self._correct_quantile_t(t, q, "upper", order, **cdf_kwargs)

    def _lr_too_small_at(self, t, tail="lower", delta=None, correction=None):
        """:func:`_lr_too_small` at the saddle points ``t``: where :meth:`cdf` is not LR."""
        t = np.asanyarray(t, dtype=float)
        x, Kt = np.asanyarray(self.cgf.dK(t)), np.asanyarray(self.cgf.K(t))
        kwargs = {"delta": delta, "correction": correction, "tail": tail}
        y = np.asanyarray(self._smooth_cdf(t, **kwargs))
        if not np.any(_lr_too_small(y, x, t, Kt, tail)):
            return np.zeros(t.shape, dtype=bool)
        bn = np.asanyarray(self._smooth_cdf(t, backend="BN", **kwargs))
        return np.isfinite(bn) & _lr_too_small(y, x, t, Kt, tail, bn)

    def _correct_quantile_t(self, t, q, tail, order=1, **cdf_kwargs):
        """
        The roots ``t`` of the Lugannani-Rice formula at the levels ``q``, replaced by those of the
        one with a nonnormal base where :meth:`cdf` uses that, so that the quantile inverts
        :meth:`cdf`. They still increase in the level: the replaced ones lie farther from the
        mean. Not for ``order=2``, whose quantiles invert the formula itself.
        """
        if order != 1:
            return t
        bad = self._lr_too_small_at(t, tail, **cdf_kwargs)
        if not np.any(bad):
            return t
        t, q = np.array(t, dtype=float), np.asarray(q, dtype=float)
        t[bad] = self._tail_t_of_backend(q[bad], tail, "auto", **cdf_kwargs)
        return t

    def _tail_t_of_backend(self, q, tail, backend, **cdf_kwargs):
        r"""
        :meth:`_tail_t` of the cdf with the given ``backend`` and the bounds of :meth:`cdf`, for the
        quantiles where :meth:`_ppf_backend` picks it. The search can go far, as a density that
        is infinite at the end of its support has :math:`|t|` up to the largest float.

        All levels are bracketed at once in a table, by the crossing nearest to :math:`t=0`, and
        solved together by the method of Ridders. Only those beyond the table are searched.
        """

        def prob(t):
            return self.cdf(t=t, backend=backend, tail=tail, **cdf_kwargs)

        q = np.asarray(q, dtype=float)
        logq = np.log(q.ravel())

        def log_tail(t):  # increasing in t
            with np.errstate(all="ignore"):
                S = np.asarray(prob(t), dtype=float)
                y = np.log(np.where((S > 0) & (S < np.inf), S, np.nan))
            return -y if tail == "upper" else y

        level = -logq if tail == "upper" else logq
        ts = self._t_grid(1e3, 60)
        ys = log_tail(ts)
        n = np.searchsorted(ts, 0.0)
        a, b = np.full((2, len(level)), np.nan)
        for sign in (1, -1):
            # Away from t = 0, up to where the tail underflows or the formula breaks down
            tt, yy = (ts[n:], ys[n:]) if sign > 0 else (ts[n::-1], ys[n::-1])
            stop = np.argmax(np.isnan(yy)) if np.any(np.isnan(yy)) else len(yy)
            if stop < 2:
                continue
            todo = np.flatnonzero(sign * (level - yy[0]) >= 0)
            i = np.searchsorted(np.maximum.accumulate(sign * yy[:stop]), sign * level[todo])
            i = np.maximum(i, 1)
            todo, i = todo[i < stop], i[i < stop]
            a[todo], b[todo] = np.sort([tt[i - 1], tt[i]], axis=0)
        t = np.full(level.shape, np.nan)
        found = np.isfinite(a)
        if np.any(found):
            t[found] = _ridders(log_tail, a[found], b[found], level[found])
        rest = np.isnan(t)
        if np.any(rest):
            t[rest] = self._tail_t(q.ravel()[rest], tail, prob, max_iter=2000, at_jump=True)
        return t.reshape(q.shape)

    def _tail_t(self, q, tail, prob, max_iter=200, at_jump=False):
        r"""
        Saddle point :math:`t` where ``prob(t)``, the probability of the ``tail``, is ``q``, solved
        in log scale. The upper tail decreases in :math:`t`, the lower one increases. The bracket is
        searched from :math:`t=0` in steps of :math:`1/\sqrt{K''(0)}` that double; a step that
        would leave the domain, or where the tail is not finite, halves the distance to the last
        good point instead. Then Brent's method. Where no bracket is found the result is NaN, or with
        ``at_jump`` the last good point: at an end of the support the probability jumps to 0 or 1.
        """
        lower, upper = self._t_domain_bounds()
        step0 = 1 / np.sqrt(float(self.cgf.d2K0))

        def f(t, logq):
            with np.errstate(all="ignore"):
                S = float(prob(t))
            if not 0 < S < np.inf:
                return np.nan
            return np.log(S) - logq if tail == "upper" else logq - np.log(S)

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
                    if step < 1e-15 * max(step0, abs(a)):
                        return a if at_jump else np.nan
                    continue
                if sign * fb <= 0:
                    lo, hi = sorted((a, b))
                    return spo.brentq(lambda t: f(t, logq), lo, hi, xtol=1e-15 * step0, rtol=1e-13)
                a, step = b, 2 * abs(b - a)
            return np.nan

        q = np.asanyarray(q, dtype=float)
        return np.reshape([solve(qq) for qq in q.ravel()], q.shape)

    def _ppf_t(self, q, t0=None, ttol=1e-4, order=1, cdf_kwargs=None, base=None, **kwargs):
        r"""
        Saddle point :math:`t` of the quantile, the solution of :math:`\hat F(K'(t))=q`, for
        ``q`` strictly between 0 and 1, see :meth:`ppf`. The cdf is of the given ``order``,
        and ``cdf_kwargs`` (e.g., a lattice ``delta``) are passed on to it; the cdf is only
        ever evaluated given ``t``.
        """
        q = np.asanyarray(q)
        cdf_kwargs = {} if cdf_kwargs is None else cdf_kwargs
        backend = self._ppf_backend(order, base=base, **cdf_kwargs)
        if backend == "bounded":
            return self._bounded_quantile(q, order=order, base=base)[1]
        if backend in ("BN", "auto"):
            self._warn_rough_quantile(**cdf_kwargs)

        if (
            order == 1
            and not cdf_kwargs
            and base in (None, self._default_backend())
            and hasattr(self, "_cdf_cache")
            and hasattr(self, "_ppf_t_cache")
        ):
            t = np.interp(q, self._cdf_cache, self._ppf_t_cache)
        elif backend in ("BN", "auto"):
            t = self._tail_t_of_backend(q, "lower", backend, **cdf_kwargs)
        else:
            t = self._solve_quantile_t(q, t0, ttol, order, cdf_kwargs, **kwargs)
            t = self._correct_quantile_t(t, q, "lower", order, **cdf_kwargs)
        return t

    def _solve_quantile_t(self, q, t0, ttol, order, cdf_kwargs, **kwargs):
        r"""
        The root :math:`t` of :math:`\hat F(K'(t))=q` for :meth:`_ppf_t`, by the general root
        finders of scipy.

        They search for :math:`s=t\sqrt{K''(0)}`, which does not depend on the unit of the
        variable. Their tolerances are absolute, and :math:`t` itself is tiny for a variable with
        a large scale. A root is accepted if its cdf is within ``ttol`` of ``q``, relative to the
        smaller of ``q`` and ``1 - q``. If no method finds one, :meth:`_tail_t` searches in log
        scale, unless the caller picked the method.
        """
        unit = 1 / np.sqrt(float(self.cgf.d2K0))
        # What the caller passes on to the root finder is in terms of t
        for name in ("x1", "xtol"):
            if kwargs.get(name) is not None:
                kwargs[name] = kwargs[name] / unit
        if kwargs.get("bracket") is not None:
            kwargs["bracket"] = [b / unit for b in kwargs["bracket"]]
        for name, power in (("fprime", 1), ("fprime2", 2), ("jac", 1)):
            if callable(kwargs.get(name)):
                kwargs[name] = lambda s, f=kwargs[name], c=unit**power: c * f(s * unit)

        def cdf(s):
            return self._smooth_cdf(s * unit, order=order, **cdf_kwargs)

        # A cdf near 1 is only known up to rounding
        tol = np.where(q < 0.5, ttol * q, np.maximum(ttol * (1 - q), 1e-15))

        def accept(s):
            return np.all(np.abs(cdf(s) - q) <= tol)

        if q.ndim > 0:
            x0 = np.broadcast_to(0.0 if t0 is None else np.asanyarray(t0) / unit, q.shape)
            if "method" in kwargs:
                kwargs["methods"] = [kwargs.pop("method")]
            res = root_with_fallback(
                lambda s: cdf(s) - q, x0, accept=lambda r: r.success and accept(r.x), **kwargs
            )
            if res is not None:
                return np.asanyarray(res.x) * unit
            t = [
                self._solve_quantile_t(qq, s * unit, ttol, order, cdf_kwargs)
                for qq, s in zip(q.ravel(), x0.ravel())
            ]
            return np.reshape(t, q.shape)

        bracket_methods = ["bisect", "brentq", "brenth", "ridder", "toms748"]
        picked = "method" in kwargs
        methods = [kwargs["method"]] if picked else ["newton", "secant", *bracket_methods]
        kwargs["x0"] = 0.0 if t0 is None else float(t0) / unit
        # Failing methods and the bracket search hit overflow, division by zero and
        # "Derivative was zero"; the caller learns of a failure from the exception
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for method in methods:
                kwargs["method"] = method
                if method in bracket_methods and "bracket" not in kwargs:
                    try:
                        kwargs["bracket"] = self._quantile_bracket(q, cdf, unit)
                    except Exception:
                        break  # the other bracketing methods need one too
                try:
                    res = spo.root_scalar(lambda s: cdf(s) - q, **kwargs)
                except Exception:
                    continue
                if res.converged and accept(res.root):
                    return np.asanyarray(res.root * unit)
        if not picked:
            t = self._tail_t(q, "lower", lambda t: self._smooth_cdf(t, order=order, **cdf_kwargs))
            if np.isfinite(t) and accept(t / unit):
                return t
        raise Exception("Failed to solve the saddle point equation.")

    def _quantile_bracket(self, q, cdf, unit):
        r"""
        Interval of :math:`s=t/` ``unit`` where the increasing ``cdf(s)`` passes ``q``. An end
        moves away from 0 by a factor that comes down to 1 as it nears a bound of the domain.
        """

        def expand(sign):
            def defined(s):
                return np.isfinite(s * unit) and not np.isnan(self.cgf.dK(s * unit))

            s = next(sign * 0.9**i for i in range(10000) if defined(sign * 0.9**i))
            scalings = (1 - 1 / fib(i) for i in range(3, 100))
            scaling = next(scalings)
            for _ in range(1000):
                if not sign * (q - cdf(s)) > 0:
                    return s
                if defined(s / scaling):
                    s = s / scaling
                    continue
                scaling = next(scalings, None)
                if scaling is None:
                    break
            # E.g., a level below the atom at an end of the support
            raise ValueError("Could not find a bracket of the quantile")

        lb, ub = expand(-1), expand(1)
        if not cdf(lb) <= q <= cdf(ub):
            raise ValueError("The cdf is assumed to be increasing")
        return [lb, ub]

    def partial_expectation(
        self,
        x=None,
        t=None,
        tail="lower",
        backend=None,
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

        which the tests check. Kwok and Zheng (2018), (5.22b), print it as well.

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
            ``"Martin"`` for (32.19), ``"BW"`` for the Butler and Wood (2004) version (32.20).
            Default is ``"Martin"``, except at order 1 for a skewed variable, see
            :meth:`cdf`. Then the cdf with a nonnormal base is integrated, which is exact for a gamma
            and an inverse Gaussian variable. The two formulas can be far off there: for an inverse
            Gaussian variable with a ratio of shape to mean of 0.6, ``"BW"`` is 0.33 times the exact
            upper tail at a probability of 0.01, and for a gamma variable with shape 0.05
            ``"Martin"`` is 2.1 times it.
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

        At and beyond a finite end of the support the value is exact, as for :meth:`cdf`. Close
        to an end that carries an atom the formulas diverge, and the value is bounded: see
        :meth:`_bound_partial_expectation`.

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
        if x is None and t is None:
            raise ValueError("either x or t should be specified")
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be either 'lower' or 'upper'")
        integrate = backend is None and self._default_backend(order) == "auto"
        backend = "Martin" if backend is None else backend
        _check_pe_options(backend, order)
        if x is None:
            x = self.cgf.dK(t)
        elif t is None:
            t = self._dK_inv(x, **solver_kwargs)
        wrapper = PandasWrapper(x)
        x, t = np.asanyarray(x), np.asanyarray(t)
        if integrate:
            y = self._integrated_partial_expectation(x, t, tail)
        else:
            y = self._partial_expectation(x, t, tail, backend, order)
        y = self._partial_expectation_at_ends(y, x, tail)
        y = np.where(np.isnan(y), fillna, y)
        return y.tolist() if y.ndim == 0 else wrapper.wrap(y)

    def _partial_expectation(self, x, t, tail="lower", backend="Martin", order=1, bound_prob=True):
        """
        The approximation of :meth:`partial_expectation` at the saddle points ``t`` of ``x``,
        bounded near the ends of the support, see :meth:`_bound_partial_expectation`.
        """
        x, t = np.asanyarray(x), np.asanyarray(t)
        mu = self.cgf.dK0
        sign = 1 if tail == "lower" else -1
        p, retval = self._tilted_tail_expectation(x, t, self._own_tilted_mean, tail, order)
        retval = retval[..., 0]
        if order == 2 and bound_prob:
            # As in _bound_cdf: the first order where the second-order terms are not small
            p1, first = self._tilted_tail_expectation(x, t, self._own_tilted_mean, tail, 1)
            kappa = self._second_order_terms(t)[1]
            bad = _order2_unreliable(p, p1, x, t, self.cgf.K(t), kappa)
            p, retval = np.where(bad, p1, p), np.where(bad, first[..., 0], retval)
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
        return self._bound_partial_expectation(retval, p, x, t, tail, order, bound_prob)

    def _bound_partial_expectation(self, y, p, x, t, tail="lower", order=1, bound_prob=True):
        r"""
        Correct the partial expectation ``y``, with tail probability ``p``, where it is
        impossible, which happens near an end of the support, above all one with an atom.

        For :math:`t>0`, :math:`\mathbb{E}[X1_{X\geq x}]=xP(X\geq x)+\mathbb{E}[(X-x)^+]`. Both
        parts are bounded in terms of :math:`B=e^{K(t)-tx}`: the probability by :math:`B`, see
        :func:`_chernoff_cap`, and the excess by

        .. math::
            0\leq\mathbb{E}[(X-x)^+]\leq \min\Big(\frac{B}{et},\,(h-x)p,\,
            \mu-l-(x-l)p\Big),

        with :math:`p=P(X\geq x)` and :math:`[l,h]` the support. The first holds as
        :math:`z^+\leq e^{tz-1}/t`, the others keep the means of :math:`X` on both sides of
        :math:`x` inside the support. The atoms at the ends bound the probability too.
        For :math:`t<0` the same holds for the lower tail and :math:`\mathbb{E}[(x-X)^+]`; the tail against the direction of ``t`` is :math:`\mu` minus
        the other. An impossible probability of order 2 is replaced by that of order 1, one
        outside [0, 1] by the one with a nonnormal base, as in :meth:`cdf`, and an impossible
        excess by the first-order one,
        :math:`|x-\mu|(\phi(w)/|w|-\Phi(-|w|))`, before the bounds apply. Possible values are
        not changed.

        With ``bound_prob=False`` only the excess is corrected, for the expected shortfall:
        there ``x`` is the quantile at which the formula for the probability, not its bound,
        equals the level.
        """
        mu = self.cgf.dK0
        s = np.where(t >= 0, 1.0, -1.0)
        other = s > 0 if tail == "lower" else s < 0
        lo, hi = self._support_ends()
        with np.errstate(all="ignore"):
            log_bound = np.asarray(self.cgf.K(t), dtype=float) - t * x
            bound = np.exp(log_bound)
            # The probability and the excess of the tail in the direction of t
            prob = np.where(other, 1 - p, p)
            excess = s * (np.where(other, mu - y, y) - x * prob)
            # For rounding, which is relative to 1 for a complement
            slack = 1e-10 * np.where(other, 1.0, bound)

            valid = np.isfinite(bound)
            bad_prob = valid & ~((prob >= -slack) & (prob <= bound + slack))
            if not bound_prob:
                bad_prob = np.zeros_like(bad_prob)
            if order == 2 and np.any(bad_prob):
                first = np.asarray(self._spapprox_cdf_LR(x, t, tail=tail), dtype=float)
                prob = np.where(bad_prob, np.where(other, 1 - first, first), prob)
            outside = bad_prob & ((prob < 0) | (prob > 1))
            if np.any(outside):
                new = np.asarray(self._spapprox_cdf_base(x, t, tail=tail), dtype=float)
                new = np.where(other, 1 - new, new)
                prob = np.where(outside & np.isfinite(new), new, prob)
            prob = np.where(bad_prob, np.clip(np.fmin(prob, bound), 0, 1), prob)
            if bound_prob:
                # The atoms at the ends bound it as well, as in _bound_by_atoms
                p_lo, p_hi = self._end_atoms()[2:]
                floor, cap = np.where(s > 0, p_hi, p_lo), 1 - np.where(s > 0, p_lo, p_hi)
                beyond_atom = valid & ((prob < floor) | (prob > cap))
                prob = np.where(beyond_atom, np.clip(prob, floor, cap), prob)
                bad_prob = bad_prob | beyond_atom

            # The distances of x and the mean to the end ahead of x, and to the one behind it
            ahead = np.where(s > 0, hi - x, x - lo)
            behind = np.where(s > 0, x - lo, hi - x)
            mean_behind = np.where(s > 0, mu - lo, hi - mu)
            max_excess = bound / (np.e * np.abs(t))
            # fmin, as inf - inf is NaN for an infinite end
            max_excess = np.fmin(max_excess, ahead * prob)
            max_excess = np.fmin(max_excess, mean_behind - behind * prob)
            max_excess = np.maximum(max_excess, 0)
            slack = slack * (np.abs(x) + np.abs(mu))
            bad_excess = valid & ~((excess >= -slack) & (excess <= max_excess + slack))
            bad = bad_excess | bad_prob
            if not np.any(bad):
                return y
            w = np.sqrt(np.maximum(-2 * log_bound, 0))
            first = np.abs(x - mu) * (sps.norm.pdf(w) / w - sps.norm.sf(w))
            # Its limit at the mean, where w = 0 and |x - mu| / w tends to the standard deviation
            first = np.where(w == 0, np.sqrt(self.cgf.d2K0 / (2 * np.pi)), first)
            first = np.where(np.isfinite(first), first, excess)
            excess = np.where(bad_excess, np.clip(first, 0, max_excess), excess)
            bounded = x * prob + s * excess
            return np.where(bad, np.where(other, mu - bounded, bounded), y)

    def _integrated_partial_expectation(self, x, t, tail="lower"):
        r"""
        The partial expectation of a skewed variable from the integral of its cdf with a
        nonnormal base,

        .. math::
            H(x) = xP(X>x) + \int_x^\infty P(X>y)\,dy, \qquad
            G(x) = xP(X\leq x) - \int_{-\infty}^x P(X\leq y)\,dy.

        The one in the direction of ``t`` is computed, and the other is the mean minus that. At
        the mean the two integrals are both :math:`\mathbb{E}|X-\mu|/2`, but their
        approximations differ unless the cdf is exact. Each side is corrected to their geometric
        mean there, so that the result has no jump: the integral by a constant factor, or on a
        side where the support ends at :math:`e` the expectation of :math:`X-e`, which keeps it
        increasing up to that end.
        """
        x, t = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(t, dtype=float))
        y = np.full(x.shape, np.nan)
        mu = float(self.cgf.dK0)
        if not hasattr(self, "_integrated_tails_cache"):
            self._integrated_tails_cache = [
                abs(self._integrated_tail(0.0, side)) for side in ("lower", "upper")
            ]
        at_mean = self._integrated_tails_cache
        middle = np.sqrt(at_mean[0] * at_mean[1])
        for side, at, end, own in zip(
            ("lower", "upper"), (t < 0, t >= 0), self._support_ends(), at_mean
        ):
            at = at & np.isfinite(t)
            if not np.any(at):
                continue

            def cdf(t):
                x = self.cgf.dK(t)
                y = self.cdf(x=x, t=t, tail=side, backend="auto")
                return np.asarray(y, dtype=float)

            ts, back = np.unique(t[at], return_inverse=True)
            integral = self._integrated_tails(ts, side)[back]
            prob = cdf(t[at])
            # The distance of the mean to the end times the probability on this side of the mean
            whole = abs(mu - end) * float(cdf(0.0)) if np.isfinite(end) else 0.0
            if middle > 0 and whole > max(middle, own):
                part = (x[at] - end) * prob + integral
                value = end * prob + part * (whole - middle) / (whole - own)
            else:
                value = x[at] * prob + integral * (middle / own if middle > 0 else 1.0)
            y[at] = value if tail == side else mu - value
        return y

    def _partial_expectation_at_ends(self, y, x, tail="lower"):
        """
        Replace the partial expectation ``y`` at and beyond a finite end of the support by its
        exact value: 0, the mean, or determined by the atom at the lower end.
        """
        lo, hi = self._support_ends()
        mu = float(self.cgf.dK0)
        # The slack is for the rounding of the ends and of x, as in _bound_cdf
        if np.isfinite(lo):
            slack = 1e-14 * abs(lo)
            y = np.where(x < lo - slack, 0.0 if tail == "lower" else mu, y)
            at_lo = np.abs(x - lo) <= slack
            if np.any(at_lo):
                G = lo * self._end_atom(lo, -1)
                y = np.where(at_lo, G if tail == "lower" else mu - G, y)
        if np.isfinite(hi):
            y = np.where(x >= hi - 1e-14 * abs(hi), mu if tail == "lower" else 0.0, y)
        return y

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

    def expected_excess(
        self, x=None, t=None, tail="upper", order=2, delta=None, fillna=np.nan, **solver_kwargs
    ):
        r"""
        Saddle point approximation of the expected excess over a threshold,
        :math:`\mathbb{E}[(X-x)^+]` (``tail="upper"``), or of the expected shortage below it,
        :math:`\mathbb{E}[(x-X)^+]` (``tail="lower"``).

        This is the payoff of a call option with strike :math:`x` (a put for the lower tail), and
        the net premium of a stop-loss contract with retention :math:`x`. The difference of two
        gives a layer: the expected loss of a tranche from :math:`a` to :math:`b` is
        :math:`\mathbb{E}[(X-a)^+]-\mathbb{E}[(X-b)^+]`.

        With :math:`\mu=K'(0)`, and :math:`w` and the saddle point :math:`t` as in :meth:`cdf`,
        the approximation of Huang and Oosterlee (2011), (5.16), is

        .. math::
            \mathbb{E}[(X-x)^+] \approx (\mu-x)\Big(1-\Phi(w)-\frac{\phi(w)}{w}\Big)
            + \phi(w)\Big(\frac{1}{t^2\sqrt{K''(t)}}+\frac{\mu-x}{w^3}\Big).

        It is exact for the normal distribution, needs no derivative beyond :math:`K''`, and its
        relative error is :math:`O(n^{-1})` for a sum of :math:`n` variables. It equals
        ``partial_expectation(x, tail="upper", order=2) - x * cdf(x, tail="upper", order=2)``,
        in which the third and fourth cumulants cancel, but does not lose digits in the
        difference far in the tail. With ``order=1`` only the first term, (5.17), which is the
        same difference at order 1: its relative error does not vanish for large :math:`n`.

        The side of the tail that :math:`t` points to is computed, and the other one follows
        from :math:`\mathbb{E}[(X-x)^+]-\mathbb{E}[(x-X)^+]=\mu-x`. Around :math:`t=0`, where the
        terms are singular, they are interpolated through their limits, as in
        :meth:`partial_expectation`. For a bounded variable the approximation is kept below the
        bounds :math:`e^{K(t)-tx}/(e|t|)` and
        :math:`(\mu-l)(h-x)/(h-l)`, with :math:`[l,h]` the support, and at and beyond the ends of
        the support it is exact. Close to a finite end the relative error of the small side is
        large: 40% for the shortage of a ``gamma(3)`` variable below 1% of its mean.

        Parameters
        ----------
        x : array_like, optional (either x or t must be provided)
            The thresholds.
        t : array_like, optional (either x or t must be provided)
            Solution of the saddle point equation. If not provided, it will be computed using
            numerical root finding.
        tail : str, optional
            ``"upper"`` (default) or ``"lower"``.
        order : int, optional
            2 (default) for the approximation above, or 1 for its first term only.
        delta : float, optional
            Span of the lattice of :math:`X`, for a discrete variable. Then
            :math:`1/t^2` becomes :math:`(\delta/2)^2/\sinh^2(t\delta/2)`, Huang and Oosterlee
            (2011), (6.8), and ``x`` must lie on the lattice: in between, the expected excess is
            linear in ``x``. There is no continuity correction. Only for ``order=2``, as the
            first term is the same.
        fillna : float, optional
            The value to replace NaNs with.
        **solver_kwargs
            Passed on to the solver of the saddle point equation.

        Returns
        -------
        float or array_like
            The approximate expected excess, of the container type of ``x``.

        Examples
        --------
        A call on a gamma variable, for which the exact value is 0.347997:

        >>> import spapprox as spa
        >>> approx = spa.UnivariateSaddlePointApprox(spa.gamma(a=3))
        >>> round(approx.expected_excess(4.0), 4)
        0.3478

        The expected number of defaults beyond the 20th among 100 loans with a default
        probability of 15%, exact 0.151095:

        >>> approx = spa.UnivariateSaddlePointApprox(spa.binomial(100, 0.15))
        >>> round(approx.expected_excess(20, delta=1), 5)
        0.15109

        References
        ----------
        [1] Huang, Oosterlee (2011) - Saddlepoint approximations for expectations and an
            application to CDO pricing. SIAM Journal on Financial Mathematics 2, 692-714.

        [2] Zheng, Kwok (2014) - Saddlepoint approximation methods for pricing derivatives on
            discrete realized variance. Applied Mathematical Finance 21(1).
        """
        if x is None and t is None:
            raise ValueError("either x or t should be specified")
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be either 'lower' or 'upper'")
        _check_order(order)
        if delta is not None and not delta > 0:
            raise ValueError("delta must be positive")
        if x is None:
            x = self.cgf.dK(t)
        elif t is None:
            t = self._dK_inv(x, **solver_kwargs)
        wrapper = PandasWrapper(x)
        x, t = np.asarray(x, dtype=float), np.asarray(t, dtype=float)
        mu, (lo, hi) = float(self.cgf.dK0), self._support_ends()
        y = self._excess_ahead(x, t, order, delta)
        # The other tail, by put-call parity
        y = np.where((t >= 0) == (tail == "upper"), y, y + np.abs(x - mu))
        # The slack is for the rounding of the ends and of x, as in _bound_cdf
        sign = 1 if tail == "upper" else -1
        outside = (x <= lo + 1e-14 * abs(lo)) | (x >= hi - 1e-14 * abs(hi))
        y = np.where(outside, np.maximum(sign * (mu - x), 0), y)
        y = np.where(np.isnan(y), fillna, y)
        return y.tolist() if y.ndim == 0 else wrapper.wrap(y)

    def _excess_ahead(self, x, t, order=2, delta=None):
        r"""
        The expected excess of :meth:`expected_excess` on the side of ``x`` that ``t`` points
        to: :math:`\mathbb{E}[(X-x)^+]` for :math:`t\geq 0`, else :math:`\mathbb{E}[(x-X)^+]`.
        """
        mu, d2K0 = float(self.cgf.dK0), float(self.cgf.d2K0)

        def exponent(x, t):  # -w^2 / 2
            return np.minimum(np.asarray(self.cgf.K(t), dtype=float) - t * x, 0)

        def ratio(x, t):
            return (x - mu) / (np.sign(t) * np.sqrt(-2 * exponent(x, t)))

        def second(x, t):
            if delta is None:
                amplitude = 1 / t**2
            else:
                amplitude = (delta / 2 / np.sinh(t * delta / 2)) ** 2
            w = np.sqrt(-2 * exponent(x, t))
            d2Kt = np.asarray(self.cgf.d2K(t), dtype=float)
            return amplitude / np.sqrt(d2Kt) - np.abs(x - mu) / w**3

        with np.errstate(all="ignore"):
            log_bound = exponent(x, t)
            w = np.sqrt(-2 * log_bound)
            # (1 - Phi(w)) / phi(w), without underflow
            mills = np.sqrt(np.pi / 2) * erfcx(w / np.sqrt(2))
            slope = self._interpolate_cdf_near_zero(ratio, x, t, np.sqrt(d2K0))
            first = slope * (1 - w * mills)
            y = first
            if order == 2:
                limit = -self._bw_limit()
                if delta is not None:
                    limit = limit - delta**2 / 12 / np.sqrt(d2K0)
                y = first + self._interpolate_near_zero_poly(second, x, t, limit)
            bound = np.exp(log_bound)
            y, first = (v * bound / np.sqrt(2 * np.pi) for v in (y, first))
            # No excess is negative or beyond the bounds, see _bound_partial_expectation. fmin,
            # as an infinite end gives inf - inf
            lo, hi = self._support_ends()
            ahead = np.where(t >= 0, hi - x, x - lo)
            mean_behind = np.where(t >= 0, mu - lo, hi - mu)
            largest = np.fmin(bound / (np.e * np.abs(t)), mean_behind)
            if np.isfinite(lo) and np.isfinite(hi):
                largest = np.fmin(largest, mean_behind * ahead / (hi - lo))
            slack = 1e-10 * largest
            y = np.where((y < -slack) | (y > largest + slack), first, y)
            return np.where(np.isnan(y), np.nan, np.clip(y, 0, largest))

    @type_wrapper(xloc=1)
    def expected_shortfall(
        self,
        q,
        tail="upper",
        backend=None,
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

        For a variable so skewed that :meth:`ppf` inverts the Barndorff-Nielsen cdf, the partial
        expectation does not fit that quantile. Then ``backend`` ``"Martin"`` and ``"BW"`` both
        return the average of the quantiles beyond level :math:`q` instead,
        :math:`\text{VaR}_q+\int_{\text{VaR}_q}^\infty P(X>x)\,dx/(1-q)`, and ``"Gordy"`` is
        kept at or above the quantile. The warning of :meth:`ppf` applies: it is rough.

        With an atom at an end of the support the expected shortfall is the average of the
        quantiles beyond level :math:`q`, so it is exact where the quantile is that end. Elsewhere
        a value that the quantile, the mean and the support rule out is replaced.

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
            ``"Martin"`` or ``"BW"``, see :meth:`partial_expectation`, or ``"Gordy"``, see
            above, which raises an error for a loss that can be negative. Default is ``"BW"`` for
            ``order=1`` and ``"Martin"`` for ``order=2``. But at order 1 for a skewed variable, see
            :meth:`cdf`, it is the average of the quantiles beyond the level, which is exact for a
            gamma and an inverse Gaussian variable. For others it can be up to 3% less accurate
            than ``"BW"``, but it does not fail as that does, by a factor of 14 at worst. At
            order 1 ``"Martin"`` can be much less accurate: for an exponential variable at
            :math:`q=0.99` it is 6% too high, against 0.04% too low for ``"BW"``.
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
        # The formulas of a given backend are consistent with the Lugannani-Rice quantile only
        base = self._default_backend(order) if backend is None else "LR"
        backend = _default_es_backend(backend, order)
        _check_pe_options(backend, order)
        formula = self._ppf_backend(order, base=base)
        if formula == "bounded":
            return self._expected_shortfall_bounded(q, tail, backend, order, fillna, base)
        t = np.asanyarray(self._ppf_t(q, t0=t0, ttol=ttol, order=order, base=base, **kwargs))
        if formula in ("BN", "auto"):
            return np.reshape(
                [
                    self._mean_beyond(tt, qq, tail, formula)
                    for tt, qq in zip(t.ravel(), np.ravel(q))
                ],
                t.shape,
            )
        pe = self._partial_expectation(self.cgf.dK(t), t, tail, backend, order, bound_prob=False)
        y = pe / (1 - q) if tail == "upper" else pe / q
        if order == 1:
            # The quantile inverts the cdf with a nonnormal base there, see _correct_quantile_t
            ahead = t > 0 if tail == "upper" else t < 0
            y, qs = np.array(y, dtype=float), np.asarray(q, dtype=float)
            for i in np.argwhere(ahead & self._lr_too_small_at(t, tail)):
                i = tuple(i)
                y[i] = self._mean_beyond(t[i], qs[i], tail)
        return np.where(np.isnan(y), fillna, y)

    def _expected_shortfall_bounded(self, q, tail, backend, order, fillna=np.nan, base="LR"):
        """
        Expected shortfall at the quantiles of :meth:`_bounded_quantile`, for a variable with an
        atom at an end of its support. Exact where the quantile is an end. In between, a value
        outside :meth:`_shortfall_limits` is replaced by :meth:`_mean_beyond`, and every value
        is if the cdf has the ``base`` ``"auto"``.
        """
        q = np.asarray(q, dtype=float)
        x, t = self._bounded_quantile(q, order=order, base=base)
        low, high = self._shortfall_limits(q, x, tail)
        # At the end beyond which nothing is left, the limits coincide; at the other end the
        # expected shortfall is what the mean leaves, the outer limit
        y = np.where(np.isfinite(t), np.nan, high if tail == "upper" else low)
        inside = np.isfinite(t)
        if np.any(inside):
            xi, ti, p = x[inside], t[inside], 1 - q[inside] if tail == "upper" else q[inside]
            pe = self._partial_expectation(xi, ti, tail, backend, order, bound_prob=True) / p
            slack = 1e-9 * np.sqrt(float(self.cgf.d2K0))
            bad = ~((pe >= low[inside] - slack) & (pe <= high[inside] + slack))
            for j in np.flatnonzero(bad | (base == "auto")):
                pe[j] = self._mean_beyond(ti[j], q[inside][j], tail, backend=base)
            y[inside] = np.clip(pe, low[inside], high[inside])
        return np.where(np.isnan(y), fillna, y)

    def _shortfall_limits(self, q, x, tail):
        r"""
        The lowest and highest expected shortfall at level ``q`` with the quantile ``x``: it is
        beyond the quantile and within the support, and the rest of the mean, :math:`q` or
        :math:`1-q` times an average, is within the support too.
        """
        lo, hi = self._support_ends()
        mu = float(self.cgf.dK0)
        if tail == "upper":
            high = np.minimum(hi, (mu - q * lo) / (1 - q))
            return np.minimum(x, high), high
        low = np.maximum(lo, (mu - (1 - q) * hi) / q)
        return low, np.maximum(x, low)

    def _mean_beyond(self, t0, q, tail, backend="auto"):
        r"""
        Expected shortfall at level ``q`` as the average of the quantiles beyond that level,

        .. math::
            v + \frac{1}{1-q}\int_v^\infty P(X>x)\,dx, \qquad
            v - \frac{1}{q}\int_{-\infty}^v P(X\leq x)\,dx,

        for the upper and lower ``tail``, with :math:`v=K'(t_0)` the quantile and the cdf with the
        given ``backend``. For the variables of :meth:`_ppf_backend`, where the partial
        expectation is not consistent with the quantile and can be negative.
        """
        integral = self._integrated_tail(t0, tail, backend)
        return float(self.cgf.dK(t0)) + integral / (1 - q if tail == "upper" else q)

    def _integrated_tail(self, t0, tail, backend="auto"):
        r"""
        The integral of the upper ``tail`` above :math:`v=K'(t_0)`, or minus that of the lower
        tail below it, see :meth:`_mean_beyond`. The integral over
        :math:`x=K'(t)` is computed over :math:`t`, by Gauss-Legendre quadrature on panels that
        grow geometrically away from :math:`t=0` and shrink towards the bounds of the domain.
        """
        return np.sum(self._integrated_panels(self._tail_panels(t0, tail), tail, backend))

    def _integrated_tails(self, ts, tail, backend="auto"):
        """:meth:`_integrated_tail` for all ``ts``, increasing and on the side of the ``tail``."""
        edges = np.unique(np.append(self._tail_panels(0.0, tail), ts))
        if tail == "lower":
            edges = edges[::-1]
        parts = self._integrated_panels(edges, tail, backend)
        beyond = np.append(np.cumsum(parts[::-1])[::-1], 0.0)
        order = (
            np.searchsorted(edges, ts)
            if tail == "upper"
            else -1 - np.searchsorted(edges[::-1], ts)
        )
        return beyond[order]

    def _tail_panels(self, t0, tail):
        """The ends of the panels of :meth:`_integrated_tail`, from ``t0`` outwards."""
        sign = 1 if tail == "upper" else -1
        bound = self._t_domain_bounds()[1 if sign > 0 else 0]
        h = self._singular_width(self._cdf_singular_width)
        edges = [np.array([t0])]
        if sign * t0 < -h:  # towards t = 0, where the panels have to be small
            start = abs(t0)
            behind = abs(self._t_domain_bounds()[0 if sign > 0 else 1])
            if np.isfinite(behind):  # and away from a bound of the domain, where K' can diverge
                gap = behind - start
                steps = behind - gap * 2.0 ** np.arange(1, 1100)
                steps = steps[steps > max(behind / 2, h)]
                edges.append(-sign * steps)
                start = min(start, *steps) if len(steps) else start
            n = int(np.ceil(np.log(start / h))) + 1
            edges.append(-sign * np.geomspace(start, h, num=n)[1:])
        if sign * t0 < h:
            edges.append(np.array([sign * h]))
        start = edges[-1][-1]
        if np.isfinite(bound):
            edges.append(bound - (bound - start) * np.exp(-np.arange(0.5, 35, 0.5)))
        else:
            step = max(abs(start), h)
            edges.append(start + sign * step * np.expm1(np.arange(0.5, 100, 0.5)))
        return np.concatenate(edges)

    def _integrated_panels(self, edges, tail, backend):
        """The parts of :meth:`_integrated_tail` between consecutive ``edges``."""
        nodes, weights = np.polynomial.legendre.leggauss(16)
        half = np.diff(edges)[:, None] / 2
        t = edges[:-1, None] + half * (1 + nodes)
        with np.errstate(all="ignore"):
            prob = np.asarray(self.cdf(t=t.ravel(), backend=backend, tail=tail), dtype=float)
            f = prob * np.asarray(self.cgf.d2K(t.ravel()), dtype=float)
        # Beyond the range of the floats there is no probability left
        f = np.where(np.isfinite(f), f, 0.0)
        return np.sum(f.reshape(t.shape) * half * weights, axis=1)  # signed as the direction

    @property
    def _size_biased_approx(self):
        """The approximation of the size-biased variable, see :func:`~spapprox.size_biased`."""
        if not hasattr(self, "_size_biased_approx_cache"):
            self._size_biased_approx_cache = UnivariateSaddlePointApprox(_size_biased(self.cgf))
        return self._size_biased_approx_cache

    def _check_nonnegative(self):
        r"""
        Raise if the variable can be negative: the size-biased version, and with it Gordy's
        expected shortfall, does not exist then, but its formulas still give numbers.

        The lower end of the support decides. An infinite one is a negative variable if the
        domain of :math:`t` is bounded below, or if :math:`K'` is seen to be negative; else the
        search for the end just did not converge.
        """
        lo, bound = self.support()[0], self._t_domain_bounds()[0]
        sd = float(np.sqrt(self.cgf.d2K0))
        slack = 1e-8 * (sd + abs(float(self.cgf.dK0)))
        negative = lo < -slack
        if np.isneginf(lo) and np.isinf(bound):
            with np.errstate(all="ignore"):
                mean = np.asarray(self.cgf.dK(-np.geomspace(1e-2, 1e2, 30) / sd), dtype=float)
            negative = np.any(mean < -slack)
        if negative:
            raise ValueError(
                f"backend='Gordy' requires a nonnegative loss, but its support starts at {lo:g}"
            )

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
        self._check_nonnegative()
        q = np.asanyarray(q, dtype=float)
        with np.errstate(all="ignore"):
            if delta is None:
                if self._ppf_backend(order) == "bounded":
                    var, t = self._bounded_quantile(q, order=order)
                else:
                    t = np.asanyarray(self._ppf_t(q, t0=t0, ttol=ttol, order=order, **kwargs))
                    var = np.asanyarray(self.cgf.dK(t), dtype=float)
                inside = np.isfinite(t)  # else the quantile is an end of the support
                tail = np.ones(np.shape(var))
                if np.any(inside):
                    sf = sb.cdf(
                        x=np.atleast_1d(var)[np.atleast_1d(inside)], order=order, tail="upper"
                    )
                    tail[inside] = np.asanyarray(sf, dtype=float)
                # The size-biased variable leaves out an atom at 0, so a low quantile can be below
                # its support, where its saddle point equation has no solution
                tail = np.where(np.isnan(tail) & (t < 0), 1.0, tail)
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
            formula = self._ppf_backend(order, delta, correction if delta is not None else None)
            if formula in ("BN", "auto"):
                y = np.maximum(y, var)  # it can come out below the rough quantile
            elif formula == "bounded":
                low, high = self._shortfall_limits(q, var, "upper")
                y = np.where(np.isfinite(t), np.clip(y, low, high), high)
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
        if x is None and t is None:
            raise ValueError("either x or t should be specified")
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
            if backend != "Gordy":  # the tail expectations contain the Lugannani-Rice cdf
                lattice["backend"] = "LR"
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
                    if mu[j] == 0:
                        continue  # a nonnegative Y_j with mean zero contributes nothing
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
            self._support_cache = self.cgf._dK_limits()
        return self._support_cache

    def _t_domain_bounds(self):
        """
        Lower and upper bounds of the domain of the cumulant generating function in terms of
        :math:`t`, possibly infinite. Linear inequality constraints are not taken into account.
        """
        return self.cgf._t_domain_bounds()

    def infer_t_range(self, atol=1e-4, rtol=1e-4, max_iter=2000):
        """
        Infers a suitable range for :math:`t` so that it covers roughly the entire probability
        mass.

        The bounds are expanded until the cdf is close to zero (lower bound) or one (upper
        bound). For lattice or bounded-support distributions the saddle point cdf may never
        get there: it can turn around, leave :math:`[0, 1]`, or become ``nan``. Such a step is
        treated as the end of the usable range, and the last valid bound is returned with a
        warning. If the variable is so skewed that the Lugannani-Rice cdf leaves :math:`[0, 1]`
        at the initial bounds, the Chernoff bound :math:`e^{K(t)-tK'(t)}` on the tail
        probabilities is used instead, which gives a wider range.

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

    def _infer_t_range(self, atol=1e-4, rtol=1e-4, max_iter=2000):
        """
        Implements :meth:`infer_t_range`, but also returns, per bound, whether the cdf reached
        its target.
        """
        # Determine initial range
        # Start at the order of magnitude of 1 / standard deviation, or less for a skewed
        # variable. Rounded, so that the search starts at 1 for a variable of ordinary size
        with np.errstate(all="ignore"):
            unit = 10.0 ** np.round(np.log10(self._singular_width(1.0)))
        if not 0 < unit < np.inf:  # no finite variance: the caller reports what is wrong
            unit = 1.0
        steps = [unit * 0.9**i for i in range(500)]
        lb = next(-t for t in steps if ~np.isnan(self.cgf.dK(-t)))
        ub = next(t for t in steps if ~np.isnan(self.cgf.dK(t)))

        def chernoff(t):
            # Bounds the probability of the tail in the direction of t; decreasing in |t|
            with np.errstate(all="ignore"):
                bound = np.exp(float(self.cgf.K(t)) - t * float(self.cgf.dK(t)))
            return bound if t < 0 else 1 - bound

        cdf = self._smooth_cdf
        cdf_lb, cdf_ub = cdf(lb), cdf(ub)
        valid = lb < ub and 0 <= cdf_lb < cdf_ub <= 1
        if not valid:
            # The approximation of the cdf of a very skewed variable leaves [0, 1] around the mean
            cdf = chernoff
            cdf_lb, cdf_ub = cdf(lb), cdf(ub)
            valid = lb < ub and 0 <= cdf_lb <= 1 and 0 <= cdf_ub <= 1
        if not valid:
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
                    cdf_new = cdf(new)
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
        t = np.asarray(self._dK_inv(x_range), dtype=float)
        # The range of t can be many orders of magnitude wider than that of x, e.g., for a
        # density that is infinite at the end of its support. Then add points equally spaced in
        # log|t|, as the t in between are interpolated
        wide = 1 / np.sqrt(float(self.cgf.d2K0))
        for end in t_range:
            if abs(end) > 32 * wide:
                t = np.append(t, np.sign(end) * np.geomspace(wide, abs(end), num=num))
        t = np.unique(t[np.isfinite(t)])
        x_range = np.asarray(self.cgf.dK(t), dtype=float)
        cdf = np.asarray(self.cdf(x=x_range, t=t))
        backend = self._ppf_backend()  # what ppf inverts without a fit
        if backend == "bounded":
            ok = np.isfinite(cdf)
            t = t[ok]
            cdf = self._remove_humps(t, cdf[ok])
        elif backend != "LR" or np.any(np.diff(self._smooth_cdf(t)) < -1e-6):  # > rounding
            # For a very skewed variable the formula decreases, and it cannot be interpolated.
            # Where only cdf jumps down, to the other formula, the levels it passes twice belong to the first
            # crossing, as without a fit
            other = "auto" if backend == "LR" else backend
            cdf = np.asarray(self.cdf(x=x_range, t=t, backend=other))
        t, cdf = t[np.isfinite(cdf)], cdf[np.isfinite(cdf)]
        cdf = np.maximum.accumulate(cdf)
        self._cdf_cache = cdf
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
            tol = 1e-10 * (np.sqrt(float(self.cgf.d2K0)) + np.abs(xr))
            with np.errstate(all="ignore"):
                for _ in range(5):
                    res = np.asarray(self.cgf.dK(t), dtype=float) - xr
                    todo = np.isfinite(res) & (np.abs(res) > tol / 100)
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

    For a lattice variable with span :math:`h`, the mean lies on a lattice with span
    :math:`h/n`, and that is the ``delta`` to pass to ``pdf``, ``cdf`` and ``ppf``: for counts
    ``delta=1 / sample_size``. With ``delta=1`` the probability mass function comes out
    :math:`n` times too large, without a warning.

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

    The mean of 10 Poisson(3) variables lies on a lattice with span 1/10:

    >>> approx = spa.UnivariateSaddlePointApproxMean(spa.poisson(3), sample_size=10)
    >>> round(approx.pdf(x=3.0, delta=1 / 10), 4)  # exact: poisson(30).pmf(30) = 0.0726
    0.0728

    See ``examples/example_parametric_bootstrap.py`` and
    ``examples/example_nonparametric_bootstrap.py``.

    References
    ----------
    [1] Daniels (1954) - Saddlepoint approximations in statistics
    [2] Davison, Hinkley (1988) - Saddlepoint approximations in resampling methods
    [3] Butler (2007) - Saddlepoint Approximations with Applications, Section 3.4
    """

    def __init__(self, cgf, sample_size, pdf_normalization=None):
        if not isinstance(cgf, UnivariateCumulantGeneratingFunction):
            raise TypeError("cgf should be a UnivariateCumulantGeneratingFunction")
        self.sample_size = sample_size
        cgf = univariate_sample_mean(cgf, sample_size)
        super().__init__(cgf, pdf_normalization=pdf_normalization)


def _ridders(f, a, b, level, max_iter=100):
    """
    The roots of ``f(t) = level`` in the brackets ``[a, b]``, for a vectorized ``f`` that
    increases, by the method of Ridders. Each step at least halves the bracket, so it also
    converges to a jump of ``f``. NaN where the ends are no bracket or ``f`` is NaN.
    """
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    fa, fb = f(a) - level, f(b) - level
    t = np.where(fa == 0, a, np.where(fb == 0, b, np.nan))
    todo = np.flatnonzero((fa < 0) & (fb > 0))
    for _ in range(max_iter):
        if len(todo) == 0:
            break
        m = (a[todo] + b[todo]) / 2
        fm = f(m) - level[todo]
        with np.errstate(all="ignore"):
            step = (m - a[todo]) * fm / np.sqrt(fm**2 - fa[todo] * fb[todo])
        c = np.clip(m - step, a[todo], b[todo])
        fc = f(c) - level[todo]
        for point, value in ((m, fm), (c, fc)):
            low = (value <= 0) & (point >= a[todo])
            high = (value >= 0) & (point <= b[todo])
            a[todo[low]], fa[todo[low]] = point[low], value[low]
            b[todo[high]], fb[todo[high]] = point[high], value[high]
        t[todo] = np.where(np.isnan(fm) | np.isnan(fc), np.nan, c)
        size = np.maximum(np.abs(a[todo]), np.abs(b[todo]))
        todo = todo[(fc != 0) & np.isfinite(t[todo]) & (b[todo] - a[todo] > 1e-15 * size)]
    return t


def _default_es_backend(backend, order):
    """
    The backend of the expected shortfall, other than ``"Gordy"``, which the callers handle: by
    default the most accurate one of the given order.
    """
    if backend not in (None, "Martin", "BW"):
        raise ValueError("backend must be 'Martin', 'BW' or 'Gordy'")
    if backend is not None:
        return backend
    return "Martin" if order == 2 else "BW"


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
