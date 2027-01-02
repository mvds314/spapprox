r"""
Cumulant generating functions (cgfs) of random variables and random vectors.

The cumulant generating function of a random variable (or vector) :math:`X` is

.. math::
    K(t) = \log\mathbb{E}\left[e^{\langle t, X\rangle}\right],

finite on a convex domain containing zero. Its derivatives at zero are the cumulants,
:math:`K'(0)=\mathbb{E}X` and :math:`K''(0)=\operatorname{Cov}X`, and it is additive over
independent variables. The saddle point approximations in :mod:`spapprox.spa` need
:math:`K`, :math:`K'`, :math:`K''` and :math:`K'''`, and the solution of the saddle point
equation :math:`K'(t)=x`.

:class:`UnivariateCumulantGeneratingFunction` and
:class:`MultivariateCumulantGeneratingFunction` wrap a callable :math:`K` plus, optionally,
its analytic derivatives, the inverse of :math:`K'`, the cumulants at zero, and a
:class:`~spapprox.domain.Domain` on which :math:`K` is finite. Whatever is not supplied is
computed numerically (with ``numdifftools`` by default, or ``findiff``) and cached.

Conventions:

* The callables describe a standardized variable :math:`Z`; the object represents
  :math:`X=\text{scale}\cdot Z+\text{loc}`, and ``K``, ``dK``, ... apply this transform:
  :math:`K_X(t)=K_Z(\text{scale}^Tt)+\langle\text{loc},t\rangle`. The domain is that of
  :math:`K_Z`.
* Outside the domain, evaluations return ``fillna`` (default NaN); the user callables are
  not evaluated there.
* The algebra returns new objects: ``cgf + c`` and ``c * cgf`` transform the variable,
  ``cgf1 + cgf2`` is the cgf of the sum of independent variables, ``mcgf[i]`` that of a
  marginal, and ``mcgf.ldot(A)`` that of :math:`AX`.

Concrete distributions are constructed with the factories in :mod:`spapprox.cgfs`. See
``examples/example_sum_random_variables.py`` and
``examples/example_permutation_one_sample.py``.

References
----------
[1] Butler (2007) - Saddlepoint Approximations with Applications, Chapters 1 and 3
[2] McCullagh (1987) - Tensor Methods in Statistics
[3] Kolassa (2006) - Series Approximation Methods in Statistics, Chapter 6
"""

import functools
import itertools
import warnings
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import scipy as sp
import scipy.optimize as spo
from scipy.special import logsumexp

try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=DeprecationWarning)
        import numdifftools as nd
    has_numdifftools = True
except ImportError:
    has_numdifftools = False

from .domain import Domain
from .util import ROOT_METHODS, cov2corr, fib, root_with_fallback, type_wrapper
from .diff import (
    Gradient,
    Hessian,
    Tressian,
    Quadressian,
    PartialDerivative,
    transform_rank3_tensor,
    transform_rank4_tensor,
    block_diag_3d,
    block_diag_4d,
)


def _unwrap_scalar(x):
    """
    Convert numpy scalars and 0-d arrays to Python scalars, leave anything else as is.
    """
    if isinstance(x, (np.generic, np.ndarray)) and np.ndim(x) == 0:
        return x.item()
    return x


def _sum_terms(cgf):
    """
    The independent terms of a cgf as a tuple of ``(cgf, loc, scale)``. A sum gives the terms it
    was built from, with its own ``loc`` and ``scale`` worked into theirs. Any other cgf, and a
    sum with a matrix for a scale, gives itself. So a sum of many cgfs stays flat, instead of
    nesting one call per addition, which exceeds the recursion limit of Python from a few
    hundred terms.

    The ``loc`` and ``scale`` are bound here, so later changes to the operands don't leak in.
    """
    loc, scale = cgf.loc, cgf.scale
    if cgf._terms is None or np.ndim(scale) == 2:
        return ((cgf, loc, scale),)
    if np.ndim(scale) == 0 and scale == 1 and np.all(np.asarray(loc) == 0):
        return cgf._terms

    def scaled(st):
        # A vector scales the rows of a matrix
        return (scale * st.T).T if np.ndim(st) == 2 else scale * st

    terms = [(term, scale * lt, scaled(st)) for term, lt, st in cgf._terms]
    first, lt, st = terms[0]
    return ((first, lt + loc, st), *terms[1:])


def _add_terms(terms, name):
    """The function that sums the method ``name`` (``K``, ``dK``, ...) over ``terms``."""

    def total(t):
        first, loc, scale = terms[0]
        out = getattr(first, name)(t, loc=loc, scale=scale)
        for cgf, loc, scale in terms[1:]:
            out = out + getattr(cgf, name)(t, loc=loc, scale=scale)
        return out

    return total


class CumulantGeneratingFunction(ABC):
    r"""
    Base class for the cumulant generating function of a random variable (or vector) :math:`X`

    The cumulant generating function :math:`K(t)` (and, optionally, its derivates) of
    a random variable (or vector) :math:`X` should be provided as callable.

    If location and scale parameters are provided, the passed callables should correspond to
    the standardized random variable (vector) :math:`Z`, i.e.,
    :math:`X=\text{scale}\times Z + \text{loc}`.

    The class contains logic to:

    * compute and evaluate derivatives
    * compute the inverse of the derivative
    * apply a location and or scale
    * add other random variables (or vectors)

    Parameters
    ----------
    K : callable
      Cumulant generating function, maps t to K(t), and is able to handle vector valued input
    loc : float, or array_like (only for random vectors) optional
      Location parameter of the distribution. If provided, the provided :math:`K` corresponds to the cumulant
      generating function of the standardized random variable :math:`Z`, and :math:`x=\text{scale}\times Z + \text{loc}`.
    scale : float, or matrix (only for random vectors) optional
      Scale parameter of the distribution. If provided, the provided :math:`K` corresponds to the cumulant
      generating function of the standardized random variable :math:`Z`, and :math:`x=\text{scale}\times Z + \text{loc}`.
    dK : callable, optional
      Derivative of the cumulant generating function, maps t to K'(t), and is able to handle vector valued input.
      If not provided, numerical differentiation is used.
    dK_inv : callable, optional
      Inverse of `dK`, maps x to the solution t of the saddle point equation K'(t)=x.
      If not provided, the saddle point equation is solved numerically.
    d2K : callable, optional
      Second derivative of the cumulant generating function, maps t to K''(t), and is able to handle vector valued input.
      If not provided, numerical differentiation is used.
    d3K : callable, optional
      Third derivative of the cumulant generating function, maps t to K'''(t), and is able to handle vector valued input.
      If not provided, numerical differentiation is used.
    dK0 : float, or array_like (of for random vectors) optional
      If provided, the derivative of the cumulant generating function at 0, i.e., :math:`K'(0)`.
      It should be provided unscaled and untranslated, i.e., corresponding `dK` which is also unscaled and untranslated.
      If not provided, it is computed and cached once needed.
    d2K0 : float, or array_like (of for random vectors) optional
      If provided, the second derivative of the cumulant generating function at 0, i.e., :math:`K''(0)`.
      It should be provided unscaled and untranslated, i.e., corresponding `d2K` which is also unscaled and untranslated.
      If not provided, it is computed and cached once needed.
    d3K0 : float, or array_like (of for random vectors) optional
      If provided, the third derivative of the cumulant generating function at 0, i.e., :math:`K'''(0)`.
      It should be provided unscaled and untranslated, i.e., corresponding `d3K` which is also unscaled and untranslated.
      If not provided, it is computed and cached once needed.
    domain : Domain or None, optional
      Domain on which the cumulant generating function of the standardized variable is
      finite. If not provided, the domain is assumed to be :math:`(-\infty, \infty)`.
    numdiff_backend : str, optional
      Backend for the numerical derivatives that are not provided: ``"numdifftools"``
      (default) or ``"findiff"``.

    References
    ----------
    [1] Butler (2007) - Saddlepoint Approximations with Applications
    """

    def __init__(
        self,
        K,
        loc=0,
        scale=1,
        dK=None,
        dK_inv=None,
        d2K=None,
        d3K=None,
        dK0=None,
        d2K0=None,
        d3K0=None,
        domain=None,
        numdiff_backend="numdifftools",
    ):
        self._K = K
        self._dK = dK
        self._dK_inv = dK_inv
        self._d2K = d2K
        self._d3K = d3K
        self._dK0_raw_cache = dK0
        self._d2K0_raw_cache = d2K0
        self._d3K0_raw_cache = d3K0
        # The terms of a sum of independent variables, see _sum_terms, set by add
        self._terms = None
        if domain is None:
            domain = Domain()
        if not isinstance(domain, Domain):
            raise TypeError("domain should be a Domain")
        self.domain = domain
        self.loc = loc
        self.scale = scale
        if numdiff_backend not in ["numdifftools", "findiff"]:
            raise ValueError("numdiff_backend should be 'numdifftools' or 'findiff'")
        self._numdiff_backend = numdiff_backend

    @property
    def loc(self):
        r"""
        Location parameter: :math:`X=\text{scale}\cdot Z+\text{loc}`, with :math:`Z` the
        standardized variable described by the callables. A scalar, or for a random vector
        also a vector. Setting it clears the cached mean.
        """
        return self._loc

    @loc.setter
    def loc(self, loc):
        for att in ["_dK0_cache"]:
            if hasattr(self, att):
                delattr(self, att)
        self._loc = loc

    @property
    def scale(self):
        r"""
        Scale parameter: :math:`X=\text{scale}\cdot Z+\text{loc}`, with :math:`Z` the
        standardized variable described by the callables. A scalar, or for a random vector
        also a vector of component scales or a matrix. Setting it clears the cached
        cumulants.
        """
        return self._scale

    @scale.setter
    def scale(self, scale):
        for att in ["_dK0_cache", "_d2K0_cache", "_d3K0_cache", "_d4K0_cache"]:
            if hasattr(self, att):
                delattr(self, att)
        self._scale = scale

    @property
    def kappa1(self):
        r"""
        First cumulant :math:`\kappa_1=K'(0)=\mathbb{E}X`, evaluated with :meth:`dK` (not
        cached, see :attr:`dK0` for the cached value).
        """
        return self.dK(0)

    @property
    def mean(self):
        r"""
        Mean :math:`\mathbb{E}X=K'(0)`, see :attr:`kappa1`.
        """
        return self.kappa1

    @property
    def kappa2(self):
        r"""
        Second cumulant :math:`\kappa_2=K''(0)`, the variance, or for a random vector the
        covariance matrix, evaluated with :meth:`d2K` (not cached, see :attr:`d2K0`).
        """
        return self.d2K(0)

    @property
    @abstractmethod
    def variance(self):
        r"""
        Variance :math:`\operatorname{Var}X`, or for a random vector the vector of the
        variances of the components.
        """
        raise NotImplementedError()

    @property
    def std(self):
        """
        Standard deviation, the square root of :attr:`variance`, or for a random vector the
        vector of the standard deviations of the components.
        """
        return np.sqrt(self.variance)

    @property
    @abstractmethod
    def _dK0_raw(self):
        """
        Note this property stores the unscaled and untranslated derivative at zero.
        """
        return self._dK0_raw_cache

    @property
    @abstractmethod
    def _d2K0_raw(self):
        """
        Note this property stores the unscaled and untranslated second order derivative at zero.
        """
        return self._d2K0_raw_cache

    @property
    @abstractmethod
    def _d3K0_raw(self):
        """
        Note this property stores the unscaled and untranslated third order derivative at zero.
        """
        return self._d3K0_raw_cache

    @property
    @abstractmethod
    def dK0(self):
        r"""
        First cumulant :math:`K'(0)`, the mean, of the scaled and translated variable.

        Computed once from the unscaled and untranslated derivative at zero (either supplied
        as ``dK0`` or obtained with :meth:`dK`) and cached.
        """
        return self._dK0_cache

    @property
    @abstractmethod
    def d2K0(self):
        r"""
        Second cumulant :math:`K''(0)`, the variance, or for a random vector the covariance
        matrix, of the scaled and translated variable. Computed once and cached.
        """
        return self._d2K0_cache

    @property
    @abstractmethod
    def d3K0(self):
        r"""
        Third cumulant :math:`K'''(0)`, or for a random vector the tensor of third order
        cumulants, of the scaled and translated variable. Computed once and cached. The cdf
        approximations need it at :math:`t=0`.
        """
        return self._d3K0_cache

    @abstractmethod
    def add(self, other, inplace=False):
        """
        Add a constant or an independent random variable, also available as
        ``self + other``. See the subclasses.
        """
        raise NotImplementedError()

    def __add__(self, other):
        return self.add(other, inplace=False)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, CumulantGeneratingFunction):
            return self.add(-1 * other, inplace=False)
        return self.add(-np.asanyarray(other), inplace=False)

    def __rsub__(self, other):
        return self.mul(-1, inplace=False).add(other, inplace=False)

    @abstractmethod
    def mul(self, other, inplace=False):
        """
        Multiply the random variable by a constant, also available as ``other * self`` and,
        with the reciprocal, as ``self / other``. See the subclasses.
        """
        raise NotImplementedError()

    def __mul__(self, other):
        return self.mul(other, inplace=False)

    def __truediv__(self, other):
        return self.mul(1 / other, inplace=False)

    def __rmul__(self, other):
        return self.__mul__(other)

    @abstractmethod
    def K(self, t, fillna=np.nan, loc=None, scale=None):
        r"""
        The cumulant generating function :math:`K(t)`. See the subclasses.
        """
        raise NotImplementedError()

    @abstractmethod
    def dK(self, t, fillna=np.nan, loc=None, scale=None):
        r"""
        The first derivative :math:`K'(t)`. See the subclasses.
        """
        raise NotImplementedError()

    @abstractmethod
    def dK_inv(self, x, loc=None, scale=None, fillna=np.nan):
        r"""
        The solution :math:`t` of the saddle point equation :math:`K'(t)=x`. See the
        subclasses.
        """
        raise NotImplementedError()

    @abstractmethod
    def d2K(self, t, fillna=np.nan, loc=None, scale=None):
        r"""
        The second derivative :math:`K''(t)`. See the subclasses.
        """
        raise NotImplementedError()

    @abstractmethod
    def d3K(self, t, fillna=np.nan, loc=None, scale=None):
        r"""
        The third derivative :math:`K'''(t)`. See the subclasses.
        """
        raise NotImplementedError()


class UnivariateCumulantGeneratingFunction(CumulantGeneratingFunction):
    r"""
    Class for cumulant generating function of a univariate distribution

    For a univariate random variable :math:`X` with probability density function :math:`f_X(x)`,
    the cumulant generating function is defined as the logarithm of the moment generating function:

    .. math::
        K_X(t) = \log \mathbb{E} \left[ e^{tX} \right].

    It satisfies the following properties:

    * :math:`\kappa_n = \frac{d^n}{dt^n} K_X(t) \big|_{t=0}`
    * :math:`\kappa_1= \mathbb{E} \left[ X \right]`
    * :math:`\kappa_2= \mathbb{E} \left[ X^2 \right] - \mathbb{E} \left[ X \right]^2= \mathrm{Var} \left[ X \right]`
    * Central moments are polynomial functions of the cumulants
    * Moments are polynomial functions of the cumulants
    * Cumulants are additive for independent random variables
    * Cumulants are homogeneous, i.e., :math:`\kappa_n(\lambda X) = \lambda^n \kappa_n(X)`
    * Cumulants are translation invariant, i.e., :math:`\kappa_n(X + c) = \kappa_n(X)`, for :math:`n=2,3,\dots`

    References
    ----------
    [1] https://en.wikipedia.org/wiki/Cumulant#Cumulant_generating_function
    [2] http://www.scholarpedia.org/article/Cumulants
    [3] Bertsekas, Tsitsiklis (2000) - Introduction to probability

    Parameters
    ----------
    K : callable
        Cumulant generating function (unscaled and untranslated)
    loc : float, optional
      Location parameter of the distribution. If provided, the provided :math:`K` corresponds to the cumulant
      generating function of the standardized random variable :math:`Z`, and :math:`x=\text{scale}\times Z + \text{loc}`.
    scale : float, optional
      Scale parameter of the distribution. If provided, the provided :math:`K` corresponds to the cumulant
      generating function of the standardized random variable :math:`Z`, and :math:`x=\text{scale}\times Z + \text{loc}`.
    dK : callable, optional
        First derivative of the cumulant generating function, unscaled and untranslated, i.e., corresponding to :math:`K` as provided above.
    d2K : callable, optional
        Second derivative of the cumulant generating function, unscaled and untranslated, i.e., corresponding to :math:`K` as provided above.
    d3K : callable, optional
        Third derivative of the cumulant generating function, unscaled and untranslated, i.e., corresponding to :math:`K` as provided above.
    domain : Domain or None, optional
        If not provided, the domain is assumed to be :math:`(-\infty, \infty)`.
    dK0 : float, optional
        If provided, the derivative of the cumulant generating function at 0, i.e., :math:`K'(0)`, also unscaled and untranslated.
    d2K0 : float, optional
        If provided, the second derivative of the cumulant generating function at 0, i.e., :math:`K''(0)`, also unscaled and untranslated.
    d3K0 : float, optional
        If provided, the third derivative of the cumulant generating function at 0, i.e., :math:`K'''(0)`, also unscaled and untranslated.
    dK_inv : callable, optional
        Inverse of `dK`, unscaled and untranslated. If not provided, the saddle point
        equation is solved numerically, see :meth:`dK_inv`.
    d4K : callable, optional
        Fourth derivative of the cumulant generating function, unscaled and untranslated.
        If not provided, it is computed numerically, see :meth:`d4K`. Only the second-order
        approximations need it.
    d4K0 : float, optional
        If provided, the fourth derivative of the cumulant generating function at 0, i.e.,
        :math:`K''''(0)`, also unscaled and untranslated.
    **kwargs
        Passed on to :class:`CumulantGeneratingFunction`, i.e., ``numdiff_backend``.

    Examples
    --------
    The cgf of the sum of a normal and an independent exponential variable:

    >>> import numpy as np
    >>> import spapprox as spa
    >>> cgf = spa.norm(loc=1, scale=2) + spa.exponential()
    >>> float(cgf.dK0), float(cgf.d2K0)
    (2.0, 5.0)

    A cgf from a callable, with numerical derivatives:

    >>> cgf = spa.UnivariateCumulantGeneratingFunction(
    ...     lambda t: -np.log(1 - t), domain=spa.Domain(l=1), scale=2
    ... )
    >>> round(cgf.dK(0.25), 6)
    4.0

    See ``examples/example_sum_random_variables.py``.
    """

    def __init__(
        self,
        K,
        loc=0,
        scale=1,
        dK=None,
        dK_inv=None,
        d2K=None,
        d3K=None,
        dK0=None,
        d2K0=None,
        d3K0=None,
        domain=None,
        d4K=None,
        d4K0=None,
        **kwargs,
    ):
        self._d4K = d4K
        self._d4K0_raw_cache = d4K0
        # Bounds of K' of the standardized variable, set by factories that know them, such as
        # the range of the data. Beyond them dK_inv returns without searching for a root
        self._dK_range = None
        # The values and probabilities of the standardized variable, if it is discrete and known
        self._raw_points = None
        super().__init__(
            K,
            loc=loc,
            scale=scale,
            dK=dK,
            dK_inv=dK_inv,
            d2K=d2K,
            d3K=d3K,
            domain=domain,
            dK0=dK0,
            d2K0=d2K0,
            d3K0=d3K0,
            **kwargs,
        )

    @CumulantGeneratingFunction.loc.setter
    def loc(self, loc):
        if isinstance(loc, np.ndarray) and loc.ndim == 0:
            loc = loc.tolist()
        assert pd.api.types.is_number(loc), "loc should be a scalar"
        CumulantGeneratingFunction.loc.fset(self, loc)

    @CumulantGeneratingFunction.scale.setter
    def scale(self, scale):
        if isinstance(scale, np.ndarray) and scale.ndim == 0:
            scale = scale.tolist()
        assert pd.api.types.is_number(scale), "scale should be a scalar"
        CumulantGeneratingFunction.scale.fset(self, float(scale))

    @property
    def variance(self):
        r"""
        Variance :math:`K''(0)`, evaluated with :meth:`d2K`.
        """
        return self.kappa2

    @type_wrapper(xloc=1)
    def K(self, t, fillna=np.nan, loc=None, scale=None):
        r"""
        The cumulant generating function
        :math:`K_X(t)=K_Z(\text{scale}\cdot t)+\text{loc}\cdot t`.

        Parameters
        ----------
        t : array_like
            Points at which to evaluate. Pandas input gives pandas output, a scalar a float.
        fillna : float, optional
            Value returned where :math:`\text{scale}\cdot t` is outside the domain. Default is
            NaN.
        loc, scale : float, optional
            Override the location and scale of the object for this evaluation, e.g.,
            ``loc=0, scale=1`` evaluates the cgf of the standardized variable.

        Returns
        -------
        float or array_like
            :math:`K(t)`, of the same shape as ``t``.
        """
        loc = self.loc if loc is None else loc
        scale = self.scale if scale is None else scale
        if not np.isscalar(loc) or not np.isscalar(scale):
            raise ValueError("loc and scale should be scalars")
        st = scale * t
        cond = self.domain.is_in_domain(st)
        st = np.where(cond, st, 0)  # prevent outside domain evaluations
        with warnings.catch_warnings():
            warnings.filterwarnings(action="ignore", message="All-NaN slice encountered")
            val = self._K(st) + loc * t
            return np.where(cond, val, fillna)

    @type_wrapper(xloc=1)
    def dK(self, t, loc=None, scale=None, fillna=np.nan):
        r"""
        First derivative of the cumulant generating function,
        :math:`K_X'(t)=\text{scale}\cdot K_Z'(\text{scale}\cdot t)+\text{loc}`.

        If ``dK`` was not supplied, it is computed by numerical differentiation of
        :math:`K` with the ``numdiff_backend``. An alternative would be the identity

        .. math::
            K'(t)=\frac{\mathbb{E}\left[ Xe^{tX}\right]}{M(t)},

        where :math:`K(t)` is the cumulant generating function, and :math:`M(t)`
        is the moment generating function of :math:`X`.

        Parameters
        ----------
        t : array_like
            Points at which to evaluate.
        loc, scale : float, optional
            Override the location and scale of the object for this evaluation.
        fillna : float, optional
            Value returned outside the domain. Default is NaN.

        Returns
        -------
        float or array_like
            :math:`K'(t)`, of the same shape as ``t``. Given :math:`t`, this is the point
            :math:`x` at which :math:`t` solves the saddle point equation.

        References
        ----------
        [1] Ganesh, O'Connell (2004) - Big Quesues in Probability and Statistics
        """
        # Initialize
        if self._dK is None:
            if self._numdiff_backend == "findiff":
                self._dK = PartialDerivative(lambda tt: self.K(tt, loc=0, scale=1), 1)
            elif self._numdiff_backend == "numdifftools":
                if not has_numdifftools:
                    raise ImportError("Numdifftools is required if derivatives are not provided")
                self._dK = nd.Derivative(lambda tt: self.K(tt, loc=0, scale=1), n=1)
            else:
                raise ValueError("Invalid numdiff_backend")
        loc = self.loc if loc is None else loc
        scale = self.scale if scale is None else scale
        if not np.isscalar(loc) or not np.isscalar(scale):
            raise ValueError("loc and scale should be scalars")
        st = scale * t
        cond = self.domain.is_in_domain(st)
        st = np.where(cond, st, 0)  # prevent outside domain evaluations
        # Evaluate
        with warnings.catch_warnings():
            warnings.filterwarnings(action="ignore", message="All-NaN slice encountered")
            return np.where(cond, scale * self._dK(st) + loc, fillna)

    @type_wrapper(xloc=1)
    def dK_inv(self, x, t0=None, loc=None, scale=None, fillna=np.nan, **kwargs):
        r"""
        Inverse of the derivative of the cumulant generating function, i.e., the saddle point
        :math:`t` that solves

        .. math::
            x = K'(t).

        If ``dK_inv`` was supplied it is used. Otherwise the equation is solved per point with
        :func:`scipy.optimize.root_scalar`, trying in turn the methods ``halley``,
        ``newton``, ``secant``, ``bisect``, ``brentq``, ``brenth``, ``ridder`` and
        ``toms748`` (bracketing methods search a valid bracket automatically) until one
        converges. This is slow for many points; see
        :meth:`spapprox.UnivariateSaddlePointApprox.fit_saddle_point_eqn` for an interpolating
        alternative, or pass :math:`t` instead of :math:`x` to the approximations.

        Note that the inverse of :math:`K'(t)` is the derivative of the Legendre-Fenchel
        transform :math:`K^*(x)`:

        .. math::
            K^*(x) = \sup_t \left\{<t,x>-K(t)\right\}

        Parameters
        ----------
        x : array_like
            Points at which to solve the saddle point equation.
        t0 : float or array_like, optional
            Starting value(s) for the root finder. Default is 0.
        loc, scale : float, optional
            Override the location and scale of the object for this evaluation.
        fillna : float, optional
            Value returned where the solution is outside the domain, and where there is none
            because ``x`` lies outside the range of :math:`K'`, e.g., outside the range of the
            data of an empirical cgf. Default is NaN.
        **kwargs
            Passed on to :func:`scipy.optimize.root_scalar`, e.g., ``method`` or
            ``bracket``. With either of these, an ``x`` without a solution raises an exception.

        Returns
        -------
        float or array_like
            The saddle point :math:`t`, of the same shape as ``x``.

        References
        ----------
        [1] McCullagh (1987) - Tensor Methods in Statistics
        """
        # Handle scaling
        loc = self.loc if loc is None else loc
        scale = self.scale if scale is None else scale
        x = np.asanyarray((x - loc) / scale)
        safeguard = kwargs.pop("_safeguard", True)
        if self._dK_inv is not None:
            with warnings.catch_warnings():
                warnings.filterwarnings(action="ignore", message="All-NaN slice encountered")
                y = self._dK_inv(x)
        elif safeguard and "method" not in kwargs and "bracket" not in kwargs:
            # A safeguarded Newton iteration first; what it leaves unsolved goes to the
            # general root finders below
            if self._dK_range is not None:
                # Beyond the range of K' Newton's method would take all its steps in vain. The
                # slack leaves the ends themselves, up to rounding, to the solver
                lower, upper = self._dK_range
                slack = 1e-12 * (1 + np.abs(x))
                x = np.where((x < lower - slack) | (x > upper + slack), np.nan, x)
            y = self._dK_inv_newton(x, t0)
            missing = np.isnan(y) & np.isfinite(x)
            if np.any(missing):
                # At and beyond the limits of K' there is no solution to search for
                lower, upper = self._dK_limits(loc=0, scale=1)
                missing &= (x > lower) & (x < upper)
            if np.any(missing):
                t0m = None if t0 is None else np.broadcast_to(t0, x.shape)[missing]
                y = np.array(y, dtype=float)
                y[missing] = self.dK_inv(
                    x[missing], t0=t0m, loc=0, scale=1, fillna=np.nan, _safeguard=False, **kwargs
                )
                y = y.reshape(x.shape)
        else:
            if x.ndim == 0:  # Then it is a scalar "array"
                x = x.tolist()
                kwargs["x0"] = 0 if t0 is None else t0
                kwargs.setdefault("fprime", lambda t: self.d2K(t, loc=0, scale=1))
                kwargs.setdefault("fprime2", lambda t: self.d3K(t, loc=0, scale=1))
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
                        "halley",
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
                                if ~np.isnan(self.dK(-1 * 0.9**i, loc=0, scale=1))
                            )
                            ub = next(
                                1 * 0.9**i
                                for i in range(10000)
                                if ~np.isnan(self.dK(1 * 0.9**i, loc=0, scale=1))
                            )
                            dKlb = self.dK(lb, loc=0, scale=1)
                            dKub = self.dK(ub, loc=0, scale=1)
                            assert lb < ub and dKlb < dKub, "dK is assumed to be increasing"
                            lb_scalings = (1 - 1 / fib(i) for i in range(3, 100))
                            ub_scalings = (1 - 1 / fib(i) for i in range(3, 100))
                            lb_scaling = next(lb_scalings)
                            ub_scaling = next(ub_scalings)
                            max_expansions = 1000
                            for _ in range(max_expansions):
                                if x > dKlb:
                                    break
                                lb_new = lb / lb_scaling
                                dKlb_new = self.dK(lb_new, loc=0, scale=1)
                                if ~np.isnan(dKlb_new):
                                    lb = lb_new
                                    dKlb = dKlb_new
                                    continue
                                try:
                                    lb_scaling = next(lb_scalings)
                                except StopIteration:
                                    raise Exception("Could not find valid lb")
                            else:
                                raise Exception("Could not find valid lb")
                            for _ in range(max_expansions):
                                if x < dKub:
                                    break
                                ub_new = ub / ub_scaling
                                dKub_new = self.dK(ub_new, loc=0, scale=1)
                                if ~np.isnan(dKub_new):
                                    ub = ub_new
                                    dKub = dKub_new
                                    continue
                                try:
                                    ub_scaling = next(ub_scalings)
                                except StopIteration:
                                    raise Exception("Could not find valid ub")
                            else:
                                raise Exception("Could not find valid ub")
                            assert self.dK(lb, loc=0, scale=1) < x < self.dK(ub, loc=0, scale=1)
                            kwargs["bracket"] = [lb, ub]
                        try:
                            res = spo.root_scalar(
                                lambda t, x=x: self.dK(t, loc=0, scale=1) - x, **kwargs
                            )
                        except Exception:
                            continue
                        if res.converged:
                            break
                    else:
                        raise Exception("Failed to solve the saddle point equation.")
                y = np.asanyarray(res.root)
            else:
                x0 = np.zeros(x.shape) if t0 is None else np.asanyarray(t0)
                kwargs.setdefault("jac", lambda t: np.diag(self.d2K(t, loc=0, scale=1)))
                if "method" in kwargs:
                    kwargs["methods"] = [kwargs.pop("method")]
                res = root_with_fallback(
                    lambda t, x=x: self.dK(t, loc=0, scale=1) - x, x0, **kwargs
                )
                if res is not None:
                    y = np.asanyarray(res.x)
                else:
                    y = np.asanyarray(
                        [
                            self.dK_inv(
                                xx,
                                loc=0,
                                scale=1,
                                t0=None if t0 is None else t0[i],
                                # Newton's method already failed; without this the call would
                                # come back here forever
                                _safeguard=safeguard,
                            )
                            for i, xx in enumerate(x)
                        ]
                    )
        cond = self.domain.is_in_domain(y)
        return np.where(cond, y / scale, fillna)

    def _t_domain_bounds(self, scale=None):
        """
        Lower and upper bounds of the domain in terms of :math:`t`, possibly infinite. Linear
        inequality constraints are not taken into account.
        """
        domain = self.domain.mul(1 / (self.scale if scale is None else scale))
        lower = max(
            (np.nanmax(v) for v in (domain.g, domain.ge) if v is not None), default=-np.inf
        )
        upper = min((np.nanmin(v) for v in (domain.l, domain.le) if v is not None), default=np.inf)
        return lower, upper

    def _dK_limits(self, loc=None, scale=None):
        r"""
        The limits of :math:`K'(t)` as :math:`t` tends to the lower and upper bound of the
        domain, possibly infinite. :math:`K'` increases, so outside these limits the saddle
        point equation has no solution. See
        :meth:`spapprox.UnivariateSaddlePointApprox.support`.
        """
        loc = self.loc if loc is None else loc
        scale = self.scale if scale is None else scale
        bounds = self._t_domain_bounds(scale)
        if self._dK_range is not None and np.all(np.isinf(bounds)):
            # Known, which saves evaluations at hundreds of points
            return tuple(sorted(loc + scale * end for end in self._dK_range))
        return tuple(self._dK_limit(b, s, loc, scale) for b, s in zip(bounds, (-1, 1)))

    def _dK_limit(self, t_bound, sign, loc, scale, max_iter=120, rtol=1e-10):
        # K' of an inverse Gaussian variable tends to 0 like |t|^(-1/2), so each doubling of t
        # gains only a factor 1.4; 60 doublings were too few to recognize the limit
        k = np.arange(max_iter)
        if np.isinf(t_bound):
            ts = sign * 2.0**k
        else:
            ts = t_bound * (1 - 2.0 ** (-k))
            # Within about 1e-12 of a finite bound, K'(t) is rounding noise: where the cgf
            # diverges there, its last values can stall and look converged, depending on
            # the machine's rounding (e.g. 1 - b A(t) in CreditRisk+). So stop before.
            ts = ts[np.abs(t_bound - ts) > 1e-12 * max(abs(t_bound), np.finfo(float).tiny)]
        # In blocks up to the first NaN, beyond which nothing is used: special functions can take
        # forever at a huge t, e.g. scipy's hyp1f1, whose run time is proportional to t
        xs = np.empty(0)
        with np.errstate(all="ignore"):
            for i in range(0, len(ts), 20):
                block = self.dK(ts[i : i + 20], loc=loc, scale=scale)
                xs = np.append(xs, np.asarray(block, dtype=float))
                if np.any(np.isnan(xs)):
                    break
            sd = float(np.sqrt(self.d2K0)) * abs(scale / self.scale)
        nan_from = int(np.argmax(np.isnan(xs))) if np.any(np.isnan(xs)) else None
        xs = xs[:nan_from]
        # K' increases, so from the first value that falls back on, they are no longer K': a
        # numerical derivative rounds to exactly 0 at a huge t, which would look converged
        with np.errstate(invalid="ignore"):
            back = sign * np.diff(xs) < -1e-6 * np.maximum(sd, np.abs(xs[:-1]))
        xs = xs[: np.argmax(back) + 1] if np.any(back) else xs
        if len(xs) < 3 or np.isinf(xs[-1]):
            return sign * np.inf
        d1, d2 = xs[-1] - xs[-2], xs[-2] - xs[-3]
        tol = rtol * max(sd, np.abs(xs[-1]))
        if np.abs(d1) > tol:
            return sign * np.inf
        if nan_from is not None and len(xs) == nan_from:
            # K' settled, and then the cgf ended between two of the points
            if self._dK_moves_before_nan(ts[nan_from - 1], ts[nan_from], sign, tol, loc, scale):
                return sign * np.inf
        # Aitken extrapolation of the (typically geometric) convergence
        limit = xs[-1] - d1**2 / (d1 - d2) if d1 != d2 else xs[-1]
        # K' increases, so a limit on the wrong side of the mean comes from beyond a pole that
        # the declared domain does not exclude, and says nothing about the range of K'
        if sign * (limit - float(self.dK(0, loc=loc, scale=scale))) < -rtol * sd:
            return sign * np.inf
        return 0.0 if np.abs(limit) <= rtol * sd else float(limit)

    def _dK_moves_before_nan(self, a, b, sign, tol, loc, scale, num=16, max_iter=14):
        r"""
        Whether :math:`K'` moves more than ``tol`` in the direction ``sign`` between ``a``, where
        it is finite, and the point before ``b`` where it becomes NaN.

        A cgf can end at a finite :math:`t` that its domain does not declare, such as that of a
        quadratic form. :math:`K'` can be almost constant for long before it diverges there, which
        looks like convergence to an end of the support. If the NaN is an overflow instead,
        :math:`K'` stays constant up to it. The search narrows the interval around the first NaN by
        a factor ``num`` at a time.
        """
        with np.errstate(all="ignore"):
            start = float(self.dK(a, loc=loc, scale=scale))
            for _ in range(max_iter):
                ts = np.linspace(a, b, num + 1)
                xs = np.asarray(self.dK(ts, loc=loc, scale=scale), dtype=float)
                end = int(np.argmax(np.isnan(xs))) if np.any(np.isnan(xs)) else num
                if np.any(sign * (xs[:end] - start) > tol):
                    return True
                if end == 0 or not abs(ts[end] - ts[end - 1]) < abs(b - a):
                    return False
                a, b = ts[end - 1], ts[end]
        return False

    def _dK_inv_newton(self, x, t0=None, max_iter=100):
        r"""
        Solve :math:`K_Z'(t)=x` for the standardized variable by Newton's method, safeguarded
        by a bracket: :math:`K'` increases, so the sign of the residual moves one end of the
        bracket. A point where :math:`K'` is NaN lies outside the domain, beyond the root, and
        becomes an end of the bracket too; the iterate then halves its distance to the last
        good point. A Newton step that leaves the bracket bisects it, or, while the bracket is
        open on one side, steps :math:`\max(1,|t|)` towards that side.

        Plain Newton from :math:`t=0` fails for any :math:`K'` that is convex and blows up at
        a domain bound, such as a gamma or chi-square sum: its first step lands beyond the
        bound and every later iterate is NaN. Vectorized over ``x``; NaN where it does not
        converge.
        """
        x = np.asanyarray(x, dtype=float)
        shape = x.shape
        x = x.reshape(-1)
        t = np.zeros(x.shape) if t0 is None else np.broadcast_to(np.asarray(t0, float), shape)
        t = np.nan_to_num(np.array(t, dtype=float).reshape(-1))
        a, b = np.full(x.shape, -np.inf), np.full(x.shape, np.inf)
        good = np.full(x.shape, np.nan)  # the last point where K' was finite
        out = np.full(x.shape, np.nan)
        todo = np.flatnonzero(np.isfinite(x))
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            # What counts as a tiny t: a sum of cgfs has no scale of its own, so its t is tiny if
            # the terms have a large scale
            tiny = np.fmin(1.0, 1 / np.sqrt(float(self._d2K0_raw)))
            for _ in range(max_iter):
                if todo.size == 0:
                    break
                tt, xx = t[todo], x[todo]
                f = np.asarray(self.dK(tt, loc=0, scale=1), dtype=float).reshape(-1) - xx
                # Outside the domain: the root lies between this point and the last good
                # one, which this point bounds; halve the distance to the last good point.
                # Without one yet (t0 outside the domain), halve the distance to 0
                nan = np.isnan(f)
                retry = nan.copy()
                if np.any(nan):
                    k = todo[nan]
                    anchor = np.where(np.isnan(good[k]), 0.0, good[k])
                    above = t[k] > anchor
                    b[k] = np.where(above, np.minimum(b[k], t[k]), b[k])
                    a[k] = np.where(above, a[k], np.maximum(a[k], t[k]))
                    retry[nan] = t[k] != anchor  # K' is NaN at t = 0 itself: give up
                    t[k] = (anchor + t[k]) / 2
                ok = ~nan
                k = todo[ok]
                if k.size == 0:
                    todo = todo[retry]
                    continue
                tk, fk = t[k], f[ok]
                good[k] = tk
                d = np.asarray(self.d2K(tk, loc=0, scale=1), dtype=float).reshape(-1)
                step = fk / d
                # Converged: a tiny residual, or a tiny step with a small residual (near a
                # pole of K' the step is tiny while the residual is huge). The residual is
                # measured against |x| and the tilted standard deviation sqrt(K''(t)), not
                # against 1: far in the lower tail of a positive variable both are tiny, and
                # an absolute tolerance accepts a t where K'(t) is still 50% off x
                sd = np.sqrt(np.abs(d))
                unit = np.abs(x[k]) + np.where(np.isfinite(sd), sd, 0.0)
                close = np.abs(fk) <= 1e-6 * unit
                conv = (np.abs(fk) <= 1e-12 * unit) | (
                    close & np.isfinite(step) & (np.abs(step) <= 1e-14 * (tiny + np.abs(tk)))
                )
                out[k[conv]] = tk[conv]
                a[k] = np.where(fk < 0, np.maximum(a[k], tk), a[k])
                b[k] = np.where(fk > 0, np.minimum(b[k], tk), b[k])
                tn = tk - step
                ak, bk = a[k], b[k]
                bad = ~(np.isfinite(tn) & (tn > ak) & (tn < bk))
                both = np.isfinite(ak) & np.isfinite(bk)
                side = tk + np.where(fk < 0, 1.0, -1.0) * np.maximum(1.0, np.abs(tk))
                tn = np.where(bad, np.where(both, (ak + bk) / 2, side), tn)
                # A bracket narrower than rounding: done if the residual is small, else give up
                narrow = both & (bk - ak <= 4 * np.finfo(float).eps * np.maximum(tiny, np.abs(tk)))
                out[k[narrow & close & ~conv]] = tk[narrow & close & ~conv]
                t[k] = tn
                todo = np.concatenate([todo[retry], k[~(conv | narrow)]])
        return out.reshape(shape)

    @type_wrapper(xloc=1)
    def d2K(self, t, fillna=np.nan, loc=None, scale=None):
        r"""
        Second derivative of the cumulant generating function,
        :math:`K_X''(t)=\text{scale}^2 K_Z''(\text{scale}\cdot t)`.

        Computed by numerical differentiation of :math:`K` if ``d2K`` was not supplied.

        Parameters
        ----------
        t : array_like
            Points at which to evaluate.
        fillna : float, optional
            Value returned outside the domain. Default is NaN.
        loc : float, optional
            Ignored, the second derivative does not depend on the location.
        scale : float, optional
            Override the scale of the object for this evaluation.

        Returns
        -------
        float or array_like
            :math:`K''(t)`, of the same shape as ``t``.

        Notes
        -----
        Higher order derivatives can sometimes
        be found if a generating polynomial exists, i.e.,
        a polynomial that relatates :math:`K(t)` with its
        derivatives.

        For example, the gamma distribution has generating
        polynomial :math:`rK''-(K')^2`.

        References
        ----------
        [1] Pistone, Wynn (1999) - Finitely generated cumulants.
        """
        # Initialize
        if self._d2K is None:
            if self._numdiff_backend == "findiff":
                self._d2K = PartialDerivative(lambda tt: self.K(tt, loc=0, scale=1), 2)
            elif self._numdiff_backend == "numdifftools":
                if not has_numdifftools:
                    raise ImportError("Numdifftools is required if derivatives are not provided")
                self._d2K = nd.Derivative(lambda tt: self.K(tt, loc=0, scale=1), n=2)
        scale = self.scale if scale is None else scale
        if not np.isscalar(scale):
            raise ValueError("scale should be a scalar")
        st = scale * t
        cond = self.domain.is_in_domain(st)
        st = np.where(cond, st, 0)  # prevent outside domain evaluations
        # Evaluate
        with warnings.catch_warnings():
            warnings.filterwarnings(action="ignore", message="All-NaN slice encountered")
            return np.where(cond, scale**2 * self._d2K(st), fillna)

    @type_wrapper(xloc=1)
    def d3K(self, t, fillna=np.nan, loc=None, scale=None):
        r"""
        Third derivative of the cumulant generating function,
        :math:`K_X'''(t)=\text{scale}^3 K_Z'''(\text{scale}\cdot t)`.

        Computed by numerical differentiation of :math:`K` if ``d3K`` was not supplied.

        Parameters
        ----------
        t : array_like
            Points at which to evaluate.
        fillna : float, optional
            Value returned outside the domain. Default is NaN.
        loc : float, optional
            Ignored, the third derivative does not depend on the location.
        scale : float, optional
            Override the scale of the object for this evaluation.

        Returns
        -------
        float or array_like
            :math:`K'''(t)`, of the same shape as ``t``.
        """
        # Initialize
        if self._d3K is None:
            if self._numdiff_backend == "findiff":
                self._d3K = PartialDerivative(lambda tt: self.K(tt, loc=0, scale=1), 3)
            elif self._numdiff_backend == "numdifftools":
                if not has_numdifftools:
                    raise ImportError("Numdifftools is required if derivatives are not provided")
                self._d3K = nd.Derivative(lambda tt: self.K(tt, loc=0, scale=1), n=3)
            else:
                raise ValueError("Invalid numdiff_backend")
        scale = self.scale if scale is None else scale
        if not np.isscalar(scale):
            raise ValueError("scale should be a scalar")
        st = scale * t
        cond = self.domain.is_in_domain(st)
        st = np.where(cond, st, 0)  # prevent outside domain evaluations
        # Evaluate
        with warnings.catch_warnings():
            warnings.filterwarnings(action="ignore", message="All-NaN slice encountered")
            return np.where(cond, scale**3 * self._d3K(st), fillna)

    @property
    def dK0(self):
        if not hasattr(self, "_dK0_cache"):
            self._dK0_cache = self.scale * self._dK0_raw + self.loc
        return self._dK0_cache

    @property
    def d2K0(self):
        if not hasattr(self, "_d2K0_cache"):
            self._d2K0_cache = self.scale**2 * self._d2K0_raw
        return self._d2K0_cache

    @property
    def d3K0(self):
        if not hasattr(self, "_d3K0_cache"):
            self._d3K0_cache = self.scale**3 * self._d3K0_raw
        return self._d3K0_cache

    @property
    def _dK0_raw(self):
        """
        Note this property stores the unscaled and untranslated derivative at zero.
        """
        if self._dK0_raw_cache is None:
            self._dK0_raw_cache = self.dK(0, loc=0, scale=1)
        return self._dK0_raw_cache

    @property
    def _d2K0_raw(self):
        """
        Note this property stores the unscaled and untranslated second order derivative at zero.
        """
        if self._d2K0_raw_cache is None:
            self._d2K0_raw_cache = self.d2K(0, loc=0, scale=1)
        return self._d2K0_raw_cache

    @property
    def _d3K0_raw(self):
        """
        Note this property stores the unscaled and untranslated third order derivative at zero.
        """
        if self._d3K0_raw_cache is None:
            self._d3K0_raw_cache = self.d3K(0, loc=0, scale=1)
        return self._d3K0_raw_cache

    @type_wrapper(xloc=1)
    def d4K(self, t, fillna=np.nan, loc=None, scale=None):
        r"""
        Fourth derivative of the cumulant generating function,
        :math:`K_X''''(t)=\text{scale}^4 K_Z''''(\text{scale}\cdot t)`.

        If ``d4K`` was not supplied, it is computed numerically. With an analytic ``d3K``,
        as a five point central difference of :meth:`d3K`, with step
        :math:`10^{-3}\min\big(\max(1,|t|),1/\sqrt{K''(t)}\big)` in the standardized
        variable, falling back to a one-sided difference close to the boundary of the domain.
        The curvature term shrinks the step where the derivatives grow fast, close to a bound.
        Otherwise :math:`K` is differentiated four times with the numerical differentiation
        backend, which is far less accurate.

        Parameters
        ----------
        t : array_like
            Points at which to evaluate.
        fillna : float, optional
            Value returned outside the domain. Default is NaN.
        loc : float, optional
            Ignored, the fourth derivative does not depend on the location.
        scale : float, optional
            Override the scale of the object for this evaluation.

        Returns
        -------
        float or array_like
            :math:`K''''(t)`, of the same shape as ``t``.
        """
        # Initialize
        if self._d4K is None:
            if self._has_analytic_d3K():
                self._d4K = self._d4K_from_d3K
            elif self._numdiff_backend == "findiff":
                self._d4K = PartialDerivative(lambda tt: self.K(tt, loc=0, scale=1), 4)
            elif self._numdiff_backend == "numdifftools":
                if not has_numdifftools:
                    raise ImportError("Numdifftools is required if derivatives are not provided")
                self._d4K = nd.Derivative(lambda tt: self.K(tt, loc=0, scale=1), n=4)
            else:
                raise ValueError("Invalid numdiff_backend")
        scale = self.scale if scale is None else scale
        if not np.isscalar(scale):
            raise ValueError("scale should be a scalar")
        st = scale * t
        cond = self.domain.is_in_domain(st)
        st = np.where(cond, st, 0)  # prevent outside domain evaluations
        # Evaluate
        with warnings.catch_warnings():
            warnings.filterwarnings(action="ignore", message="All-NaN slice encountered")
            return np.where(cond, scale**4 * self._d4K(st), fillna)

    def _has_analytic_d3K(self):
        """
        Whether ``d3K`` was supplied, rather than built by numerical differentiation of K.
        """
        if self._d3K is None or isinstance(self._d3K, PartialDerivative):
            return False
        return not (has_numdifftools and isinstance(self._d3K, nd.Derivative))

    def _has_analytic_d4K(self):
        """
        Whether :meth:`d4K` does not rest on numerical differentiation of K alone: ``d4K`` or
        ``d3K`` was supplied, for a sum by all its terms.
        """
        if self._terms:
            return all(cgf._has_analytic_d4K() for cgf, _, _ in self._terms)
        if self._has_analytic_d3K():
            return True
        if self._d4K is None or isinstance(self._d4K, PartialDerivative):
            return False
        return not (has_numdifftools and isinstance(self._d4K, nd.Derivative))

    def _d4K_from_d3K(self, st):
        r"""
        Fourth derivative of the standardized cgf as a finite difference of :meth:`d3K`, see
        :meth:`d4K`. The step is at most :math:`10^{-3}/\sqrt{K''(t)}`, which follows the
        curvature of :math:`K`, and close to a bound of the domain at most 1/200 of the distance
        to it, as the derivatives blow up there. Both caps only shrink the absolute step
        :math:`10^{-3}\max(1,|t|)`: where :math:`K''` is tiny, in the tails of a lattice or
        empirical cgf, the curvature step alone would be far too large. Where the stencil still
        leaves the domain, the step is reduced up to four times by a factor 10, and then a
        one-sided difference is used.
        """
        st = np.asarray(st, dtype=float)

        def d3(s):
            return np.asarray(self.d3K(s, loc=0, scale=1), dtype=float)

        h0 = 1e-3 * np.maximum(1.0, np.abs(st))
        with np.errstate(invalid="ignore", divide="ignore"):
            d2 = np.asarray(self.d2K(st, loc=0, scale=1), dtype=float)
            curved = np.isfinite(d2) & (d2 > 0)
            h0 = np.where(curved, np.minimum(h0, 1e-3 / np.sqrt(np.where(curved, d2, 1.0))), h0)
        for bound in (self.domain.l, self.domain.le, self.domain.g, self.domain.ge):
            if bound is not None and np.size(bound) == 1 and np.isfinite(bound):
                dist = np.abs(st - float(np.squeeze(bound)))
                h0 = np.where(dist > 0, np.minimum(h0, dist / 200), h0)
        retval = np.full(st.shape, np.nan)
        for k in range(5):
            todo = ~np.isfinite(retval)
            if not np.any(todo):
                return retval
            h = h0 * 10.0**-k
            f = {j: d3(st + j * h) for j in (-2, -1, 1, 2)}
            with np.errstate(invalid="ignore"):
                five = (8 * (f[1] - f[-1]) - (f[2] - f[-2])) / (12 * h)
            retval = np.where(todo, five, retval)
        with np.errstate(invalid="ignore"):
            mid = d3(st)
            forward = (d3(st + h) - mid) / h
            backward = (mid - d3(st - h)) / h
        one_sided = np.where(np.isfinite(forward), forward, backward)
        return np.where(np.isfinite(retval), retval, one_sided)

    @property
    def d4K0(self):
        r"""
        Fourth cumulant :math:`K''''(0)` of the scaled and translated variable. Computed once
        and cached. The second-order approximations need it.
        """
        if not hasattr(self, "_d4K0_cache"):
            self._d4K0_cache = self.scale**4 * self._d4K0_raw
        return self._d4K0_cache

    @property
    def _d4K0_raw(self):
        """
        Note this property stores the unscaled and untranslated fourth order derivative at zero.
        """
        if self._d4K0_raw_cache is None:
            self._d4K0_raw_cache = self.d4K(0, loc=0, scale=1)
        return self._d4K0_raw_cache

    def add(self, other, inplace=False):
        r"""
        Add a constant (a shift) or an independent random variable (a convolution), also
        available as ``self + other``.

        We use the following properties of the cumulant generating function
        for independent random variables :math:`X` and :math:`Y`:

        .. math::
            K_{aX+bY+c}(t) = K_X(at)+ K_Y(bt) +ct.

        Parameters
        ----------
        other : int, float or UnivariateCumulantGeneratingFunction
            Object to add. A cgf is treated as independent of ``self``; the domains are
            intersected.
        inplace : bool, optional
            Whether to change the current object or create a new one. No matter what is chosen,
            the result is always returned. Only supported when adding a constant.

        Returns
        -------
        UnivariateCumulantGeneratingFunction
            The cgf of the sum.

        Examples
        --------
        >>> import spapprox as spa
        >>> cgf = spa.gamma(a=2) + spa.gamma(a=3)  # gamma(a=5)
        >>> float(cgf.dK0)
        5.0

        See ``examples/example_sum_random_variables.py``.

        References
        ----------
        [1] Bertsekas, Tsitsiklis (2000) - Introduction to probability
        """
        other = _unwrap_scalar(other)
        if isinstance(other, (int, float)):
            if inplace:
                self.loc = self.loc + other
                if hasattr(self, "_dK0_cache"):
                    delattr(self, "_dK0_cache")
                return self
            else:
                out = UnivariateCumulantGeneratingFunction(
                    self._K,
                    loc=self.loc + other,
                    scale=self.scale,
                    dK=self._dK,
                    dK_inv=self._dK_inv,
                    d2K=self._d2K,
                    d3K=self._d3K,
                    dK0=self._dK0_raw_cache,
                    d2K0=self._d2K0_raw_cache,
                    d3K0=self._d3K0_raw_cache,
                    d4K=self._d4K,
                    d4K0=self._d4K0_raw_cache,
                    domain=self.domain,
                    numdiff_backend=self._numdiff_backend,
                )
                out._dK_range = self._dK_range
                out._raw_points = self._raw_points
                out._terms = self._terms
                return out
        elif isinstance(other, UnivariateCumulantGeneratingFunction):
            assert not inplace, "inplace not supported for UnivariateCumulantGeneratingFunction"
            terms = _sum_terms(self) + _sum_terms(other)
            out = UnivariateCumulantGeneratingFunction(
                _add_terms(terms, "K"),
                dK=_add_terms(terms, "dK"),
                d2K=_add_terms(terms, "d2K"),
                d3K=_add_terms(terms, "d3K"),
                d4K=_add_terms(terms, "d4K"),
                # Extract scaled derivatives and pass them if unscaled derivatives are already computed
                dK0=(
                    self.dK0 + other.dK0
                    if (hasattr(self, "_dK0_cache") or self._dK0_raw_cache is not None)
                    and (hasattr(other, "_dK0_cache") or other._dK0_raw_cache is not None)
                    else None
                ),
                d2K0=(
                    self.d2K0 + other.d2K0
                    if (hasattr(self, "_d2K0_cache") or self._d2K0_raw_cache is not None)
                    and (hasattr(other, "_d2K0_cache") or other._d2K0_raw_cache is not None)
                    else None
                ),
                d3K0=(
                    self.d3K0 + other.d3K0
                    if (hasattr(self, "_d3K0_cache") or self._d3K0_raw_cache is not None)
                    and (hasattr(other, "_d3K0_cache") or other._d3K0_raw_cache is not None)
                    else None
                ),
                d4K0=(
                    self.d4K0 + other.d4K0
                    if (hasattr(self, "_d4K0_cache") or self._d4K0_raw_cache is not None)
                    and (hasattr(other, "_d4K0_cache") or other._d4K0_raw_cache is not None)
                    else None
                ),
                # Other arguments
                domain=self.domain.mul(1 / self.scale).intersect(
                    other.domain.mul(1 / other.scale)
                ),
                numdiff_backend=self._numdiff_backend,
            )
            out._terms = terms
            return out
        else:
            raise ValueError(
                "Can only add a scalar or another UnivariateCumulantGeneratingFunction"
            )

    def mul(self, other, inplace=False):
        r"""
        Multiply the random variable by a constant, also available as ``other * self`` and,
        with the reciprocal, as ``self / other``. This multiplies both ``loc`` and ``scale``.

        We use the following properties of the cumulant generating function
        for independent random variables :math:`X` and :math:`Y`:

        .. math::
            K_{aX+bY+c}(t) = K_X(at)+ K_Y(bt) +ct.

        Parameters
        ----------
        other : int or float
            The constant :math:`a`.
        inplace : bool, optional
            Whether to change the current object or create a new one. The result is always
            returned.

        Returns
        -------
        UnivariateCumulantGeneratingFunction
            The cgf of :math:`aX`.

        References
        ----------
        [1] Bertsekas, Tsitsiklis (2000) - Introduction to probability
        """
        other = _unwrap_scalar(other)
        if isinstance(other, (int, float)):
            if inplace:
                self.loc = other * self.loc
                self.scale = other * self.scale
                for att in ["_dK0_cache", "_d2K0_cache", "_d3K0_cache", "_d4K0_cache"]:
                    if hasattr(self, att):
                        delattr(self, att)
                return self
            else:
                out = UnivariateCumulantGeneratingFunction(
                    self._K,
                    loc=other * self.loc,
                    scale=other * self.scale,
                    dK=self._dK,
                    dK_inv=self._dK_inv,
                    d2K=self._d2K,
                    d3K=self._d3K,
                    dK0=self._dK0_raw_cache,
                    d2K0=self._d2K0_raw_cache,
                    d3K0=self._d3K0_raw_cache,
                    d4K=self._d4K,
                    d4K0=self._d4K0_raw_cache,
                    domain=self.domain,
                    numdiff_backend=self._numdiff_backend,
                )
                out._dK_range = self._dK_range
                out._raw_points = self._raw_points
                out._terms = self._terms
                return out
        else:
            raise ValueError("Can only multiply with a scalar")

    def tilt(self, s):
        r"""
        Exponential tilt (Esscher transform): reweight the distribution by
        :math:`e^{sx}`. The density (or probability function) becomes
        :math:`e^{sx-K(s)}f(x)`, with cumulant generating function

        .. math::
            K_s(t) = K(t+s) - K(s),

        finite where :math:`t+s` is in the domain of :math:`K`. Its derivatives are those of
        :math:`K`, shifted by :math:`s`, so the mean becomes :math:`K'(s)`. A tilted normal,
        gamma or Poisson variable is again normal, gamma or Poisson.

        Its use is the exponential tail expectation

        .. math::
            \mathbb{E}\left[e^{sX}1_{X\leq x}\right] = e^{K(s)}P_s(X\leq x),

        with :math:`P_s` the tilted distribution. For a log price :math:`X` and :math:`s=1` it
        writes an option price as two tail probabilities (Rogers and Zane, 1999): a put with
        strike :math:`e^\alpha` is worth, before discounting,
        :math:`e^\alpha P(X\leq\alpha)-e^{K(1)}P_1(X\leq\alpha)`.

        Parameters
        ----------
        s : float
            The tilt, a point where :math:`K` is finite.

        Returns
        -------
        UnivariateCumulantGeneratingFunction
            The cgf of the tilted variable.

        Raises
        ------
        ValueError
            If :math:`K(s)` is not finite.

        Examples
        --------
        >>> import numpy as np
        >>> import spapprox as spa
        >>> cgf = spa.gamma(a=2, scale=2).tilt(0.25)  # gamma(a=2, scale=4)
        >>> round(float(cgf.dK0), 10), round(float(cgf.d2K0), 10)
        (8.0, 32.0)

        A put with strike 1 on a lognormal price, which is the Black-Scholes price:

        >>> cgf = spa.norm(loc=-0.02, scale=0.2)
        >>> spot = spa.UnivariateSaddlePointApprox(cgf)
        >>> share = spa.UnivariateSaddlePointApprox(cgf.tilt(1))
        >>> round(float(spot.cdf(x=0.0) - np.exp(cgf.K(1)) * share.cdf(x=0.0)), 6)
        0.079656

        References
        ----------
        [1] Rogers, Zane (1999) - Saddlepoint approximations to option prices
        [2] Butler (2007) - Saddlepoint Approximations with Applications, Section 2.4.5
        """
        s = _unwrap_scalar(s)
        if not pd.api.types.is_number(s):
            raise ValueError("s should be a scalar")
        if not (np.isfinite(s) and np.isfinite(self.K(s))):
            raise ValueError(f"The tilt needs a finite K(s), got s={s}")
        return self._tilt_raw(self.scale * s)

    def _tilt_raw(self, h):
        """
        Tilt the standardized variable by ``h``, and keep ``loc`` and ``scale``: with
        ``X = scale * Z + loc``, a tilt of ``X`` by ``s`` is one of ``Z`` by ``scale * s``.
        """
        if self._terms is not None:
            # The terms of a sum are tilted one by one, and stay independent
            terms = tuple((cgf._tilt_raw(sc * h), loc, sc) for cgf, loc, sc in self._terms)
            funcs = {name: _add_terms(terms, name) for name in ("K", "dK", "d2K", "d3K", "d4K")}
        else:
            terms = None
            Kh = self.K(h, loc=0, scale=1)
            # The methods, not the callables behind them: these mask points that rounding puts
            # outside the domain, and supply the derivatives that were not given
            funcs = {
                "K": lambda z: self.K(z + h, loc=0, scale=1) - Kh,
                "dK": lambda z: self.dK(z + h, loc=0, scale=1),
                "d2K": lambda z: self.d2K(z + h, loc=0, scale=1),
            }
            # Left out if numerical, as the approximations check whether they are exact
            if self._has_analytic_d3K():
                funcs["d3K"] = lambda z: self.d3K(z + h, loc=0, scale=1)
            if self._has_analytic_d4K():
                funcs["d4K"] = lambda z: self.d4K(z + h, loc=0, scale=1)
        if self._dK_inv is not None:
            funcs["dK_inv"] = lambda x, dK_inv=self._dK_inv: dK_inv(x) - h
        out = UnivariateCumulantGeneratingFunction(
            funcs.pop("K"),
            loc=self.loc,
            scale=self.scale,
            domain=self.domain.add(-h),
            numdiff_backend=self._numdiff_backend,
            **funcs,
        )
        out._terms = terms
        out._dK_range = self._dK_range  # a tilt does not change the support
        if self._raw_points is not None:
            x, p = self._raw_points
            out._raw_points = (x, p * np.exp(h * x - self.K(h, loc=0, scale=1)))
        return out


def _diagonal_tensor(v, rank):
    """
    Tensor of the given rank with the vector ``v`` on its diagonal :math:`i=j=\\ldots` and
    zeros elsewhere.
    """
    v = np.asarray(v, dtype=float)
    out = np.zeros((len(v),) * rank)
    idx = np.arange(len(v))
    out[(idx,) * rank] = v
    return out


def _domain_in_t_units(cgf):
    """
    Domain of :math:`t` on which ``cgf.K(t)`` is finite, i.e., the domain of the
    standardized variable transformed by the cgf's scale.
    """
    if isinstance(cgf, UnivariateCumulantGeneratingFunction):
        return cgf.domain.mul(1 / cgf.scale)
    return cgf.domain.ldotinv(cgf.scale_mat.T)


def _mixture_terms(cgfs, logp, t, order):
    r"""
    The mixture cgf :math:`K(t)=\log\sum_i p_i e^{K_i(t)}` and its derivatives up to
    ``order`` (at most 4), as a list ``[K, K', ...]`` of arrays of the shape of ``t``.

    With the tilted mixing weights :math:`w_i(t)=p_ie^{K_i(t)-K(t)}` and
    :math:`d_i=K_i'(t)-K'(t)`, the law of total cumulance gives
    :math:`K'=\sum_iw_iK_i'`, :math:`K''=\sum_iw_i(K_i''+d_i^2)`,
    :math:`K'''=\sum_iw_i(K_i'''+3K_i''d_i+d_i^3)` and
    :math:`K''''=\sum_iw_i(K_i''''+3K_i''^2+4K_i'''d_i+6K_i''d_i^2+d_i^4)-3K''^2`. The centred
    form avoids the cancellation of the raw moments.
    """
    t = np.asarray(t, dtype=float)

    def stack(name):
        return np.stack([np.asarray(getattr(c, name)(t), dtype=float) for c in cgfs])

    a = logp.reshape((-1,) + (1,) * t.ndim) + stack("K")
    K = logsumexp(a, axis=0)
    out = [K]
    if order == 0:
        return out
    w = np.exp(a - K)
    d1 = stack("dK")
    k1 = np.sum(w * d1, axis=0)
    out.append(k1)
    if order == 1:
        return out
    d = d1 - k1
    d2 = stack("d2K")
    k2 = np.sum(w * (d2 + d**2), axis=0)
    out.append(k2)
    if order == 2:
        return out
    d3 = stack("d3K")
    out.append(np.sum(w * (d3 + 3 * d2 * d + d**3), axis=0))
    if order == 3:
        return out
    d4 = stack("d4K")
    k4 = np.sum(w * (d4 + 3 * d2**2 + 4 * d3 * d + 6 * d2 * d**2 + d**4), axis=0) - 3 * k2**2
    out.append(k4)
    return out


@functools.lru_cache(maxsize=None)
def _block_orders(ranks):
    """
    The distinct ways to divide the indices ``0, ..., sum(ranks) - 1`` over blocks of the given
    sizes, with blocks of equal size interchangeable. Each is a tuple of indices, the blocks
    one after the other.
    """
    splits = np.cumsum((0, *ranks))
    out = set()
    for perm in itertools.permutations(range(sum(ranks))):
        blocks = [tuple(sorted(perm[i:j])) for i, j in zip(splits[:-1], splits[1:])]
        by_size = {r: iter(sorted(b for b in blocks if len(b) == r)) for r in ranks}
        out.add(tuple(i for r in ranks for i in next(by_size[r])))
    return sorted(out)


def _sym(T, ranks):
    r"""
    Sum of a tensor over the distinct index permutations that make it symmetric. The last
    ``sum(ranks)`` axes of ``T`` are divided into consecutive blocks of sizes ``ranks``; ``T``
    should be symmetric within each block and under the exchange of blocks of equal size.
    Leading axes are batch dimensions.
    """
    m = sum(ranks)
    n = T.ndim - m
    return sum(
        np.transpose(T, (*range(n), *(n + np.argsort(order)))) for order in _block_orders(ranks)
    )


def _sym_outer(*tensors):
    r"""
    Symmetrized outer product: the sum of :math:`A\otimes B\otimes\cdots` over the distinct
    index permutations, e.g.
    :math:`\mathrm{sym}(a\otimes B)_{jkl}=a_jB_{kl}+a_kB_{jl}+a_lB_{jk}`.

    Each argument is a pair ``(tensor, rank)``; the last ``rank`` axes are the tensor's
    indices and the axes before them batch dimensions. The tensors should be symmetric, and
    those of equal rank the same.
    """
    letters = iter("abcdefgh")
    subs = ["".join(next(letters) for _ in range(r)) for _, r in tensors]
    T = np.einsum(
        ",".join("..." + sub for sub in subs) + "->..." + "".join(subs), *[T for T, _ in tensors]
    )
    return _sym(T, tuple(r for _, r in tensors))


def _tensor_at(f, t, rank):
    """
    The derivative tensor ``f(t)`` as a float array of shape ``t.shape[:-1] + (dim,) * rank``.
    """
    return np.asarray(f(t), dtype=float).reshape(t.shape[:-1] + t.shape[-1:] * rank)


def _mvar_mixture_terms(cgfs, logp, t, order):
    r"""
    The mixture cgf of random vectors and its derivative tensors up to ``order`` (at most 4),
    the tensor form of :func:`_mixture_terms`. With the tilted weights :math:`w_i` and
    :math:`d_i=K_i'-K'`,

    .. math::
        K' &= \sum_iw_iK_i', \\
        K'' &= \sum_iw_i(K_i''+d_i\otimes d_i), \\
        K''' &= \sum_iw_i(K_i'''+\mathrm{sym}(K_i''\otimes d_i)+d_i^{\otimes3}), \\
        K'''' &= \sum_iw_i(K_i''''+\mathrm{sym}(K_i'''\otimes d_i)
        +\mathrm{sym}(K_i''\otimes K_i'')+\mathrm{sym}(K_i''\otimes d_i\otimes d_i)
        +d_i^{\otimes4})-\mathrm{sym}(K''\otimes K''),

    see :func:`_sym_outer` for :math:`\mathrm{sym}`.
    """
    t = np.asarray(t, dtype=float)

    def stack(name, rank):
        return np.stack([_tensor_at(getattr(c, name), t, rank) for c in cgfs])

    def average(T, rank):
        return np.sum(w.reshape(w.shape + (1,) * rank) * T, axis=0)

    a = logp.reshape((-1,) + (1,) * (t.ndim - 1)) + stack("K", 0)
    K = logsumexp(a, axis=0)
    out = [K]
    if order == 0:
        return out
    w = np.exp(a - K)
    d1 = stack("dK", 1)
    k1 = average(d1, 1)
    out.append(k1)
    if order == 1:
        return out
    d = (d1 - k1, 1)
    d2 = (stack("d2K", 2), 2)
    k2 = average(d2[0] + _sym_outer(d, d), 2)
    out.append(k2)
    if order == 2:
        return out
    d3 = (stack("d3K", 3), 3)
    out.append(average(d3[0] + _sym_outer(d2, d) + _sym_outer(d, d, d), 3))
    if order == 3:
        return out
    d4 = stack("d4K", 4)
    k4 = average(
        d4
        + _sym_outer(d3, d)
        + _sym_outer(d2, d2)
        + _sym_outer(d2, d, d)
        + _sym_outer(d, d, d, d),
        4,
    )
    out.append(k4 - _sym_outer((k2, 2), (k2, 2)))
    return out


def _mixture(cgfs, weights):
    r"""
    Cumulant generating function of a finite mixture, see :func:`spapprox.mixture`.
    """
    cgfs = list(cgfs)
    if len(cgfs) == 0:
        raise ValueError("A mixture needs at least one component")
    multivariate = all(isinstance(c, MultivariateCumulantGeneratingFunction) for c in cgfs)
    if multivariate:
        if len({c.dim for c in cgfs}) > 1:
            raise TypeError("Mixture components should have the same dimension")
    elif not all(isinstance(c, UnivariateCumulantGeneratingFunction) for c in cgfs):
        raise TypeError(
            "Mixture components should be all UnivariateCumulantGeneratingFunction or all "
            "MultivariateCumulantGeneratingFunction"
        )
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (len(cgfs),):
        raise ValueError("There should be one weight per component")
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("Mixture weights should be positive")
    if not np.isclose(weights.sum(), 1, rtol=0, atol=1e-8):
        raise ValueError("Mixture weights should sum to one")
    logp = np.log(weights / weights.sum())
    domain = _domain_in_t_units(cgfs[0])
    for c in cgfs[1:]:
        domain = domain.intersect(_domain_in_t_units(c))
    if multivariate:
        return _mvar_from_terms(
            lambda t, order: _mvar_mixture_terms(cgfs, logp, t, order), cgfs[0].dim, domain
        )
    return UnivariateCumulantGeneratingFunction(
        lambda t, cgfs=cgfs, logp=logp: _mixture_terms(cgfs, logp, t, 0)[0],
        dK=lambda t, cgfs=cgfs, logp=logp: _mixture_terms(cgfs, logp, t, 1)[1],
        d2K=lambda t, cgfs=cgfs, logp=logp: _mixture_terms(cgfs, logp, t, 2)[2],
        d3K=lambda t, cgfs=cgfs, logp=logp: _mixture_terms(cgfs, logp, t, 3)[3],
        d4K=lambda t, cgfs=cgfs, logp=logp: _mixture_terms(cgfs, logp, t, 4)[4],
        domain=domain,
    )


def _mvar_from_terms(terms, dim, domain):
    """
    Multivariate cgf from ``terms(t, order)``, which returns the list ``[K, K', ...]`` of
    derivative tensors up to ``order``.
    """
    return MultivariateCumulantGeneratingFunction(
        lambda t: terms(t, 0)[0],
        dim=dim,
        dK=lambda t: terms(t, 1)[1],
        d2K=lambda t: terms(t, 2)[2],
        d3K=lambda t: terms(t, 3)[3],
        d4K=lambda t: terms(t, 4)[4],
        domain=domain,
    )


def _cumulants_from_moments(m1, m2, m3, m4):
    """The first four cumulants from the first four raw moments."""
    return (
        m1,
        m2 - m1**2,
        m3 - 3 * m2 * m1 + 2 * m1**3,
        m4 - 4 * m3 * m1 - 3 * m2**2 + 12 * m2 * m1**2 - 6 * m1**4,
    )


def _count_p0(count):
    r"""
    :math:`P(N=0)=\lim_{u\to-\infty}e^{K_N(u)}` for a count :math:`N` with values in
    :math:`\{0,1,2,\ldots\}`, evaluated at :math:`u=-700`, where :math:`e^u` is still a
    normal float. If :math:`P(N=0)=0`, :math:`K_N(u)\approx k_0u+\log P(N=k_0)` keeps falling
    with :math:`u`, so a change between :math:`u=-350` and :math:`u=-700` means zero.
    """
    k700, k350 = float(count.K(-700.0)), float(count.K(-350.0))
    if not abs(k700 - k350) < 1:
        return 0.0
    with np.errstate(under="ignore"):
        return float(np.exp(k700))


def _count_domain_upper(count):
    r"""
    Upper bound ``(c, strict)`` on :math:`u` for which :math:`K_N(u)` is finite, or
    ``(np.inf, True)``. A count has no lower bound on its domain: :math:`K_N(u)` decreases
    to :math:`\log P(N=0)` as :math:`u\to-\infty`.
    """
    dom = _domain_in_t_units(count)
    if dom.has_ineq_constraints:
        raise NotImplementedError("Counts with linear domain constraints are not supported")
    if any(b is not None and np.isfinite(b) for b in (dom.g, dom.ge)):
        raise NotImplementedError(
            "The count's domain has a lower bound; is it a count with values in {0, 1, ...}?"
        )
    bounds = [(b, s) for b, s in ((dom.l, True), (dom.le, False)) if b is not None]
    bounds = [(float(b), s) for b, s in bounds if np.isfinite(b)]
    if not bounds:
        return np.inf, True
    return min(bounds, key=lambda bs: (bs[0], not bs[1]))


def _sublevel_bound(K, c, side, end):
    r"""
    End point on one side of 0 of the interval :math:`\{t: K(t)<c\}`, for a convex :math:`K`
    with :math:`K(0)=0<c`, as a pair ``(inside, outside)`` that brackets it to machine
    precision, or ``None`` if :math:`K` stays below :math:`c` up to ``end``, the bound of the
    domain of :math:`K` on that side (``np.inf`` if none).
    """

    def ok(t):
        with np.errstate(all="ignore"):
            v = K(t)
        return np.isfinite(v) and v < c

    if np.isfinite(end):
        hi = end
        if ok(hi - side * 1e-12 * max(1.0, abs(hi))):
            return None
    else:
        s = 1e-2
        while ok(side * s):
            s *= 2
            if s > 1e12:
                return None
        hi = side * s
    lo = 0.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if mid in (lo, hi):
            break
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo, hi


def _compound_domain(count, severity):
    r"""
    Domain of :math:`t` for the compound cgf :math:`K_N(K_Y(t))`: :math:`t` in the domain of
    :math:`Y` and :math:`K_Y(t)` in the domain of :math:`N`. The domain of a count is an
    interval :math:`u<c` (or :math:`u\le c`), and as :math:`K_Y` is convex with
    :math:`K_Y(0)=0`, :math:`\{t: K_Y(t)<c\}` is an interval around 0, whose end points are
    found by bisection.
    """
    dom_y = _domain_in_t_units(severity)
    c, strict = _count_domain_upper(count)
    if not np.isfinite(c):
        return dom_y
    if c <= 0:
        raise ValueError("The count's cgf should be finite at 0")
    upper = [b for b in (dom_y.l, dom_y.le) if b is not None and np.isfinite(b)]
    lower = [b for b in (dom_y.g, dom_y.ge) if b is not None and np.isfinite(b)]
    hi_end = min(upper) if upper else np.inf
    lo_end = max(lower) if lower else -np.inf
    K = lambda t: severity.K(t)  # noqa: E731
    bounds = {}
    br = _sublevel_bound(K, c, 1, hi_end)
    if br is not None:
        bounds["l" if strict else "le"] = br[1] if strict else br[0]
    br = _sublevel_bound(K, c, -1, lo_end)
    if br is not None:
        bounds["g" if strict else "ge"] = br[1] if strict else br[0]
    return dom_y.intersect(Domain(**bounds))


def _whole(slope):
    """Round the slope of a count's cgf at its floor, a whole number up to a small error."""
    return np.where(np.abs(slope - np.rint(slope)) < 1e-2, np.rint(slope), slope)


def _count_floor(d, z):
    r"""
    The point :math:`u` where :math:`d(u)=K_N(u)-K_N(-\infty)`, which increases from 0, reaches
    ``z``, by bisection on :math:`[-700,-3]`. Below it the difference
    :math:`e^{K_N(u)}-P(N=0)` has a relative rounding error above ``1e-16 / z``.
    """
    lo, hi = -700.0, -3.0
    if not d(hi) > z:
        return hi
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if d(mid) > z else (mid, hi)
    return hi


def _positive_terms(cgf, p0, u, order):
    r"""
    :math:`\log\big((e^{K(u)}-p_0)/(1-p_0)\big)`, the cgf of :math:`X\mid X>0` for an
    :math:`X\geq 0` with cgf :math:`K` and :math:`P(X=0)=p_0`, and its derivatives up to
    ``order``, see :func:`_zero_truncated`. Loses digits where :math:`e^{K(u)}` is close to
    :math:`p_0`.
    """
    u = np.asarray(u, dtype=float)
    KN = np.asarray(cgf.K(u), dtype=float)
    # log(M_N - p0) = K_N + log(1 - e^{-d}), d = K_N - log p0 >= 0: log(-expm1(-d)) is
    # accurate for small and large d alike, where expm1(d) would overflow
    d = KN - np.log(p0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log1m = np.log(-np.expm1(-d))
        K = KN + log1m - np.log1p(-p0)
        if order == 0:
            return [K]
        r = -1 / np.expm1(-d)  # M_N / (M_N - p0)
    k1 = np.asarray(cgf.dK(u), dtype=float)
    k2 = np.asarray(cgf.d2K(u), dtype=float) if order >= 2 else 0.0
    k3 = np.asarray(cgf.d3K(u), dtype=float) if order >= 3 else 0.0
    k4 = np.asarray(cgf.d4K(u), dtype=float) if order >= 4 else 0.0
    m1 = k1
    m2 = k2 + k1**2
    m3 = k3 + 3 * k2 * k1 + k1**3
    m4 = k4 + 4 * k3 * k1 + 3 * k2**2 + 6 * k2 * k1**2 + k1**4
    return [K, *_cumulants_from_moments(r * m1, r * m2, r * m3, r * m4)[:order]]


def _raw_moment_ratios(cgf, u, order):
    """The tilted raw moments :math:`E[X^ke^{uX}]/E[Xe^{uX}]`, ``k = 1..order``."""
    k = [np.asarray(f(u), dtype=float) for f in (cgf.dK, cgf.d2K, cgf.d3K, cgf.d4K)[:order]]
    m = [np.ones_like(k[0])]
    if order >= 2:
        m.append(k[1] / k[0] + k[0])
    if order >= 3:
        m.append(k[2] / k[0] + 3 * k[1] + k[0] ** 2)
    if order >= 4:
        m.append(k[3] / k[0] + 4 * k[2] + 3 * k[1] ** 2 / k[0] + 6 * k[1] * k[0] + k[0] ** 3)
    return m


def _given_positive(cgf, p0):
    r"""
    Cumulant generating function of :math:`X\mid X>0` for any :math:`X\geq 0` with
    :math:`P(X=0)=p_0`, as :func:`_zero_truncated` for a count, but :math:`X` can have any
    unit, and be continuous apart from the atom.

    Far in the lower tail, :math:`A(t)=E[e^{tX}1_{X>0}]=M(t)-p_0` is lost to rounding. But
    :math:`M'` has no contribution of the atom, so there

    .. math::
        A(t) = \int_0^\infty M'(t-s)\,ds,

    which is computed with the exp-sinh rule. Its derivatives are those of :math:`M`. Further
    down, where :math:`M'` underflows, the cgf is linear, with slope the smallest positive value
    of :math:`X`. Returns None if that value cannot be found, because the next one is relatively
    close to it, or because :math:`K'` has a rounding error that is not relative to its own size.
    """
    logp0, sd = np.log(p0), float(np.sqrt(cgf.d2K0))
    # Where the difference is 1e-5 relative to p0, and has a rounding error of 1e-11
    hi = -1e-3 / sd
    while float(cgf.K(2 * hi)) - logp0 > 1e-5 and hi > -1e150 / sd:
        hi *= 2
    floor = 2 * hi
    bottom = floor
    while float(cgf.dK(2 * bottom)) > 1e-250 * sd and bottom > -1e150 / sd:
        bottom *= 2
    (_, end), (_, before) = (_raw_moment_ratios(cgf, t, 2) for t in (bottom, bottom / 2))
    if not abs(before - end) <= 1e-9 * sd:
        return None
    v = np.linspace(-4.5, 4.5, 145)
    nodes = np.exp(np.pi / 2 * np.sinh(v))
    weights = nodes * np.pi / 2 * np.cosh(v) * (v[1] - v[0])

    def deep(t, order):  # t of shape (n,)
        m = _raw_moment_ratios(cgf, t, max(order, 2))
        s = nodes / m[1][:, None]
        K, dK = (np.asarray(f(t), dtype=float)[:, None] for f in (cgf.K, cgf.dK))
        ts = t[:, None] - s
        Ks, dKs = (np.asarray(f(ts.ravel())).reshape(ts.shape) for f in (cgf.K, cgf.dK))
        A = np.nansum(weights * np.exp(Ks - K) * dKs / dK, axis=1) / m[1]  # relative to M'(t)
        out = [K[:, 0] + np.log(dK[:, 0]) + np.log(A) - np.log1p(-p0)]
        if order:
            # At a single value of X the variance is lost to rounding
            single = m[1] - 1 / A <= 1e-9 * m[1]
            k = _cumulants_from_moments(*(m[j] / A if j < order else 0.0 for j in range(4)))
            limits = [m[1], 0.0, 0.0, 0.0]
            out += [np.where(single, a, b) for a, b in zip(limits, k[:order])]
        return out

    def terms(t, order):
        t = np.asarray(t, dtype=float)
        out = _positive_terms(cgf, p0, np.maximum(t, floor), order)
        low = t < floor
        if np.any(low):
            out = [np.array(np.broadcast_to(o, t.shape), dtype=float) for o in out]
            with np.errstate(all="ignore"):
                values = deep(np.maximum(t[low], bottom), order)
            beyond = np.minimum(t[low] - bottom, 0.0)
            values[0] = values[0] + end * beyond
            for k, a in zip(range(1, order + 1), [end, 0.0, 0.0, 0.0]):
                values[k] = np.where(beyond < 0, a, values[k])
            for o, val in zip(out, values):
                o[low] = val
        return out

    return UnivariateCumulantGeneratingFunction(
        lambda t: terms(t, 0)[0],
        dK=lambda t: terms(t, 1)[1],
        d2K=lambda t: terms(t, 2)[2],
        d3K=lambda t: terms(t, 3)[3],
        d4K=lambda t: terms(t, 4)[4],
        domain=_domain_in_t_units(cgf),
    )


def _zero_truncated(count, p0):
    r"""
    Cumulant generating function of :math:`N\mid N>0`,
    :math:`K_{N|N>0}(u)=\log\big((e^{K_N(u)}-p_0)/(1-p_0)\big)`. Its derivatives follow from the
    tilted raw moments of :math:`N`, :math:`m_k(u)=M_N^{(k)}(u)/M_N(u)`, scaled by
    :math:`M_N(u)/(M_N(u)-p_0)`. The difference is evaluated as
    :math:`p_0\,\mathrm{expm1}(K_N(u)-\log p_0)`.

    For :math:`u\to-\infty` the difference is lost to rounding, but there :math:`N\mid N>0` is
    its smallest positive value and the cgf is linear. So it is extended linearly below the
    point where the difference is ``1e-8`` relative to :math:`p_0`. The first derivative is
    exactly that smallest value there, and the higher ones are zero: the values at that point
    itself have a rounding error of about ``1e-8``, which would move the end of the support.
    """
    logp0 = np.log(p0)

    def terms(u, order):
        u = np.asarray(u, dtype=float)
        K, *derivatives = _positive_terms(count, p0, np.maximum(u, floor), order)
        if whole:
            limits = [slope, 0.0, 0.0, 0.0]
            derivatives = [np.where(u < floor, a, d) for a, d in zip(limits, derivatives)]
        return [K + slope * np.minimum(u - floor, 0.0), *derivatives]

    floor = _count_floor(lambda u: float(count.K(u)) - logp0, 1e-8)
    slope = _whole(_positive_terms(count, p0, floor, 1)[1])
    # Not so if the floor is still too high for one value of the count to dominate
    whole = slope == np.rint(slope)

    return UnivariateCumulantGeneratingFunction(
        lambda u: terms(u, 0)[0],
        dK=lambda u: terms(u, 1)[1],
        d2K=lambda u: terms(u, 2)[2],
        d3K=lambda u: terms(u, 3)[3],
        d4K=lambda u: terms(u, 4)[4],
        domain=_domain_in_t_units(count),
    )


def _compound_terms(count, severity, t, order):
    r"""
    The compound cgf :math:`K_N(K_Y(t))` and its derivatives up to ``order`` (at most 4), by
    the chain rule (Faa di Bruno), with :math:`u=K_Y(t)`:
    :math:`K'=K_N'Y_1`, :math:`K''=K_N''Y_1^2+K_N'Y_2`,
    :math:`K'''=K_N'''Y_1^3+3K_N''Y_1Y_2+K_N'Y_3` and
    :math:`K''''=K_N''''Y_1^4+6K_N'''Y_1^2Y_2+K_N''(3Y_2^2+4Y_1Y_3)+K_N'Y_4`, where
    :math:`Y_k=K_Y^{(k)}(t)`.
    """
    t = np.asarray(t, dtype=float)
    u = np.asarray(severity.K(t), dtype=float)
    out = [np.asarray(count.K(u), dtype=float)]
    if order == 0:
        return out
    y1 = np.asarray(severity.dK(t), dtype=float)
    n1 = np.asarray(count.dK(u), dtype=float)
    out.append(n1 * y1)
    if order == 1:
        return out
    y2 = np.asarray(severity.d2K(t), dtype=float)
    n2 = np.asarray(count.d2K(u), dtype=float)
    out.append(n2 * y1**2 + n1 * y2)
    if order == 2:
        return out
    y3 = np.asarray(severity.d3K(t), dtype=float)
    n3 = np.asarray(count.d3K(u), dtype=float)
    out.append(n3 * y1**3 + 3 * n2 * y1 * y2 + n1 * y3)
    if order == 3:
        return out
    y4 = np.asarray(severity.d4K(t), dtype=float)
    n4 = np.asarray(count.d4K(u), dtype=float)
    out.append(n4 * y1**4 + 6 * n3 * y1**2 * y2 + n2 * (3 * y2**2 + 4 * y1 * y3) + n1 * y4)
    return out


def _vector_severity_terms(count, severity, t, order):
    r"""
    The compound cgf :math:`K_N(K_Y(t))` of a univariate count and a vector severity, and its
    derivative tensors up to ``order`` (at most 4), the tensor form of
    :func:`_compound_terms`. With :math:`n_k=K_N^{(k)}(K_Y(t))` and :math:`g,G,T,Q` the first
    to fourth derivative tensors of :math:`K_Y` at :math:`t`,

    .. math::
        K' &= n_1g, \\
        K'' &= n_2\,g\otimes g+n_1G, \\
        K''' &= n_3\,g^{\otimes3}+n_2\,\mathrm{sym}(g\otimes G)+n_1T, \\
        K'''' &= n_4\,g^{\otimes4}+n_3\,\mathrm{sym}(g\otimes g\otimes G)
        +n_2\left(\mathrm{sym}(G\otimes G)+\mathrm{sym}(g\otimes T)\right)+n_1Q,

    see :func:`_sym_outer` for :math:`\mathrm{sym}`.
    """
    t = np.asarray(t, dtype=float)
    u = _tensor_at(severity.K, t, 0)
    out = [np.asarray(count.K(u), dtype=float)]

    def n(name, rank):  # K_N^(k)(u), to be multiplied with a tensor of the given rank
        val = np.asarray(getattr(count, name)(u), dtype=float)
        return val.reshape(u.shape + (1,) * rank)

    if order == 0:
        return out
    g = (_tensor_at(severity.dK, t, 1), 1)
    out.append(n("dK", 1) * g[0])
    if order == 1:
        return out
    G = (_tensor_at(severity.d2K, t, 2), 2)
    out.append(n("d2K", 2) * _sym_outer(g, g) + n("dK", 2) * G[0])
    if order == 2:
        return out
    T = (_tensor_at(severity.d3K, t, 3), 3)
    out.append(
        n("d3K", 3) * _sym_outer(g, g, g) + n("d2K", 3) * _sym_outer(g, G) + n("dK", 3) * T[0]
    )
    if order == 3:
        return out
    Q = _tensor_at(severity.d4K, t, 4)
    out.append(
        n("d4K", 4) * _sym_outer(g, g, g, g)
        + n("d3K", 4) * _sym_outer(g, g, G)
        + n("d2K", 4) * (_sym_outer(G, G) + _sym_outer(g, T))
        + n("dK", 4) * Q
    )
    return out


def _vector_count_terms(count, severities, t, order):
    r"""
    The compound cgf :math:`K_N(u)`, :math:`u_j=K_{Y_j}(t_j)`, of a vector count and one
    severity per component, and its derivative tensors up to ``order`` (at most 4).

    Write :math:`a_j,b_j,c_j,e_j` for the first to fourth derivatives of :math:`K_{Y_j}` at
    :math:`t_j` and :math:`N_{jk\cdots}` for the derivative tensors of :math:`K_N` at
    :math:`u`. As :math:`u_j` only depends on :math:`t_j`, Faa di Bruno's formula gives

    .. math::
        K'_j &= N_ja_j, \\
        K''_{jk} &= N_{jk}a_ja_k+\delta_{jk}N_jb_j, \\
        K'''_{jkl} &= N_{jkl}a_ja_ka_l+\mathrm{sym}(\delta_{jk}N_{jl}b_ja_l)
        +\delta_{jkl}N_jc_j, \\
        K''''_{jklm} &= N_{jklm}a_ja_ka_la_m+\mathrm{sym}(\delta_{jk}N_{jlm}b_ja_la_m)
        +\mathrm{sym}(\delta_{jk}\delta_{lm}N_{jl}b_jb_l)
        +\mathrm{sym}(\delta_{jkl}N_{jm}c_ja_m)+\delta_{jklm}N_je_j,

    with 3 terms in the first :math:`\mathrm{sym}`, and 6, 3 and 4 in those of the fourth
    derivative, see :func:`_sym`.
    """
    t = np.asarray(t, dtype=float)

    def per_line(name):
        return np.stack(
            [
                np.asarray(getattr(y, name)(t[..., j]), dtype=float).reshape(t.shape[:-1])
                for j, y in enumerate(severities)
            ],
            axis=-1,
        )

    u = per_line("K")
    out = [_tensor_at(count.K, u, 0)]
    if order == 0:
        return out
    eye = np.eye(t.shape[-1])
    a = per_line("dK")
    N1 = _tensor_at(count.dK, u, 1)
    out.append(N1 * a)
    if order == 1:
        return out
    b = per_line("d2K")
    N2 = _tensor_at(count.d2K, u, 2)
    out.append(
        np.einsum("...jk,...j,...k->...jk", N2, a, a) + np.einsum("...j,jk->...jk", N1 * b, eye)
    )
    if order == 2:
        return out
    c = per_line("d3K")
    N3 = _tensor_at(count.d3K, u, 3)
    out.append(
        np.einsum("...jkl,...j,...k,...l->...jkl", N3, a, a, a)
        + _sym(np.einsum("...jl,...j,...l,jk->...jkl", N2, b, a, eye), (2, 1))
        + np.einsum("...j,jk,jl->...jkl", N1 * c, eye, eye)
    )
    if order == 3:
        return out
    e = per_line("d4K")
    N4 = _tensor_at(count.d4K, u, 4)
    out.append(
        np.einsum("...jklm,...j,...k,...l,...m->...jklm", N4, a, a, a, a)
        + _sym(np.einsum("...jlm,...j,...l,...m,jk->...jklm", N3, b, a, a, eye), (2, 1, 1))
        + _sym(np.einsum("...jl,...j,...l,jk,lm->...jklm", N2, b, b, eye, eye), (2, 2))
        + _sym(np.einsum("...jm,...j,...m,jk,jl->...jklm", N2, c, a, eye, eye), (3, 1))
        + np.einsum("...j,jk,jl,jm->...jklm", N1 * e, eye, eye, eye)
    )
    return out


def _vector_count_compound(count, severities):
    r"""
    Cumulant generating function of :math:`S_j=\sum_{k\le N_j}Y_{jk}` for a vector count, see
    :func:`spapprox.compound`. The declared domain is the product of the severities' domains;
    the cgf is NaN where :math:`u(t)` leaves the count's domain.
    """
    if not isinstance(severities, (list, tuple)) or not all(
        isinstance(y, UnivariateCumulantGeneratingFunction) for y in severities
    ):
        raise TypeError(
            "With a multivariate count, the severity should be a list of "
            "UnivariateCumulantGeneratingFunction, one per component"
        )
    if len(severities) != count.dim:
        raise ValueError(
            f"The count has {count.dim} components, but there are {len(severities)} severities"
        )
    severities = list(severities)
    return _mvar_from_terms(
        lambda t, order: _vector_count_terms(count, severities, t, order),
        count.dim,
        Domain.from_domains(*[_domain_in_t_units(y) for y in severities]),
    )


def _count_cell_terms(count, lines, floor, u, order):
    r"""
    The cgf :math:`\log E[e^{\langle u,N_A\rangle}1\{N_A>0,N_{A^c}=0\}]` of a vector count
    :math:`N` on the event that exactly the lines :math:`A` (``lines``, at least two) have a
    positive count, not normalized, and its derivative tensors up to ``order`` (at most 4).

    Setting :math:`u_j\to-\infty` leaves only :math:`N_j=0`, so by inclusion-exclusion the
    moment generating function is

    .. math::
        \sum_{B\subseteq A}(-1)^{|A\setminus B|}e^{K_N(u_B,-\infty)},

    and the same holds for its raw moments, which are converted to cumulants at the end. As in
    :func:`_count_p0`, :math:`-700` stands for :math:`-\infty`.

    For :math:`u_j\to-\infty` with :math:`j\in A` the terms cancel, but there :math:`N_j` is
    its smallest positive value and the cgf is linear in :math:`u_j`. So it is extended
    linearly below ``floor[j]``, which balances the error of this step against rounding, see
    :func:`_count_cells`.
    """
    u = np.asarray(u, dtype=float)
    k = len(lines)
    v = np.maximum(u, floor)
    requested = order
    if np.any(u < v):
        order = max(order, 1)  # the slope of the extension
    moments, ref = None, None
    for size in range(k, -1, -1):
        for B in itertools.combinations(range(k), size):
            w = np.full(u.shape[:-1] + (count.dim,), -700.0)
            for i in B:
                w[..., lines[i]] = v[..., i]
            K = _tensor_at(count.K, w, 0)
            if ref is None:  # B = A, the largest term
                ref = K
                moments = [np.zeros(u.shape[:-1] + (k,) * r) for r in range(order + 1)]
            sign = (-1) ** (k - size)
            with np.errstate(under="ignore"):
                weight = sign * np.exp(K - ref)
            c = []
            for r, name in enumerate(("dK", "d2K", "d3K", "d4K")[:order], start=1):
                T = _tensor_at(getattr(count, name), w, r)
                c.append((T[(..., *np.ix_(*[lines] * r))], r))
            for r, m in enumerate(_mvar_raw_moments(c)):
                moments[r] += weight.reshape(weight.shape + (1,) * r) * m
    with np.errstate(invalid="ignore", divide="ignore"):
        total = np.where(moments[0] > 0, moments[0], np.nan)
        K = ref + np.log(total)
        m = [(M / total.reshape(total.shape + (1,) * r), r) for r, M in enumerate(moments)][1:]
    out = _mvar_cumulants(m)
    below = u < v
    if np.any(below):  # N_j is fixed there, so that its higher cumulants are zero
        out[0] = np.where(below, _whole(out[0]), out[0])
        K = K + np.sum((u - v) * out[0], axis=-1)
        for r in range(2, order + 1):
            for axis in range(r):
                shape = u.shape[:-1] + (1,) * axis + (k,) + (1,) * (r - 1 - axis)
                out[r - 1] = np.where(below.reshape(shape), 0.0, out[r - 1])
    return [K, *out[:requested]]


def _mvar_raw_moments(c):
    """
    Raw moment tensors of order 0, 1, ... (at most 4) from the cumulant tensors ``c``, a list
    of pairs ``(tensor, rank)`` as for :func:`_sym_outer`.
    """
    out = [1.0]
    if len(c) >= 1:
        k1 = c[0]
        out.append(k1[0])
    if len(c) >= 2:
        k2 = c[1]
        out.append(k2[0] + _sym_outer(k1, k1))
    if len(c) >= 3:
        k3 = c[2]
        out.append(k3[0] + _sym_outer(k2, k1) + _sym_outer(k1, k1, k1))
    if len(c) >= 4:
        out.append(
            c[3][0]
            + _sym_outer(k3, k1)
            + _sym_outer(k2, k2)
            + _sym_outer(k2, k1, k1)
            + _sym_outer(k1, k1, k1, k1)
        )
    return out


def _mvar_cumulants(m):
    """The inverse of :func:`_mvar_raw_moments`, without the order 0."""
    out = []
    if len(m) >= 1:
        m1 = m[0]
        out.append(m1[0])
    if len(m) >= 2:
        m2 = m[1]
        out.append(m2[0] - _sym_outer(m1, m1))
    if len(m) >= 3:
        m3 = m[2]
        out.append(m3[0] - _sym_outer(m2, m1) + 2 * _sym_outer(m1, m1, m1))
    if len(m) >= 4:
        out.append(
            m[3][0]
            - _sym_outer(m3, m1)
            - _sym_outer(m2, m2)
            + 2 * _sym_outer(m2, m1, m1)
            - 6 * _sym_outer(m1, m1, m1, m1)
        )
    return out


def _count_cells(count, prune=1e-10):
    r"""
    Split a vector count :math:`N\in\{0,1,\ldots\}^d` by the set :math:`A` of components that
    are positive.

    Returns the probability that all counts are zero, and a list of ``(A, p_A, cgf)`` with
    ``A`` a tuple of indices, :math:`p_A=P(N_A>0,N_{A^c}=0)` and the cgf of :math:`N_A` given
    that event, univariate if :math:`A` has one element. Events with a probability up to
    ``prune`` are left out, and the other probabilities are scaled to sum to one.
    """
    d = count.dim
    _check_count_lower_limit(count)
    log_p0 = float(count.K(np.full(d, -700.0)))
    with np.errstate(under="ignore"):
        p0 = float(np.exp(log_p0))
    cells = []
    for size in range(1, d + 1):
        # Below the floor, where P(N_j > 0) tilted by u_j is z, the cgf is extended linearly, with
        # relative error O(z); above it rounding costs at most 1e-16 / z^size
        z = 10.0 ** (-16 / (size + 1))
        floors = np.array([_line_floor(count, j, z) for j in range(d)])
        for A in itertools.combinations(range(d), size):
            if size == 1:
                p, cgf = _single_count_cell(count, A[0], log_p0)
            else:
                idx = np.array(A)
                terms = functools.partial(_count_cell_terms, count, idx, floors[idx])
                logp = float(terms(np.zeros(size), 0)[0])
                p = np.exp(logp) if np.isfinite(logp) else 0.0
                cgf = _mvar_from_terms(_normalized(terms, logp), size, None)
            if p > prune:
                cells.append((A, float(p), cgf))
    if p0 <= prune:
        p0 = 0.0
    total = p0 + sum(p for _, p, _ in cells)
    if not np.isclose(total, 1, rtol=0, atol=1e-6 + prune * 2**d):
        raise ValueError(
            f"The probabilities of the events N_j > 0 sum to {total}; is the count a vector with "
            "values in {0, 1, ...}?"
        )
    return p0 / total, [(A, p / total, cgf) for A, p, cgf in cells]


def _line_floor(count, j, z):
    """:func:`_count_floor` for count ``j`` of a vector count, the others unrestricted."""

    def K(u):
        w = np.zeros(count.dim)
        w[j] = u
        return float(count.K(w))

    K_lower = K(-700.0)
    return _count_floor(lambda u: K(u) - K_lower, z)


def _normalized(terms, logp):
    """``terms(t, order)`` with ``logp`` subtracted from the cgf."""

    def f(t, order):
        K, *derivatives = terms(t, order)
        return [K - logp, *derivatives]

    return f


def _check_count_lower_limit(count):
    """Raise if a count takes negative values: then its cgf grows as ``u -> -inf``."""
    for j in range(count.dim):
        u = np.zeros(count.dim)
        u[j] = -700.0
        K = float(count.K(u))
        if not K <= 1e-9:
            raise ValueError(
                f"The cgf of count {j} is {K} at u = -700; is it a count with values in "
                "{0, 1, ...}?"
            )


def _single_count_cell(count, j, log_p0):
    r"""
    :math:`P(N_j>0,N_{-j}=0)` and the cgf of :math:`N_j` given that event, from the count
    with cgf :math:`K_N(u_j,-\infty)-K_N(0,-\infty)`, truncated at zero.
    """

    def at(name, u, rank):
        u = np.asarray(u, dtype=float)
        w = np.full(u.shape + (count.dim,), -700.0)
        w[..., j] = u
        return _tensor_at(getattr(count, name), w, rank)[(..., *(j,) * rank)]

    log_q = float(at("K", 0.0, 0))  # P(N_{-j} = 0)
    given_rest = UnivariateCumulantGeneratingFunction(
        lambda u: at("K", u, 0) - log_q,
        dK=lambda u: at("dK", u, 1),
        d2K=lambda u: at("d2K", u, 2),
        d3K=lambda u: at("d3K", u, 3),
        d4K=lambda u: at("d4K", u, 4),
    )
    with np.errstate(under="ignore"):
        p = float(np.exp(log_q) * -np.expm1(log_p0 - log_q))
        p0 = float(np.exp(log_p0 - log_q))
    if not 0 < p0 < 1:
        return p, given_rest
    return p, _zero_truncated(given_rest, p0)


def _compound(count, severity, given_positive=False, p0=None):
    r"""
    Cumulant generating function of the random sum :math:`S=Y_1+\cdots+Y_N`, see
    :func:`spapprox.compound`.
    """
    if isinstance(count, MultivariateCumulantGeneratingFunction):
        if given_positive or p0 is not None:
            raise NotImplementedError("given_positive and p0 need a univariate count")
        return _vector_count_compound(count, severity)
    if not isinstance(count, UnivariateCumulantGeneratingFunction):
        raise TypeError("The count should be a cumulant generating function")
    if not isinstance(
        severity, (UnivariateCumulantGeneratingFunction, MultivariateCumulantGeneratingFunction)
    ):
        raise TypeError("With a univariate count, the severity should be a single cgf")
    if given_positive:
        p0 = _count_p0(count) if p0 is None else float(p0)
        if not 0 < p0 < 1:
            raise ValueError(f"given_positive needs 0 < P(N = 0) < 1, got {p0}")
        count = _zero_truncated(count, p0)
    elif p0 is not None:
        raise ValueError("p0 is only used with given_positive=True")
    if isinstance(severity, MultivariateCumulantGeneratingFunction):
        # The set K_Y(t) < c is convex but not linear, so Domain cannot hold it: declare the
        # severity's domain, and the count returns NaN beyond c
        _count_domain_upper(count)  # raises for a count that is bounded below
        return _mvar_from_terms(
            lambda t, order: _vector_severity_terms(count, severity, t, order),
            severity.dim,
            _domain_in_t_units(severity),
        )
    domain = _compound_domain(count, severity)
    return UnivariateCumulantGeneratingFunction(
        lambda t, n=count, y=severity: _compound_terms(n, y, t, 0)[0],
        dK=lambda t, n=count, y=severity: _compound_terms(n, y, t, 1)[1],
        d2K=lambda t, n=count, y=severity: _compound_terms(n, y, t, 2)[2],
        d3K=lambda t, n=count, y=severity: _compound_terms(n, y, t, 3)[3],
        d4K=lambda t, n=count, y=severity: _compound_terms(n, y, t, 4)[4],
        domain=domain,
    )


_GL_S, _GL_W = np.polynomial.legendre.leggauss(20)
_GL_S, _GL_W = (_GL_S + 1) / 2, _GL_W / 2  # Gauss-Legendre on [0, 1]


def _tilted_raw_moments(cgf, t, order):
    r"""
    The tilted raw moments :math:`m_k(t)=M^{(k)}(t)/M(t)`, :math:`k=1,\ldots,` ``order`` (at
    most 4), from the derivatives :math:`K',\ldots,K^{(k)}` of the cgf.
    """
    k1 = np.asarray(cgf.dK(t), dtype=float)
    k2 = np.asarray(cgf.d2K(t), dtype=float) if order >= 2 else 0.0
    k3 = np.asarray(cgf.d3K(t), dtype=float) if order >= 3 else 0.0
    k4 = np.asarray(cgf.d4K(t), dtype=float) if order >= 4 else 0.0
    m = [k1, k2 + k1**2, k3 + 3 * k2 * k1 + k1**3]
    m.append(k4 + 4 * k3 * k1 + 3 * k2**2 + 6 * k2 * k1**2 + k1**4)
    return m[:order]


def _equilibrium_terms(cgf, mu, h, t, order):
    r"""
    The equilibrium cgf :math:`K_e(t)=\log g(t)-\log\mu`, :math:`g(t)=(M(t)-1)/t`, and its
    derivatives up to ``order`` (at most 3), as a list ``[K_e, K_e', ...]``.

    With :math:`r_k=g^{(k)}/g`, the derivatives of :math:`\log g` are the cumulants belonging
    to the "raw moments" :math:`r_k`. For :math:`|t|\ge h`, :math:`tg=M-1` gives the recursion
    :math:`tr_k=q\,m_k-kr_{k-1}`, with :math:`r_0=1`, :math:`q=tM/(M-1)` and :math:`m_k` the
    tilted raw moments. For :math:`|t|<h` it cancels, and
    :math:`g^{(k)}(t)=\int_0^1s^kM^{(k+1)}(st)\,ds` by Gauss-Legendre quadrature instead.
    """
    t = np.asarray(t, dtype=float)
    shape = t.shape
    t = t.reshape(-1)
    near = np.abs(t) < h
    logg = np.empty_like(t)
    r = [np.empty_like(t) for _ in range(order)]
    if np.any(~near):
        tf = t[~near]
        Kf = np.asarray(cgf.K(tf), dtype=float)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            # log((M - 1) / t), with M - 1 = expm1(K) of the sign of t
            pos = Kf + np.log(-np.expm1(-Kf)) - np.log(np.abs(tf))
            neg = np.log(-np.expm1(Kf)) - np.log(np.abs(tf))
            logg[~near] = np.where(tf > 0, pos, neg)
            if order:
                q = tf / -np.expm1(-Kf)
                m = _tilted_raw_moments(cgf, tf, order)
                prev = 1.0
                for k in range(order):
                    prev = (q * m[k] - (k + 1) * prev) / tf
                    r[k][~near] = prev
    if np.any(near):
        st = _GL_S[:, None] * t[near][None, :]
        flat = st.reshape(-1)
        M = np.exp(np.asarray(cgf.K(flat), dtype=float)).reshape(st.shape)
        m = [mk.reshape(st.shape) for mk in _tilted_raw_moments(cgf, flat, order + 1)]
        w = _GL_W[:, None]
        s = _GL_S[:, None]
        g = np.sum(w * M * m[0], axis=0)
        logg[near] = np.log(g)
        for k in range(order):
            r[k][near] = np.sum(w * s ** (k + 1) * M * m[k + 1], axis=0) / g
    out = [logg - np.log(mu)]
    if order:
        zeros = [0.0] * (4 - order)
        out.extend(_cumulants_from_moments(*r, *zeros)[:order])
    return [o.reshape(shape) for o in out]


def _equilibrium(cgf):
    r"""
    Cumulant generating function of the equilibrium distribution, see
    :func:`spapprox.equilibrium`.
    """
    if not isinstance(cgf, UnivariateCumulantGeneratingFunction):
        raise TypeError("The cgf should be a UnivariateCumulantGeneratingFunction")
    mu = float(cgf.dK0)
    if not mu > 0:
        raise ValueError(f"The equilibrium distribution needs a positive mean, got {mu}")
    domain = _domain_in_t_units(cgf)
    if domain.has_ineq_constraints:
        raise NotImplementedError("Domains with linear constraints are not supported")
    sd = np.sqrt(max(float(cgf.d2K0), 0.0))
    h = 0.05 / (sd if sd > 0 else mu)  # a point mass has sd 0
    for b in (domain.l, domain.le, domain.g, domain.ge):
        if b is not None and np.isfinite(b):
            if b == 0:
                raise ValueError("The cgf should be finite around 0")
            h = min(h, abs(float(b)) / 2)
    return UnivariateCumulantGeneratingFunction(
        lambda t, c=cgf: _equilibrium_terms(c, mu, h, t, 0)[0],
        dK=lambda t, c=cgf: _equilibrium_terms(c, mu, h, t, 1)[1],
        d2K=lambda t, c=cgf: _equilibrium_terms(c, mu, h, t, 2)[2],
        d3K=lambda t, c=cgf: _equilibrium_terms(c, mu, h, t, 3)[3],
        domain=domain,
    )


def _size_biased_terms(cgf, logmu, t, order):
    r"""
    The size-biased cgf :math:`K(t)+\log K'(t)-\log\mu` and its derivatives up to ``order``
    (at most 3), with :math:`r=K''/K'`: :math:`\tilde K'=K'+r`,
    :math:`\tilde K''=K''+K'''/K'-r^2` and
    :math:`\tilde K'''=K'''+K''''/K'-3rK'''/K'+2r^3`.
    """
    t = np.asarray(t, dtype=float)
    k1 = np.asarray(cgf.dK(t), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = [np.asarray(cgf.K(t), dtype=float) + np.log(k1) - logmu]
        if order == 0:
            return out
        k2 = np.asarray(cgf.d2K(t), dtype=float)
        r = k2 / k1
        out.append(k1 + r)
        if order == 1:
            return out
        k3 = np.asarray(cgf.d3K(t), dtype=float)
        out.append(k2 + k3 / k1 - r**2)
        if order == 2:
            return out
        k4 = np.asarray(cgf.d4K(t), dtype=float)
        out.append(k3 + k4 / k1 - 3 * r * k3 / k1 + 2 * r**3)
    return out


def _size_biased(cgf):
    r"""
    Cumulant generating function of the size-biased distribution, see
    :func:`spapprox.size_biased`.
    """
    if not isinstance(cgf, UnivariateCumulantGeneratingFunction):
        raise TypeError("The cgf should be a UnivariateCumulantGeneratingFunction")
    mu = float(cgf.dK0)
    if not mu > 0:
        raise ValueError(f"The size-biased distribution needs a positive mean, got {mu}")
    logmu = np.log(mu)
    return UnivariateCumulantGeneratingFunction(
        lambda t, c=cgf: _size_biased_terms(c, logmu, t, 0)[0],
        dK=lambda t, c=cgf: _size_biased_terms(c, logmu, t, 1)[1],
        d2K=lambda t, c=cgf: _size_biased_terms(c, logmu, t, 2)[2],
        d3K=lambda t, c=cgf: _size_biased_terms(c, logmu, t, 3)[3],
        domain=_domain_in_t_units(cgf),
    )


def _tilted_size_biased_terms(cgf, tilted, i, logmu, t, order):
    r"""
    The cgf :math:`K(t)+\log g_i(t)-\log g_i(0)` of :math:`X` under the measure tilted by
    :math:`Y_i/\mathbb{E}[Y_i]`, with :math:`g_i` the tilted mean of :math:`Y_i`, column ``i``
    of ``tilted``, and its derivatives up to ``order`` (at most 3), with :math:`r=g_i'/g_i`:
    :math:`K'+r`, :math:`K''+g_i''/g_i-r^2` and
    :math:`K'''+g_i'''/g_i-3rg_i''/g_i+2r^3`. For :math:`Y_i=X` this is
    :func:`_size_biased_terms`.
    """
    t = np.asarray(t, dtype=float)
    g = [np.asarray(tilted[k](t), dtype=float)[..., i] for k in range(order + 1)]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = [np.asarray(cgf.K(t), dtype=float) + np.log(g[0]) - logmu]
        if order == 0:
            return out
        r = g[1] / g[0]
        out.append(np.asarray(cgf.dK(t), dtype=float) + r)
        if order == 1:
            return out
        out.append(np.asarray(cgf.d2K(t), dtype=float) + g[2] / g[0] - r**2)
        if order == 2:
            return out
        out.append(
            np.asarray(cgf.d3K(t), dtype=float) + g[3] / g[0] - 3 * r * g[2] / g[0] + 2 * r**3
        )
    return out


def _tilted_size_biased(cgf, tilted, i):
    r"""
    Cumulant generating function of :math:`X` under the measure tilted by
    :math:`Y_i/\mathbb{E}[Y_i]`, from the tilted means ``tilted`` of the
    :math:`Y_j`, a list of callables :math:`g^{(k)}`, see
    :meth:`spapprox.UnivariateSaddlePointApprox.es_contributions`. Then
    :math:`\mathbb{E}[Y_i1_{X\geq x}]=\mathbb{E}[Y_i]\tilde P_i(X\geq x)`. The third derivative
    is numerical unless ``tilted`` has :math:`g'''`.
    """
    mu = float(np.asarray(tilted[0](np.zeros(1)), dtype=float)[0, i])
    if not mu > 0:
        raise ValueError(f"The tilt needs a positive mean, got {mu} for column {i}")
    logmu = np.log(mu)
    terms = _tilted_size_biased_terms
    return UnivariateCumulantGeneratingFunction(
        lambda t: terms(cgf, tilted, i, logmu, t, 0)[0],
        dK=lambda t: terms(cgf, tilted, i, logmu, t, 1)[1],
        d2K=lambda t: terms(cgf, tilted, i, logmu, t, 2)[2],
        d3K=(lambda t: terms(cgf, tilted, i, logmu, t, 3)[3]) if len(tilted) > 3 else None,
        domain=_domain_in_t_units(cgf),
    )


def _ruin_kappa(claims, lam, c, sigma, v, order):
    r"""
    :math:`\kappa(v)=\lambda(M_Y(v)-1)-cv+\sigma^2v^2/2`, the exponent of the claim surplus
    process, and its derivatives up to ``order`` (at most 3), as a list.
    """
    v = np.asarray(v, dtype=float)
    KY = np.asarray(claims.K(v), dtype=float)
    out = [lam * np.expm1(KY) - c * v + sigma**2 * v**2 / 2]
    if order:
        M = np.exp(KY)
        m = _tilted_raw_moments(claims, v, order)
        out.append(lam * M * m[0] - c + sigma**2 * v)
        if order >= 2:
            out.append(lam * M * m[1] + sigma**2)
        if order >= 3:
            out.append(lam * M * m[2])
    return out


def _ruin_h(eq, lam, mu, c, sigma, v, order):
    r"""
    :math:`h(v)=\kappa(v)/v=\lambda\mu M_e(v)-c+\sigma^2v/2`, with :math:`M_e` the mgf of the
    equilibrium distribution ``eq``, and its derivatives up to ``order`` (at most 3).
    """
    v = np.asarray(v, dtype=float)
    Me = lam * mu * np.exp(np.asarray(eq.K(v), dtype=float))
    out = [Me - c + sigma**2 * v / 2]
    if order:
        m = _tilted_raw_moments(eq, v, order)
        out.append(Me * m[0] + sigma**2 / 2)
        out.extend(Me * mk for mk in m[1:])
    return out


def _divided_difference(f, b, r, width):
    r"""
    The divided difference :math:`D=(f(b)-f(r))/(b-r)` and its partial derivatives
    ``D, D_b, D_r, D_bb, D_br, D_rr``, with ``f(v, order)`` returning :math:`f,\ldots,f'''`.
    Directly for :math:`|b-r|\ge` ``width``; closer, where that cancels, from
    :math:`D=\int_0^1f'(r+s(b-r))\,ds` by Gauss-Legendre quadrature.
    """
    d = b - r
    near = np.abs(d) < width
    out = [np.full(b.shape, np.nan) for _ in range(6)]
    if np.any(~near):
        bf, rf = b[~near], r[~near]
        dd = bf - rf
        fb, fr = f(bf, 2), f(rf, 2)
        D = (fb[0] - fr[0]) / dd
        Db = (fb[1] - D) / dd
        Dr = (D - fr[1]) / dd
        vals = [D, Db, Dr, (fb[2] - 2 * Db) / dd, (Db - Dr) / dd, (2 * Dr - fr[2]) / dd]
        for o, v in zip(out, vals):
            o[~near] = v
    if np.any(near):
        bn, rn = b[near], r[near]
        s, w = _GL_S[:, None], _GL_W[:, None]
        v = rn + s * (bn - rn)
        fv = [x.reshape(v.shape) for x in f(v.reshape(-1), 3)]
        vals = [
            np.sum(w * fv[1], axis=0),
            np.sum(w * s * fv[2], axis=0),
            np.sum(w * (1 - s) * fv[2], axis=0),
            np.sum(w * s**2 * fv[3], axis=0),
            np.sum(w * s * (1 - s) * fv[3], axis=0),
            np.sum(w * (1 - s) ** 2 * fv[3], axis=0),
        ]
        for o, val in zip(out, vals):
            o[near] = val
    return out


class _RuinTimeCGF:
    r"""
    Pieces of the joint cgf of the time of ruin :math:`T` and the initial capital :math:`X`
    under :math:`\nu(dt,dx)=P_x(T\in dt)\,dx`, normalized, see :func:`_ruin_time_cgf`.
    """

    def __init__(self, claims, lam, c, sigma):
        self.claims, self.lam, self.c, self.sigma = claims, float(lam), float(c), float(sigma)
        self.mu = float(claims.dK0)
        self.eq = _equilibrium(claims)
        ey2 = float(claims.d2K0) + self.mu**2
        self.kappa1_0 = self.lam * self.mu - self.c  # kappa'(0) < 0
        self.logC0 = np.log((self.lam * ey2 + self.sigma**2) / (2 * -self.kappa1_0))
        self.width = 0.1 / np.sqrt(ey2)
        dom = _domain_in_t_units(claims)
        ub = [float(x) for x in (dom.l, dom.le) if x is not None and np.isfinite(x)]
        self.v_max = min(ub) if ub else np.inf
        # r* = argmin kappa, on (0, v_max): kappa' increases from kappa'(0) < 0
        if np.isfinite(self.v_max):
            hi = self.v_max * (1 - 1e-12)
            k1 = float(self.kappa(hi, 1)[1])
            if np.isfinite(k1) and k1 <= 0:
                raise ValueError("The claims cgf is not steep: kappa' stays negative")
        else:
            hi = 1.0
            while not float(self.kappa(hi, 1)[1]) > 0:
                hi *= 2
        lo = 0.0
        for _ in range(200):
            mid = (lo + hi) / 2
            if mid in (lo, hi):
                break
            k1 = self.kappa(mid, 1)[1]
            if np.isfinite(k1) and k1 < 0:
                lo = mid
            else:
                hi = mid
        self.r_star = lo
        self.a_max = -float(self.kappa(lo, 0)[0])

    def kappa(self, v, order):
        return _ruin_kappa(self.claims, self.lam, self.c, self.sigma, v, order)

    def h(self, v, order):
        return _ruin_h(self.eq, self.lam, self.mu, self.c, self.sigma, v, order)

    def r_of(self, a):
        r"""The smaller root of :math:`\kappa(r)=-a`, by Newton from the left; NaN for
        :math:`a\ge a_{max}`."""
        a = np.asarray(a, dtype=float)
        ok = a < self.a_max
        r = np.where(ok, -(np.abs(a) + 1) / -self.kappa1_0, np.nan)
        for _ in range(300):
            k0, k1 = self.kappa(np.where(ok, r, 0.0), 1)
            step = np.where(ok, (k0 + a) / k1, 0.0)
            r = r - step
            if np.all(np.abs(step) <= 1e-15 * (1 + np.abs(r))):
                break
        return np.where(ok, np.minimum(r, self.r_star), np.nan)

    def terms(self, z, order):
        r"""``[K]``, ``[K, grad]`` or ``[K, grad, hess]`` at the points ``z[..., (a, b)]``."""
        z = np.asarray(z, dtype=float)
        shape = z.shape[:-1]
        a, b = z[..., 0].reshape(-1), z[..., 1].reshape(-1)
        r = self.r_of(a)
        ok = np.isfinite(r) & (b < self.v_max)
        K = np.full(a.shape, np.nan)
        grad = np.full(a.shape + (2,), np.nan)
        hess = np.full(a.shape + (2, 2), np.nan)
        if np.any(ok):
            bo, ro = b[ok], r[ok]
            H = _divided_difference(self.h, bo, ro, self.width)
            G = _divided_difference(self.kappa, bo, ro, self.width)
            with np.errstate(invalid="ignore", divide="ignore"):
                valid = (H[0] > 0) & (G[0] < 0)
                Kv = np.where(valid, np.log(H[0]) - np.log(-G[0]) - self.logC0, np.nan)
                K[ok] = Kv
                if order:
                    k1, k2 = self.kappa(ro, 2)[1:]
                    r1 = -1 / k1
                    r2 = k2 * r1**3
                    hb, hr = H[1] / H[0], H[2] / H[0]
                    gb, gr = G[1] / G[0], G[2] / G[0]
                    Fb, Fr = hb - gb, hr - gr
                    g = np.stack([Fr * r1, Fb], axis=-1)
                    grad[ok] = np.where(valid[:, None], g, np.nan)
                    if order >= 2:
                        Fbb = H[3] / H[0] - hb**2 - G[3] / G[0] + gb**2
                        Fbr = H[4] / H[0] - hb * hr - G[4] / G[0] + gb * gr
                        Frr = H[5] / H[0] - hr**2 - G[5] / G[0] + gr**2
                        Kaa = Frr * r1**2 + Fr * r2
                        Kab = Fbr * r1
                        hm = np.stack([np.stack([Kaa, Kab], -1), np.stack([Kab, Fbb], -1)], -2)
                        hess[ok] = np.where(valid[:, None, None], hm, np.nan)
        out = [K.reshape(shape)]
        if order:
            out.append(grad.reshape(shape + (2,)))
        if order >= 2:
            out.append(hess.reshape(shape + (2, 2)))
        return out

    def _steps(self, z):
        # finite-difference steps, well inside the distance to the bound a < a_max
        return 1e-5 * np.array([min(1.0, max(self.a_max - z[0], 1e-12)), 1.0])

    def d3K(self, z):
        r"""Third derivative tensor by central differences of the analytic Hessian."""
        z = np.asarray(z, dtype=float)
        if z.ndim > 1:
            out = np.array([self.d3K(zz) for zz in z.reshape(-1, 2)])
            return out.reshape(z.shape[:-1] + (2, 2, 2))
        e, E = self._steps(z), np.eye(2)
        return np.array(
            [
                (self.terms(z + e[i] * E[i], 2)[2] - self.terms(z - e[i] * E[i], 2)[2]) / (2 * e[i])
                for i in range(2)
            ]
        )

    def d4K(self, z):
        r"""Fourth derivative tensor by central differences of :meth:`d3K`."""
        z = np.asarray(z, dtype=float)
        if z.ndim > 1:
            out = np.array([self.d4K(zz) for zz in z.reshape(-1, 2)])
            return out.reshape(z.shape[:-1] + (2, 2, 2, 2))
        e, E = 30 * self._steps(z), np.eye(2)
        return np.array(
            [(self.d3K(z + e[i] * E[i]) - self.d3K(z - e[i] * E[i])) / (2 * e[i]) for i in range(2)]
        )

    def dK_inv(self, y, max_iter=200):
        r"""
        The saddle point :math:`z=(a,b)` with :math:`\nabla K(z)=y`: the minimizer of the convex
        :math:`K(z)-z\cdot y`, by damped Newton from 0, which keeps :math:`z` inside the curved
        domain.
        """
        y = np.asarray(y, dtype=float)
        if y.ndim == 2:
            return np.array([self.dK_inv(yy, max_iter) for yy in y])
        z = np.zeros(2)
        phi = 0.0
        for _ in range(max_iter):
            _, g, H = self.terms(z, 2)
            g = g - y
            small = np.abs(g) <= 1e-7 * (1 + np.abs(y))
            if np.all(np.abs(g) <= 1e-8 * (1 + np.abs(y))):
                return z
            try:
                step = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                return np.full(2, np.nan)
            if not np.all(np.isfinite(step)) or g @ step >= 0:
                step = -g  # not a descent direction: steepest descent
            t = 1.0
            for _ in range(80):
                zn = z + t * step
                pn = float(self.terms(zn, 0)[0]) - zn @ y
                if np.isfinite(pn) and pn <= phi + 1e-4 * t * (g @ step):
                    break
                t /= 2
            else:
                # no decrease left: rounding in K, fine if the gradient is already small
                return z if np.all(small) else np.full(2, np.nan)
            z, phi = zn, pn
        return z if np.all(small) else np.full(2, np.nan)


def _ruin_maximum_cgf(claims, lam, c, sigma):
    r"""
    Cumulant generating function of the maximum :math:`M` of the claim surplus process with
    diffusion ``sigma``, :math:`E[e^{bM}]=h(0)/h(b)`, :math:`h(v)=\kappa(v)/v`, see
    :class:`~spapprox.RuinProbability`. Its domain is :math:`b<R`, the positive root of
    :math:`h`, found by bisection (:math:`h` increases).
    """
    eq = _equilibrium(claims)
    lam, c, sigma, mu = float(lam), float(c), float(sigma), float(claims.dK0)

    def h(v, order):
        return _ruin_h(eq, lam, mu, c, sigma, v, order)

    h0 = float(h(0.0, 0)[0])
    dom = _domain_in_t_units(claims)
    ub = [float(x) for x in (dom.l, dom.le) if x is not None and np.isfinite(x)]
    v_max = min(ub) if ub else np.inf

    def neg(v):
        with np.errstate(all="ignore"):
            hv = float(h(v, 0)[0])
        return np.isfinite(hv) and hv < 0

    hi = v_max * (1 - 1e-12) if np.isfinite(v_max) else 1.0
    while not np.isfinite(v_max) and neg(hi):
        hi *= 2
    if neg(hi):
        raise ValueError("No adjustment coefficient: the claims cgf is not steep")
    lo = 0.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if mid in (lo, hi):
            break
        lo, hi = (mid, hi) if neg(mid) else (lo, mid)

    def terms(b, order):
        H = h(b, order)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = [np.log(-h0) - np.log(-H[0])]
            if order:
                q1 = H[1] / H[0]
                out.append(-q1)
            if order >= 2:
                q2 = H[2] / H[0]
                out.append(-q2 + q1**2)
            if order >= 3:
                out.append(-H[3] / H[0] + 3 * q2 * q1 - 2 * q1**3)
        return out

    return UnivariateCumulantGeneratingFunction(
        lambda b: terms(b, 0)[0],
        dK=lambda b: terms(b, 1)[1],
        d2K=lambda b: terms(b, 2)[2],
        d3K=lambda b: terms(b, 3)[3],
        domain=Domain(l=hi),
    )


def _ruin_time_cgf(claims, lam, c, sigma=0.0):
    r"""
    Joint cumulant generating function of :math:`(T,X)`, the time of ruin and the initial
    capital, under the measure :math:`\nu(dt,dx)=P_x(T\in dt)\,dx/\int_0^\infty\psi(x)\,dx`,
    for the Cramér-Lundberg model with intensity ``lam``, premium rate ``c`` and diffusion
    ``sigma``. See ``docs/ruin_finite_horizon_plan.md``: with :math:`h(v)=\kappa(v)/v` and
    :math:`r(a)` the smaller root of :math:`\kappa(r)=-a`,
    :math:`K(a,b)=\log h[b,r]-\log(-\kappa[b,r])-\log\int\psi`. Returns the cgf and the
    helper object.
    """
    rt = _RuinTimeCGF(claims, lam, c, sigma)
    cgf = MultivariateCumulantGeneratingFunction(
        lambda z: rt.terms(z, 0)[0],
        dim=2,
        dK=lambda z: rt.terms(z, 1)[1],
        d2K=lambda z: rt.terms(z, 2)[2],
        d3K=rt.d3K,
        d4K=rt.d4K,
        dK_inv=rt.dK_inv,
        domain=Domain(l=np.array([rt.a_max, rt.v_max]), dim=2),
    )
    return cgf, rt


class MultivariateCumulantGeneratingFunction(CumulantGeneratingFunction):
    r"""
    Class for cumulant generating function of a multivariate distribution

    For a random vector :math:`X` with probability density function :math:`f_X(x)`,
    the cumulant generating function is defined as the logarithm of the moment generating function:

    .. math::
        K_X(t) = \log \mathbb{E} \left[ e^{<t,X>} \right],
    where :math:`<t,X>` is the inner product of :math:`t` and :math:`X`.

    The m-th partial derivatives, denoted by:

    .. math::
        \frac{\partial^m}{\partial^i t_i} K_X(t),
    and where in the denominator we multiply over :math:`i` combinations that sum up to m,
    are supposed to take the form of numpy arrays with m indices.
    By doing so, the first derivative becomes the gradient, the second the Hessian, and the third
    a tensor of rank 3 (the "Tressian"), etc.

    References
    ----------
    [1] https://en.wikipedia.org/wiki/Cumulant#Cumulant_generating_function
    [2] Bertsekas, Tsitsiklis (2000) - Introduction to probability
    [3] McCullagh (1987) - Tensor Methods in Statistics
    [4] Queens university lecture notes: https://mast.queensu.ca/~stat353/slides/5-multivariate_normal17_4.pdf
    [5] Kolassa (2006) - Series approximation methods in statistics, Chapter 6

    Parameters
    ----------
    K : callable
        Cumulant generating function
    dim : int, optional
        Dimension of the random vector
    loc : float, array_like, optional
        Location parameter of the distribution. If provided, the provided :math:`K` corresponds to the cumulant
        generating function of the standardized random variable :math:`Z`, and :math:`x=\text{scale}\times Z + \text{loc}`.
    scale : float, array_like, optional
        Scale parameter of the distribution. If provided, the provided :math:`K` corresponds to the cumulant
        generating function of the standardized random variable :math:`Z`, and :math:`x=\text{scale}\times Z + \text{loc}`.
    dK : callable, optional
        First derivative of the cumulant generating function, unscaled and untranslated, i.e., corresponding to :math:`K` as provided above.
    d2K : callable, optional
        Second derivative of the cumulant generating function, unscaled and untranslated, i.e., corresponding to :math:`K` as provided above.
    d3K : callable, optional
        Third derivative of the cumulant generating function, unscaled and untranslated, i.e., corresponding to :math:`K` as provided above.
    dK0 : float, array_like, optional
        If provided, the derivative of the cumulant generating function at 0, i.e., :math:`K'(0)`, also unscaled and untranslated.
    d2K0 : float, array_like, optional
        If provided, the second derivative of the cumulant generating function at 0, i.e., :math:`K''(0)`, also unscaled and untranslated.
    d3K0 : float, array_like, optional
        If provided, the third derivative of the cumulant generating function at 0, i.e., :math:`K'''(0)`, also unscaled and untranslated.
    domain : Domain or None, optional
        Should correspond to the functions :math:`K` as provided above.
        Note that these can be of higher dimension when scale is a projection matrix.
        If not provided, the domain is assumed to be :math:`(-\infty, \infty)` for variables.
    dK_inv : callable, optional
        Inverse of `dK`, unscaled and untranslated. If not provided, the saddle point
        equation is solved numerically, see :meth:`dK_inv`.
    d4K : callable, optional
        Tensor of fourth order partial derivatives of the cumulant generating function,
        unscaled and untranslated. If not provided, it is computed numerically, see
        :meth:`d4K`.
    d4K0 : array_like, optional
        If provided, the fourth derivative tensor at 0, unscaled and untranslated.
    **kwargs
        Passed on to :class:`CumulantGeneratingFunction`, i.e., ``numdiff_backend``.

    Notes
    -----
    With a matrix ``scale`` :math:`A` of shape ``(dim, domain.dim)`` and vector ``loc``
    :math:`b`, the object describes :math:`X=AZ+b`, with cumulant generating function
    :math:`K_X(t)=K_Z(A^Tt)+<b,t>`. A vector ``scale`` stands for the diagonal matrix
    :math:`\operatorname{diag}(\text{scale})`. When ``dim < domain.dim`` the scale is a
    projection and is not invertible, in which case :meth:`dK_inv` cannot be used.

    Missing derivatives are computed numerically. Note that the third derivative
    :meth:`d3K` requires ``findiff`` if ``d3K`` is not supplied.

    Examples
    --------
    Stack independent univariate variables into a random vector, and take a linear
    combination:

    >>> import numpy as np
    >>> import spapprox as spa
    >>> mcgf = spa.MultivariateCumulantGeneratingFunction.from_univariate(
    ...     spa.norm(), spa.gamma(a=2)
    ... )
    >>> mcgf.dim, mcgf.dK0.tolist()
    (2, [0.0, 2.0])
    >>> mcgf.ldot(np.array([1.0, 1.0])).dK0.tolist()  # vector -> univariate cgf of X1 + X2
    2.0

    See ``examples/example_Kolassa2003.py`` and ``examples/example_permutation_one_sample.py``.
    """

    def __init__(
        self,
        K,
        dim=2,
        loc=0,
        scale=1,
        dK=None,
        dK_inv=None,
        d2K=None,
        d3K=None,
        dK0=None,
        d2K0=None,
        d3K0=None,
        domain=None,
        d4K=None,
        d4K0=None,
        **kwargs,
    ):
        self._d4K = d4K
        self._d4K0_raw_cache = d4K0
        assert pd.api.types.is_integer(dim) and dim > 0, (
            "dimimension must be an integer greater than 0"
        )
        self.dim = dim
        if domain is None:
            if pd.api.types.is_array_like(loc):
                domain = Domain(dim=len(loc))
            elif pd.api.types.is_array_like(scale):
                domain = Domain(dim=len(scale))
            else:
                domain = Domain(dim=dim)
        super().__init__(
            K,
            loc=loc,
            scale=scale,
            dK=dK,
            dK_inv=dK_inv,
            d2K=d2K,
            d3K=d3K,
            domain=domain,
            dK0=dK0,
            d2K0=d2K0,
            d3K0=d3K0,
            **kwargs,
        )

    @property
    def loc_vect(self):
        """
        Location as a vector of length :attr:`dim`, also when :attr:`loc` is a scalar.
        """
        if not hasattr(self, "_loc_vect_cache"):
            if isinstance(self.loc, np.ndarray) and self.loc.ndim == 1:
                self._loc_vect_cache = self.loc
            elif pd.api.types.is_number(self.loc):
                self._loc_vect_cache = np.full(self.dim, self.loc)
            elif isinstance(self.loc, np.ndarray) and self.loc.ndim == 0:
                self._loc_vect_cache = np.full(self.dim, self.loc.tolist())
            else:
                raise ValueError("Invalid type")
        return self._loc_vect_cache

    @property
    def scale_mat(self):
        """
        Scale as a matrix of shape ``(dim, domain.dim)``: a scalar becomes a multiple of the
        identity and a vector a diagonal matrix.
        """
        if not hasattr(self, "_scale_mat_cache"):
            if isinstance(self.scale, np.ndarray) and self.scale.ndim == 2:
                self._scale_mat_cache = self.scale
            elif isinstance(self.scale, np.ndarray) and self.scale.ndim == 1:
                self._scale_mat_cache = np.diag(self.scale)
            elif isinstance(self.scale, np.ndarray) and self.scale.ndim == 0:
                self._scale_mat_cache = np.eye(self.dim) * self.scale.tolist()
            elif pd.api.types.is_number(self.scale):
                self._scale_mat_cache = np.eye(self.dim) * self.scale
            else:
                raise ValueError("Invalid type")
        return self._scale_mat_cache

    @CumulantGeneratingFunction.loc.setter
    def loc(self, loc):
        loc = np.asanyarray(loc)
        self._validate_loc(loc)
        for attr in [
            "_loc_vect_cache",
            "_dK0_cache",
        ]:
            if hasattr(self, attr):
                delattr(self, attr)
        CumulantGeneratingFunction.loc.fset(self, np.asanyarray(loc))

    def _validate_loc(self, loc):
        valid = pd.api.types.is_number(loc)
        valid |= isinstance(loc, np.ndarray) and loc.ndim == 0
        valid |= isinstance(loc, np.ndarray) and loc.ndim == 1 and len(loc) == self.dim
        if not valid:
            raise AssertionError(f"loc should be a scalar or a vector of length {self.dim}")

    @CumulantGeneratingFunction.scale.setter
    def scale(self, scale):
        scale = np.asanyarray(scale)
        self._validate_scale(scale)
        for attr in [
            "_scale_mat_cache",
            "_scale_inv_cache",
            "_scale_mat_inv_cache",
            "_scale_is_invertible_cache",
            "_dK0_cache",
            "_d2K0_cache",
            "_d3K0_cache",
        ]:
            if hasattr(self, attr):
                delattr(self, attr)
        CumulantGeneratingFunction.scale.fset(self, np.asanyarray(scale))

    def _validate_scale(self, scale):
        valid = pd.api.types.is_number(scale)
        valid |= isinstance(scale, np.ndarray) and scale.ndim == 0
        valid |= (
            isinstance(scale, np.ndarray)
            and scale.ndim == 1
            and len(scale) == self.dim == self.domain.dim
        )
        valid |= (
            isinstance(scale, np.ndarray)
            and scale.ndim == 2
            and scale.shape[0] == self.dim
            and scale.shape[1] == self.domain.dim
        )
        if not valid:
            raise AssertionError(
                f"scale should be a scalar, vector of length {self.dim}, or a matrix"
            )

    @property
    def scale_is_invertible(self):
        """
        Whether the scale is invertible, i.e., nonzero, or a square matrix of full rank. A
        projection (``dim != domain.dim``) is not invertible.
        """
        if not hasattr(self, "_scale_is_invertible_cache"):
            self._scale_is_invertible_cache = self._scale_is_invertible(self.scale)
        return self._scale_is_invertible_cache

    def _scale_is_invertible(self, scale):
        if pd.api.types.is_number(scale) or (isinstance(scale, np.ndarray) and scale.ndim == 0):
            return not np.isclose(scale, 0)
        elif self.dim != self.domain.dim:
            return False
        elif isinstance(scale, np.ndarray) and scale.ndim == 1:
            return not np.isclose(scale, 0).any()
        elif isinstance(scale, np.ndarray) and scale.ndim == 2:
            assert scale.shape[0] == scale.shape[1], (
                "Scale matrix is expected to be square if dim equals dim of domain"
            )
            return np.linalg.matrix_rank(scale) == self.dim
        else:
            raise RuntimeError("Unexpected type or scale of shape")

    @property
    def scale_inv(self):
        """
        (Pseudo-)inverse of :attr:`scale` in the same form: the reciprocal of a scalar or
        vector, or the Moore-Penrose pseudo-inverse of a matrix.
        """
        if not hasattr(self, "_scale_inv_cache"):
            self._scale_inv_cache = self._get_scale_inv()
        return self._scale_inv_cache

    def _validate_scale_inv(self, scale_inv):
        valid = pd.api.types.is_number(scale_inv)
        valid |= isinstance(scale_inv, np.ndarray) and scale_inv.ndim == 0
        valid |= (
            isinstance(scale_inv, np.ndarray)
            and scale_inv.ndim == 1
            and len(scale_inv) == self.dim == self.domain.dim
        )
        valid |= (
            isinstance(scale_inv, np.ndarray)
            and scale_inv.ndim == 2
            and scale_inv.shape[1] == self.dim
            and scale_inv.shape[0] == self.domain.dim
        )
        if not valid:
            raise AssertionError(
                f"scale_inv should be a scalar, vector of length {self.dim}, or a matrix"
            )

    def _get_scale_inv(self, scale=None):
        if scale is None:
            scale = self.scale
        else:
            self._validate_scale(scale)
        if isinstance(scale, np.ndarray) and scale.ndim == 2:
            scale_inv = np.linalg.pinv(scale)
        elif isinstance(scale, np.ndarray) and scale.ndim <= 1:
            scale_inv = 1 / scale
        elif pd.api.types.is_number(scale):
            scale_inv = 1 / scale
        else:
            raise ValueError("Invalid type for scale")
        self._validate_scale_inv(scale_inv)
        return scale_inv

    @property
    def scale_mat_inv(self):
        """
        (Pseudo-)inverse of :attr:`scale` as a matrix, see :attr:`scale_inv`.
        """
        if not hasattr(self, "_scale_mat_inv_cache"):
            self._scale_mat_inv_cache = self._get_scale_mat_inv()
        return self._scale_mat_inv_cache

    def _get_scale_mat_inv(self, scale_inv=None, scale=None, scale_mat=None):
        if scale_inv is None:
            if scale is None and scale_mat is None:
                scale_inv = self.scale_inv
            elif scale is not None:
                scale_inv = self._get_scale_inv(scale)
            elif scale_mat is not None:
                scale_inv = np.linalg.pinv(scale_mat)
            else:
                raise ValueError("Invalid input")
        self._validate_scale_inv(scale_inv)
        if isinstance(scale_inv, np.ndarray) and scale_inv.ndim == 2:
            scale_mat_inv = scale_inv
        elif isinstance(scale_inv, np.ndarray) and scale_inv.ndim == 1:
            scale_mat_inv = np.diag(scale_inv)
        elif isinstance(scale_inv, np.ndarray) and scale_inv.ndim == 0:
            scale_mat_inv = np.eye(self.dim) * scale_inv.tolist()
        elif pd.api.types.is_number(scale_inv):
            scale_mat_inv = np.eye(self.dim) * scale_inv
        else:
            raise ValueError("Invalid type for scale_inv")
        return scale_mat_inv

    @type_wrapper(xloc=1)
    def _scale_t(self, t, scale=None):
        """
         Apply the scaling to the :math:`t_Y` variable of the cumulant generating function of
         the transformed random vector :math:`Y`.

         Given a random vector :math:`X` with cumulant generating function :math:`K_X(t_X)`,
         the cumulant generating function of the transformed random vector :math:`Y=AX+b` is given by:

         .. math::
             K_Y(t_Y) = K_X(t_X)+<b,t_Y>,
        were :math:`t_X = A^Tt_Y` is the transformed variable, and :math:`b` is the translation.
        """
        if scale is None:
            scale = self.scale
            validate_dim = True
        else:
            scale = np.asanyarray(scale)
            # Note manually specified scales do not necessarily have to map to the domain
            validate_dim = False
        ts = scale * t if scale.ndim <= 1 else np.dot(t, scale)
        if validate_dim and ts.shape[-1] != self.domain.dim:
            raise AssertionError("Dimensions do not match")
        return ts

    @type_wrapper(xloc=1)
    def _inv_scale_t(self, ts, inv_scale=None):
        """
        Apply the inverse scaling to the :math:`t_Y` variable of the cumulant generating function of
        the transformed random vector :math:`Y`.

        Given a random vector :math:`X` with cumulant generating function :math:`K_X(t_X)`,
        the cumulant generating function of the transformed random vector :math:`Y=AX+b` is given by:

        .. math::
            K_Y(t_Y) = K_X(t_X)+<b,t_Y>,
        were :math:`t_X = A^Tt_Y` is the transformed variable, and :math:`b` is the translation.
        """
        if inv_scale is None:
            inv_scale = self.scale_inv
            validate_dim = True
        else:
            inv_scale = np.asanyarray(inv_scale)
            self._validate_scale_inv(inv_scale)
            validate_dim = False
        t = ts * inv_scale if inv_scale.ndim <= 1 else np.dot(ts, inv_scale)
        if validate_dim and t.shape[-1] != self.dim:
            raise AssertionError("Dimensions do not match")
        return t

    @property
    def cov(self):
        r"""
        Covariance matrix :math:`K''(0)`, i.e., :attr:`d2K0`.
        """
        return self.d2K0

    @property
    def cor(self):
        """
        Correlation matrix, derived from :attr:`cov`.
        """
        return cov2corr(self.cov)

    @property
    def variance(self):
        """
        Vector of the variances of the components, the diagonal of :attr:`cov`.
        """
        return np.diag(self.cov)

    @property
    def dK0(self):
        if not hasattr(self, "_dK0_cache"):
            if np.asanyarray(self.scale).ndim <= 1:
                self._dK0_cache = self.scale * self._dK0_raw + self.loc
            else:
                self._dK0_cache = self.scale.dot(self._dK0_raw) + self.loc
        return self._dK0_cache

    @property
    def d2K0(self):
        if not hasattr(self, "_d2K0_cache"):
            if np.asanyarray(self.scale).ndim == 0:
                self._d2K0_cache = self.scale**2 * self._d2K0_raw
            elif np.asanyarray(self.scale).ndim == 1:
                self._d2K0_cache = self._d2K0_raw * np.outer(self.scale, self.scale)
            else:
                self._d2K0_cache = np.dot(np.dot(self.scale, self._d2K0_raw), self.scale.T)
        return self._d2K0_cache

    @property
    def d3K0(self):
        if not hasattr(self, "_d3K0_cache"):
            if np.asanyarray(self.scale).ndim == 0:
                self._d3K0_cache = self.scale**3 * self._d3K0_raw
            elif np.asanyarray(self.scale).ndim == 1:
                self._d3K0_cache = self._d3K0_raw * np.einsum(
                    "i,j,k->ijk", self.scale, self.scale, self.scale
                )
            else:
                self._d3K0_cache = transform_rank3_tensor(self._d3K0_raw, self.scale_mat)
        return self._d3K0_cache

    @property
    def _dK0_raw(self):
        """
        Note this property stores the unscaled and untranslated derivative at zero.
        """
        if self._dK0_raw_cache is None:
            self._dK0_raw_cache = self.dK(np.zeros(self.domain.dim), loc=0, scale=1)
        return self._dK0_raw_cache

    @property
    def _d2K0_raw(self):
        """
        Note this property stores the unscaled and untranslated second order derivative at zero.
        """
        if self._d2K0_raw_cache is None:
            self._d2K0_raw_cache = self.d2K(np.zeros(self.domain.dim), loc=0, scale=1)
        return self._d2K0_raw_cache

    @property
    def _d3K0_raw(self):
        """
        Note this property stores the unscaled and untranslated third order derivative at zero.
        """
        if self._d3K0_raw_cache is None:
            self._d3K0_raw_cache = self.d3K(np.zeros(self.domain.dim), loc=0, scale=1)
        return self._d3K0_raw_cache

    @property
    def d4K0(self):
        r"""
        Tensor of fourth order cumulants :math:`K''''(0)` of the scaled and translated
        variable, of shape ``(dim,) * 4``. Computed once and cached.
        """
        if not hasattr(self, "_d4K0_cache"):
            if np.asanyarray(self.scale).ndim == 0:
                self._d4K0_cache = self.scale**4 * self._d4K0_raw
            else:
                self._d4K0_cache = transform_rank4_tensor(self._d4K0_raw, self.scale_mat)
        return self._d4K0_cache

    @property
    def _d4K0_raw(self):
        """
        Note this property stores the unscaled and untranslated fourth order derivative at zero.
        """
        if self._d4K0_raw_cache is None:
            self._d4K0_raw_cache = self.d4K(np.zeros(self.domain.dim), loc=0, scale=1)
        return self._d4K0_raw_cache

    def __getitem__(self, item):
        """
        Marginal cumulant generating function of a subset of the components.

        The marginal cgf is obtained by setting the other components of :math:`t` to zero,
        :math:`K_{X_J}(t_J)=K_X(t_J, 0)`.

        Parameters
        ----------
        item : int, list of int, tuple of int or slice
            Index of the component(s). An integer gives a
            :class:`UnivariateCumulantGeneratingFunction`, the others a
            :class:`MultivariateCumulantGeneratingFunction`.

        Returns
        -------
        UnivariateCumulantGeneratingFunction or MultivariateCumulantGeneratingFunction
            The marginal cgf.

        References
        ----------
        [1] Kolassa (2006) - Series approximation methods in statistics, Chapter 6.8
        """
        if isinstance(item, int):
            assert item < self.dim, "Index out of bounds"
            mcgf = self[[item]]
            return UnivariateCumulantGeneratingFunction(
                lambda t, mcgf=mcgf: mcgf.K(np.expand_dims(t, -1)),
                dK=lambda t, mcgf=mcgf: mcgf.dK(np.expand_dims(t, -1)).squeeze(),
                d2K=lambda t, mcgf=mcgf: mcgf.d2K(np.expand_dims(t, -1)).squeeze(),
                d3K=lambda t, mcgf=mcgf: mcgf.d3K(np.expand_dims(t, -1)).squeeze(),
                d4K=lambda t, mcgf=mcgf: mcgf.d4K(np.expand_dims(t, -1)).squeeze(),
                dK0=(
                    mcgf.dK0.squeeze()
                    if mcgf._dK0_raw_cache is not None or hasattr(mcgf, "_dK0_cache")
                    else None
                ),
                d2K0=(
                    mcgf.d2K0.squeeze()
                    if mcgf._d2K0_raw_cache is not None or hasattr(mcgf, "_d2K0_cache")
                    else None
                ),
                d3K0=(
                    mcgf.d3K0.squeeze()
                    if mcgf._d3K0_raw_cache is not None or hasattr(mcgf, "_d3K0_cache")
                    else None
                ),
                d4K0=(
                    mcgf.d4K0.squeeze()
                    if mcgf._d4K0_raw_cache is not None or hasattr(mcgf, "_d4K0_cache")
                    else None
                ),
                domain=mcgf.domain,
                loc=0,
                scale=1,
                numdiff_backend=self._numdiff_backend,
            )
        elif isinstance(item, slice):
            return self[list(range(self.dim))[item]]
        elif isinstance(item, tuple):
            return self[list(item)]
        elif isinstance(item, list):
            assert all(pd.api.types.is_integer(i) for i in item), "Invalid index"
            assert all(i < self.dim for i in item), "Index out of bounds"
            assert len(set(item)) == len(item), "Index must be unique"
            # return self.ldot(np.eye(self.dim)[item]) #alternative implementation
            idmat = np.eye(self.dim)
            if isinstance(self.scale, np.ndarray) and self.scale.ndim == 2:
                scale = self.scale.T.dot(idmat[:, item]).T
            elif isinstance(self.scale, np.ndarray) and self.scale.ndim == 1:
                scale = np.diag(self.scale)[item]
            else:
                scale = self.scale * idmat[:, item].T
            if isinstance(self.loc, np.ndarray) and self.loc.ndim == 1:
                loc = self.loc[item]
            else:
                loc = self.loc
            return MultivariateCumulantGeneratingFunction(
                lambda t, loc=loc, scale=scale: self.K(t, loc=loc, scale=scale),
                dim=len(item),
                dK=(
                    None
                    if self._dK is None
                    else lambda t, loc=loc, scale=scale: (
                        self.dK(t, loc=loc, scale=scale) if self._dK is not None else None
                    )
                ),
                d2K=(
                    None
                    if self._d2K is None
                    else lambda t, loc=loc, scale=scale: self.d2K(t, loc=loc, scale=scale)
                ),
                d3K=(
                    None
                    if self._d3K is None
                    else lambda t, loc=loc, scale=scale: self.d3K(t, loc=loc, scale=scale)
                ),
                # Note, store these derivatives if they are already computed
                dK0=(
                    self.dK0[item]
                    if self._dK0_raw_cache is not None or hasattr(self, "_dK0_cache")
                    else None
                ),
                d2K0=(
                    self.d2K0[np.ix_(item, item)]
                    if self._d2K0_raw_cache is not None or hasattr(self, "_d2K0_cache")
                    else None
                ),
                d3K0=(
                    self.d3K0[np.ix_(item, item, item)]
                    if self._d3K0_raw_cache is not None or hasattr(self, "_d3K0_cache")
                    else None
                ),
                d4K=lambda t, loc=loc, scale=scale: self.d4K(t, loc=loc, scale=scale),
                d4K0=(
                    self.d4K0[np.ix_(item, item, item, item)]
                    if self._d4K0_raw_cache is not None or hasattr(self, "_d4K0_cache")
                    else None
                ),
                domain=self.domain.ldotinv(scale.T),
                loc=0,
                scale=1,
                numdiff_backend=self._numdiff_backend,
            )
        else:
            raise ValueError("Invalid index")

    def add(self, other, inplace=False):
        r"""
        We use the following properties of the cumulant generating function
        for independent random vectors :math:`X` and :math:`Y`:

        .. math::
            K_{AX+BY+c}(t) = K_X(A^Tt)+ K_Y(B^Tt) +<c,t>

        Note, when add a univariate random variable :math:`Y`, i.e., in terms of its
        cumulant generating function, we add a univariate random varible
        independent of everything else,

        .. math::
            \text{correlation}(X_i,Y)=0, \forall i
        but the variable will have full correlation with itself.
        Consequently:

        ..math::
            \text{covariance(X_i+Y, X_j+Y)} = covariance(X_i,X_j) + variance(Y).

        References
        ----------
        [1] Bertsekas, Tsitsiklis (2000) - Introduction to probability
        [2] Queens university lecture notes: https://mast.queensu.ca/~stat353/slides/5-multivariate_normal17_4.pdf
        [3] Kolassa (2006) - Series approximation methods in statistics, Chapter 6
        """
        other = _unwrap_scalar(other)
        if isinstance(other, (int, float, np.ndarray, list)):
            if isinstance(other, list):
                other = np.asanyarray(other)
            if isinstance(other, np.ndarray):
                if len(other) != self.dim:
                    raise AssertionError("Dimensions do not match")
            if inplace:
                # Note required caches are reset in loc setter
                self.loc = self.loc + other
                return self
            else:
                out = MultivariateCumulantGeneratingFunction(
                    self._K,
                    dim=self.dim,
                    loc=self.loc + other,
                    scale=self.scale,
                    dK=self._dK,
                    dK_inv=self._dK_inv,
                    d2K=self._d2K,
                    d3K=self._d3K,
                    dK0=self._dK0_raw_cache,
                    d2K0=self._d2K0_raw_cache,
                    d3K0=self._d3K0_raw_cache,
                    d4K=self._d4K,
                    d4K0=self._d4K0_raw_cache,
                    domain=self.domain,
                    numdiff_backend=self._numdiff_backend,
                )
                out._terms = self._terms
                return out
        elif isinstance(other, UnivariateCumulantGeneratingFunction):
            assert not inplace, "inplace not supported for UnivariateCumulantGeneratingFunction"
            # Bind loc and scale at construction, so later changes to the operands don't leak in
            ls, ss, lo, so = self.loc, self.scale, other.loc, other.scale
            return MultivariateCumulantGeneratingFunction(
                lambda t: (
                    self.K(t, loc=ls, scale=ss) + other.K(np.sum(t, axis=-1), loc=lo, scale=so)
                ),
                dim=self.dim,
                dK=lambda t: np.apply_along_axis(
                    lambda x: np.add(x, other.dK(np.sum(t, axis=-1), loc=lo, scale=so)),
                    0,
                    self.dK(t, loc=ls, scale=ss),
                ),
                d2K=lambda t: np.apply_along_axis(
                    lambda x: np.add(x, other.d2K(np.sum(t, axis=-1), loc=lo, scale=so)),
                    0,
                    self.d2K(t, loc=ls, scale=ss),
                ),
                d3K=lambda t: np.apply_along_axis(
                    lambda x: np.add(x, other.d3K(np.sum(t, axis=-1), loc=lo, scale=so)),
                    0,
                    self.d3K(t, loc=ls, scale=ss),
                ),
                d4K=lambda t: np.apply_along_axis(
                    lambda x: np.add(x, other.d4K(np.sum(t, axis=-1), loc=lo, scale=so)),
                    0,
                    self.d4K(t, loc=ls, scale=ss),
                ),
                # Extract scaled derivatives and pass them if unscaled derivatives are already computed
                dK0=(
                    self.dK0 + other.dK0
                    if (hasattr(self, "_dK0_cache") or self._dK0_raw_cache is not None)
                    and (hasattr(other, "_dK0_cache") or other._dK0_raw_cache is not None)
                    else None
                ),
                d2K0=(
                    self.d2K0 + other.d2K0
                    if (hasattr(self, "_d2K0_cache") or self._d2K0_raw_cache is not None)
                    and (hasattr(other, "_d2K0_cache") or other._d2K0_raw_cache is not None)
                    else None
                ),
                d3K0=(
                    self.d3K0 + other.d3K0
                    if (hasattr(self, "_d3K0_cache") or self._d3K0_raw_cache is not None)
                    and (hasattr(other, "_d3K0_cache") or other._d3K0_raw_cache is not None)
                    else None
                ),
                d4K0=(
                    self.d4K0 + other.d4K0
                    if (hasattr(self, "_d4K0_cache") or self._d4K0_raw_cache is not None)
                    and (hasattr(other, "_d4K0_cache") or other._d4K0_raw_cache is not None)
                    else None
                ),
                domain=self.domain.ldotinv(self.scale_mat.T).intersect(
                    other.domain.mul(1 / other.scale).ldotinv(np.ones((1, self.dim)))
                ),
                numdiff_backend=self._numdiff_backend,
            )
        elif isinstance(other, MultivariateCumulantGeneratingFunction):
            assert not inplace, "inplace not supported for MultivariateCumulantGeneratingFunction"
            assert self.dim == other.dim, "Dimensions must be equal"
            terms = _sum_terms(self) + _sum_terms(other)
            out = MultivariateCumulantGeneratingFunction(
                _add_terms(terms, "K"),
                dK=_add_terms(terms, "dK"),
                d2K=_add_terms(terms, "d2K"),
                d3K=_add_terms(terms, "d3K"),
                d4K=_add_terms(terms, "d4K"),
                # Extract scaled derivatives and pass them if unscaled derivatives are already computed
                dK0=(
                    self.dK0 + other.dK0
                    if (hasattr(self, "_dK0_cache") or self._dK0_raw_cache is not None)
                    and (hasattr(other, "_dK0_cache") or other._dK0_raw_cache is not None)
                    else None
                ),
                d2K0=(
                    self.d2K0 + other.d2K0
                    if (hasattr(self, "_d2K0_cache") or self._d2K0_raw_cache is not None)
                    and (hasattr(other, "_d2K0_cache") or other._d2K0_raw_cache is not None)
                    else None
                ),
                d3K0=(
                    self.d3K0 + other.d3K0
                    if (hasattr(self, "_d3K0_cache") or self._d3K0_raw_cache is not None)
                    and (hasattr(other, "_d3K0_cache") or other._d3K0_raw_cache is not None)
                    else None
                ),
                d4K0=(
                    self.d4K0 + other.d4K0
                    if (hasattr(self, "_d4K0_cache") or self._d4K0_raw_cache is not None)
                    and (hasattr(other, "_d4K0_cache") or other._d4K0_raw_cache is not None)
                    else None
                ),
                dim=self.dim,
                domain=self.domain.ldotinv(self.scale_mat.T).intersect(
                    other.domain.ldotinv(other.scale_mat.T)
                ),
                numdiff_backend=self._numdiff_backend,
            )
            out._terms = terms
            return out
        else:
            raise ValueError("Can only add a scalar or another CumulantGeneratingFunction")

    def mul(self, other, inplace=False):
        r"""
        We use the following properties of the cumulant generating function
        for independent random variables :math:`X` and :math:`Y`:

         .. math::
            K_{AX}(t) = K_X(A^Tt)

        References
        ----------
        [1] Bertsekas, Tsitsiklis (2000) - Introduction to probability
        [2] Queens university lecture notes: https://mast.queensu.ca/~stat353/slides/5-multivariate_normal17_4.pdf
        [3] Kolassa (2006) - Series approximation methods in statistics, Chapter 6
        """
        other = _unwrap_scalar(other)
        if isinstance(other, (int, float)):
            if inplace:
                # Note caches are reset in setters
                self.loc = self.loc * other
                self.scale = self.scale * other
                return self
            else:
                out = MultivariateCumulantGeneratingFunction(
                    self._K,
                    loc=self.loc * other,
                    scale=self.scale * other,
                    dK=self._dK,
                    dK_inv=self._dK_inv,
                    d2K=self._d2K,
                    d3K=self._d3K,
                    dK0=self._dK0_raw_cache,
                    d2K0=self._d2K0_raw_cache,
                    d3K0=self._d3K0_raw_cache,
                    d4K=self._d4K,
                    d4K0=self._d4K0_raw_cache,
                    domain=self.domain,
                    dim=self.dim,
                    numdiff_backend=self._numdiff_backend,
                )
                out._terms = self._terms
                return out
        elif isinstance(other, list):
            return self.mul(np.asanyarray(other), inplace=inplace)
        elif isinstance(other, np.ndarray) and other.ndim == 1:
            assert len(other) == self.dim, "Vector rescaling should work on all variables"
            # This is simply a rescaling of all the components
            if inplace:
                # Note caches are reset in setters
                self.loc = self.loc * other
                self.scale = (other * np.asanyarray(self.scale).T).T
                return self
            else:
                out = MultivariateCumulantGeneratingFunction(
                    self._K,
                    loc=other * self.loc,
                    scale=(other * np.asanyarray(self.scale).T).T,
                    dK=self._dK,
                    dK_inv=self._dK_inv,
                    d2K=self._d2K,
                    d3K=self._d3K,
                    dK0=self._dK0_raw_cache,
                    d2K0=self._d2K0_raw_cache,
                    d3K0=self._d3K0_raw_cache,
                    d4K=self._d4K,
                    d4K0=self._d4K0_raw_cache,
                    domain=self.domain,
                    dim=self.dim,
                    numdiff_backend=self._numdiff_backend,
                )
                out._terms = self._terms
                return out
        else:
            raise ValueError("Can only multiply with a scalar or vector")

    def ldot(self, A, inplace=False):
        """
        Dot product with a matrix or vector.

        If :math:`A` is a matrix, it transforms the random vector :math:`X` to :math:`AX`.
        In this case the result is another multivariate cumulant generating function

        If :math:`A` is a vector, it transforms :math:`X` to :math:`<A,x>`, where
        :math:`<.,.>` denotes the inner product.
        In this case, the result is a univariate cumulant generating function.

        We use the following property of the cumulant generating function:

        .. math::
            K_{AX}(t) = K_X(A^Tt)

        Parameters
        ----------
        A : array_like
            A matrix of shape ``(m, dim)`` or a vector of length ``dim``.
        inplace : bool, optional
            Whether to change the current object, only possible for a square matrix. The
            result is always returned.

        Returns
        -------
        MultivariateCumulantGeneratingFunction or UnivariateCumulantGeneratingFunction
            The cgf of :math:`AX`, or of :math:`<A,X>` if :math:`A` is a vector.

        Examples
        --------
        See ``examples/example_permutation_one_sample.py`` and
        ``examples/example_Kolassa2003.py``.

        References
        ----------
        [1] Bertsekas, Tsitsiklis (2000) - Introduction to probability
        [2] Queens university lecture notes: https://mast.queensu.ca/~stat353/slides/5-multivariate_normal17_4.pdf
        [3] Kolassa (2006) - Series approximation methods in statistics, Chapter 6
        """
        if isinstance(A, np.ndarray) and A.ndim == 1:
            assert not inplace, "Inplace not possible when projecting to univariate case"
            return self.ldot(np.atleast_2d(A), inplace=inplace)[0]
        elif isinstance(A, list):
            return self.ldot(np.asanyarray(A), inplace=inplace)
        elif isinstance(A, np.ndarray) and A.ndim == 2 and A.shape[1] == self.dim:
            if inplace:
                if A.shape[0] != self.dim:
                    raise AssertionError(
                        "inplace ldot only possible if dimension remains the same"
                    )
                self.loc = A.dot(self.loc_vect)
                self.scale = A.dot(self.scale_mat)
                return self
            else:
                return MultivariateCumulantGeneratingFunction(
                    self._K,
                    dim=A.shape[0],
                    loc=A.dot(self.loc_vect),
                    scale=A.dot(self.scale_mat),
                    dK=self._dK,
                    dK_inv=self._dK_inv,
                    d2K=self._d2K,
                    d3K=self._d3K,
                    dK0=self._dK0_raw_cache,
                    d2K0=self._d2K0_raw_cache,
                    d3K0=self._d3K0_raw_cache,
                    d4K=self._d4K,
                    d4K0=self._d4K0_raw_cache,
                    domain=self.domain,
                    numdiff_backend=self._numdiff_backend,
                )
        else:
            raise ValueError("Invalid shape")

    def tilt(self, s):
        r"""
        Exponential tilt (Esscher transform): reweight the distribution by
        :math:`e^{<s,x>}`. The cumulant generating function becomes

        .. math::
            K_s(t) = K(t+s) - K(s),

        finite where :math:`t+s` is in the domain of :math:`K`. Its derivatives are those of
        :math:`K`, shifted by :math:`s`. See :meth:`UnivariateCumulantGeneratingFunction.tilt`.

        Parameters
        ----------
        s : array_like
            The tilt, a vector of length :attr:`dim` where :math:`K` is finite. A scalar is
            broadcast to such a vector.

        Returns
        -------
        MultivariateCumulantGeneratingFunction
            The cgf of the tilted vector.

        Raises
        ------
        ValueError
            If :math:`K(s)` is not finite.

        Examples
        --------
        The mean of a normal vector moves by the covariance matrix times :math:`s`:

        >>> import spapprox as spa
        >>> cgf = spa.multivariate_norm(loc=[0, 0], cov=[[1, 0.5], [0.5, 1]])
        >>> cgf.tilt([1, 0]).dK0.round(10).tolist()
        [1.0, 0.5]

        References
        ----------
        [1] Butler (2007) - Saddlepoint Approximations with Applications, Section 2.4.5
        """
        s = self._validate_points(np.asarray(s, dtype=float), name="s")
        if s.ndim != 1:
            raise ValueError("s should be a single vector")
        if not (np.all(np.isfinite(s)) and np.isfinite(self.K(s))):
            raise ValueError(f"The tilt needs a finite K(s), got s={s}")
        # Tilt the standardized vector Z, with X = scale Z + loc, and keep loc and scale
        h = np.asarray(self._scale_t(s), dtype=float)
        Kh = self.K(h, loc=0, scale=1)
        return MultivariateCumulantGeneratingFunction(
            lambda z: self.K(z + h, loc=0, scale=1) - Kh,
            dim=self.dim,
            loc=self.loc,
            scale=self.scale,
            dK=lambda z: self.dK(z + h, loc=0, scale=1),
            dK_inv=(
                None if self._dK_inv is None else lambda x, dK_inv=self._dK_inv: dK_inv(x) - h
            ),
            d2K=lambda z: self.d2K(z + h, loc=0, scale=1),
            d3K=lambda z: self.d3K(z + h, loc=0, scale=1),
            d4K=lambda z: self.d4K(z + h, loc=0, scale=1),
            domain=self.domain.add(-h if self.domain.dim > 1 else -float(h[0])),
            numdiff_backend=self._numdiff_backend,
        )

    def stack(self, other):
        """
        Stack with an independent random variable or vector into a longer random vector
        :math:`(X, Y)`, see :meth:`from_cgfs`.

        Parameters
        ----------
        other : UnivariateCumulantGeneratingFunction or MultivariateCumulantGeneratingFunction
            The cgf of :math:`Y`, independent of :math:`X`.

        Returns
        -------
        MultivariateCumulantGeneratingFunction
            The cgf of :math:`(X, Y)`, of dimension ``self.dim + other.dim``.
        """
        return self.from_cgfs(self, other)

    def _validate_points(self, t, scale=None, name="t"):
        """
        Validate that ``t`` is a point, i.e., a vector, or a list of points, and return it.

        A point should have the dimension of the (scaled) random vector, which is also the
        case when the dimension is one. As a convenience, a scalar is broadcast to a point.
        """
        scale = self.scale if scale is None else np.asanyarray(scale)
        n = scale.shape[0] if scale.ndim == 2 else self.domain.dim
        if t.ndim == 0:
            return np.full(n, t)
        if t.ndim > 2 or t.shape[-1] != n:
            raise ValueError(
                f"{name} should be a scalar, a vector of length {n}, or a list of such vectors, "
                f"got shape {t.shape}"
            )
        return t

    @type_wrapper(xloc=1)
    def K(self, t, fillna=np.nan, loc=None, scale=None):
        r"""
        The cumulant generating function :math:`K_X(t)=K_Z(A^Tt)+<b,t>`, with :math:`A` the
        scale and :math:`b` the location.

        Parameters
        ----------
        t : array_like
            A point, i.e., a vector of length :attr:`dim`, or an array of shape
            ``(n, dim)`` of points. A scalar is broadcast to a point.
        fillna : float, optional
            Value returned where the scaled point is outside the domain. Default is NaN.
        loc, scale : float or array_like, optional
            Override the location and scale of the object for this evaluation.

        Returns
        -------
        float or numpy.ndarray
            :math:`K(t)`, a scalar for a single point or a vector of length ``n``.
        """
        # Initialize
        loc = self.loc if loc is None else np.asanyarray(loc)
        scale = self.scale if scale is None else np.asanyarray(scale)
        t = self._validate_points(t, scale=scale)
        st = self._scale_t(t, scale=scale)
        cond = np.squeeze(self.domain.is_in_domain(st))
        st = np.where(cond, st.T, 0).T  # prevent outside domain evaluations
        # Evaluate
        with warnings.catch_warnings():
            warnings.filterwarnings(action="ignore", message="All-NaN slice encountered")
            val = self._K(st)
            if np.isscalar(val):
                val += np.sum(loc * t)
            elif pd.api.types.is_array_like(val) and val.ndim == 1 and t.ndim == 1:
                # Single evaluation point, K returned shape (1,): return a scalar
                val = np.squeeze(val) + np.sum(loc * t)
            elif pd.api.types.is_array_like(val) and val.ndim == 1:
                val += np.sum((loc * t).T, axis=0)
            elif isinstance(val, np.ndarray) and val.ndim == 0:
                # Then it's a scalar packaged as numpy array
                val += np.sum(loc * t)
            else:
                raise RuntimeError("Only scalar and vector valued return values are supported")
            return np.where(cond, val, fillna)

    @type_wrapper(xloc=1)
    def dK(self, t, loc=None, scale=None, fillna=np.nan):
        r"""
        Gradient of the cumulant generating function,
        :math:`\nabla K_X(t)=A\nabla K_Z(A^Tt)+b`, with :math:`A` the scale and :math:`b` the
        location.

        If ``dK`` was not supplied, it is computed by numerical differentiation of
        :math:`K`. An alternative would be the identity

        .. math::
            K'(t)=\frac{E X\exp{<t,X>}}{M(t)},

        where :math:`K(t)` is the cumulant generating function, and :math:`M(t)`
        is the moment generating function of :math:`X`.

        Parameters
        ----------
        t : array_like
            A point of length :attr:`dim`, or an array of shape ``(n, dim)`` of points.
        loc, scale : float or array_like, optional
            Override the location and scale of the object for this evaluation.
        fillna : float, optional
            Value returned outside the domain. Default is NaN.

        Returns
        -------
        numpy.ndarray
            The gradient, of shape ``(dim,)`` or ``(n, dim)``.

        References
        ----------
        [1] Ganesh, O'Connell (2004) - Big Quesues in Probability and Statistics
        """
        # Initialize
        t = self._validate_points(t, scale=scale)
        if self._dK is None:
            if self._numdiff_backend == "numdifftools":
                if not has_numdifftools:
                    raise ValueError("Numdifftools is required if derivatives are not provided")
                grad = nd.Gradient(lambda tt: self.K(tt, loc=0, scale=1))

                def _dK(tt):
                    """
                    Note vectorize gradient does not seem to work, return shape is
                    not a vector for 1 dim evaluations.
                    """
                    tt = np.asanyarray(tt)
                    if tt.ndim == 2:
                        return np.asanyarray([grad(ttt) for ttt in tt])
                    elif tt.ndim == 1:
                        return np.atleast_1d(grad(tt))
                    else:
                        raise ValueError("Invalid shape")

            elif self._numdiff_backend == "findiff":
                _dK = Gradient(lambda tt: self.K(tt, loc=0, scale=1), self.domain.dim)
            else:
                raise ValueError("Invalid numdiff backend")
            self._dK = _dK
        loc = self.loc if loc is None else np.asanyarray(loc)
        scale = self.scale if scale is None else np.asanyarray(scale)
        ts = self._scale_t(t, scale=scale)
        cond = np.squeeze(self.domain.is_in_domain(ts))
        ts = np.where(cond, ts.T, 0).T  # Package numdifftools doesn't work if any evaluates to NaN
        # Evaluate
        with warnings.catch_warnings():
            warnings.filterwarnings(action="ignore", message="All-NaN slice encountered")
            if scale.ndim <= 1:
                y = np.add(scale * self._dK(ts), loc)
            else:
                y = np.add(np.dot(self._dK(ts), scale.T), loc)
            if np.isscalar(cond):
                if cond:
                    return y
                elif np.isscalar(y):
                    return fillna
                else:
                    return np.full(np.asanyarray(y).shape, fillna)
            else:
                y = y.astype(np.float64)
                y[~cond] = fillna
                return y

    @type_wrapper(xloc=1)
    def dK_inv(self, x, t0=None, loc=None, scale=None, fillna=np.nan, **kwargs):
        r"""
        Inverse of the derivative of the cumulant generating function.

        It solves:

        .. math::
            x = \nabla_{t_x} K_X(t_X).

        When X, i.e., the random vector of which this class defines the cumulant
        generating function is specified as a linear transormation through the
        `scale` and `loc` paramters, i.e., :math:`X=AU+b`, the we solve

        .. math::
            x = \nabla_{t_X} \left[K_U(A^Tt_X)+b\cdot t_X\right]
            = A \nabla_{t_U} K_U(A^T t_x) + b.


        Typically, we will use the pseudo inverse :math:`P` of :math:`A` to find
        a solution. The following cases are to be distinguished.

        If :math:`A` is invertible, then the solution is given by:

        .. math::
            t_x = (\nabla K_U)^{-1} \left(P(x-b)\right).

        If :math:`A` is not invertible, then either :math:`x-b` is not in the range of
        :math:`A`, in which case there is no solution to

        .. math::
            A \nabla_{t_U} K_U(A^T t_x) = x - b.

        Or, there might be multiple solutions, depending on whether the null space
        of :math:`A` intersects with the range of :math:`\nabla K_U`.

        In the current implementation, we merely check whether :math:`x-b` is in the
        range of A (if A is not invertible). If it is, we solve
        :math:`A \nabla_{t_U} K_U(A^T t_x) = x - b` numerically

        Parameters
        ----------
        x : array_like
            A point of length :attr:`dim`, or an array of shape ``(n, dim)`` of points.
        t0 : array_like, optional
            Starting value(s) for the root finder, a point or an array of points.
        loc, scale : float or array_like, optional
            Override the location and scale of the object for this evaluation.
        fillna : float, optional
            Value returned where there is no (valid) solution. Default is NaN.
        **kwargs
            Passed on to the numerical root finder.

        Returns
        -------
        numpy.ndarray
            The saddle point :math:`t`, of shape ``(dim,)`` or ``(n, dim)``.
        """
        # Handle vectorized evaluation
        x = self._validate_points(x, scale=scale, name="x")
        if t0 is not None and t0.ndim > 2:
            raise ValueError("Invalid shape")
        elif x.ndim == 2 and (t0 is None or t0.ndim == 1):
            return np.asanyarray(
                [self.dK_inv(xx, t0=t0, loc=loc, scale=scale, fillna=fillna, **kwargs) for xx in x]
            )
        elif x.ndim == 2 and t0.ndim == 2:
            return np.asanyarray(
                [
                    self.dK_inv(xx, t0=tt0, loc=loc, scale=scale, fillna=fillna, **kwargs)
                    for xx, tt0 in zip(x, t0)
                ]
            )
        # Otherwise just a single evaluation
        # Handle scaling
        loc = self.loc if loc is None else loc
        if scale is None:
            scale = self.scale
            scale_is_invertible = self.scale_is_invertible
            scale_inv = self.scale_inv
        else:
            self._validate_scale(scale)
            scale_is_invertible = self._scale_is_invertible(scale)
            scale_inv = self._get_scale_inv(scale)
        # Invert based on whether dK_inv is provided and scale is invertible
        if self._dK_inv is not None and scale_is_invertible:
            # Initialize
            if pd.api.types.is_number(scale_inv):
                x = np.asanyarray(x - loc) * scale_inv
            elif isinstance(scale_inv, np.ndarray) and scale_inv.ndim == 1:
                x = np.asanyarray(x - loc) * scale_inv
            else:
                x = scale_inv.dot(np.asanyarray(x - loc))
            # Solve
            with warnings.catch_warnings():
                warnings.filterwarnings(action="ignore", message="All-NaN slice encountered")
                t = self._dK_inv(x)
            # Verify whether found solution is in domain
            cond = np.squeeze(self.domain.is_in_domain(t))
            # Post processing
            t = self._inv_scale_t(t, inv_scale=scale_inv)
        else:
            # Test if x - loc is in the range of A, otherwise, there is no solution
            if not scale_is_invertible:
                assert isinstance(scale_inv, np.ndarray) and scale_inv.ndim == 2, (
                    "The (pseudo)-inverse should be matrix"
                )
                if not np.allclose(scale.dot(scale_inv.dot(x - loc)), x - loc):
                    return np.full(self.dim, fillna)
            # Proceed with finding a solution numerically
            x0 = np.zeros(x.shape) if t0 is None else np.asanyarray(t0)
            kwargs.setdefault("jac", lambda tt: self.d2K(tt, loc=loc, scale=scale))
            if "method" in kwargs:
                kwargs["methods"] = [kwargs.pop("method")]
            # The equation is the gradient of the convex t -> K(t) - <t, x>, so its Jacobian is
            # positive definite. When lm converges (J^T f = 0) to a point that is not a root, it
            # was pushed off to infinity: there is no root, and the other methods are slow to
            # find that out.
            kwargs.setdefault("give_up", lambda method, res: method == "lm" and res.success)
            methods = kwargs.pop("methods", ROOT_METHODS)

            def solve(methods):
                return root_with_fallback(
                    lambda t, x=x: self.dK(t, loc=loc, scale=scale) - x,
                    x0,
                    methods=methods,
                    **kwargs,
                )

            # The root finders and their tolerances depend on the unit of x. Far from the mean on
            # that scale, e.g., for a gamma variable close to 0, they fail or stop too early. So
            # Newton's method checks and improves what the first one finds, and replaces it if it
            # fails; the others are slow, and come last
            res = solve(methods[:1])
            t = self._dK_inv_newton(x, x0 if res is None else res.x, loc, scale)
            if t is None:
                res = solve(methods[1:]) if res is None else res
                if res is None:
                    return np.full(self.dim, fillna)
                t = np.asanyarray(res.x)
            # Verify whether found solution is in domain
            cond = np.squeeze(self.domain.is_in_domain(self._scale_t(t, scale=scale)))
        # Return
        with warnings.catch_warnings():
            warnings.filterwarnings(action="ignore", message="All-NaN slice encountered")
            if np.isscalar(cond):
                if cond:
                    return t
                elif np.isscalar(t):
                    return fillna
                else:
                    return np.full(np.asanyarray(t).shape, fillna)
            else:
                t = t.astype(np.float64)
                t[~cond] = fillna
                return t

    def _dK_inv_newton(self, x, t0, loc, scale, max_iter=100, tol=1e-6):
        r"""
        Damped Newton method for the saddle point equation at one point, as the minimum of the
        convex :math:`K(t)-\langle t,x\rangle`. The stopping rule, that the Newton decrement
        :math:`\sqrt{g^TK''(t)^{-1}g}`, :math:`g=K'(t)-x`, is below ``tol``, does not depend on
        the unit of :math:`x`: it is the residual in standard deviations of the tilted
        variable. Returns ``t0`` itself if it satisfies the rule, and None without convergence.
        A step to below the tangent of the convex objective leads past a pole, out of a domain
        that the cgf does not declare, and is cut as well.
        """
        t = np.asarray(t0, dtype=float)

        def objective(t):
            return float(self.K(t, loc=loc, scale=scale)) - t @ x

        with np.errstate(all="ignore"):
            f = objective(t)
            for k in range(max_iter):
                g = np.asarray(self.dK(t, loc=loc, scale=scale), dtype=float) - x
                H = np.asarray(self.d2K(t, loc=loc, scale=scale), dtype=float)
                if not (np.isfinite(f) and np.isfinite(g).all() and np.isfinite(H).all()):
                    return None
                try:
                    step = np.linalg.solve(H, g)
                except np.linalg.LinAlgError:
                    return None
                decrement2 = g @ step
                if not decrement2 >= 0:
                    return None
                if decrement2 <= tol**2:
                    return t if k == 0 else t - step  # which squares the error
                s, slack = 1.0, 1e-14 * abs(f)
                while s > 1e-12:
                    new = t - s * step
                    fn = objective(new)
                    drop = f - fn  # NaN outside the domain
                    if 1e-4 * s * decrement2 - slack <= drop <= s * decrement2 + slack:
                        break
                    s /= 2
                else:
                    return None
                t, f = new, fn
        return None

    @type_wrapper(xloc=1)
    def d2K(self, t, loc=None, scale=None, fillna=np.nan):
        r"""
        Hessian of the cumulant generating function, i.e., the matrix with second order
        partial derivatives, :math:`\nabla^2 K_X(t)=A\nabla^2 K_Z(A^Tt)A^T`.

        Computed by numerical differentiation if ``d2K`` was not supplied.

        Parameters
        ----------
        t : array_like
            A point of length :attr:`dim`, or an array of shape ``(n, dim)`` of points.
        loc : float or array_like, optional
            Ignored, the Hessian does not depend on the location.
        scale : float or array_like, optional
            Override the scale of the object for this evaluation.
        fillna : float, optional
            Value returned outside the domain. Default is NaN.

        Returns
        -------
        numpy.ndarray
            The Hessian, of shape ``(dim, dim)`` or ``(n, dim, dim)``.
        """
        # Initialize
        t = self._validate_points(t, scale=scale)
        if self._d2K is None:
            if self._numdiff_backend == "numdifftools":
                if not has_numdifftools:
                    raise ValueError("Numdifftools is required if derivatives are not provided")
                _d2K = np.vectorize(
                    nd.Hessian(lambda tt: self.K(tt, loc=0, scale=1)),
                    signature="(n)->(n,n)",
                )
            elif self._numdiff_backend == "findiff":
                assert self.dim > 0
                _d2K = Hessian(lambda tt: self.K(tt, loc=0, scale=1), self.domain.dim)
            else:
                raise ValueError("Invalid numdiff backend")
            self._d2K = _d2K
        loc = self.loc if loc is None else np.asanyarray(loc)
        scale = self.scale if scale is None else np.asanyarray(scale)
        assert self._d2K is not None, "d2K must be specified"
        t = np.asanyarray(t)
        ts = self._scale_t(t, scale=scale)
        cond = self.domain.is_in_domain(ts)
        ts = np.where(cond, ts.T, 0).T  # Package numdifftools doesn't work if any evaluates to NaN
        with warnings.catch_warnings():
            warnings.filterwarnings(action="ignore", message="All-NaN slice encountered")
            y = self._d2K(ts)
            if scale.ndim == 0:
                y = y * scale**2
            elif scale.ndim == 1:
                # This is supposed to be equivalent to the else case
                def diagscalemult(x):
                    x = np.apply_along_axis(lambda z: np.multiply(scale, z), 0, x)
                    return np.apply_along_axis(lambda z: np.multiply(z, scale), 1, x)

                if y.ndim == 2:
                    y = diagscalemult(y)
                elif y.ndim == 3:
                    y = np.array([diagscalemult(yy) for yy in y])
                else:
                    raise IndexError("retval should be a matrix or list of matrices")
            else:
                if y.ndim == 2:
                    y = np.dot(np.dot(scale, y), scale.T)
                elif y.ndim == 3:
                    y = np.array([np.dot(np.dot(scale, yy), scale.T) for yy in y])
                else:
                    raise IndexError("retval should be a matrix or list of matrices")

            if np.isscalar(cond):
                if cond:
                    return y
                elif np.isscalar(y):
                    return fillna
                else:
                    return np.full(np.asanyarray(y).shape, fillna)
            elif t.ndim == 1:
                cond = cond.squeeze()
                if cond:
                    return y.astype(np.float64)
                else:
                    return np.full(np.asanyarray(y).shape, fillna)
            else:
                y = y.astype(np.float64)
                y[~cond] = fillna
                return y

    @type_wrapper(xloc=1)
    def d3K(self, t, loc=None, scale=None, fillna=np.nan):
        """
        Tensor of third order partial derivatives of the cumulant generating function, with
        the scale pushed through each of the three indices.

        If ``d3K`` was not supplied, it is computed by numerical differentiation: with
        :class:`spapprox.diff.Tressian` for the ``findiff`` backend, and as the Jacobian of
        :meth:`d2K` for the ``numdifftools`` backend.

        Parameters
        ----------
        t : array_like
            A point of length :attr:`dim`, or an array of shape ``(n, dim)`` of points.
        loc : float or array_like, optional
            Ignored, the derivative does not depend on the location.
        scale : float or array_like, optional
            Override the scale of the object for this evaluation.
        fillna : float, optional
            Value returned outside the domain. Default is NaN.

        Returns
        -------
        numpy.ndarray
            The tensor, of shape ``(dim, dim, dim)`` or ``(n, dim, dim, dim)``.

        References
        ----------
        [1] Kolassa (2006) - Series approximation methods in statistics, Chapter 6
        """
        # Initialize
        t = self._validate_points(t, scale=scale)
        if self._d3K is None:
            if self._numdiff_backend == "numdifftools":
                if not has_numdifftools:
                    raise ValueError("Numdifftools is required if derivatives are not provided")
                dim = self.domain.dim
                jac = nd.Jacobian(lambda tt: np.ravel(self.d2K(tt, loc=0, scale=1)))
                self._d3K = np.vectorize(
                    lambda tt: jac(tt).reshape(dim, dim, dim), signature="(n)->(n,n,n)"
                )
            elif self._numdiff_backend == "findiff":
                self._d3K = Tressian(lambda tt: self.K(tt, loc=0, scale=1), self.domain.dim)
            else:
                raise ValueError("Invalid numdiff backend")
        loc = self.loc if loc is None else np.asanyarray(loc)
        scale = self.scale if scale is None else np.asanyarray(scale)
        assert self._d3K is not None, "d3K must be specified"
        t = np.asanyarray(t)
        ts = self._scale_t(t, scale=scale)
        cond = self.domain.is_in_domain(ts)
        ts = np.where(cond, ts.T, 0).T  # Package numdifftools doesn't work if any evaluates to NaN
        with warnings.catch_warnings():
            warnings.filterwarnings(action="ignore", message="All-NaN slice encountered")
            y = self._d3K(ts)
            if scale.ndim == 0:
                y = y * scale**3
            else:
                if y.ndim == 3:
                    y = transform_rank3_tensor(y, scale)
                elif y.ndim == 4:
                    y = np.array([transform_rank3_tensor(yy, scale) for yy in y])
                else:
                    raise IndexError("retval should a matrix of list of matrices")
            if np.isscalar(cond):
                if cond:
                    return y
                elif np.isscalar(y):
                    return fillna
                else:
                    return np.full(np.asanyarray(y).shape, fillna)
            elif t.ndim == 1:
                cond = cond.squeeze()
                if cond:
                    return y.astype(np.float64)
                else:
                    return np.full(np.asanyarray(y).shape, fillna)
            else:
                y = y.astype(np.float64)
                y[~cond] = fillna
                return y

    @type_wrapper(xloc=1)
    def d4K(self, t, loc=None, scale=None, fillna=np.nan):
        r"""
        Tensor of fourth order partial derivatives of the cumulant generating function,
        :math:`K_{ijkl}(t)=\partial^4 K(t)/\partial t_i\partial t_j\partial t_k\partial t_l`,
        with the scale pushed through each of the four indices.

        If ``d4K`` was not supplied, it is computed numerically. With the ``findiff`` backend
        and no analytic ``d3K``, as the :class:`spapprox.diff.Quadressian` of :math:`K`.
        Otherwise as a five point central difference of :meth:`d3K` along each axis, with
        step :math:`10^{-3}\min\big(\max(1,|t_m|),1/\sqrt{K_{mm}(t)}\big)` in the standardized
        variable, so that it follows the curvature of :math:`K` and shrinks close to the
        boundary of the domain, but does not grow where :math:`K_{mm}` is tiny. Where
        the stencil leaves the domain, the step is reduced up to four times by a factor 10,
        and then a one-sided difference is used. The result is symmetrized. Unlike the
        univariate :meth:`UnivariateCumulantGeneratingFunction.d4K`, a numerical ``d3K`` is
        differenced as well: a fourth numerical differentiation of :math:`K` with
        ``numdifftools`` would nest three Jacobians.

        Parameters
        ----------
        t : array_like
            A point of length :attr:`dim`, or an array of shape ``(n, dim)`` of points.
        loc : float or array_like, optional
            Ignored, the derivative does not depend on the location.
        scale : float or array_like, optional
            Override the scale of the object for this evaluation.
        fillna : float, optional
            Value returned outside the domain. Default is NaN.

        Returns
        -------
        numpy.ndarray
            The tensor, of shape ``(dim,) * 4`` or ``(n,) + (dim,) * 4``.

        References
        ----------
        [1] Kolassa (1996) - Higher-order approximations to conditional distribution functions

        [2] McCullagh (1987) - Tensor Methods in Statistics
        """
        # Initialize
        t = self._validate_points(t, scale=scale)
        if self._d4K is None:
            if self._numdiff_backend == "findiff" and (
                self._d3K is None or isinstance(self._d3K, Tressian)
            ):
                self._d4K = Quadressian(lambda tt: self.K(tt, loc=0, scale=1), self.domain.dim)
            elif self._numdiff_backend in ("findiff", "numdifftools"):
                self._d4K = self._d4K_from_d3K
            else:
                raise ValueError("Invalid numdiff backend")
        scale = self.scale if scale is None else np.asanyarray(scale)
        t = np.asanyarray(t)
        ts = self._scale_t(t, scale=scale)
        cond = self.domain.is_in_domain(ts)
        ts = np.where(cond, ts.T, 0).T  # Package numdifftools doesn't work if any evaluates to NaN
        with warnings.catch_warnings():
            warnings.filterwarnings(action="ignore", message="All-NaN slice encountered")
            y = np.asanyarray(self._d4K(ts))
            if scale.ndim == 0:
                y = y * scale**4
            elif y.ndim == 4:
                y = transform_rank4_tensor(y, scale)
            elif y.ndim == 5:
                y = np.array([transform_rank4_tensor(yy, scale) for yy in y])
            else:
                raise IndexError("retval should be a rank 4 tensor or a list of them")
            if np.isscalar(cond):
                if cond:
                    return y
                elif np.isscalar(y):
                    return fillna
                else:
                    return np.full(np.asanyarray(y).shape, fillna)
            elif t.ndim == 1:
                cond = cond.squeeze()
                if cond:
                    return y.astype(np.float64)
                else:
                    return np.full(np.asanyarray(y).shape, fillna)
            else:
                y = y.astype(np.float64)
                y[~cond] = fillna
                return y

    def _d4K_from_d3K(self, ts):
        """
        Fourth derivative tensor of the standardized cgf at ``ts`` (one point, or an array of
        points) as a finite difference of :meth:`d3K`, see :meth:`d4K`.
        """
        ts = np.asarray(ts, dtype=float)
        if ts.ndim == 2:
            return np.array([self._d4K_from_d3K(tt) for tt in ts])
        dim = ts.shape[0]

        def d3(s):
            return np.asarray(self.d3K(s, loc=0, scale=1), dtype=float)

        diag = np.diagonal(np.asarray(self.d2K(ts, loc=0, scale=1), dtype=float))
        T4 = np.empty((dim,) * 4)
        for m in range(dim):
            e = np.zeros(dim)
            e[m] = 1.0
            h0 = 1e-3 * max(1.0, abs(ts[m]))
            if np.isfinite(diag[m]) and diag[m] > 0:
                h0 = min(h0, 1e-3 / np.sqrt(diag[m]))
            val = None
            for k in range(5):
                h = h0 * 10.0**-k
                f = {j: d3(ts + j * h * e) for j in (-2, -1, 1, 2)}
                if all(np.isfinite(v).all() for v in f.values()):
                    val = (8 * (f[1] - f[-1]) - (f[2] - f[-2])) / (12 * h)
                    break
            if val is None:
                mid, up = d3(ts), d3(ts + h * e)
                val = (up - mid) / h if np.isfinite(up).all() else (mid - d3(ts - h * e)) / h
            T4[..., m] = val
        # The difference is symmetric in the first three indices; average over the position
        # of the differentiated one
        return (
            T4
            + np.transpose(T4, (3, 1, 2, 0))
            + np.transpose(T4, (0, 3, 2, 1))
            + np.transpose(T4, (0, 1, 3, 2))
        ) / 4

    @classmethod
    def from_univariate(
        cls, *cgfs, numdiff_backend=None, dK0=None, d2K0=None, d3K0=None, d4K0=None
    ):
        r"""
        Create a multivariate cgf from a list of univariate cgfs.

        It follows directly from the definition of the cumulant generating function
        that the cumulant generating function of independent random variables :math:`X_i`
        stacked in a vector :math:`X` is the sum of the cumulant generating functions.

        .. math::
           K_X(t) = \mathbb{E} \exp{<t,X>} = \sum_i K_{X_i}(t_i).

        Parameters
        ----------
        cgfs : list
            List of univariate cumulant generating functions
        numdiff_backend : str
            Numdiff backend to use for numerical differentiation, one of "numdifftools" or "findiff"
        dK0 : numpy.ndarray
            Explicitly set the derivatives at zero
        d2K0 : numpy.ndarray
            Explicitly set the second order derivatives at zero
        d3K0 : numpy.ndarray
            Explicitly set the third order derivatives at zero
        d4K0 : numpy.ndarray
            Explicitly set the fourth order derivatives at zero

        Returns
        -------
        MultivariateCumulantGeneratingFunction
            The cgf of the random vector :math:`X=(X_1,\dots,X_d)` of independent
            components.

        Examples
        --------
        >>> import spapprox as spa
        >>> mcgf = spa.MultivariateCumulantGeneratingFunction.from_univariate(
        ...     spa.poisson(1), spa.poisson(2), spa.poisson(3)
        ... )
        >>> mcgf.dim
        3

        See ``examples/example_Kolassa2003.py``.
        """
        assert len(cgfs) >= 1, (
            "at least 1 univariate cumulant generating function should be supplied"
        )
        assert all(isinstance(cgf, UnivariateCumulantGeneratingFunction) for cgf in cgfs), (
            "All cgfs must be univariate"
        )
        dim = len(cgfs)
        if dK0 is not None:
            dK0 = np.asanyarray(dK0)
            if dK0.shape != (dim,):
                raise ValueError("Invalid shape for dK0")
        elif all(cgf._dK0_raw_cache is not None or hasattr(cgf, "_dK0_cache") for cgf in cgfs):
            dK0 = np.array([cgf.dK0 for cgf in cgfs])
        if d2K0 is not None:
            d2K0 = np.asanyarray(d2K0)
            if d2K0.shape != (dim, dim):
                raise ValueError("Invalid shape for d2K0")
        elif all(cgf._d2K0_raw_cache is not None or hasattr(cgf, "_d2K0_cache") for cgf in cgfs):
            # This einsum effectively puts the univariate derivatives on the diagonal
            d2K0 = np.einsum("i,ij->ij", np.array([cgf.d2K0 for cgf in cgfs]), np.eye(dim))
        if d3K0 is not None:
            d3K0 = np.asanyarray(d3K0)
            if d3K0.shape != (dim, dim, dim):
                raise ValueError("Invalid shape for d3K0")
        elif all(cgf._d3K0_raw_cache is not None or hasattr(cgf, "_d3K0_cache") for cgf in cgfs):
            # This einsum effectively puts the univariate derivatives on the diagonal
            d3K0 = np.einsum(
                "i,ijk->ijk",
                np.array([cgf.d3K0 for cgf in cgfs]),
                # Note this gives a multi-dimensional identity tensor
                np.eye(dim).reshape((dim, dim, 1)) * np.eye(dim).reshape((1, dim, dim)),
            )
        if d4K0 is not None:
            d4K0 = np.asanyarray(d4K0)
            if d4K0.shape != (dim,) * 4:
                raise ValueError("Invalid shape for d4K0")
        elif all(cgf._d4K0_raw_cache is not None or hasattr(cgf, "_d4K0_cache") for cgf in cgfs):
            d4K0 = _diagonal_tensor(np.array([cgf.d4K0 for cgf in cgfs]), 4)
        return cls(
            lambda t, cgfs=cgfs: np.sum([cgf.K(ti) for ti, cgf in zip(t.T, cgfs)], axis=0),
            dim=dim,
            loc=0,
            scale=1,
            dK=lambda t, cgfs=cgfs: np.array([cgf.dK(ti) for ti, cgf in zip(t.T, cgfs)]).T,
            # These einsums effectively put the univariate derivatives on the diagonal
            d2K=lambda t, cgfs=cgfs: np.einsum(
                "i...,ij->...ij",
                np.array([cgf.d2K(ti) for ti, cgf in zip(t.T, cgfs)]),
                np.eye(dim),
            ),
            d3K=np.vectorize(
                lambda t, cgfs=cgfs: np.einsum(
                    "i,ijk->ijk",
                    np.array([cgf.d3K(ti) for ti, cgf in zip(t.T, cgfs)]),
                    # Note this gives a multi-dimensional identity tensor
                    np.eye(dim).reshape((dim, dim, 1)) * np.eye(dim).reshape((1, dim, dim)),
                ),
                signature=f"({dim})->({dim},{dim},{dim})",
            ),
            d4K=np.vectorize(
                lambda t, cgfs=cgfs: _diagonal_tensor(
                    np.array([cgf.d4K(ti) for ti, cgf in zip(t.T, cgfs)]), 4
                ),
                signature=f"({dim})->({dim},{dim},{dim},{dim})",
            ),
            dK0=dK0,
            d2K0=d2K0,
            d3K0=d3K0,
            d4K0=d4K0,
            domain=Domain.from_domains(*[_domain_in_t_units(cgf) for cgf in cgfs]),
            numdiff_backend=(
                next(c._numdiff_backend for c in cgfs)
                if numdiff_backend is None
                else numdiff_backend
            ),
        )

    @classmethod
    def from_cgfs(
        cls, *cgfs, dK0=None, d2K0=None, d3K0=None, d4K0=None, numdiff_backend=None
    ):
        r"""
        Create a multivariate cgf by stacking independent random variables and/or vectors.

        As with the univariate case, see :meth:`from_univariate`, the cumulant generating
        function of independent random vectors :math:`X_i` stacked into a vector :math:`X` is
        the sum of the cumulant generating functions:

        .. math::
           K_X(t) = \sum_i K_{X_i}(t_i),

        where :math:`t_i` is the block of :math:`t` belonging to :math:`X_i`. This follows
        directly from the definition of the cumulant generating function.

        Parameters
        ----------
        cgfs : UnivariateCumulantGeneratingFunction or MultivariateCumulantGeneratingFunction
            The cgfs of the independent blocks, in order.
        dK0, d2K0, d3K0, d4K0 : numpy.ndarray, optional
            Explicitly set the derivatives at zero.
        numdiff_backend : str, optional
            Numdiff backend to use for numerical differentiation, one of "numdifftools" or
            "findiff".

        Returns
        -------
        MultivariateCumulantGeneratingFunction
            The cgf of the stacked random vector, of dimension the sum of the dimensions.
        """
        if not all(isinstance(cgf, CumulantGeneratingFunction) for cgf in cgfs):
            raise AssertionError("All cgfs must be CumulantGeneratingFunction")
        if all(isinstance(cgf, UnivariateCumulantGeneratingFunction) for cgf in cgfs):
            return cls.from_univariate(
                *cgfs,
                numdiff_backend=numdiff_backend,
                dK0=dK0,
                d2K0=d2K0,
                d3K0=d3K0,
                d4K0=d4K0,
            )
        else:
            dims = np.array(
                [
                    cgf.dim if isinstance(cgf, MultivariateCumulantGeneratingFunction) else 1
                    for cgf in cgfs
                ]
            )

            def ti(t, i):
                if isinstance(cgfs[i], MultivariateCumulantGeneratingFunction):
                    return t.T[dims[:i].sum() : dims[: i + 1].sum()].T
                else:
                    return t.T[dims[:i].sum() : dims[: i + 1].sum()].T.squeeze()

            @type_wrapper(xloc=0)
            def K(t):
                return np.sum(
                    [np.squeeze(cgf.K(ti(t, i))) for i, cgf in enumerate(cgfs)],
                    axis=0,
                )

            @type_wrapper(xloc=0)
            def dK(t):
                vals = [np.atleast_1d(cgf.dK(ti(t, i))) for i, cgf in enumerate(cgfs)]
                if t.ndim > 1:
                    vals = [v.reshape((t.shape[0], dims[i])) for i, v in enumerate(vals)]
                else:
                    vals = [v.reshape(dims[i]) for i, v in enumerate(vals)]
                return np.concatenate(vals, axis=-1)

            @type_wrapper(xloc=0)
            def d2K(t):
                if t.ndim == 1:
                    return sp.linalg.block_diag(*[cgf.d2K(ti(t, i)) for i, cgf in enumerate(cgfs)])
                elif t.ndim == 2:
                    return np.array([d2K(tt) for tt in t])
                else:
                    raise ValueError("Invalid shape")

            @type_wrapper(xloc=0)
            def d3K(t):
                if t.ndim == 1:
                    return block_diag_3d(
                        *[np.atleast_3d(cgf.d3K(ti(t, i))) for i, cgf in enumerate(cgfs)]
                    )
                elif t.ndim == 2:
                    return np.array([d3K(tt) for tt in t])
                else:
                    raise ValueError("Invalid shape")

            @type_wrapper(xloc=0)
            def d4K(t):
                if t.ndim == 1:
                    return block_diag_4d(
                        *[
                            np.reshape(cgf.d4K(ti(t, i)), (d,) * 4)
                            for i, (cgf, d) in enumerate(zip(cgfs, dims))
                        ]
                    )
                elif t.ndim == 2:
                    return np.array([d4K(tt) for tt in t])
                else:
                    raise ValueError("Invalid shape")

            if dK0 is not None:
                dK0 = np.asanyarray(dK0)
            elif all(cgf._dK0_raw_cache is not None or hasattr(cgf, "_dK0_cache") for cgf in cgfs):
                dK0 = np.concatenate([np.atleast_1d(cgf.dK0) for cgf in cgfs], axis=-1)
            else:
                dK0 = None
            if d2K0 is not None:
                d2K0 = np.asanyarray(d2K0)
            elif all(
                cgf._d2K0_raw_cache is not None or hasattr(cgf, "_d2K0_cache") for cgf in cgfs
            ):
                d2K0 = sp.linalg.block_diag(*[np.atleast_2d(cgf.d2K0) for cgf in cgfs])
            else:
                d2K0 = None
            if d3K0 is not None:
                d3K0 = np.asanyarray(d3K0)
            elif all(
                cgf._d3K0_raw_cache is not None or hasattr(cgf, "_d3K0_cache") for cgf in cgfs
            ):
                d3K0 = block_diag_3d(
                    *[np.reshape(cgf.d3K0, (d,) * 3) for cgf, d in zip(cgfs, dims)]
                )
            else:
                d3K0 = None
            if d4K0 is not None:
                d4K0 = np.asanyarray(d4K0)
            elif all(
                cgf._d4K0_raw_cache is not None or hasattr(cgf, "_d4K0_cache") for cgf in cgfs
            ):
                d4K0 = block_diag_4d(
                    *[np.reshape(cgf.d4K0, (d,) * 4) for cgf, d in zip(cgfs, dims)]
                )
            else:
                d4K0 = None
            domain = Domain.from_domains(*[_domain_in_t_units(cgf) for cgf in cgfs])
            return cls(
                K,
                dim=dims.sum(),
                loc=0,
                scale=1,
                dK=dK,
                d2K=d2K,
                d3K=d3K,
                d4K=d4K,
                dK0=dK0,
                d2K0=d2K0,
                d3K0=d3K0,
                d4K0=d4K0,
                domain=domain,
                numdiff_backend=(
                    next(c._numdiff_backend for c in cgfs)
                    if numdiff_backend is None
                    else numdiff_backend
                ),
            )
