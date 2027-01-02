"""Saddle point approximations of the distribution of a random vector, joint and conditional."""

import operator
import warnings
from collections.abc import Mapping

import numpy as np
import pandas as pd
import scipy.linalg as spl
import scipy.stats as sps
from scipy.integrate import quad
from scipy.interpolate import RegularGridInterpolator

from ..cgfs import MultivariateCumulantGeneratingFunction
from ..diff import transform_rank3_tensor
from ..domain import Domain
from ..kl import _kl_cdf as _kl_cdf_general
from ..kl import _order_reliability
from ..mvn import _kolassa_orthant, _mvn_logtail, _orthant_expansion
from ..util import PandasWrapper, type_wrapper, _lagrange_weights
from .base import (
    SaddlePointApprox,
    _check_correction,
    _check_order,
    _parse_delta,
    _solve_increasing,
)
from .univariate import UnivariateSaddlePointApprox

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


def _logdet_covariance(H):
    r"""
    Logarithm of the determinant of the covariance matrices ``H``, of shape ``(..., d, d)``; NaN
    where one is not finite or not positive definite.

    Whether a matrix is singular is judged by the eigenvalues of its correlation matrix, compared
    with the rounding error. Its determinant says little: that of :math:`0.01I_5` is
    :math:`10^{-10}`, and it depends on the units of the variables.
    """
    H = np.asarray(H, dtype=float)
    dim = H.shape[-1]
    var = np.diagonal(H, axis1=-2, axis2=-1)
    ok = np.isfinite(H).all(axis=(-2, -1)) & (var > 0).all(axis=-1)
    sd = np.sqrt(np.where(ok[..., None], var, 1.0))
    R = np.where(ok[..., None, None], H, np.eye(dim)) / sd[..., :, None] / sd[..., None, :]
    eig = np.linalg.eigvalsh(R)
    ok &= eig[..., 0] > 10 * dim * np.finfo(float).eps
    logdet = np.sum(np.log(np.where(ok[..., None], eig, 1.0)), axis=-1)
    return np.where(ok, logdet + 2 * np.sum(np.log(sd), axis=-1), np.nan)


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
    [5] Gatto (2019) - Saddlepoint approximation for data in simplices: a review with new
        applications
    [6] Kolassa (2003) - Multivariate saddlepoint tail probability approximations
    [7] Kolassa, Li (2010) - Multivariate saddlepoint approximations in tail probability and
        conditional inference
    [8] Skovgaard (1987) - Saddlepoint expansions for conditional distributions
    [9] Butler (2007) - Saddlepoint Approximations with Applications, Sections 3.1, 4.1
    """

    def __init__(self, cgf, pdf_normalization=None):
        if not isinstance(cgf, MultivariateCumulantGeneratingFunction):
            raise TypeError("cgf should be a MultivariateCumulantGeneratingFunction")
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

    def _resolve_given(self, given, i, solver_kwargs):
        r"""
        Translate the mapping form ``given={j: x_j}`` of the conditional methods into the
        positional form. Returns ``(approx, i, given, solver_kwargs)``: ``approx`` is the marginal
        approximation of the variables of interest and the conditioning variables, or
        ``self`` if they are all variables, ``i`` the index (or indices) of the variables of
        interest in it, and ``given`` the conditioning values in increasing order of index,
        shape ``(len(given),)`` or ``(n, len(given))``. Without ``i``, the variables of
        interest are all variables not in ``given``; variables in neither are integrated out.
        A starting value ``t0`` in ``solver_kwargs`` is cut down to the variables of ``approx``.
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
        solver_kwargs = self._conditional_start(solver_kwargs, idx)
        return approx, pos[I[0]] if scalar else [pos[k] for k in I], xJ, solver_kwargs

    def _conditional_start(self, solver_kwargs, idx=None):
        """
        ``solver_kwargs`` of the conditional methods with a starting value ``t0``, if any, as
        one full point, or its components ``idx``.
        """
        if solver_kwargs.get("t0") is None:
            return solver_kwargs
        t0 = np.asarray(solver_kwargs["t0"], dtype=float)
        if t0.ndim > 0 and t0.shape != (self.dim,):
            raise ValueError(
                f"t0 should be a scalar or a vector with one value for each of the {self.dim} "
                f"variables, got shape {t0.shape}"
            )
        t0 = np.broadcast_to(t0, (self.dim,))
        return {**solver_kwargs, "t0": t0 if idx is None else t0[idx]}

    def _conditional_denominator_saddle(self, i, J, xJ, t0=None, **solver_kwargs):
        """
        Saddlepoint with component i fixed at zero, solving dK_J = x_J, from the components J
        of the starting value ``t0``.
        """
        if t0 is not None:
            solver_kwargs["t0"] = float(t0[J[0]]) if len(J) == 1 else t0[J]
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
        # The smallest eigenvalue as the inverse of the largest of H^-1 V, with the variables in
        # units of their tilted standard deviation: otherwise it drowns in the rounding of the
        # others when the variables have very different scales
        d = np.sqrt(np.diag(H))
        if not (d > 0).all():
            return np.nan, np.nan, np.nan
        try:
            largest = spl.eigvalsh(V / np.outer(d, d), H / np.outer(d, d))[-1]
        except np.linalg.LinAlgError:  # H is not positive definite
            return np.nan, np.nan, np.nan
        if not largest * self._boundary_eigenvalue <= 1:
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
        # In steps: a single sum over all indices takes O(d^6) operations
        rho4 = np.sum(np.tensordot(T4, Hi, axes=2) * Hi)
        a = np.tensordot(Hi, T3, axes=2)
        rho13 = a @ Hi @ a
        rho23 = np.sum(transform_rank3_tensor(T3, Hi) * T3)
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
        tail="lower",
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

        With ``backend="BN"`` the form of Barndorff-Nielsen is used,

        .. math::
            P(X_i\leq x\mid X_J=x_J) \approx
            \Phi\left(\hat w + \frac{1}{\hat w}\log\frac{\hat u}{\hat w}\right),

        which differs little from Skovgaard's formula where that is accurate, but cannot leave
        :math:`[0,1]`. The others can, if the variables are very skewed or the conditional
        distribution is far from unimodal. Such values are replaced by those of ``"BN"``, with a
        ``RuntimeWarning``: they are probabilities then, but no formula is reliable there.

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
            ``"Skovgaard"`` (default, first order), ``"BN"`` (first order, always a
            probability) or ``"Kolassa"`` (second order). For two or more variables of interest,
            only ``"KL"`` is available, which is the default.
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
            variable of interest, and not for ``backend="Kolassa"``.
        tail : str, optional
            ``"lower"`` (default), or ``"upper"`` for :math:`P(X_i>x\mid X_J=x_J)`, one minus the
            approximation above, computed without the subtraction, so that a small upper tail
            keeps its relative accuracy. For a lattice it is :math:`P(X_i\geq x+\delta)`, as in
            :meth:`UnivariateSaddlePointApprox.cdf`. Only for one variable of interest.
        **solver_kwargs
            Passed on to the solver of the saddle point equations, e.g., ``t0``, the starting
            value: a vector with one value for each variable of this approximation, or a scalar.

        Notes
        -----
        The result is NaN where the saddle point equation has no solution, i.e., for :math:`x` or
        :math:`x_J` outside the support, and where the saddle point is taken to have diverged: if
        the tilted standard deviation of some combination of the variables is less than about
        :math:`10^{-6}` of its original one. A positive variable that is given a value a million
        times below its mean gets there while the value is inside the support; then divide the
        variables by a scale first, if the distribution allows it. Far from the mean, the solver
        also needs the ``domain`` of the cgf: without one it can step past a pole where ``K`` is
        finite but meaningless.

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
            approx, i, given, solver_kwargs = self._resolve_given(given, i, solver_kwargs)
            if approx is not self:
                return approx.conditional_cdf(
                    x, given, i, backend, delta, fillna, correction, tail, **solver_kwargs
                )
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be either 'lower' or 'upper'")
        solver_kwargs = self._conditional_start(solver_kwargs)
        i = 0 if i is None else i
        if isinstance(i, (list, tuple, np.ndarray)):
            if len(i) > 1 and tail == "upper":
                raise NotImplementedError("tail='upper' requires a single variable of interest")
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
                tail=tail,
                **solver_kwargs,
            )
        correction = _check_correction(correction, delta)
        backend = "Skovgaard" if backend is None else backend
        if backend not in ("Skovgaard", "BN", "Kolassa"):
            raise ValueError(f"Unknown backend {backend!r}, use 'Skovgaard', 'BN' or 'Kolassa'")
        if backend == "Kolassa" and correction == 1:
            raise NotImplementedError("correction=1 requires backend='Skovgaard' or 'BN'")
        if delta is not None and not delta > 0:
            raise ValueError("delta must be positive")
        wrapper = PandasWrapper(x)
        i, J, x, given = self._conditional_inputs(x, given, i)
        options = {"delta": delta, "correction": correction, "tail": tail, **solver_kwargs}
        values = [
            self._possible_conditional_cdf_at(xi, xJ, i, J, backend, **options)
            for xi, xJ in zip(x.ravel(), given)
        ]
        y, formula = np.array(values, dtype=float).reshape(-1, 2).T
        self._warn_impossible(formula)
        y = np.where(np.isnan(y), fillna, y).reshape(x.shape)
        return y.tolist() if y.ndim == 0 else wrapper.wrap(y)

    def _possible_conditional_cdf_at(self, xi, xJ, i, J, backend, **kwargs):
        """
        The value of :meth:`conditional_cdf` at a point, that of ``"BN"`` where the formula of
        ``backend`` leaves [0, 1], and the value of that formula, for :meth:`_warn_impossible`.
        """
        formula = y = self._conditional_cdf_at(xi, xJ, i, J, backend, **kwargs)
        if y < 0 or y > 1:
            bn = self._conditional_cdf_at(xi, xJ, i, J, "BN", **kwargs)
            y = np.clip(y if np.isnan(bn) else bn, 0, 1)
        return y, formula

    @staticmethod
    def _warn_impossible(y, atol=1e-6):
        """Warn if values of a conditional cdf are outside [0, 1] by more than ``atol``."""
        if np.any((y < -atol) | (y > 1 + atol)):
            warnings.warn(
                "The approximation of the conditional cdf leaves [0, 1] at some points, e.g., "
                f"{y[np.nanargmax(np.abs(y - 0.5))]:.4g}. A probability is returned there, but "
                "it is not reliable, nor are values close by",
                RuntimeWarning,
                stacklevel=3,
            )

    def _conditional_cdf_vector(
        self,
        x,
        given,
        i,
        backend=None,
        delta=None,
        fillna=np.nan,
        correction=None,
        tail="lower",
        **solver_kwargs,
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
                x, given, I[0], backend, delta, fillna, correction, tail, **solver_kwargs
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
        self._warn_impossible(y)
        y = np.clip(y, 0, 1)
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
        solver_kwargs.pop("t0", None)  # for the saddle points above, not for those below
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
        tail="lower",
        **solver_kwargs,
    ):
        if not (np.isfinite(xi) and np.isfinite(xJ).all()):
            return np.nan
        sign = 1 if tail == "lower" else -1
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
                    bracket = w**-3 - 1 / w + c / z
                    return sps.norm.cdf(sign * w) - sign * sps.norm.pdf(w) * bracket
            w, tau_i, sigma = self._conditional_terms(xfull, i, J, tau0, **solver_kwargs)
            if delta is None:
                u = tau_i * sigma
            elif correction == 1:
                u = -np.expm1(-tau_i * delta) / delta * sigma
            else:
                u = 2 * np.sinh(tau_i * delta / 2) / delta * sigma
            with np.errstate(divide="ignore", invalid="ignore"):
                if backend == "BN":
                    return sps.norm.cdf(sign * (w + np.log(u / w) / w))
                return sps.norm.cdf(sign * w) + sign * sps.norm.pdf(w) * (1 / w - 1 / u)

        # Interpolate near the singular point x_i = K_i'(tau_0), where tau_hat_i = 0
        center = float(self.cgf.dK(tau0)[i])
        H0 = np.asarray(self.cgf.d2K(tau0))
        h = self._conditional_singular_width / np.sqrt(np.linalg.inv(H0)[i, i])
        for _ in range(30):
            if not abs(xi - center) < h:
                break
            offsets = h * np.array([-4.0, -2.0, 2.0, 4.0])
            values = [point(center + v) for v in offsets]
            if np.isfinite(values).all():
                return np.polyval(np.polyfit(offsets, values, deg=3), xi - center)
            # A node is outside the support, which can be narrow compared with the standard
            # deviation of a very skewed variable
            h /= 2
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
            approx, i, given, solver_kwargs = self._resolve_given(given, i, solver_kwargs)
            if approx is not self:
                return approx.conditional_pdf(
                    x, given, i, normalize_pdf, fillna, order, **solver_kwargs
                )
        solver_kwargs = self._conditional_start(solver_kwargs)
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

        Where the formula leaves :math:`[0,1]`, the value of :meth:`conditional_cdf` is that of
        ``backend="BN"``. If the search meets such a point there is a ``RuntimeWarning``: the
        quantile is not reliable then, or not found.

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
            approx, i, given, solver_kwargs = self._resolve_given(given, i, solver_kwargs)
            if approx is not self:
                return approx.conditional_ppf(
                    q, given, i, backend, fillna, xtol, delta, correction, **solver_kwargs
                )
        solver_kwargs = self._conditional_start(solver_kwargs)
        i = 0 if i is None else i
        if isinstance(i, (list, tuple, np.ndarray)):
            raise ValueError("conditional_ppf needs a single variable of interest")
        backend = "Skovgaard" if backend is None else backend
        if backend not in ("Skovgaard", "BN", "Kolassa"):
            raise ValueError(f"Unknown backend {backend!r}, use 'Skovgaard', 'BN' or 'Kolassa'")
        correction = _check_correction(correction, delta)
        if delta is not None and not delta > 0:
            raise ValueError("delta must be positive")
        if backend == "Kolassa" and correction == 1:
            raise NotImplementedError("correction=1 requires backend='Skovgaard' or 'BN'")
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
        formulas = []  # the values met in the searches

        def cdf_at(v, xJ, *args, **kwargs):
            value, formula = self._possible_conditional_cdf_at(
                v, xJ, i, J, backend, *args, **kwargs, **solver_kwargs
            )
            formulas.append(formula)
            return value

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
                    F = cdf_at(v, xJ, delta=delta, correction=correction, tau0=tau0)
                    return F if np.isfinite(F) else float(v > center)

                n0 = int(np.ceil((center - origin) / delta))
                n = _smallest_index_reaching(G, qq, n0, max(1, int(sd / delta)))
                y[k] = origin + n * delta
                continue

            def F(v, xJ=xJ, tau0=tau0):
                return cdf_at(v, xJ, tau0=tau0)

            y[k] = _solve_increasing(F, qq, center, sd, xtol=xtol)
        formulas = np.array(formulas, dtype=float)
        if np.any((formulas < -1e-6) | (formulas > 1 + 1e-6)):
            warnings.warn(
                "The approximation of the conditional cdf leaves [0, 1] at some points near a "
                f"quantile, e.g., {formulas[np.nanargmax(np.abs(formulas - 0.5))]:.4g}. The "
                "quantile is not reliable",
                RuntimeWarning,
                stacklevel=2,
            )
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
        if x is None and t is None:
            raise ValueError("either x or t should be specified")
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
        :meth:`UnivariateSaddlePointApprox.expected_shortfall` of :math:`L` with
        ``backend="Martin"`` at the same order (the default there is ``"BW"`` at order 1).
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

    def _at_support_boundary(self, x, t):
        r"""
        Whether the solution(s) ``t`` of the saddle point equation at ``x`` have diverged: one
        boolean for each point.

        On the boundary of the convex hull of the support there is no solution: :math:`K'(t)`
        tends to :math:`x` as :math:`t` runs off to infinity in some direction, and the solver
        stops where the difference drops below its tolerance, or below rounding. A small
        :math:`K''(t)` does not tell this from a genuine solution far in a tail. Moving on by a
        tenth does: at a genuine solution :math:`K'(t)` then moves away from :math:`x`, about as
        far as :math:`K''(t)` predicts. On the boundary it comes closer, although the density
        changes, or it is stuck in rounding. The directions tried are those in which the variance
        has nearly vanished, separately and together.
        """
        x, t = np.asarray(x, dtype=float), np.asarray(t, dtype=float)
        if t.ndim == 2:
            x = np.broadcast_to(x, t.shape)
            return np.array([self._at_support_boundary(xx, tt) for xx, tt in zip(x, t)], bool)
        if not (np.isfinite(t).all() and np.isfinite(x).all()):
            return False
        V = np.asarray(self.cgf.d2K0, dtype=float)
        H = np.asarray(self.cgf.d2K(t), dtype=float)
        logdet = _logdet_covariance(H)
        if np.isnan(logdet) or np.isnan(_logdet_covariance(V)):
            return False
        # In the coordinates of uncorrelated variables with unit variance, C^{-1} X
        C = np.linalg.cholesky(V)
        eig, U = np.linalg.eigh(np.linalg.solve(C, np.linalg.solve(C, H).T))
        small = eig < self._vanishing_eigenvalue
        if not small.any():
            return False
        eig, U = eig[small], U[:, small]
        to_u = np.linalg.solve(C.T, U).T
        s = U.T @ (C.T @ t) / 10
        # One row for each direction, and one for all of them together
        moves = np.vstack([np.diag(s), s])

        def residual(tt):
            return np.abs(to_u @ (np.asarray(self.cgf.dK(tt), dtype=float) - x))

        # Rounding of K'(t), which is close to x
        noise = np.abs(to_u) @ (8 * np.finfo(float).eps * np.abs(x))
        start = np.maximum(2 * residual(t), noise)
        for move in moves:
            moved, further = move != 0, t + move @ to_u
            with np.errstate(all="ignore"):
                dist = residual(further)[moved]
                closer = np.all(dist <= start[moved])
                predicted = np.abs(eig * move)[moved]
                stuck = np.all((dist <= predicted / 10) & (predicted > 2 * start[moved]))
                if not moved.any() or not (closer or stuck):
                    continue
                change = _logdet_covariance(self.cgf.d2K(further)) - logdet
            # NaN: the variance has vanished altogether
            if stuck or not abs(change) <= 0.1:
                return True
        return False

    # Only directions in which the variance has dropped below this fraction of that at t=0 are
    # examined by _at_support_boundary. The solvers stop at about 1e-8.
    _vanishing_eigenvalue = 1e-4

    @type_wrapper(xloc=1)
    def _spapprox_pdf(self, x, t, fillna=np.nan):
        with np.errstate(over="ignore", invalid="ignore"):
            # One exponential, as the determinant alone can over- or underflow
            retval = np.exp(self._spapprox_logpdf(x, t))
        return np.where(np.isnan(retval), fillna, retval)

    def _spapprox_logpdf(self, x, t):
        t = np.asanyarray(t)
        logdet = _logdet_covariance(self.cgf.d2K(t, fillna=np.nan))
        with np.errstate(over="ignore", invalid="ignore"):
            return (
                self.cgf.K(t)
                - np.multiply(t, x).sum(axis=-1)
                - (self.dim * np.log(2 * np.pi) + logdet) / 2
            )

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

    def _integrate_pdf(self, order=1, tol=1e-7):
        r"""
        Integral of the unnormalized pdf of the given order. Over :math:`t`, with Jacobian
        :math:`\det K''(t)`, the integrand is

        .. math::
            (2\pi)^{-d/2}\sqrt{\det K''(t)}\exp\big(K(t)-t^\top K'(t)\big).

        With :math:`K''(0)=CC^\top` and :math:`t=C^{-\top}s`, :math:`s` is the argument of the
        cgf of the uncorrelated variables :math:`C^{-1}X`, so that a box in :math:`s` fits the
        mass under strong dependence, too. With :math:`s_i=\sinh v_i` the box also reaches far
        into slowly decaying tails. It grows by slabs until these add less than ``tol``, relative
        to the integral. The step of the trapezoidal rule in :math:`v` is then halved until the
        integral changes by less than ``1e-3``, or the grid has too many points. For a smooth
        function that vanishes at the ends halving the step about squares the error, so that the
        last value is then much better than that.

        The second-order correction diverges towards the atoms at the ends of a bounded support.
        Where it exceeds one half, the first-order density is used, as in one dimension.
        """
        dim = self.dim
        # The integral does not depend on the location, but t * loc loses digits for a large t
        cgf = self.cgf - self.cgf.loc
        cov = np.asarray(cgf.d2K0, dtype=float)
        if np.isnan(_logdet_covariance(cov)):
            raise ValueError(
                "The density cannot be normalized: the covariance matrix K''(0) is not finite and "
                "positive definite. Use normalize_pdf=False"
            )
        C = np.linalg.cholesky(cov)
        to_t = np.linalg.inv(C)
        scale = np.exp(-dim * np.log(2 * np.pi) / 2 + np.linalg.slogdet(to_t)[1])
        # The fourth cumulants of the second order are slow, about 0.5 ms per point
        chunk, max_points = (100_000, 1_000_000) if order == 1 else (10_000, 50_000)
        peak = np.exp(np.linalg.slogdet(C)[1])  # the integrand at zero, without the scale

        def box_sum(axes, order=1):
            """Sum of the integrand over the tensor grid of ``axes``."""
            shape = tuple(len(ax) for ax in axes)
            size, total = int(np.prod(shape)), 0.0
            for start in range(0, size, chunk):
                index = np.unravel_index(np.arange(start, min(start + chunk, size)), shape)
                v = np.stack([ax[k] for ax, k in zip(axes, index)], axis=-1)
                t = np.sinh(v) @ to_t
                with np.errstate(all="ignore"):
                    x = np.asarray(cgf.dK(t), dtype=float)
                    exponent = np.asarray(cgf.K(t), dtype=float) - np.sum(t * x, axis=-1)
                    exponent += _logdet_covariance(cgf.d2K(t)) / 2
                    y = np.exp(exponent) * np.prod(np.cosh(v), axis=-1)
                    # NaN outside the domain
                    y = np.where(np.isfinite(y), y, 0.0)
                    bulk = y > 1e-7 * peak
                    if order == 2 and np.any(bulk):
                        correction = self._second_order_correction(t[bulk])
                        y[bulk] *= np.where(np.abs(correction) <= 0.5, 1 + correction, 1.0)
                total += float(np.sum(y))
            return total

        # The box on a coarse grid of step h, by its first and last multiples of h
        h, limit = 0.5, 300
        box = np.array([[-3, 3]] * dim)

        def axes(box):
            return [h * np.arange(lo, hi + 1) for lo, hi in box]

        total, grown = box_sum(axes(box)), True
        while grown:
            grown = False
            for i, side in np.ndindex(dim, 2):
                while abs(box[i, side]) < limit:
                    slab = box.copy()
                    edge = box[i, side]
                    slab[i] = (edge + 1, edge + 2) if side else (edge - 2, edge - 1)
                    mass = box_sum(axes(slab))
                    total += mass
                    box[i, side] += 2 if side else -2
                    if not abs(mass) > tol * abs(total):
                        break
                    grown = True
        val, change = (total if order == 1 else box_sum(axes(box), order)) * h**dim, np.inf
        while change > 1e-3:
            points = np.prod(2.0 * (box[:, 1] - box[:, 0]) + 1)
            # Refine at least once if at all possible, to know the error
            if points > (max_points if np.isfinite(change) else 4_000_000):
                break
            box, h, previous = 2 * box, h / 2, val
            val = box_sum(axes(box), order) * h**dim
            change = abs(val - previous) / abs(val) if val else 0.0
        val *= scale
        if not (np.isfinite(val) and val > 0):
            raise ValueError(
                f"The density cannot be normalized: its integral is {val}. Check that K and its "
                "derivatives are finite on the domain of the cgf, also at t=0, or use "
                "normalize_pdf=False"
            )
        if change > 1e-2:
            warnings.warn(
                "The normalization of the density may be inaccurate: "
                + (
                    f"the last refinement of the grid changed it by {change:.1e}, relatively"
                    if np.isfinite(change)
                    else "the dimension is too high to refine the grid"
                ),
                RuntimeWarning,
                stacklevel=2,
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

    def _second_order_factor(self, t):
        """The factor of the second-order density, see :meth:`pdf`."""
        return 1 + self._second_order_correction(t)

    def logpdf(
        self, x=None, t=None, normalize_pdf=True, fillna=np.nan, order=1, **solver_kwargs
    ):
        if x is not None and t is None:
            t = np.array(self._dK_inv(x, **solver_kwargs), dtype=float)
            t[self._at_support_boundary(x, t)] = np.nan
        return super().logpdf(x=x, t=t, normalize_pdf=normalize_pdf, fillna=fillna, order=order)

    logpdf.__doc__ = SaddlePointApprox.logpdf.__doc__

    def pdf(self, x=None, t=None, normalize_pdf=True, fillna=np.nan, order=1, **solver_kwargs):
        r"""
        Saddle point approximation of the probability density function, see
        :meth:`SaddlePointApprox.pdf`,

        .. math::
            \hat f(x) = \frac{\exp\left(K(t) - t^\top x\right)}{(2\pi)^{d/2}
            \sqrt{\det K''(t)}},

        where :math:`t` solves the saddle point equation :math:`K'(t)=x`. On the boundary of the
        convex hull of the support, e.g., where a binomial component is 0, it has no solution, and
        ``fillna`` is returned.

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
        if x is not None and t is None:
            t = np.array(self._dK_inv(x, **solver_kwargs), dtype=float)
            t[self._at_support_boundary(x, t)] = np.nan
        if order == 1:
            return super().pdf(x=x, t=t, normalize_pdf=normalize_pdf, fillna=fillna)
        if x is None and t is None:
            raise ValueError("either x or t should be specified")
        if x is None:
            x = self.cgf.dK(t)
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
        if x is None and t is None:
            raise ValueError("either x or t should be specified")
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
        :meth:`cdf` approximates this tail probability directly; inclusion-exclusion over lower
        orthants would cancel badly far in the upper tail. There ``"KL"`` and ``"Kolassa"``
        keep their relative accuracy, but ``"Wang"`` does not: for a bivariate gamma with shapes
        (2, 1, 3) it is 1.04 times the exact probability at (6, 9), 1.35 times at (10, 14) and
        4.6 times at (15, 20), where the others are within 7%. For a lattice, :math:`-\mathbf{x}` lies on the lattice of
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
        proportional to :math:`\prod_{k\neq j}z_k^2`, and the remaining ones recursively. An
        order with a nested minimizer close to the boundary of the domain is inaccurate, and
        gets less weight, see :meth:`spapprox.kl._KLOrder.reliability`.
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
        a lattice, ``x`` is the continuity corrected point. By Lugannani-Rice, also for a skewed
        variable, as the joint terms are of that kind and their errors partly cancel.
        """
        if self.delta is None or self.delta[i] == 0:
            return self[i].cdf(x=x, t=t, backend="LR", **solver_kwargs)
        d = self.delta[i]
        return self[i].cdf(x=x - d / 2, delta=d, backend="LR", **solver_kwargs)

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

        The formula above needs :math:`K(\mathbf{s_0})`, the reversed one
        :math:`K(\mathbf{t_0})`. If only one of them is finite, that order is used, whatever the
        rule says, with a ``RuntimeWarning``: the result can be far off, e.g., 0.304 for an exact
        probability of 0.406. The other backends do not have this problem.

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

    def _inner_order(self, x, t):
        """
        The index of the variable to integrate over first: the one with the smaller
        :math:`\\tilde w_0`, see :meth:`_wang_cdf`. If the cgf is infinite at the projection of
        ``t`` that one order needs, the other one is used, with a warning.
        """
        w0 = [self._inner_w0(x, t, i) for i in (0, 1)]
        if np.isfinite(w0[0]) != np.isfinite(w0[1]):
            warnings.warn(
                'backend="Wang" can integrate in one order only, as the cgf is infinite at a '
                "projection of the saddle point on an axis. The other order may be the accurate "
                'one, so the cdf can be far off; use backend="KL" or "Kolassa" instead',
                RuntimeWarning,
                stacklevel=2,
            )
            return 0 if np.isfinite(w0[0]) else 1
        return 1 if w0[1] <= w0[0] else 0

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
            inner = self._inner_order(x, t)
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
            F(\mathbf{x}) \approx \frac{z_2^2q_{12}F_{12}(\mathbf{x})
                + z_1^2q_{21}F_{21}(\mathbf{x})}{z_2^2q_{12}+z_1^2q_{21}},
                \quad z_j = t_j\sqrt{K''_{jj}(\mathbf{0})},

        which is continuous, and does not depend on the order of the variables. The
        order of the error is the same as for either order.

        :math:`F_{12}` evaluates :math:`K` at :math:`(t_1,0)` and :math:`F_{21}` at
        :math:`(0,t_2)`, where :math:`K` can be infinite although it is finite at :math:`t`,
        e.g., for a compound sum with a negative binomial count. Then the other order is used
        alone; if neither exists the result is NaN. If the point is inside the domain, but
        close to its boundary, the order has a value, but an inaccurate one. The variance
        blows up there, so that order gets less weight by the factor

        .. math::
            q_{12} = \min\left(1, \frac{K_{11}(\hat\tau)}{K_{11}(\hat\tau_1, 0)}\right)^3,\quad
            q_{21} = \min\left(1, \frac{K_{22}(\hat\tau)}{K_{22}(0, \hat\tau_2)}\right)^3,

        which vanishes at the boundary, and is 1 for the normal distribution and for
        independent components. The power is empirical, see
        :func:`spapprox.kl._order_reliability`.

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
        vals, weights, q = [], [], []
        H = self.cgf.d2K(t)

        def reliability(i):
            ti = np.zeros(2)
            ti[i] = t[i]
            return _order_reliability(self.cgf.d2K(ti)[i, i], H[i, i])

        if w > 0:
            vals.append(self._kl_cdf_ordered(x, t, **solver_kwargs))
            weights.append(w)
            q.append(reliability(0))
        if w < 1:
            vals.append(self._kl_swapped()._kl_cdf_ordered(x[::-1], t[::-1], **solver_kwargs))
            weights.append(1 - w)
            q.append(reliability(1))
        # An order that needs K outside its domain is NaN: leave it out
        ok = ~np.isnan(vals)
        if not ok.any():
            return np.nan
        # An order close to the boundary of its domain is inaccurate: less weight
        vals, weights, q = np.array(vals)[ok], np.array(weights)[ok], np.array(q)[ok]
        if (weights * q).sum() > 0:
            weights = weights * q
        return vals @ weights / weights.sum()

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
        try:
            T, T1, T2, T11, T12, T111, T112 = _bvn_tail_derivatives(b, c, logscale=logC)
        except np.linalg.LinAlgError:
            # (t_1, 0) is on the boundary of the domain up to rounding: c is so large that A is
            # numerically singular. As outside the domain, the order is left out
            return np.nan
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


def _negate(v):
    """``-v`` for an array-like ``v``, keeping pandas containers; ``None`` stays ``None``."""
    if v is None or isinstance(v, (np.ndarray, pd.Series, pd.DataFrame)):
        return v if v is None else -v
    return -np.asarray(v, dtype=float)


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
