"""Saddle point approximations of ruin probabilities."""

import numpy as np
import scipy.stats as sps

from ..cgf_base import _compound, _ruin_kappa, _ruin_maximum_cgf, _ruin_time_cgf
from ..cgfs import (
    UnivariateCumulantGeneratingFunction,
    equilibrium,
    mixture,
    negative_binomial,
    norm,
    poisson,
)
from ..util import PandasWrapper, type_wrapper
from .base import _check_order
from .multivariate import BivariateSaddlePointApprox
from .univariate import UnivariateSaddlePointApprox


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
        \psi(u) = \rho\,\hat P(Z>u\mid N>0),

    with :math:`\hat P` the saddle point approximation of the upper tail of the compound sum
    given :math:`N>0`, see :func:`~spapprox.compound` with ``given_positive=True``.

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

        **Finite horizon** (``backend="Seal"``, the default). Let :math:`X_s=S_s-cs-\sigma W_s`
        be the claim surplus at time :math:`s` (claims less premiums less the Brownian part),
        :math:`f_s` its density and :math:`X_s^-=\max(-X_s,0)`. Then

        .. math::
            \psi(u,t) = P(X_t>u) + \int_0^t f_{t-s}(u)\,\frac{E[X_s^-]}{s}\,ds,

        exactly. Reverse time, so that :math:`\psi(u,t)` becomes the probability that the
        reversed capital ends more than :math:`u` below its running maximum, and apply
        Kendall's identity for the time the maximum first passes a level (Borovkov and Burq,
        2001). For :math:`\sigma=0` this is Seal's formula (Asmussen and Albrecher, 2010,
        chapter V). Each term is a distribution at a fixed time, which a saddle point
        approximates well, unlike the time of ruin itself. The approximation splits
        :math:`X_s` on the number of claims: without a claim it is exactly normal (a point mass
        for :math:`\sigma=0`), with at least one it is the saddle point approximation of
        :func:`~spapprox.compound` with ``given_positive=True``. The integral uses ``nodes``
        Gauss-Legendre nodes on each half of :math:`[0,t]`. See ``docs/ruin_seal_plan.md``.

        Against the exact :math:`\psi(u,t)` for exponential claims (mean 1,
        :math:`\lambda=0.7`, :math:`c=1`, :math:`\sigma=0`), for :math:`t` from 1 to 100, the
        largest relative errors are:

        ============  ===========  ===========
        :math:`u`     order 1      order 2
        ============  ===========  ===========
        0.5           +6.2%        -0.6%
        1             +6.1%        -0.5%
        3             +5.2%        +0.3%
        10            +4.4%        +0.4%
        ============  ===========  ===========

        With diffusion (:math:`\lambda=1`, :math:`c=1.1`, :math:`\sigma=0.5`, :math:`u` from
        0.5 to 10) ``order=2`` is within 1% and ``order=1`` within 3.5%; for gamma claims within
        0.6% and 5%. The largest errors are at short horizons and small capital. About 5 s per
        distinct ``t`` (values of ``u`` with the same ``t`` share the work).

        ``backend="Skovgaard"`` is the method of Gatto and Baumgartner (2016): treat the
        capital as a variable :math:`X`, so that :math:`\nu(ds,dx)=P_x(T\in ds)\,dx` is a joint
        (defective) distribution of :math:`(T,X)`, and :math:`\psi(u,t)=\psi(u)\,
        P_\nu(T\le t\mid X=u)`, a conditional cdf by Skovgaard's formula,
        :meth:`BivariateSaddlePointApprox.conditional_cdf`. With :math:`r(a)` the smaller root
        of :math:`\kappa(r)=-a`, the fluctuation identity for spectrally negative Lévy
        processes (Kyprianou, 2014, Theorem 8.1) gives the transform

        .. math::
            \int\!\!\int e^{as+bx}\,\nu(ds,dx) = \frac{h[b,r(a)]}{-\kappa[b,r(a)]},

        with :math:`f[b,r]=(f(b)-f(r))/(b-r)` the divided difference, normalized by
        :math:`\int\psi=(\lambda E[Y^2]+\sigma^2)/(2(c-\lambda\mu))`. It is accurate for large
        capital only: in the case above it is off by +19% / -35% (order 1 / 2) at
        :math:`u=0.5`, +8% / -7% at :math:`u=3` and +4% / -1.8% at :math:`u=10`, and with
        diffusion by 24-34% for :math:`u\le3`. The time of ruin itself is the difficulty: the
        Lugannani-Rice formula applied to its exact transform for fixed :math:`u` gives the
        same errors.

        Parameters
        ----------
        u : array_like
            Initial capital. :math:`\psi(u)=1` for :math:`u<0`; :math:`\psi(0)=\rho` for
            :math:`\sigma=0` and 1 for :math:`\sigma>0`.
        t : array_like, optional
            Time horizon, broadcast against ``u``. Default ``None``: infinite.
            :math:`\psi(u,t)=0` for :math:`t\le0`. With ``backend="Skovgaard"``, :math:`u=0`
            and :math:`\sigma=0` give NaN.
        fillna : float, optional
            Replaces NaNs, see :meth:`UnivariateSaddlePointApprox.cdf`.
        **kwargs
            Passed to :meth:`UnivariateSaddlePointApprox.cdf`, e.g., ``backend`` or ``order``,
            but not ``tail``: :math:`\psi` is an upper tail, and computed as one, so that it
            keeps its relative accuracy for large ``u``.
            With ``t``: ``order`` (2 is recommended, about 1.3 times the cost); ``backend``,
            ``"Seal"`` (default) or ``"Skovgaard"``, where ``order=2`` uses the second-order
            conditional approximation of Kolassa (1996); and ``nodes``, the number of
            quadrature nodes on each half of :math:`[0,t]` for ``"Seal"``, default 20.

        Returns
        -------
        array_like
            :math:`\psi(u)` or :math:`\psi(u,t)`.

        Examples
        --------
        >>> import spapprox as spa
        >>> ruin = spa.RuinProbability(spa.exponential(), intensity=0.7, premium=1)
        >>> round(float(ruin.psi(10.0, t=30.0)), 4)  # exact 0.02405
        0.0244
        >>> round(float(ruin.psi(10.0, t=30.0, order=2)), 5)
        0.02405

        References
        ----------
        [1] Gatto, Baumgartner (2016) - Saddlepoint approximations to the probability of ruin
            in finite time for the compound Poisson risk process perturbed by diffusion
        [2] Kyprianou (2014) - Fluctuations of Lévy Processes with Applications, Theorem 8.1
        [3] Asmussen, Albrecher (2010) - Ruin Probabilities, chapter V
        [4] Kolassa (1996) - Higher-order approximations to conditional distribution functions
        [5] Borovkov, Burq (2001) - Kendall's identity for the first crossing time revisited,
            Electron. Commun. Probab. 6
        """
        if "tail" in kwargs:
            raise TypeError("psi() does not accept 'tail': a ruin probability is an upper tail")
        if t is not None:
            return self._psi_finite(u, t, fillna=fillna, **kwargs)
        u = np.asarray(u, dtype=float)
        at0 = 1.0 if self.diffusion > 0 else self.rho
        out = np.where(u < 0, 1.0, at0)
        pos = u > 0
        if np.any(pos):
            sf = np.asarray(self.approx.cdf(x=u[pos], tail="upper", **kwargs), dtype=float)
            out[pos] = at0 * sf
        return np.where(np.isnan(out), fillna, out)

    def _psi_finite(self, u, t, fillna=np.nan, order=1, backend="Seal", nodes=20):
        r""":meth:`psi` with a finite horizon ``t``."""
        _check_order(order)
        if backend not in ("Seal", "Skovgaard"):
            raise ValueError(f"backend should be 'Seal' or 'Skovgaard', got {backend!r}")
        nodes = int(nodes)
        if nodes < 1:
            raise ValueError(f"nodes should be a positive integer, got {nodes}")
        u, t = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(t, dtype=float))
        out = np.where(u < 0, 1.0, np.nan)
        out = np.where((u >= 0) & (t <= 0), 0.0, out)
        if self.diffusion > 0:
            out = np.where((u == 0) & (t > 0), 1.0, out)
        if backend == "Seal":
            todo = (u >= 0) & (t > 0) & np.isnan(out)
        else:
            todo = (u > 0) & (t > 0)
        if np.any(todo):
            out = out.copy()
            if backend == "Seal":
                out[todo] = self._psi_seal(u[todo], t[todo], order, nodes)
            else:
                out[todo] = self._psi_skovgaard(u[todo], t[todo], order)
        return np.where(np.isnan(out), fillna, out)

    def _psi_skovgaard(self, u, t, order):
        r""":math:`\psi(u)P_\nu(T\le t\mid X=u)` by Skovgaard's conditional cdf."""
        if not hasattr(self, "_time_approx_cache"):
            cgf, _ = _ruin_time_cgf(self.claims, self.intensity, self.premium, self.diffusion)
            self._time_approx_cache = BivariateSaddlePointApprox(cgf)
        approx = self._time_approx_cache
        backend = "Kolassa" if order == 2 else "Skovgaard"
        psi_u = np.asarray(self.psi(u, order=order), dtype=float)
        cond = np.array(
            [
                approx.conditional_cdf(float(tt), given={1: float(uu)}, backend=backend)
                for uu, tt in zip(u, t)
            ],
            dtype=float,
        )
        return psi_u * np.clip(cond, 0.0, 1.0)

    def _psi_seal(self, u, t, order, nodes):
        r"""
        :math:`\psi(u,t)=P(X_t>u)+\int_0^tf_{t-s}(u)E[X_s^-]/s\,ds`, see :meth:`psi`, by
        Gauss-Legendre rules on two halves. On :math:`s\le t/2`, :math:`s=(t/2)w^2` removes
        the :math:`s^{-1/2}` singularity of :math:`E[X_s^-]/s` (:math:`\sigma>0`). On
        :math:`\tau=t-s\le t/2`, :math:`\tau=e^z` with :math:`z` over 14 units: the density
        :math:`f_\tau(u)` lives on :math:`\tau` of a few times :math:`u/(c-\lambda\mu)`,
        however long the horizon, and vanishes as :math:`\tau\to0` (it needs a claim). One
        pass per distinct ``t``.
        """
        x, wx = np.polynomial.legendre.leggauss(nodes)
        x, wx = (x + 1) / 2, wx / 2
        out = np.empty_like(u)
        for tt in np.unique(t):
            sel = t == tt
            uu = u[sel]
            half = tt / 2
            total = _SurplusAtTime(self, tt).tail(uu, order)
            # s = half * x^2, ds = 2 half x dx
            for xi, wi in zip(x, wx):
                s = half * xi**2
                neg = _SurplusAtTime(self, s).negative_part(order)
                dens = _SurplusAtTime(self, tt - s).pdf(uu, order)
                total = total + wi * 2 * half * xi * dens * neg / s
            # tau = exp(z), z in [log(half) - 14, log(half)], dtau = tau dz
            for xi, wi in zip(x, wx):
                tau = half * np.exp(14.0 * (xi - 1))
                neg = _SurplusAtTime(self, tt - tau).negative_part(order)
                dens = _SurplusAtTime(self, tau).pdf(uu, order)
                total = total + wi * 14.0 * tau * dens * neg / (tt - tau)
            out[sel] = total
        return np.clip(out, 0.0, 1.0)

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
        exact derivative of ``psi(u, backend="LR")``; the default of :meth:`psi` is more accurate
        for a skewed variable, see :meth:`UnivariateSaddlePointApprox.cdf`. Close to :math:`t=0`, where :math:`u` is near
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


class _SurplusAtTime:
    r"""
    The claim surplus :math:`X_s=S_s-cs-\sigma W_s` at a fixed time :math:`s`, split on the
    number of claims :math:`N_s`: :math:`N_s=0` (probability :math:`p_0=e^{-\lambda s}`) is
    the normal :math:`-cs+\sigma W_s`, exact (a point mass for :math:`\sigma=0`);
    :math:`N_s\ge1` is the saddle point approximation of the compound Poisson sum given a
    claim, plus :math:`\sigma W_s`, shifted by :math:`-cs`. Where :math:`p_0` underflows,
    the plain compound sum. The plain saddle point approximation of :math:`X_s` fails for
    small :math:`\lambda s`, where :math:`X_s` is nearly the point mass plus one claim.
    """

    def __init__(self, ruin, s):
        lam, c, sigma = ruin.intensity, ruin.premium, ruin.diffusion
        self.p0 = float(np.exp(-lam * s))
        self.m = -c * s
        self.sd = sigma * np.sqrt(s)
        if 0 < self.p0 < 1:
            cgf = _compound(poisson(lam * s), ruin.claims, given_positive=True, p0=self.p0)
        else:
            cgf, self.p0 = _compound(poisson(lam * s), ruin.claims), 0.0
        if self.sd > 0:
            cgf = cgf + norm(0, self.sd)
        self.approx = UnivariateSaddlePointApprox(cgf)

    def pdf(self, x, order):
        r"""The density of :math:`X_s` at ``x``, for :math:`x>-cs` if :math:`\sigma=0`."""
        d = np.asarray(self.approx.pdf(x - self.m, normalize_pdf=False, order=order), dtype=float)
        d0 = sps.norm.pdf(x, self.m, self.sd) if self.sd > 0 else 0.0
        return self.p0 * d0 + (1 - self.p0) * d

    def tail(self, x, order):
        r""":math:`P(X_s>x)`, for :math:`x>-cs` if :math:`\sigma=0`."""
        F = np.asarray(self.approx.cdf(x - self.m, order=order), dtype=float)
        t0 = sps.norm.sf(x, self.m, self.sd) if self.sd > 0 else 0.0
        return self.p0 * t0 + (1 - self.p0) * (1 - F)

    def negative_part(self, order):
        r"""
        :math:`E[X_s^-]=-E[X_s;X_s\le0]`. With :math:`X_s=Z+m`, :math:`m=-cs`:
        :math:`E[X_s;X_s\le0]=E[Z;Z\le-m]+mP(Z\le-m)`.
        """
        m, sd = self.m, self.sd
        if sd > 0:
            e0 = -m * sps.norm.cdf(-m / sd) + sd * sps.norm.pdf(m / sd)
        else:
            e0 = -m
        t = self.approx.cgf.dK_inv(-m)
        G = float(self.approx.partial_expectation(t=t, order=order))
        G += m * float(self.approx.cdf(t=t, order=order))
        return self.p0 * e0 + (1 - self.p0) * (-G)
