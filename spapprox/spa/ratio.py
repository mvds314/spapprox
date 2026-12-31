"""
Saddle point approximations of functions of a bivariate random vector: the ratio of its
components, and the marginal after a nonlinear transformation.
"""

import warnings

import numpy as np
import scipy.optimize as spo
import scipy.stats as sps
from scipy.integrate import quad

from ..cgfs import (
    MultivariateCumulantGeneratingFunction,
    multivariate_empirical,
    multivariate_quadratic_form,
    multivariate_sample_mean,
    _rotate_quadratic_forms,
)
from ..util import PandasWrapper
from .multivariate import BivariateSaddlePointApprox
from .univariate import UnivariateSaddlePointApprox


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


def _adaptive_gauss(f, a, b, atol=1e-10, rtol=1e-8, max_depth=20, regime=None):
    """
    Integral of the vectorized ``f`` over ``[a, b]``: Gauss-Legendre with 20 nodes, the error
    estimated from 12 nodes, on halves of the interval where that error is too large.

    ``f`` may jump where the vectorized boolean ``regime`` changes, or diverge on one side of that
    point as the inverse square root of the distance. The interval is then split there: halving
    it around such a point converges slowly, and goes on until ``max_depth``.
    """
    (x, w), (x0, w0) = _GAUSS
    half = (b - a) / 2
    values = f(a + half * (1 + np.r_[x, x0]))
    value = half * (w @ values[: x.size])
    error = abs(value - half * (w0 @ values[x.size :]))
    if not error > max(atol, rtol * abs(value)) or max_depth == 0:
        return float(value)
    cuts = [] if regime is None else _regime_changes(regime, a, b)
    if not cuts:
        m = a + half
        return sum(
            _adaptive_gauss(f, c, d, atol / 2, rtol, max_depth - 1, regime)
            for c, d in ((a, m), (m, b))
        )

    def from_cut(cut, end):
        # With x = cut + (end - cut) v^2 the integrand is smooth in v. The tolerance is larger and
        # the depth smaller, as rounding errors in the location of a singularity, above all of
        # numerical derivatives of g, matter close to it
        width = end - cut
        return _adaptive_gauss(
            lambda v: 2 * abs(width) * v * f(cut + width * v**2),
            0.0,
            1.0,
            max(atol, 1e-6),
            rtol,
            min(max_depth - 1, 8),
        )

    middle = [(c + d) / 2 for c, d in zip(cuts, cuts[1:])]
    return sum(
        from_cut(cut, end)
        for cut, lower, upper in zip(cuts, [a, *middle], [*middle, b])
        for end in (lower, upper)
    )


def _regime_changes(regime, a, b, xtol=1e-11):
    """The points in ``(a, b)`` where ``regime`` changes, by bisection between the Gauss nodes,
    up to ``xtol`` times the width of the interval."""
    x = a + (b - a) / 2 * (1 + _GAUSS[0][0])
    values = regime(x)
    cuts = []
    for i in np.flatnonzero(values[1:] != values[:-1]):
        lower, upper = x[i], x[i + 1]
        while upper - lower > xtol * (b - a):
            m = (lower + upper) / 2
            if not lower < m < upper:
                break
            if regime(np.array([m]))[0] == values[i]:
                lower = m
            else:
                upper = m
        cuts.append(float(lower + (upper - lower) / 2))
    return cuts


_GAUSS = tuple(np.polynomial.legendre.leggauss(n) for n in (20, 12))


def _outward_masses(
    f, center, scale, support=(-np.inf, np.inf), rtol=1e-9, max_panels=200, regime=None
):
    r"""
    Integrals of a density ``f`` over panels that double in width outwards from ``center``.

    Each side stops at the end of the support, or at the first panel whose mass is below
    ``rtol`` times the total so far. Points far in the tail, where ``f`` can be slow or
    impossible to evaluate, are thus not visited, unlike in a quadrature over the whole line.
    The masses of the panels in a power tail decrease by a constant factor; once they do, the
    rest of the tail is the sum of a geometric series. Towards a finite end of the support at
    which the density vanishes fast, the panels halve in width instead, for the same reason.

    Parameters
    ----------
    f : callable
        The density at a 1-d array.
    center : float
        Where to start, near the bulk of the mass and inside the support.
    scale : float
        Width of the first panel on either side, about a standard deviation.
    support : tuple of float, optional
        Where the density lives.
    rtol : float, optional
        Relative mass of a panel at which to stop.
    max_panels : int, optional
        Bound on the number of panels on one side.
    regime : callable, optional
        Boolean at a 1-d array, where ``f`` can jump if it changes, see :func:`_adaptive_gauss`.

    Returns
    -------
    tuple of array
        The increasing edges of the panels, infinite for the rest of a power tail, and the
        mass of each panel. A ``nan`` mass stops its side.
    """
    sides, total = [], 0.0
    for direction, end in ((-1, support[0]), (1, support[1])):
        a, width, side, factor = float(center), scale, [], np.nan
        for _ in range(max_panels):
            if direction * (end - a) <= 0:
                break
            b = center + direction * width
            if direction * (end - b) < 0:
                b = float(end)
                m = (a + b) / 2
                f_a, f_m = f(np.array([a, m]))
                if f_m < 0.1 * f_a:
                    b = m
                    # The rest if the density vanishes as a power, or faster
                    rest = f_a * abs(end - a) / (1 + np.log2(f_a / f_m)) if f_m > 0 else 0.0
                    if rest < rtol * total:
                        side.append((float(end), rest))
                        break
            mass = _adaptive_gauss(f, min(a, b), max(a, b), regime=regime)
            side.append((b, mass))
            total += mass
            if not abs(mass) > rtol * abs(total):
                break
            if np.isinf(end) and len(side) > 1 and side[-2][1] > mass > 0:
                previous, factor = factor, mass / side[-2][1]
                rest = mass * factor / (1 - factor)
                # The error of the factor, amplified by the sum of the series
                if abs(factor - previous) * rest / (factor * (1 - factor)) < rtol * total / 10:
                    side.append((direction * np.inf, rest))
                    total += rest
                    break
            a, width = b, 2 * width
        sides.append(side)
    left, right = sides
    edges = [b for b, _ in left[::-1]] + [float(center)] + [b for b, _ in right]
    return np.array(edges), np.array([m for _, m in left[::-1]] + [m for _, m in right])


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

    @staticmethod
    def _sign_probs(cgf, t0, backend):
        r"""
        :math:`P(V<0)` and :math:`P(V>0)` for a variable :math:`V` with saddle point ``t0`` at
        zero, each computed as a tail, so that a small one keeps its relative accuracy.
        """
        if np.isfinite(t0):
            approx = UnivariateSaddlePointApprox(cgf)
            return tuple(
                float(approx.cdf(t=t0, backend=backend, tail=tail)) for tail in ("lower", "upper")
            )
        # Zero lies outside the support of V, so V has the sign of its mean
        return (1.0, 0.0) if cgf.dK0 < 0 else (0.0, 1.0)

    def _probs_Y(self, backend):
        r""":math:`P(Y<0)` and :math:`P(Y>0)`."""
        key = f"_probs_Y_{backend}_cache"
        if not hasattr(self, key):
            if self.definite_pair is not None and np.isinf(self.definite_pair[0]):
                # P(X - beta Y < 0) = delta for beta = +inf means P(Y > 0) = delta
                beta, delta = self.definite_pair
                positive = delta == 1 if beta > 0 else delta == 0
                p = (0.0, 1.0) if positive else (1.0, 0.0)
            else:
                Y = self.cgf.ldot(np.array([0.0, 1.0]))
                with np.errstate(all="ignore"):
                    t0 = _increasing_root(lambda t: Y.dK(t, fillna=np.nan))
                p = self._sign_probs(Y, t0, backend)
            setattr(self, key, p)
        return getattr(self, key)

    def _prob_Y_negative(self, backend):
        r""":math:`P(Y<0)`."""
        return self._probs_Y(backend)[0]

    def _definite_tail(self, r, W, Y, tail):
        r"""
        Lemma 1 of [1] for :math:`P(R<r)` or :math:`P(R>r)`, from the pairs ``W`` and ``Y`` of
        :meth:`_sign_probs`, without subtracting from one.

        For :math:`\delta=1`, i.e., :math:`X<\beta Y`, and :math:`r<\beta`, a negative
        :math:`Y` implies a negative :math:`W=X-rY`, so :math:`P(R<r)=P(W<0,Y>0)=
        P(W<0)-P(Y<0)` and :math:`P(R>r)=P(W>0)+P(Y<0)`. For :math:`r>\beta` a positive
        :math:`Y` implies a negative :math:`W`, and :math:`P(R<r)=P(Y>0)+P(W>0)`. The case
        :math:`\delta=0` is that of :math:`(-X,-Y)`, with the same ratio.
        """
        beta, delta = self.definite_pair
        if delta == 0:
            W, Y = W[::-1], Y[::-1]
        (w_neg, w_pos), (y_neg, y_pos) = W, Y

        def difference(a, b, not_a, not_b):  # a - b = not_b - not_a, from the smaller terms
            return a - b if b == 0 or a <= not_b else not_b - not_a

        if r == beta:
            return y_pos if tail == "lower" else y_neg
        if r < beta:
            if tail == "lower":
                return difference(w_neg, y_neg, w_pos, y_pos)
            return w_pos + y_neg
        if tail == "lower":
            return y_pos + w_pos
        return difference(w_neg, y_pos, w_pos, y_neg)

    def _cdf_at(self, r, backend, univariate_backend, tail="lower", **solver_kwargs):
        if np.isnan(r):
            return np.nan
        if np.isinf(r):
            return 1.0 if (r > 0) == (tail == "lower") else 0.0
        W, s0 = self._inner(r)
        probs_W = self._sign_probs(W, s0, univariate_backend)
        probs_Y = self._probs_Y(univariate_backend)
        if self.definite_pair is not None:
            return self._definite_tail(r, probs_W, probs_Y, tail)
        sh, th = self._outer
        WY = BivariateSaddlePointApprox(self.cgf.ldot(self._transform(r)))
        pWY = float(WY.cdf(t=np.array([sh, th + r * sh]), backend=backend, **solver_kwargs))
        if tail == "lower":
            return probs_W[0] + probs_Y[0] - 2 * pWY
        return probs_W[1] - probs_Y[0] + 2 * pWY

    def cdf(
        self,
        r,
        backend="Kolassa",
        univariate_backend="LR",
        fillna=np.nan,
        tail="lower",
        **solver_kwargs,
    ):
        r"""
        Saddle point approximation of :math:`P(R<r)`, or of :math:`P(R>r)`.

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
        tail : str, optional
            ``"lower"`` (default) for :math:`P(R<r)`, or ``"upper"`` for :math:`P(R>r)`. For a
            denominator of one sign, either tail keeps its relative accuracy when it is small,
            where one minus the other is lost to rounding below about 1e-16. For other pairs
            it is a sum of terms that can cancel, with a rounding error of about 1e-16.
        **solver_kwargs
            Passed on to :meth:`BivariateSaddlePointApprox.cdf`, e.g., ``order``. Not accepted
            for a definite pair, which needs no bivariate cdf.
        """
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be either 'lower' or 'upper'")
        if self.definite_pair is not None and solver_kwargs:
            raise TypeError(
                "cdf() of a definite pair uses no bivariate cdf, and does not accept "
                + ", ".join(repr(k) for k in solver_kwargs)
            )
        wrapper = PandasWrapper(r)
        r = np.asarray(r, dtype=float)
        y = np.array(
            [
                self._cdf_at(rr, backend, univariate_backend, tail, **solver_kwargs)
                for rr in r.ravel()
            ],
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
                center = self._center()
                height = self._pdf_at(center)
                # The standard deviation of a normal density of this height. In these units
                # around the center, the quadrature cannot miss a narrow peak far from 0
                scale = 1 / (np.sqrt(2 * np.pi) * height) if height > 0 else 1 + abs(center)

                def f(u):
                    return scale * np.nan_to_num(self._pdf_at(center + scale * u))

                # Split at R = 0, often the end of the support, and close to the center
                cuts = {-np.inf, 0.0, np.inf, -center / scale}
                if abs(center) > 10 * scale:
                    cuts.add(-10.0 * np.sign(center))
                cuts = sorted(cuts)
                val = sum(quad(f, a, b, limit=200)[0] for a, b in zip(cuts, cuts[1:]))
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

    This is the Laplace approximation (``backend="laplace"``) of the integral over :math:`y_2`
    of the saddle point density of :math:`Y`,

    .. math::
        \hat f(y_1) = \int \frac{|\det\partial g/\partial y|}{2\pi\sqrt{\det K''(\hat t)}}
        \exp\big(K(\hat t)-\hat t^\top g(y)\big)\,dy_2, \qquad K'(\hat t)=g(y).

    It needs an integrand with a single peak in :math:`y_2`. With two peaks, as for the
    standard deviation of a sample from a mixture of two normals [1, Section 5], the solution
    of the equations can be the trough between them, or one of the two. So a grid over the
    plausible values of :math:`y_2` is searched for a second peak, at least ``exp(-5)`` times as
    high. Where there is one, the integral is computed numerically instead, with a warning.
    Close to such points the Laplace approximation is poor. ``backend="integrate"`` computes the
    integral at every point, over all peaks: slower, but accurate in these cases. Either can
    still miss a peak much narrower than the spacing of the grid, 40 or 80 points.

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
        :math:`g^{-1}(x)`, the same way; used for :math:`\alpha` and the start of the
        continuation, and by ``backend="integrate"`` to leave out values of :math:`y_2` that
        are not of the form :math:`g^{-1}(x)`, e.g., a negative standard deviation.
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
        self.cgf, self.g, self.g_inv, self.support = cgf, g, g_inv, tuple(support)
        self.dg = dg if dg is not None else self._numerical_dg
        self.d2g = d2g if d2g is not None else self._numerical_d2g
        y0 = np.asarray(g_inv(np.asarray(cgf.dK0, dtype=float)), dtype=float)
        if y0.shape != (2,) or not np.all(np.isfinite(y0)):
            raise ValueError("g_inv(K'(0)) should be a finite vector of length 2")
        self.alpha = float(y0[0])
        # Solved points (y_1, (t_1, t_2, y_2)), starting with alpha, where t = 0
        self._solved_y, self._solved_z = [self.alpha], [np.r_[0.0, 0.0, y0[1]]]
        self._masses_cache = {}
        self._plausible_cache = None

    def _numerical_dg(self, y):
        h0, h1 = 1e-6 * (1 + np.abs(y))
        e0, e1 = np.array([h0, 0.0]), np.array([0.0, h1])
        out = np.empty((2, 2))
        out[:, 0] = (self.g(y + e0) - self.g(y - e0)) / (2 * h0)
        out[:, 1] = (self.g(y + e1) - self.g(y - e1)) / (2 * h1)
        return out

    def _numerical_d2g(self, y):
        h = 1e-4 * (1 + abs(y[1]))
        e = np.array([0.0, h])
        return (self.g(y + e) - 2 * self.g(y) + self.g(y - e)) / h**2

    def _solve(self, y1, z0, max_iter=50):
        """The saddle point ``(t_1, t_2, y_2)`` at ``y1`` by damped Newton iterations from
        ``z0``; None if they fail, which takes few iterations, so that the caller can take a
        smaller step."""

        def F(z):
            t, y = z[:2], np.array([y1, z[2]])
            b = self.dg(y)[:, 1]
            return np.r_[np.asarray(self.cgf.dK(t), dtype=float) - self.g(y), t @ b], b

        z = np.array(z0, dtype=float)
        with np.errstate(all="ignore"):
            r, b = F(z)
            for _ in range(max_iter):
                t = z[:2]
                H = np.asarray(self.cgf.d2K(t), dtype=float)
                if not (np.isfinite(H).all() and np.isfinite(r).all() and np.linalg.det(H) > 0):
                    return None
                Hinv = np.linalg.inv(H)
                info = b @ Hinv @ b  # squared scale of 1 / y_2
                jac = np.zeros((3, 3))
                jac[:2, :2], jac[:2, 2], jac[2, :2] = H, -b, b
                jac[2, 2] = t @ self.d2g(np.array([y1, z[2]]))
                try:
                    step = np.linalg.solve(jac, r)
                except np.linalg.LinAlgError:
                    return None

                def size(r):
                    # Squared residual in units of the standard deviations of the tilted X
                    return r[:2] @ Hinv @ r[:2] + r[2] ** 2 / info

                old, lam = size(r), 1.0
                distance = step[:2] @ H @ step[:2] + step[2] ** 2 * info
                if distance < 1e-18:
                    # Newton converges quadratically: this step reaches roundoff
                    return z - step
                for _ in range(12):
                    z_new = z - lam * step
                    r_new, b_new = F(z_new)
                    if size(r_new) <= (1 - 1e-4 * lam) * old:
                        break
                    lam /= 2
                else:
                    # Rounding errors, above all of numerical derivatives of g multiplied by a
                    # large t, can keep the residual from decreasing at the solution. The step is
                    # then not small if the exponent is flat in y_2, but it does not change the
                    # exponent, of which the solution is a stationary point
                    change = np.abs(r * step).sum()
                    stalled = distance < 1e-10 or (old < 1e-10 and change < 1e-6)
                    return z if stalled else None
                z, r, b = z_new, r_new, b_new
        return None

    def _invertible(self, y):
        """Whether ``g_inv(g(y))`` is ``y``. If not, a large step has ended in a solution outside
        the range on which ``g`` is a bijection, e.g., with a negative standard deviation."""
        with np.errstate(all="ignore"):
            back = np.asarray(self.g_inv(self.g(y)), dtype=float)
        return not np.any(np.abs(back - y) > 1e-4 * np.abs(y) + 1e-8 * np.array([1.0, abs(y[1])]))

    def _path(self, y1, max_failures=200):
        """Saddle points at the 1-d ``y1``, by continuation from alpha outwards; NaN rows where
        the continuation fails, and beyond the point where ``max_failures`` steps have failed."""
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
            # Near a point that cannot be passed the steps shrink forever, without a single one
            # that fails altogether, so the number of failures is bounded, too
            failures = 0
            for i in idx:
                if failures >= max_failures:
                    break
                target, ok, limit = y1[i], True, np.inf
                while prev_y != target and ok:
                    # After a step that had to be halved, grow the steps again gradually: a
                    # failing solve is much slower than a succeeding one
                    step = np.clip(target - prev_y, -limit, limit)
                    for _ in range(40):
                        znew = self._solve(prev_y + step, z)
                        if znew is not None and np.isfinite(znew).all():
                            if self._invertible(np.array([prev_y + step, znew[2]])):
                                break
                        failures += 1
                        if failures >= max_failures or prev_y + step / 2 == prev_y:
                            ok = False
                            break
                        step /= 2
                        limit = abs(step)
                    else:
                        ok = False
                    if not ok:
                        break
                    prev_y = target if step == target - prev_y else prev_y + step
                    z, limit = znew, 2 * limit
                if ok:
                    out[i] = z
                    if len(self._solved_y) < 10000:
                        self._solved_y.append(float(target))
                        self._solved_z.append(z)
        return out

    def _terms(self, y1, check=True):
        """``w``, ``u`` and ``d`` at the 1-d ``y1``, and where the Laplace approximation fails
        (``u`` is NaN): where the solution is not a minimum in ``y_2`` of the exponent, and, with
        ``check``, where the integrand has a second peak that matters."""
        z = self._path(y1)
        w, u, d = (np.full(y1.size, np.nan) for _ in range(3))
        trough = self._second_peak(y1, z) if check else np.zeros(y1.size, dtype=bool)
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
                trough[i] |= inner <= 0
                u[i] = np.nan if trough[i] else np.sqrt(np.linalg.det(K2) * inner)
                u[i] /= abs(np.linalg.det(J))
                d[i] = 1 / (t @ J[:, 0])
        return w, u, d, trough

    def _plausible_y2(self, directions=48, levels=24):
        r"""
        Values of :math:`y_2` over the plane of :math:`X`, sorted, with the exponent
        :math:`I=t^\top x-K(t)` of the density there, for :meth:`_scan`: the points
        :math:`x=K'(t)` along rays from :math:`t=0`, on which :math:`I` increases.
        """
        if self._plausible_cache is None:
            K = self.cgf
            L = np.linalg.cholesky(np.linalg.inv(np.asarray(K.d2K0, dtype=float)))
            angle = 2 * np.pi * (np.arange(directions) + 0.5) / directions
            rays = np.column_stack([np.cos(angle), np.sin(angle)]) @ L.T

            def points(radius):
                t = radius[:, None] * rays
                x = np.asarray(K.dK(t), dtype=float)
                return x, np.sum(t * x, axis=1) - np.asarray(K.K(t), dtype=float)

            y2, exponent = [], []
            with np.errstate(all="ignore"):
                # Per ray, the steps grow while they stay in the domain, and shrink at its bound
                radius, step = np.zeros(directions), np.full(directions, 0.25)
                for _ in range(4 * levels):
                    x, exp = points(radius + step)
                    ok = np.isfinite(x).all(axis=1) & np.isfinite(exp) & (exp < 1e4)
                    radius = np.where(ok, radius + step, radius)
                    step = np.where(ok, step * 1.25, step / 2)
                    for v, e in zip(x[ok], exp[ok]):
                        y2.append(float(np.asarray(self.g_inv(v), dtype=float)[1]))
                        exponent.append(float(e))
            y2, exponent = np.array(y2), np.array(exponent)
            good = np.isfinite(y2)
            order = np.argsort(y2[good])
            self._plausible_cache = y2[good][order], exponent[good][order]
        return self._plausible_cache

    def _scan(self, center, max_exponent, num):
        """
        Per row, ``num`` sorted points ``y_2`` at which to look for peaks other than the one at
        ``center``: half of them spread as the plausible values with an exponent up to
        ``max_exponent`` are, and half equally spaced over their range.
        """
        values, exponent = self._plausible_y2()
        out = np.empty((center.size, num))
        for i, (c, limit) in enumerate(zip(center, max_exponent)):
            v = values[exponent <= limit]
            v = np.append(v, c)
            spread = np.quantile(v, np.linspace(0, 1, num // 2))
            even = np.linspace(v.min(), v.max(), num - num // 2 + 2)[1:-1]
            out[i] = np.sort(np.r_[spread, even])
        return out

    def _second_peak(self, y1, z, num=40, drop=5.0):
        """
        Whether the integrand over ``y_2`` has a peak that the solution ``z`` of the Laplace
        approximation, a peak itself, does not see: at least ``exp(-drop)`` times as high, and
        separated from it by a trough.
        """
        out = np.zeros(y1.size, dtype=bool)
        rows = np.flatnonzero(np.isfinite(z).all(axis=1))
        if not rows.size:
            return out
        y1, t0, center = y1[rows], z[rows, :2], z[rows, 2]
        with np.errstate(all="ignore"):
            x0 = np.array([self.g(np.array(y)) for y in zip(y1, center)], dtype=float)
            exponent = np.sum(t0 * x0, axis=1) - np.asarray(self.cgf.K(t0), dtype=float)
            # The factor in front of the exponential varies, too
            limit = exponent + 3 * drop
            grid = np.column_stack([center, self._scan(center, limit, num)])
            n = grid.shape[1]
            values, _ = self._log_joint(
                np.repeat(y1, n),
                grid.ravel(),
                np.repeat(t0, n, axis=0),
                np.repeat(np.abs(center) + np.ptp(grid, axis=1), n),
                np.repeat(-limit - drop, n),
            )
        values = values.reshape(grid.shape)
        for row, y, v in zip(rows, grid, values):
            order = np.argsort(y, kind="stable")
            own, v = np.flatnonzero(order == 0)[0], v[order]
            if not np.isfinite(v[own]):
                continue
            v = np.maximum(v, v[own] - 100)  # instead of -inf, where there is no density
            for j in 1 + np.flatnonzero((v[1:-1] >= v[:-2]) & (v[1:-1] >= v[2:])):
                between = v[min(j, own) : max(j, own) + 1]
                if not min(v[j], v[own]) - between.min() > 0.01:
                    continue
                # The peak lies between grid points: take the top of the parabola through three
                height, (left, right) = v[j], np.diff(y[order][j - 1 : j + 2])
                if left > 0 and right > 0:
                    up, down = (v[j] - v[j - 1]) / left, (v[j + 1] - v[j]) / right
                    curvature = (down - up) / (left + right)
                    slope = (up * right + down * left) / (left + right)
                    if curvature < 0:
                        height -= slope**2 / (4 * curvature)
                if height >= v[own] - drop:
                    out[row] = True
                    break
        return out

    def _saddles(self, x, t0, floor, max_iter=60):
        """Solve ``K'(t) = x`` for the rows of ``x`` by damped Newton iterations from the rows
        of ``t0``; NaN rows where there is no solution, or where ``K(t) - t'x`` drops below
        ``floor``. Its minimum is the exponent of the density."""
        K = self.cgf
        out = np.full(x.shape, np.nan)
        todo, t = np.arange(len(x)), np.array(t0, dtype=float)

        def objective(t, x):
            return np.asarray(K.K(t), dtype=float) - np.sum(t * x, axis=1)

        obj = objective(t, x)
        for _ in range(max_iter):
            grad = np.asarray(K.dK(t), dtype=float) - x
            H = np.asarray(K.d2K(t), dtype=float)
            det = np.linalg.det(H)
            ok = np.isfinite(obj) & np.isfinite(det) & (det > 0) & np.isfinite(grad).all(axis=1)
            ok &= obj > floor[todo]
            todo, t, x, obj, grad, H = (v[ok] for v in (todo, t, x, obj, grad, H))
            if not len(todo):
                break
            step = np.linalg.solve(H, grad[..., None])[..., 0]
            decrement = np.sum(grad * step, axis=1)
            # Rounding error of the objective, a difference that can be of large terms
            noise = 1e-15 * np.sum(np.abs(t * x), axis=1)
            lam = np.ones(len(todo))
            new_t = t - step
            new_obj = objective(new_t, x)
            # Close to the solution the decrease is below the resolution of the objective
            search = decrement >= 1e-9 + 100 * noise
            for _ in range(30):
                search = search & ~(new_obj <= obj - 1e-4 * lam * decrement)
                if not search.any():
                    break
                lam[search] /= 2
                new_t[search] = t[search] - lam[search, None] * step[search]
                new_obj[search] = objective(new_t[search], x[search])
            # Newton converges quadratically: the step just taken squares this decrement
            done = decrement < 1e-12 + noise
            out[todo[done]] = new_t[done]
            keep = ~done & ~search
            todo, t, x, obj = todo[keep], new_t[keep], x[keep], new_obj[keep]
            if not len(todo):
                break
        return out

    def _log_joint(self, y1, y2, t0, scale, floor):
        """Log of the saddle point density of ``Y`` at the points ``(y1, y2)``, 1-d arrays, and
        the saddle points, started at the rows of ``t0``; -inf where it does not exist, where
        its exponent is below ``floor``, or where ``g_inv(g(y))`` is not ``y``, i.e., outside
        the range on which ``g`` is a bijection. ``scale`` is the order of magnitude of
        ``y2``."""
        ys = np.column_stack([y1, y2])
        x = np.array([self.g(y) for y in ys], dtype=float).reshape(ys.shape)
        det = np.linalg.det(np.array([self.dg(y) for y in ys], dtype=float).reshape(-1, 2, 2))
        back = np.array([self.g_inv(v) for v in x], dtype=float).reshape(ys.shape)
        tol = 1e-4 * np.abs(ys) + 1e-8 * np.column_stack([np.ones(y2.size), scale])
        out, saddles = np.full(y2.size, -np.inf), np.full(ys.shape, np.nan)
        idx = np.flatnonzero((det != 0) & (np.abs(back - ys) <= tol).all(axis=1))
        if idx.size:
            t = self._saddles(x[idx], t0[idx], floor[idx])
            good = np.isfinite(t).all(axis=1)
            idx, t = idx[good], t[good]
            saddles[idx] = t
        if idx.size:
            _, logdet = np.linalg.slogdet(np.asarray(self.cgf.d2K(t), dtype=float))
            exponent = np.asarray(self.cgf.K(t), dtype=float) - np.sum(t * x[idx], axis=1)
            out[idx] = exponent - logdet / 2 + np.log(np.abs(det[idx])) - np.log(2 * np.pi)
        return np.where(np.isnan(out), -np.inf, out), saddles

    def _integrated(self, y1, rtol=1e-9, drop=40.0):
        r"""
        The density at the 1-d ``y1`` as the integral over :math:`y_2`, by Gauss-Legendre
        quadrature over the ranges where the integrand is within a factor ``exp(-drop)`` of its
        highest peak. All points are handled at once: the evaluations of the cgf are vectorized.
        """
        with np.errstate(all="ignore"):
            return self._integrate_joint(np.asarray(y1, dtype=float), rtol, drop)

    def _integrate_joint(self, y1, rtol, drop):
        out = np.full(y1.size, np.nan)
        # The solution of the Laplace approximation is a peak of the integrand, or a trough
        z = self._path(y1)
        rows = np.flatnonzero(np.isfinite(z).all(axis=1))
        if not rows.size:
            return out
        y1, t0, center = y1[rows], z[rows, :2], z[rows, 2]
        ys = np.column_stack([y1, center])
        J = np.array([self.dg(y) for y in ys])
        b = J[:, :, 1:]
        H = np.asarray(self.cgf.d2K(t0), dtype=float)
        width = 1 / np.sqrt((b.transpose(0, 2, 1) @ np.linalg.solve(H, b))[:, 0, 0])
        scale = np.abs(center) + width
        x0 = np.array([self.g(y) for y in ys])
        floor = np.asarray(self.cgf.K(t0), dtype=float) - np.sum(t0 * x0, axis=1) - 2 * drop
        # Per row, the points solved so far (sorted) and their saddle points, as starts
        known = [(np.array([c]), t[None]) for c, t in zip(center, t0)]

        def log_f(rows, y2):
            """At the 2-d ``y2``, one row for each of ``rows``."""
            start = np.empty(y2.shape + (2,))
            for i, r in enumerate(rows):
                for k in range(2):
                    start[i, :, k] = np.interp(y2[i], known[r][0], known[r][1][:, k])
            m = y2.shape[1]
            values, t = self._log_joint(
                np.repeat(y1[rows], m),
                y2.ravel(),
                start.reshape(-1, 2),
                np.repeat(scale[rows], m),
                np.repeat(floor[rows], m),
            )
            values, t = values.reshape(y2.shape), t.reshape(start.shape)
            for i, r in enumerate(rows):
                good = np.isfinite(values[i])
                y, order = np.unique(np.r_[known[r][0], y2[i, good]], return_index=True)
                known[r] = y, np.vstack([known[r][1], t[i, good]])[order]
            return values

        n = y1.size
        top = log_f(np.arange(n), center[:, None])[:, 0]
        failed = ~np.isfinite(top)
        # Look for other peaks, which the search from the center outwards does not find beyond a
        # gap. A range is searched around each peak: ``parent`` is the row it belongs to
        grid = self._scan(center, -floor - drop, 80)
        values = log_f(np.arange(n), grid)
        top = np.maximum(top, np.max(values, axis=1))
        padded = np.pad(values, ((0, 0), (1, 1)), constant_values=-np.inf)
        peak = (values > padded[:, :-2]) & (values >= padded[:, 2:])
        extra, j = np.nonzero(peak & (values >= top[:, None] - drop) & ~failed[:, None])
        parent = np.r_[np.arange(n), extra]
        center, width = np.r_[center, grid[extra, j]], width[parent]
        # The ranges outside which the integrand is negligible, by steps that double. The
        # integrand can stop abruptly, at the edge of the range of y_2
        ends = np.empty((2, parent.size))
        for direction, end in zip((-1, 1), ends):
            inside, outside = np.zeros(parent.size), width / 2
            todo = np.flatnonzero(~failed[parent])
            for _ in range(40):
                values = log_f(parent[todo], (center + direction * outside)[todo, None])[:, 0]
                np.maximum.at(top, parent[todo], values)
                todo = todo[values >= top[parent[todo]] - drop]
                if not todo.size:
                    break
                inside[todo] = outside[todo]
                outside[todo] *= 2
            failed[parent[todo]] = True
            todo = np.flatnonzero(~failed[parent])
            for _ in range(15):
                if not todo.size:
                    break
                grid = np.linspace(inside[todo], outside[todo], 10, axis=1)
                values = log_f(parent[todo], center[todo, None] + direction * grid[:, 1:-1])
                np.maximum.at(top, parent[todo], np.max(values, axis=1))
                again = []
                for i, r in enumerate(todo):
                    side = np.r_[np.inf, values[i], -np.inf]
                    j = np.flatnonzero(side >= top[parent[r]] - drop)[-1]
                    inside[r], outside[r] = grid[i, j], grid[i, j + 1]
                    smooth = 0 < j and side[j] < top[parent[r]] - drop / 2
                    if not smooth and outside[r] - inside[r] > 1e-11 * outside[r]:
                        again.append(r)
                todo = np.array(again, dtype=int)
            end[:] = center + direction * outside
        # Ranges that overlap are one
        ranges, owner = [], []
        for r in np.flatnonzero(~failed):
            mine = np.flatnonzero(parent == r)
            mine = mine[np.argsort(ends[0][mine])]
            for lower, upper in ends[:, mine].T:
                if owner and owner[-1] == r and lower <= ranges[-1][1]:
                    ranges[-1][1] = max(ranges[-1][1], upper)
                else:
                    ranges.append([lower, upper])
                    owner.append(r)
        ranges, owner = np.reshape(ranges, (-1, 2)), np.array(owner, dtype=int)
        nodes, weights = np.polynomial.legendre.leggauss(16)
        value, todo = np.full(owner.size, np.nan), np.arange(owner.size)
        for panels in (3, 6, 12, 24, 48, 96):
            if not todo.size:
                break
            half = (ranges[todo, 1] - ranges[todo, 0]) / (2 * panels)
            unit = (2 * np.arange(panels)[:, None] + 1 + nodes).ravel()
            f = np.exp(log_f(owner[todo], ranges[todo, :1] + half[:, None] * unit))
            new, old = half * (f @ np.tile(weights, panels)), value[todo]
            value[todo] = new
            total = np.bincount(owner, weights=value, minlength=n)
            todo = todo[~(np.abs(new - old) <= rtol * total[owner[todo]])]
        total = np.bincount(owner, weights=value, minlength=n)
        out[rows] = np.where(failed, np.nan, total)
        return out

    @staticmethod
    def _check_backend(backend):
        if backend not in ("laplace", "integrate"):
            raise ValueError("backend must be either 'laplace' or 'integrate'")

    @staticmethod
    def _warn_trough():
        warnings.warn(
            "The Laplace approximation fails at some points, where the integrand has more than "
            "one peak; numerical integration is used there. Use backend='integrate' to "
            "integrate numerically at all points.",
            RuntimeWarning,
            stacklevel=3,
        )

    def pdf(self, y1, normalize_pdf=False, fillna=np.nan, backend="laplace"):
        r"""
        The marginal density :math:`\hat f(y_1)`, see the class.

        Parameters
        ----------
        y1 : array_like
            Points at which to evaluate.
        normalize_pdf : bool, optional
            Divide by the integral of the density over ``support``, computed once.
        fillna : float, optional
            The value to replace NaNs with.
        backend : str, optional
            ``"laplace"`` (default), :math:`\phi(w)/u`, or ``"integrate"``, the numerical
            integral over :math:`y_2`.
        """
        self._check_backend(backend)
        wrapper = PandasWrapper(y1)
        y = np.atleast_1d(np.asarray(y1, dtype=float))
        if backend == "integrate":
            f = self._integrated(y.reshape(-1))
        else:
            w, u, _, trough = self._terms(y.reshape(-1))
            f = sps.norm.pdf(w) / u
            if trough.any():
                self._warn_trough()
                f[trough] = self._integrated(y.reshape(-1)[trough])
        if normalize_pdf:
            f = f / np.sum(self._masses(backend)[1])
        f = np.where(np.isnan(f), fillna, f).reshape(y.shape)
        return float(f[0]) if np.ndim(y1) == 0 else wrapper.wrap(f)

    def _masses(self, backend):
        """Edges and masses of panels covering ``support``, see :func:`_outward_masses`."""
        if backend not in self._masses_cache:
            scale = float(self._terms(np.array([self.alpha]), check=False)[1][0])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._masses_cache[backend] = _outward_masses(
                    lambda v: self.pdf(v, backend=backend),
                    self.alpha,
                    scale,
                    self.support,
                    rtol=1e-9 if backend == "laplace" else 1e-7,
                    # The density jumps where the integral takes over from Laplace
                    regime=(lambda v: self._terms(v)[3]) if backend == "laplace" else None,
                )
        return self._masses_cache[backend]

    def _integrated_upper(self, y):
        r"""
        The integral of the integrated density from the scalar ``y`` to the end of the support.
        The panels start at ``y`` and the density is taken relative to its value there, so that
        a small tail keeps its relative accuracy.
        """
        if y >= self.support[1]:
            return 0.0
        top = self._integrated(np.array([y]))[0]
        if not top > 0:
            return top
        # Start with twice the distance over which the density falls by a factor e, which is far
        # from the standard deviation in a tail
        step = 1e-2 * min(y - self.alpha, self.support[1] - y)
        with np.errstate(divide="ignore"):
            decay = np.log(top / self._integrated(np.array([y + step]))[0])
        scale = float(self._terms(np.array([self.alpha]), check=False)[1][0])
        if decay > 0:
            width = 2 * step / decay if np.isfinite(decay) else step
            scale = min(width, max(scale, y - self.alpha))
        _, masses = _outward_masses(
            lambda v: self._integrated(v) / top, y, scale, (y, self.support[1]), rtol=1e-7
        )
        return top * np.sum(masses)

    def _integrated_cdf(self, y1, tail="lower"):
        """The cdf at the 1-d ``y1``, or the upper tail: the normalized integral of the
        integrated density. Right of ``alpha`` the upper tail is integrated directly."""
        if tail == "upper":
            out = 1 - self._integrated_cdf(np.minimum(y1, self.alpha))
            total = np.sum(self._masses("integrate")[1])
            for i in np.flatnonzero(y1 > self.alpha):
                out[i] = self._integrated_upper(y1[i]) / total
            return out
        edges, masses = self._masses("integrate")
        below = np.r_[0.0, np.cumsum(masses)]
        out = np.full(y1.size, np.nan)
        for i, y in enumerate(y1):
            if np.isnan(y):
                continue
            y = np.clip(y, edges[0], edges[-1])
            if y in (edges[0], edges[-1]):
                out[i] = float(y == edges[-1])
                continue
            j = np.argmin(np.abs(edges - y))
            part = _adaptive_gauss(self._integrated, edges[j], y)
            out[i] = (below[j] + part) / below[-1]
        return out

    @property
    def _window(self):
        """Half the width of the window around ``alpha`` across which :meth:`cdf` interpolates: a
        thousandth of the standard deviation, which is ``u`` at ``alpha``."""
        sd = float(self._terms(np.array([self.alpha]), check=False)[1][0])
        # No standard deviation if the integrand has a trough at alpha
        return 1e-3 * (sd if np.isfinite(sd) and sd > 0 else 1 + abs(self.alpha))

    def cdf(self, y1, fillna=np.nan, backend="laplace", tail="lower"):
        r"""
        The marginal distribution function
        :math:`\hat F(y_1)=\Phi(w)+\phi(w)(1/w-d/u)`, see the class, or the upper tail
        :math:`1-\hat F(y_1)=\Phi(-w)-\phi(w)(1/w-d/u)`. Within a small distance
        of :math:`\alpha` it is interpolated linearly across the removable singularity.

        Parameters
        ----------
        y1 : array_like
            Points at which to evaluate.
        fillna : float, optional
            The value to replace NaNs with.
        backend : str, optional
            ``"laplace"`` (default), the formula above, or ``"integrate"``, the integral of the
            normalized density of ``pdf(backend="integrate")`` up to :math:`y_1`.
        tail : {"lower", "upper"}, optional
            ``"lower"`` (default) for :math:`P(Y_1\le y_1)`, ``"upper"`` for
            :math:`P(Y_1>y_1)`, computed directly: ``1 - cdf`` loses all digits once the tail
            is of the order of the rounding error, about ``1e-16``.
        """
        self._check_backend(backend)
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be either 'lower' or 'upper'")
        wrapper = PandasWrapper(y1)
        y = np.atleast_1d(np.asarray(y1, dtype=float)).reshape(-1)
        if backend == "integrate":
            F = self._integrated_cdf(y, tail)
            F = np.where(np.isnan(F), fillna, F).reshape(np.shape(np.atleast_1d(y1)))
            return float(F[0]) if np.ndim(y1) == 0 else wrapper.wrap(F)
        h = self._window
        near = np.abs(y - self.alpha) < h
        pts = np.r_[np.where(near, self.alpha + h, y), self.alpha - h, self.alpha + h]
        w, u, d, trough = self._terms(pts)
        with np.errstate(divide="ignore", invalid="ignore"):
            sign = 1 if tail == "lower" else -1
            F = sps.norm.cdf(sign * w) + sign * sps.norm.pdf(w) * (1 / w - d / u)
        lo, hi = F[-2], F[-1]
        F, trough = F[:-2], trough[:-2]
        F[near] = lo + (hi - lo) * (y[near] - (self.alpha - h)) / (2 * h)
        if trough.any():
            self._warn_trough()
            F[trough] = self._integrated_cdf(y[trough], tail)
        F = np.where(np.isnan(F), fillna, F).reshape(np.shape(np.atleast_1d(y1)))
        return float(F[0]) if np.ndim(y1) == 0 else wrapper.wrap(F)

    def ppf(self, q, xtol=1e-10, backend="laplace", tail="lower"):
        r"""
        Inverse of :meth:`cdf`, by Brent's method on a bracket widened from :math:`\alpha`.

        Parameters
        ----------
        q : array_like
            Probabilities, in :math:`(0, 1)`.
        xtol : float, optional
            Absolute tolerance on the quantile.
        backend : str, optional
            As in :meth:`cdf`. With ``"integrate"`` a quantile takes many integrals.
        tail : {"lower", "upper"}, optional
            ``"lower"`` (default), or ``"upper"`` for the point with upper tail ``q``, solved on
            the log scale, so that ``q`` can be far below the rounding error of ``1 - q``.
        """
        self._check_backend(backend)
        if tail not in ("lower", "upper"):
            raise ValueError("tail must be either 'lower' or 'upper'")

        def cdf(v):  # increasing, for the upper tail minus its logarithm
            y = self.cdf(v, backend=backend, tail=tail)
            return y if tail == "lower" else -np.log(np.maximum(y, np.finfo(float).tiny))

        wrapper = PandasWrapper(q)
        qa = np.atleast_1d(np.asarray(q, dtype=float))
        if np.any((qa <= 0) | (qa >= 1)):
            raise ValueError("q must lie in (0, 1)")
        qa = qa if tail == "lower" else -np.log(qa)
        out = np.full(qa.shape, np.nan)
        for k, qq in enumerate(qa.reshape(-1)):
            a = b = self.alpha
            fa = fb = cdf(self.alpha)
            for i in range(60):
                if fa < qq <= fb:
                    break
                if fa >= qq:
                    a = self.alpha - 2.0**i
                    fa = cdf(a)
                if fb < qq:
                    b = self.alpha + 2.0**i
                    fb = cdf(b)
            if np.isfinite(fa) and np.isfinite(fb) and fa < qq <= fb:
                out.reshape(-1)[k] = spo.brentq(lambda v: cdf(v) - qq, a, b, xtol=xtol)
        return float(out[0]) if np.ndim(q) == 0 else wrapper.wrap(out)
