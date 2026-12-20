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
from ..util import PandasWrapper, root_with_fallback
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
