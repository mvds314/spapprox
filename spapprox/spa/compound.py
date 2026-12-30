"""Sensitivity of the tail of a compound sum to the distribution of its terms."""

import numpy as np

from ..cgf_base import (
    UnivariateCumulantGeneratingFunction,
    _compound,
    _count_p0,
    _size_biased,
)
from ..util import PandasWrapper
from .base import _check_order
from .mixture import MixtureSaddlePointApprox
from .univariate import UnivariateSaddlePointApprox


def compound_sensitivity(count, severity, s, x=None, cgf=None, order=1):
    r"""
    Sensitivity of the tail of a compound sum :math:`S=Y_1+\cdots+Y_N` to the distribution
    :math:`H` of its terms: the derivative

    .. math::
        \tau(s) = \frac{\partial}{\partial\varepsilon}P_\varepsilon(S>s)\Big|_{\varepsilon=0},
        \qquad H_\varepsilon=(1-\varepsilon)H+\varepsilon G,

    where :math:`G` is the point mass at :math:`x`, or any other distribution. If a fraction
    :math:`\varepsilon` of the claims of an insurer is of size :math:`x`, on top of the model,
    then :math:`P(S>s)` changes by about :math:`\varepsilon\tau(s)`. Gatto (2018) calls this the
    stability of the aggregate loss distribution.

    For :math:`N=n` the derivative replaces one of the :math:`n` terms, each in turn, so it is
    :math:`n\{P(S_{n-1}+G>s)-P(S_{n-1}+Y>s)\}`, with :math:`S_{n-1}` the sum of the other terms.
    The weights :math:`nP(N=n)/\mathbb{E}[N]` are the probabilities of the size-biased count
    :math:`\tilde N`, see :func:`~spapprox.size_biased`. So exactly

    .. math::
        \tau(s) = \mathbb{E}[N]\big\{P(\tilde S+G>s)-P(\tilde S+Y>s)\big\},
        \qquad \tilde S=Y_1+\cdots+Y_{\tilde N-1},

    and :math:`P(\tilde S+G>s)=P(\tilde S>s-x)` for the point mass. For a Poisson count
    :math:`\tilde N-1` has the distribution of :math:`N`. Only these two tail probabilities are
    approximated, by :class:`MixtureSaddlePointApprox`, with the atom :math:`P(\tilde N=1)` of
    :math:`\tilde S` at 0 split off. Gatto (2018) differentiates the Lugannani-Rice formula
    instead and keeps the leading term, which is too large for :math:`x` close to :math:`s`: for
    a Poisson count with mean 2, gamma(2) claims, :math:`s=14.75` and :math:`x=10` it gives
    0.764. The exact value is 0.640, and this function gives 0.646, or 0.641 with ``order=2``.

    Parameters
    ----------
    count : UnivariateCumulantGeneratingFunction
        The cgf of the count :math:`N`, with values in :math:`\{0,1,2,\ldots\}`, e.g.,
        :func:`poisson`, :func:`negative_binomial` or :func:`binomial`.
    severity : UnivariateCumulantGeneratingFunction
        The cgf of a term :math:`Y`, a continuous variable.
    s : array_like
        The threshold(s).
    x : array_like, optional
        The point(s) at which the mass is added, broadcast against ``s``. Give either ``x`` or
        ``cgf``.
    cgf : UnivariateCumulantGeneratingFunction, optional
        The cgf of the direction :math:`G`, a continuous variable.
    order : int, optional
        1 (default) or 2, the order of the tail probabilities, see
        :meth:`UnivariateSaddlePointApprox.cdf`.

    Returns
    -------
    float or array_like
        :math:`\tau(s)`, of the container type of ``s``.

    Examples
    --------
    Extra claims of size 1 lower the probability of a yearly loss above 14.75, as they are
    smaller than the average claim of 2, and extra claims of size 10 raise it:

    >>> import spapprox as spa
    >>> tau = spa.compound_sensitivity(spa.poisson(2), spa.gamma(a=2), 14.75, x=[1, 10], order=2)
    >>> tau.round(3).tolist()
    [-0.024, 0.641]

    See ``examples/example_compound_sensitivity.py``, and :meth:`RuinProbability.sensitivity` for
    the probability of ruin.

    References
    ----------
    [1] Gatto (2018) - The stability of the aggregate loss distribution, Risks 6(3), 91
    """
    for name, f in [("count", count), ("severity", severity)]:
        if not isinstance(f, UnivariateCumulantGeneratingFunction):
            raise TypeError(f"{name} should be a UnivariateCumulantGeneratingFunction")
    if (x is None) == (cgf is None):
        raise ValueError("Give either x or cgf")
    if cgf is not None and not isinstance(cgf, UnivariateCumulantGeneratingFunction):
        raise TypeError("cgf should be a UnivariateCumulantGeneratingFunction")
    _check_order(order)
    wrapper = PandasWrapper(s)
    s = np.asarray(s, dtype=float)
    rest = _size_biased(count) - 1  # the number of other terms

    def tail(approx, points):
        out = np.asarray(approx.cdf(points.reshape(-1), order=order, tail="upper"), dtype=float)
        return out.reshape(points.shape)

    def tail_plus(term):
        # A sum of at least one continuous variable has no atom
        return tail(UnivariateSaddlePointApprox(_compound(rest, severity) + term), s)

    if x is None:
        out = tail_plus(cgf) - tail_plus(severity)
    else:
        points = s - np.asarray(x, dtype=float)
        p0 = _count_p0(rest)
        if p0 > 1 - 1e-12:  # there never is another term
            perturbed = np.where(points < 0, 1.0, 0.0)
            base = tail(UnivariateSaddlePointApprox(severity), s)
        else:
            approx = MixtureSaddlePointApprox.from_compound(rest, severity, p0=p0)
            perturbed, base = tail(approx, points), tail_plus(severity)
        out = perturbed - base
    out = float(count.dK0) * out
    if out.ndim == 0:
        return out.tolist()
    return wrapper.wrap(out) if out.shape == s.shape else out
