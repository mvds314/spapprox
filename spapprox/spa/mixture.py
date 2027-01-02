"""Saddle point approximations of finite mixtures, with atoms, of random variables and vectors."""

import functools
import itertools
import operator
import warnings
from collections.abc import Mapping

import numpy as np
import pandas as pd
import scipy.optimize as spo
import scipy.stats as sps
from scipy.special import roots_hermitenorm

from ..cgf_base import _compound, _count_cells, _count_p0, _given_positive
from ..cgfs import (
    MultivariateCumulantGeneratingFunction,
    UnivariateCumulantGeneratingFunction,
    bernoulli,
    bernoulli_portfolio,
    bernoulli_portfolio_tilted_mean,
    discrete,
    univariate_empirical,
    univariate_sample_mean,
    _bernoulli_portfolio_derivatives,
    _bernoulli_portfolio_inputs,
    _bernoulli_portfolio_saddle_points,
    _bernoulli_portfolio_support,
)
from ..util import PandasWrapper
from .base import (
    _barndorff_nielsen,
    _bound_by_atoms,
    _chernoff_cap,
    _check_correction,
    _check_order,
    _check_tilted_mean,
    _contributions_output,
    _lattice_u,
    _lugannani_rice,
    _nonnormal_base,
    _order2_unreliable,
    _outlier_counts,
    _outlier_indices,
    _parse_delta,
    _normal_base,
    _normal_base_limit,
    _replace_too_small,
    _saddle_point_offset,
)
from .multivariate import (
    BivariateSaddlePointApprox,
    MultivariateSaddlePointApprox,
    _smallest_index_reaching,
)
from .univariate import (
    UnivariateSaddlePointApprox,
    _cdf_order2_term,
    _default_es_backend,
    _second_order_terms,
)


def _dominant_exposures(v, p, ratio=3.0, max_names=10):
    r"""
    The obligors whose loss stands apart from that of the others, largest first: those with an
    exposure above ``ratio`` times both the standard deviation of the loss on the smaller ones and
    their typical loss at a default, :math:`\sum v^2p/\sum vp`. At most ``max_names``. They give
    the loss distribution separate humps, which a single saddle point cannot follow.
    """
    active = np.flatnonzero((v > 0) & (p > 0) & (p < 1))
    order = active[np.argsort(-v[active], kind="stable")]
    found = []
    for k, i in enumerate(order[:-1][:max_names]):
        rest = order[k + 1 :]
        vr, pr = v[rest], p[rest]
        sd = np.sqrt(np.sum(vr**2 * pr * (1 - pr)))
        if not v[i] > ratio * max(sd, np.sum(vr**2 * pr) / np.sum(vr * pr)):
            break
        found.append(int(i))
    return found


def _split_obligors(pz, weights, split, tol=1e-8):
    """
    Split each row of default probabilities ``pz`` on whether the obligors ``split`` default:
    their probabilities become 0 or 1, and the weights are multiplied by the probability of that
    outcome. Rows with a weight below ``tol`` are not split further, which keeps the number of rows
    down and the total probability and the mean exact. Returns the rows, their weights, and the
    index of the row each came from.
    """
    origin = np.arange(weights.size)
    for i in split:
        pi = pz[:, i]
        todo = (weights >= tol) & (pi > 0) & (pi < 1)
        no, yes = pz.copy(), pz[todo]
        no[todo, i], yes[:, i] = 0.0, 1.0
        weights = np.r_[np.where(todo, weights * (1 - pi), weights), weights[todo] * pi[todo]]
        origin = np.r_[origin, origin[todo]]
        pz = np.concatenate([no, yes])
    return pz, weights, origin


def _probability_zero(cgf):
    """:math:`P(Y=0)` of a :math:`Y\\geq 0`, or 0 if :math:`Y` can be negative."""
    if not isinstance(cgf, UnivariateCumulantGeneratingFunction):
        return 0.0
    approx = UnivariateSaddlePointApprox(cgf)
    if approx._support_ends()[0] != 0 or not approx._end_atoms()[2] > 0:
        return 0.0
    if cgf._raw_points is not None:
        x, p = cgf._raw_points
        return float(p[cgf.loc + cgf.scale * x <= 1e-12 * cgf.scale].sum())
    # There is an atom, to which exp(K(t)) decreases, up to the rounding of t * loc within K(t)
    t, size = -1 / float(np.sqrt(cgf.d2K0)), 1e-15 * abs(float(cgf.loc))
    K = float(cgf.K(t))
    for _ in range(500):
        K, before, t = float(cgf.K(2 * t)), K, 2 * t
        if not before - K > size * abs(t):
            break
    return float(np.exp(min(K, before)))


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
    [1] Kuonen (2001) - Computer-intensive statistical methods: saddlepoint approximations
        with applications in bootstrap and robust inference, EPFL thesis 2449, section 5.2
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

        A term :math:`Y\geq 0` can be zero itself, with probability :math:`q=P(Y=0)`: a count or
        another lattice variable that includes 0, or, e.g., a :func:`~spapprox.compound_poisson`
        sum. Then :math:`S=0` also if all terms are zero, so the atom is
        :math:`P(S=0)=e^{K_N(\log q)}` and the component :math:`S\mid S>0`. :math:`q` is found
        from the limit of :math:`K_Y(t)` as :math:`t\to-\infty`. An atom at zero of a term that can
        also be negative is not detected, and stays in the component.

        Parameters
        ----------
        count, severity : UnivariateCumulantGeneratingFunction
            The cgfs of :math:`N` and of a single term :math:`Y`.
        p0 : float, optional
            :math:`P(N=0)`. By default :math:`\lim_{u\to-\infty}e^{K_N(u)}`. Not used if the
            terms can be zero.

        Returns
        -------
        MixtureSaddlePointApprox

        Examples
        --------
        A Poisson number of claims with mean 2, of which half are zero:

        >>> import spapprox as spa
        >>> approx = spa.MixtureSaddlePointApprox.from_compound(spa.poisson(2), spa.bernoulli(0.5))
        >>> round(float(approx.cdf(0)), 6)  # exp(-1)
        0.367879
        """
        p0 = _count_p0(count) if p0 is None else float(p0)
        if not 0 <= p0 < 1:
            raise ValueError(f"P(N = 0) should be in [0, 1), got {p0}")
        q = _probability_zero(severity)
        if q > 0:
            p = float(np.exp(count.K(np.log(q))))
            points = severity._raw_points
            if points is None:
                positive = _given_positive(_compound(count, severity), p)
            else:  # the number of positive terms, and a term given that it is positive
                values, probs = severity.loc + severity.scale * points[0], points[1]
                keep = values > 1e-12 * severity.scale
                positive = _compound(
                    _compound(count, bernoulli(1 - q)),
                    discrete(values[keep], probs[keep] / probs[keep].sum()),
                    given_positive=True,
                    p0=p,
                )
            if positive is not None:
                return cls([positive], [1 - p], atoms={0.0: p})
            warnings.warn(
                f"The terms are zero with probability {q:.4g}, but their smallest positive value "
                "could not be determined, so only P(N = 0) is split off and not all of P(S = 0). "
                "Thin the count instead: compound(count, bernoulli(1 - q)) with the "
                "terms given that they are positive",
                RuntimeWarning,
                stacklevel=2,
            )
        if p0 == 0:
            return cls([_compound(count, severity)], [1.0])
        positive = _compound(count, severity, given_positive=True, p0=p0)
        return cls([positive], [1 - p0], atoms={0.0: p0})

    @classmethod
    def from_bootstrap_outlier(cls, x, outlier=None, tail_tol=1e-10):
        r"""
        The bootstrap distribution of the mean of a sample with one or more outliers, split by
        the number of times each outlier is resampled (Kuonen, 2001, section 5.2, for one).

        With one outlier :math:`x_j`, its resample count :math:`f_j^*` is
        :math:`\text{Binom}(n, 1/n)`. Given :math:`f_j^*=r`, the other :math:`n-r` draws are
        i.i.d. from the remaining :math:`n-1` points, with empirical cgf :math:`K_{-j}`, so the
        mean has cgf :math:`K_r(t)=rx_jt/n+(n-r)K_{-j}(t/n)` and

        .. math::
            P(\bar X^*\le x) = \sum_{r=0}^{n}\binom{n}{r}\frac{(n-1)^{n-r}}{n^n}\hat F_r(x),

        with :math:`\hat F_r` the saddle point approximation of :math:`K_r`. For :math:`r=n`
        the mean is :math:`x_j`, an atom of mass :math:`n^{-n}`.

        With outliers :math:`x_j,\ j\in J`, the counts :math:`r=(r_j)_{j\in J}` and the number
        of other draws :math:`n-s,\ s=\sum_jr_j`, are multinomial with probabilities
        :math:`1/n` for each outlier and :math:`1-|J|/n` for the rest. There is one component
        for each :math:`r`, with weight and cgf

        .. math::
            p_r = \frac{n!}{(n-s)!\prod_jr_j!}\frac{(n-|J|)^{n-s}}{n^n},\qquad
            K_r(t) = \frac{t}{n}\sum_{j\in J}r_jx_j+(n-s)K_{-J}(t/n),

        and for :math:`s=n` an atom at :math:`\sum_jr_jx_j/n`. Outliers with the same value
        are counted together.

        The plain approximation, of :math:`nK(t/n)` with :math:`K` the empirical cgf of the
        whole sample, is unimodal; with an outlier the bootstrap distribution has a bump for
        each :math:`r`. Kuonen's rule of thumb: the plain approximation fails when the outlier
        lies beyond about 3 interquartile ranges from the quartiles. But the threshold moves
        with :math:`n`: the bumps are :math:`|x_j-m|/n` apart and about :math:`s/\sqrt{n}` wide,
        with :math:`m` and :math:`s` the mean and standard deviation of the other points, so
        they show where :math:`|x_j-m|/(\sqrt{n}s)` is large. For normal scores with an outlier
        at 8 interquartile ranges, the largest error of the plain cdf is 0.03 for :math:`n=10`,
        0.016 for :math:`n=20` and within the simulation noise of 0.003 for :math:`n=50`. For
        the Daniels and Young (1991) data the mixture is 10 to 100 times closer to the exact
        bootstrap cdf.

        Parameters
        ----------
        x : array_like
            The sample, one-dimensional, at least 3 points.
        outlier : int or sequence of int, optional
            The index :math:`j` of the outlier, or the indices of several, which leave at least
            two different values among the other points. By default the one point farthest from
            the median.
        tail_tol : float, optional
            Leave out the least likely counts, of total probability below ``tail_tol``, and
            renormalize the weights. Default ``1e-10``, which for one outlier keeps all
            :math:`r` for :math:`n\le10` and about 12 components for any larger :math:`n`. The
            number of components grows fast with the number of distinct outliers: about 130 for
            two, 1,200 for three and 10,000 for four, or 70, 500 and 3,500 with ``1e-6``. ``0`` keeps all.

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
            J = [int(np.argmax(np.abs(x - np.median(x))))]
        else:
            J = _outlier_indices(outlier, n)
        if not 0 <= tail_tol < 1:
            raise ValueError("tail_tol should be in [0, 1)")
        rest = np.delete(x, J)
        if rest.size < 2 or np.ptp(rest) == 0:
            raise ValueError("The points other than the outliers should not all be equal")
        values, copies = np.unique(x[J], return_counts=True)
        counts, pmf = _outlier_counts(n, copies, tail_tol)
        s, shift = counts.sum(axis=1), counts @ values / n
        # The outliers fill all n draws: the mean is a fixed value
        atoms = {}
        for a, p in zip(shift[s == n], pmf[s == n]):
            atoms[float(a)] = atoms.get(float(a), 0.0) + float(p)
        m, shift, pmf = (n - s)[s < n], shift[s < n], pmf[s < n]
        K_rest = univariate_empirical(rest)
        base = {
            int(k): UnivariateSaddlePointApprox(univariate_sample_mean(K_rest, int(k)) * (k / n))
            for k in np.unique(m)
        }
        components = [_ShiftedSaddlePointApprox(base[int(k)], c) for k, c in zip(m, shift)]
        mix = cls(components, pmf, atoms=atoms)
        # All components share the cgf of the other points: solve their saddle points in one go
        mix._batch_saddle_points = functools.partial(
            _bootstrap_outlier_saddle_points, rest, n, m, shift
        )
        mix._batch_derivatives = functools.partial(
            _bootstrap_outlier_derivatives, rest, n, m, shift
        )
        mix._seed_supports((shift + m / n * rest.min(), shift + m / n * rest.max()))
        return mix

    @classmethod
    def from_gaussian_copula(
        cls, exposures, pd, loadings, factor_corr=None, nodes=None, prune=1e-14, split=None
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

        A few exposures far above the others give the loss separate humps, which one saddle point
        per node cannot follow: the cdf is then not even increasing, and quantiles can be far off.
        With ``split`` the mixture also runs over the outcomes of those obligors: in every
        component each of them has defaulted or not, and only the others are approximated. Use
        ``split="auto"`` for such portfolios; there is a ``RuntimeWarning`` if one is passed
        without ``split``. An independent portfolio has zero loadings and needs one node only.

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
        split : array_like of int or "auto", optional
            The indices of the obligors to split on, see above. Every obligor at most doubles the
            number of components; outcomes with a probability below 1e-8 are not split further.
            ``"auto"`` takes, from the largest exposure down and at most ten, those above three
            times both the standard deviation of the loss on the smaller ones and its typical size
            at a default, :math:`\sum v^2p/\sum vp`, both for independent defaults. Default: none.

        Returns
        -------
        MixtureSaddlePointApprox
            The mixture of K components, one per node and outcome of the obligors in ``split``,
            with attributes ``tilted_mean`` (one tuple per component), ``factor_nodes`` (the node
            :math:`x_k` of each component, shape ``(K, M)``), ``conditional_pd`` (the
            :math:`p_i(x_k)`, shape ``(K, n)``, 0 or 1 for an obligor that was split on) and
            ``split_obligors`` (the indices, a tuple).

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

        Fifty independent loans, one of them 150 times as large as the others:

        >>> approx = spa.MixtureSaddlePointApprox.from_gaussian_copula(
        ...     np.r_[np.ones(49), 150], np.full(50, 0.02), np.zeros(50), nodes=1, split="auto"
        ... )
        >>> float(approx.ppf(0.97, delta=1)), float(approx.ppf(0.99, delta=1))  # both exact
        (4.0, 151.0)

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
            # Not numpy's hermegauss: its weights are NaN from about 384 nodes
            z, wz = roots_hermitenorm(int(nodes))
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
        if isinstance(split, str):
            if split != "auto":
                raise ValueError("split should be 'auto' or the indices of obligors")
            split = _dominant_exposures(v, p)
        elif split is None:
            split = []
            large = _dominant_exposures(v, p)
            if large:
                warnings.warn(
                    f"{len(large)} exposure(s) stand far above the others, the largest "
                    f"{v[large[0]]:g}. The cdf need not be increasing then, and quantiles and "
                    "expected shortfalls can be far off. Pass split='auto' to treat the defaults "
                    "of these obligors exactly",
                    RuntimeWarning,
                    stacklevel=2,
                )
        split = np.asarray(split)
        if split.size == 0:
            split = split.astype(int)
        if split.ndim != 1 or not np.issubdtype(split.dtype, np.integer):
            raise ValueError("split should be 'auto' or the indices of obligors")
        if np.any((split < 0) | (split >= v.size)) or np.unique(split).size != split.size:
            raise ValueError(f"split should hold distinct indices from 0 to {v.size - 1}")
        rest = np.setdiff1d(np.arange(v.size), split)
        if split.size and not np.any((v[rest] > 0) & (p[rest] > 0) & (p[rest] < 1)):
            raise ValueError("split should leave obligors whose default is uncertain")
        pz, weights, origin = _split_obligors(pz, weights, split)
        x = x[origin]
        mix = cls([bernoulli_portfolio(v, pk) for pk in pz], weights)
        mix.split_obligors = tuple(int(i) for i in split)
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
    def from_vasicek(cls, exposures, pd, rho, nodes=64, prune=1e-14, split=None):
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
        nodes, prune, split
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
        return cls.from_gaussian_copula(v, p, np.sqrt(rho), nodes=nodes, prune=prune, split=split)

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
            # The slack is for the rounding of the bounds, as in UnivariateSaddlePointApprox
            inside = (flat >= lo - 1e-14 * abs(lo)) & (flat <= hi + 1e-14 * abs(hi))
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
            if method == "cdf":
                # For the batched values, and at an end of the support, which can carry an atom
                tail, delta = kwargs.get("tail", "lower"), kwargs.get("delta")
                val = c._bound_by_atoms(val, flat, tail, delta)
            total += p * val
        return total.reshape(x.shape)

    def _batched_cdf(
        self, saddle_points, order=1, delta=None, correction=None, derivatives=None, **kwargs
    ):
        r"""
        The default cdfs of all components at their saddle points at once, shape
        ``(components, points)``, for a mixture whose components share their structure, from
        ``_batch_derivatives`` (the Bernoulli portfolios of :meth:`from_gaussian_copula`, the
        resample counts of :meth:`from_bootstrap_outlier`).
        It is what each component's ``cdf(t=...)`` computes (also with ``tail="upper"``), the
        interpolation around
        :math:`t=0` included (:meth:`UnivariateSaddlePointApprox._interpolate_cdf_near_zero`
        and, for order 2, :meth:`UnivariateSaddlePointApprox._interpolate_near_zero_poly`),
        and the corrections of :func:`_order2_unreliable`, :func:`_replace_too_small` and
        :func:`_chernoff_cap`, but for all components in one go. The bounds by the atoms at the
        ends of the support are left to the caller, see
        :meth:`UnivariateSaddlePointApprox._bound_by_atoms`. ``None``
        for other options (e.g., ``backend="BN"``) or without ``_batch_derivatives``.
        ``derivatives`` replaces ``_batch_derivatives``, for other cgfs of the same structure, see
        :meth:`_batched_gordy_parts`.
        """
        if derivatives is None:
            derivatives = getattr(self, "_batch_derivatives", None)
        backend = kwargs.get("backend")
        if derivatives is None or backend not in (None, "LR"):
            return None
        if set(kwargs) - {"backend", "tail"} or order not in (1, 2):
            return None
        tail = kwargs.get("tail", "lower")
        correction = _check_correction(correction, delta)
        T = np.asarray(saddle_points, dtype=float)
        lattice = (delta, correction)

        def at(formula, t):  # _lugannani_rice or _barndorff_nielsen
            Kt, X, d2Kt, _, _ = derivatives(t)
            return formula(X, t, Kt, d2Kt, *lattice, tail)

        def term(t):
            Kt, X, d2Kt, d3Kt, d4Kt = derivatives(t)
            return _cdf_order2_term(X, t, Kt, d2Kt, d3Kt, d4Kt, *lattice)

        with np.errstate(all="ignore"):
            _, _, d2K0, d3K0, d4K0 = (d[:, 0] for d in derivatives(np.zeros((T.shape[0], 1))))
            rho3 = d3K0 / np.power(d2K0, 3 / 2)
            UA = UnivariateSaddlePointApprox

            def width(w):  # as UnivariateSaddlePointApprox._singular_width
                return (w / np.sqrt(d2K0) / np.maximum(1.0, np.abs(rho3)))[:, None]

            # Order 1: the quadratic through t = -h, 0 (the limit), h
            h = width(UA._cdf_singular_width)
            limit = rho3 / 6
            if delta is not None and correction == 1:
                limit = limit - delta / 2 / np.sqrt(d2K0)
            limit = (limit if tail == "lower" else -limit)[:, None]

            def interpolated(formula, limit, h=h):
                fm, fp = (formula(s * h) for s in (-1, 1))
                quad = limit + (fp - fm) / (2 * h) * T + (fp - 2 * limit + fm) / (2 * h**2) * T**2
                return np.where(np.abs(T) < h, quad, formula(T))

            def lr(t):
                return at(_lugannani_rice, t)

            y = first = interpolated(lr, 1 / 2 + limit / np.sqrt(2 * np.pi))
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
            Kt, X, d2Kt, d3Kt, d4Kt = derivatives(T)

            def bn():
                return interpolated(lambda t: at(_barndorff_nielsen, t), sps.norm.cdf(limit))

            def replacement():  # as UnivariateSaddlePointApprox._spapprox_cdf_base
                def formula(t):
                    Kt, X, *d = derivatives(t)
                    w = np.sign(t) * np.sqrt(2 * (t * X - Kt))
                    du = 1 / w - 1 / _lattice_u(t, d[0], *lattice)
                    rhos = d[1] / np.power(d[0], 3 / 2), d[2] / np.square(d[0])
                    return _nonnormal_base(w, du, *rhos, "auto", tail, at(_normal_base, t))

                du = limit if tail == "lower" else -limit
                rhos = rho3[:, None], (d4K0 / np.square(d2K0))[:, None]
                y0 = _nonnormal_base(0.0, du, *rhos, "auto", tail, _normal_base_limit(du, tail))
                return interpolated(formula, y0)

            if order == 2:
                kappa = _second_order_terms(d2Kt, d3Kt, d4Kt)[1]
                bad = _order2_unreliable(y, first, X, T, Kt, kappa)
                # interpolated uses its own h, not that of the cubic above
                first = _replace_too_small(first, X, T, Kt, tail, bn, replacement)
                y = np.where(bad, first, y)
            else:
                y = _replace_too_small(y, X, T, Kt, tail, bn, replacement)
                # As UnivariateSaddlePointApprox._default_backend
                skewed = (np.abs(rho3) > UA._skewed_from) & np.isfinite(d4K0)
                if backend is None and np.any(skewed):
                    y = np.where(skewed[:, None], replacement(), y)
            y = _chernoff_cap(
                y,
                X,
                T,
                Kt,
                tail,
                first=first if order == 2 else None,
                fallback=replacement,
            )
        return y

    @staticmethod
    def _out(y, wrapper, fillna):
        y = np.where(np.isnan(y), fillna, y)
        return float(y) if y.ndim == 0 else wrapper.wrap(y)

    def pdf(self, x, normalize_pdf=None, fillna=np.nan, **solver_kwargs):
        r"""
        Density of the continuous part, :math:`\sum_ip_i\hat f_i(x)`; atoms are left out.

        Parameters
        ----------
        x : array_like
            Points at which to evaluate.
        normalize_pdf : bool, optional
            Normalize each component's density, see :meth:`UnivariateSaddlePointApprox.pdf`.
            As there, the default is ``True``, but ``False`` with ``delta``, for a lattice.
        fillna : float, optional
            The value to replace NaNs with.
        **solver_kwargs
            Passed on to the components' ``pdf``, e.g., ``order``, or ``delta`` for the
            probabilities of a lattice.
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
        atom, exactly.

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
            # Inside the jump of an atom the quantile is the atom itself
            jump = [v for v, m in self.atoms.items() if a < v <= b and F(v) - m < qq <= F(v)]
            if jump:
                y[k] = jump[0]
            elif fb == qq:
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

    def expected_excess(
        self, x, tail="upper", order=2, delta=None, fillna=np.nan, **solver_kwargs
    ):
        r"""
        The expected excess :math:`\mathbb{E}[(X-x)^+]` (``tail="upper"``) or the expected
        shortage :math:`\mathbb{E}[(x-X)^+]` (``tail="lower"``), the components' values, see
        :meth:`UnivariateSaddlePointApprox.expected_excess`, mixed, plus the atoms. For a credit
        portfolio of :meth:`from_vasicek` or :meth:`from_gaussian_copula` differences give the
        expected losses of the tranches of a CDO, Huang and Oosterlee (2011).

        Parameters
        ----------
        x : array_like
            The thresholds.
        tail : str, optional
            ``"upper"`` (default) or ``"lower"``.
        order : int, optional
            2 (default) or 1.
        delta : float, optional
            Span of the lattice on which the variable lies; then so must ``x``.
        fillna : float, optional
            The value to replace NaNs with.
        **solver_kwargs
            Passed on to the solver of the saddle point equations.

        Examples
        --------
        The net premium of a stop-loss contract that pays the aggregate claims beyond 10:

        >>> import spapprox as spa
        >>> approx = spa.MixtureSaddlePointApprox.from_compound(
        ...     spa.poisson(1), spa.gamma(a=2, scale=3)
        ... )
        >>> round(float(approx.expected_excess(10.0)), 2)
        1.63
        """
        if tail not in ("lower", "upper"):
            raise ValueError("tail should be 'lower' or 'upper'")
        wrapper = PandasWrapper(x)
        x = np.asarray(x, dtype=float)
        flat, sign = x.reshape(-1), 1 if tail == "upper" else -1
        y = np.where(np.isfinite(flat), 0.0, np.nan)
        saddle_points = self._component_saddle_points(flat, **solver_kwargs)
        for p, c, t in zip(self.weights, self.components, saddle_points):
            lo, hi = self._support(c)
            # Exact outside the support
            val = np.maximum(sign * (float(c.cgf.dK0) - flat), 0)
            inside = (flat > lo) & (flat < hi)
            solved = inside & np.isfinite(t)
            for part, kwargs in ((solved, {"t": t[solved]}), (inside & ~solved, solver_kwargs)):
                if np.any(part):
                    val[part] = c.expected_excess(
                        flat[part], tail=tail, order=order, delta=delta, **kwargs
                    )
            y += p * val
        for a, q in self.atoms.items():
            y += q * np.maximum(sign * (a - flat), 0)
        return self._out(y.reshape(x.shape), wrapper, fillna)

    def expected_shortfall(
        self,
        q,
        tail="upper",
        backend=None,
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
            ``"Martin"`` or ``"BW"``, for the partial expectation, see
            :meth:`UnivariateSaddlePointApprox.partial_expectation`, or ``"Gordy"``, see above.
            Default is ``"BW"`` for ``order=1`` and ``"Martin"`` for ``order=2``, see
            :meth:`UnivariateSaddlePointApprox.expected_shortfall`.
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
        backend = _default_es_backend(backend, order)
        kwargs = {"backend": "LR", **kwargs}  # the partial expectation contains that cdf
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
        for c in self.components:
            if not self._support(c)[0] >= 0:
                c._check_nonnegative()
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
            lo, hi = (end[:, None] for end in _bernoulli_portfolio_support(v, pd))
            # The probabilities of the smallest and of the largest loss
            p_lo = np.where((v > 0) & (pd < 1), 1 - pd, 1.0).prod(-1)[:, None]
            p_hi = np.where((v > 0) & (pd > 0), pd, 1.0).prod(-1)[:, None]
            with np.errstate(all="ignore"):
                T = _bernoulli_portfolio_saddle_points(v, pd, points)
                derivatives = functools.partial(_bernoulli_portfolio_derivatives, v, pd)
                y = self._batched_cdf(T, derivatives=derivatives, **lattice)
            # Below the support the tail is 1; points the solver left unsolved stay NaN
            return _bound_by_atoms(y, below[None, :], lo, hi, p_lo, p_hi, "upper", delta)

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

    def _check_contribution_inputs(self, tilted_mean, needed, atom_means=None):
        """
        Validate the per-component tilted means of the contributions, and the means at the
        atoms; return both, the latter as a dict of 1-d arrays.
        """
        if tilted_mean is None:
            tilted_mean = getattr(self, "tilted_mean", None)
        if tilted_mean is None or len(tilted_mean) != len(self.components):
            raise ValueError("tilted_mean should hold one sequence per component")
        tilted = [_check_tilted_mean(tm, needed) for tm in tilted_mean]
        if not self.atoms:
            return tilted, {}
        if atom_means is None:
            raise ValueError("Contributions in a mixture with atoms need atom_means")
        means = {float(a): np.asarray(m, dtype=float).reshape(-1) for a, m in atom_means.items()}
        if set(means) != set(self.atoms):
            raise ValueError("atom_means should have one mean per atom, keyed by the atom")
        if len({m.size for m in means.values()}) != 1:
            raise ValueError("The atom means should all have the same length")
        return tilted, means

    def _at_atom(self, xs, a, delta=None):
        """Whether the points ``xs`` are the atom ``a``, up to rounding (and a quantile search)."""
        scale = max(1.0, abs(a)) if delta is None else delta
        return np.abs(xs - a) <= 1e-9 * scale

    def var_contributions(
        self,
        x,
        tilted_mean=None,
        order=1,
        normalize_pdf=False,
        delta=None,
        fillna=np.nan,
        atom_means=None,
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

        Atoms need their means :math:`m_a=\mathbb{E}[Y\mid X=a]` (``atom_means``). For a
        continuous :math:`X` the point mass outweighs the densities, so at an atom the
        contribution is :math:`m_a`, and elsewhere the atoms play no part. For a lattice
        :math:`X` (``delta``) the atom adds :math:`q_a m_a` to the numerator and its mass
        :math:`q_a` to the probability :math:`P(X=a)` in the denominator.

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
        atom_means : dict, optional
            ``{a: E[Y | X = a]}``, one array of length :math:`m` per atom; needed if the
            mixture has atoms.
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
        tilted, means = self._check_contribution_inputs(tilted_mean, order + 1, atom_means)
        xs = np.atleast_1d(np.asarray(x, dtype=float))
        c = self._var_contributions(
            xs, tilted, order, normalize_pdf, delta, means, **solver_kwargs
        )
        return _contributions_output(c, x, fillna)

    def _var_contributions(
        self, xs, tilted, order, normalize_pdf, delta, atom_means=None, **solver_kwargs
    ):
        """:meth:`var_contributions` at the 1-d ``xs``, shape ``(n, m)``; inputs validated."""
        atom_means = {} if atom_means is None else atom_means
        at = {a: self._at_atom(xs, a, delta) for a in atom_means}
        hit = np.any(list(at.values()), axis=0) if at else np.zeros(xs.shape, bool)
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
            if not np.any(hit):
                raise ValueError("x lies outside the support of every component")
            num = np.zeros((xs.size, next(iter(atom_means.values())).size))
        if delta is None:
            # A point mass outweighs the densities
            num[hit], den[hit] = 0.0, 0.0
        for a, m in atom_means.items():
            num = num + self.atoms[a] * at[a][:, None] * m[None, :]
            den = den + self.atoms[a] * at[a]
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
        atom_means=None,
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

        An atom :math:`a` in the tail adds its mass :math:`q_a` to the denominator and
        :math:`q_am_a` to the numerator, with :math:`m_a=\mathbb{E}[Y\mid X=a]` from
        ``atom_means``.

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
            the mixture VaR contributions of :meth:`var_contributions`. The same holds for a
            continuous :math:`X` whose value at risk is an atom; then the contributions add up
            to :meth:`expected_shortfall` with the same ``backend`` and ``order``.
        fillna : float, optional
            The value to replace NaNs with.
        atom_means : dict, optional
            ``{a: E[Y | X = a]}``, see :meth:`var_contributions`; needed if the mixture has
            atoms.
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
        tilted, means = self._check_contribution_inputs(
            tilted_mean, 3 if backend == "Gordy" else order + 1, atom_means
        )
        given = x
        if q is not None:
            given = q
            levels = np.atleast_1d(np.asarray(q, dtype=float))
            lattice = {} if delta is None else {"delta": delta, "correction": correction}
            if backend != "Gordy":  # the tail expectations contain the Lugannani-Rice cdf
                lattice["backend"] = "LR"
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
        for a, m in means.items():
            # The closed tail: X >= x, or X <= x
            closed = (xs <= a) if tail == "upper" else (xs >= a)
            closed = closed | self._at_atom(xs, a, delta)
            masses.append(self.atoms[a] * closed)
            parts.append(self.atoms[a] * closed[:, None] * m[None, :])
        den = np.sum(masses, axis=0)
        num = 0.0
        for part, mass in zip(parts, masses):
            # A component without tail mass, e.g., a far node of the factor, adds nothing;
            # there its root searches may fail
            negligible = (mass <= 1e-14 * den)[:, None] & np.isnan(part)
            num = num + np.where(negligible, 0.0, part)
        with np.errstate(divide="ignore", invalid="ignore"):
            c = num / den[:, None]
            # The coherent contributions: split the atom at the value at risk, of a lattice or
            # of the atoms of a continuous X
            split = np.zeros(xs.shape, bool)
            if q is not None:
                split[:] = delta is not None
                for a in means:
                    split |= self._at_atom(xs, a, delta)
            if np.any(split):
                g = self._var_contributions(
                    xs[split], tilted, order, False, delta, means, **solver_kwargs
                )
                lv, P = levels[split][:, None], den[split][:, None]
                if tail == "upper":
                    c[split] = (num[split] - g * (lv - (1 - P))) / (1 - lv)
                else:
                    c[split] = (num[split] - g * (P - lv)) / lv
        return _contributions_output(c, given, fillna)


class _ShiftedSaddlePointApprox(UnivariateSaddlePointApprox):
    """The approximation of ``base`` plus a constant, which shares its slow normalization."""

    def __init__(self, base, shift):
        super().__init__(base.cgf + float(shift))
        self._base = base

    @property
    def _pdf_normalization(self):
        return self._base._pdf_normalization

    @property
    def _pdf_normalization_order2(self):
        return self._base._pdf_normalization_order2


def _empirical_cumulants(x, t, chunk=4_000_000):
    r"""
    :math:`K` and its first four derivatives of the empirical cgf of ``x`` at any array ``t``,
    as a list of five arrays of its shape.
    """
    loc, flat = x.mean(), np.asarray(t, dtype=float).reshape(-1)
    z = x - loc
    out = np.empty((5, flat.size))
    rows = max(1, chunk // x.size)
    for start in range(0, flat.size, rows):
        sl = slice(start, start + rows)
        tz = flat[sl, None] * z
        top = tz.max(axis=1, keepdims=True)
        w = np.exp(tz - top)
        total = w.sum(axis=1, keepdims=True)
        w /= total
        m = w @ z
        d = z - m[:, None]
        w2 = w * d * d
        m2, m3, m4 = w2.sum(axis=1), (w2 * d).sum(axis=1), (w2 * d * d).sum(axis=1)
        K = (top + np.log(total / x.size))[:, 0] + loc * flat[sl]
        out[:, sl] = K, m + loc, m2, m3, m4 - 3 * m2**2
    return [o.reshape(np.shape(t)) for o in out]


def _bootstrap_outlier_derivatives(rest, n, m, shift, t):
    r"""
    :math:`K` and its first four derivatives of the components of
    :meth:`MixtureSaddlePointApprox.from_bootstrap_outlier`,
    :math:`K_k(t)=c_kt+m_kK_{-J}(t/n)` with ``shift`` :math:`c_k`, at ``t`` of shape
    ``(components, points)``.
    """
    m, shift = m[:, None], shift[:, None]
    K, d1, d2, d3, d4 = _empirical_cumulants(rest, t / n)
    r = m / n
    return [shift * t + m * K, shift + r * d1, r * d2 / n, r * d3 / n**2, r * d4 / n**3]


def _bootstrap_outlier_saddle_points(rest, n, m, shift, points, tol=1e-12, max_iter=200):
    r"""
    The saddle points of :func:`_bootstrap_outlier_derivatives` at ``points``, of shape
    ``(components, points)``: :math:`K_{-J}'(t/n)=(x-c_k)n/m_k`, by one vectorized Newton
    iteration from a tabulated start. The derivative of a cgf increases, so each sign of the
    residual narrows a bracket; a step out of the bracket bisects it. Steps are capped at four
    over the standard deviation, or at the size of the iterate, so that they can grow towards a
    bound of the support. NaN outside the open support and where the iteration did not converge.
    """
    y = (points[None, :] - shift[:, None]) * n / m[:, None]
    out = np.full(y.shape, np.nan)
    inside = (y > rest.min()) & (y < rest.max())
    target = y[inside]
    xtol, cap = tol * np.ptp(rest), 4 / rest.std()
    # Start from a table of the derivative, which also gives the bracket
    grid = cap * np.sinh(np.linspace(-10, 10, 1001))
    table = np.maximum.accumulate(_empirical_cumulants(rest, grid)[1])
    u, i = np.interp(target, table, grid), np.searchsorted(table, target)
    grid = np.r_[-np.inf, grid, np.inf]
    a, b = grid[i], grid[i + 1]
    done = np.zeros(target.shape, dtype=bool)
    for _ in range(max_iter):
        todo = np.flatnonzero(~done)
        if todo.size == 0:
            break
        ut = u[todo]
        _, d1, d2, _, _ = _empirical_cumulants(rest, ut)
        f = d1 - target[todo]
        done[todo] = np.abs(f) <= xtol
        a[todo] = at = np.where(f < 0, ut, a[todo])
        b[todo] = bt = np.where(f > 0, ut, b[todo])
        step = np.maximum(cap, np.abs(ut))
        with np.errstate(all="ignore"):
            new = np.where(d2 > 0, ut - f / d2, -np.sign(f) * np.inf)
            new = np.clip(new, ut - step, ut + step)
            mid = (at + bt) / 2
        new = np.where((new > at) & (new < bt), new, mid)
        u[todo] = np.where(done[todo], ut, new)
    out[inside] = np.where(done, n * u, np.nan)
    return out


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
        approx, _, _ = self._portfolio(w)
        return approx

    def _portfolio(self, w):
        r"""
        The portfolio :math:`L=w^\top X` as in :meth:`ldot`, with what its contributions need:
        the tilted means :math:`g_k(s)=\mathbb{E}_k[Xe^{sL}]/\mathbb{E}_k[e^{sL}]` of every
        component and their first two derivatives, see :meth:`_component_tilted_mean`, and the
        means :math:`\mathbb{E}[X\mid L=a]` at the atoms :math:`a` of :math:`L`. An atom of
        :math:`L` collects the atoms of :math:`X` and the components on which :math:`L` is
        constant, all at the same value.
        """
        atoms, means, components, weights, tilted = {}, {}, [], [], []

        def add_atom(v, q, m):
            atoms[v] = atoms.get(v, 0.0) + q
            means[v] = means.get(v, 0.0) + q * m

        for a, q in self.atoms.items():
            add_atom(float(w @ np.array(a)), q, np.array(a))
        for k, (p, c, f) in enumerate(zip(self.weights, self.components, self.fixed)):
            v = float(sum(w[i] * vi for i, vi in f.items()))
            free = self._free(k)
            wf = w[free]
            used = np.flatnonzero(wf)
            if used.size == 0:
                m = np.zeros(self._dim)
                m[list(f)] = list(f.values())
                m[free] = c.cgf.dK0
                add_atom(v, p, m)
                continue
            if c.dim == 1:
                cgf = float(wf[0]) * c.cgf
            elif used.size == 1:
                cgf = float(wf[used[0]]) * c.cgf[int(used[0])]
            else:
                cgf = c.cgf.ldot(wf)
            components.append(cgf + v if v != 0 else cgf)
            weights.append(p)
            tilted.append(self._component_tilted_mean(k, wf))
        approx = MixtureSaddlePointApprox(components, weights, atoms=atoms)
        return approx, tilted, {v: m / atoms[v] for v, m in means.items()}

    def _component_tilted_mean(self, k, wf):
        r"""
        The tilted means :math:`g(s)=\mathbb{E}_k[Xe^{sL}]/\mathbb{E}_k[e^{sL}]` of all
        coordinates in component ``k``, and their first two derivatives in :math:`s`, as
        callables returning shape ``s.shape + (dim,)``. For the free coordinates they are
        :math:`K'(sw)`, :math:`K''(sw)w` and :math:`K'''(sw)[w,w]` with the weights ``wf`` of
        the free coordinates, from the component's full cgf, so that a coordinate with weight
        zero gets its contribution too; a fixed coordinate has its value, constant in
        :math:`s`.
        """
        c, f, free = self.components[k], self.fixed[k], self._free(k)
        if c.dim == 1:
            a = float(wf[0])
            derivatives = [
                lambda s, h=h, r=r: (a**r * np.asarray(h(a * s), dtype=float))[..., None]
                for r, h in enumerate((c.cgf.dK, c.cgf.d2K, c.cgf.d3K))
            ]
        else:
            derivatives = c._tilted_mean(np.asarray(wf, dtype=float))

        def full(h, r):
            def g(s):
                s = np.asarray(s, dtype=float)
                out = np.zeros(s.shape + (self._dim,))
                out[..., free] = h(s)
                if r == 0:
                    out[..., list(f)] = list(f.values())
                return out

            return g

        return [full(h, r) for r, h in enumerate(derivatives)]

    def _check_weights(self, weights):
        w = np.ones(self._dim) if weights is None else np.asarray(weights, dtype=float)
        if w.shape != (self._dim,):
            raise ValueError(f"weights should be a vector of length {self._dim}")
        return w

    def _cached_portfolio(self, w):
        """:meth:`_portfolio`, cached per weight vector: its components cache their supports."""
        cache = self.__dict__.setdefault("_portfolio_cache", {})
        key = tuple(w)
        if key not in cache:
            cache[key] = self._portfolio(w)
        return cache[key]

    def var_contributions(
        self,
        x,
        weights=None,
        order=1,
        normalize_pdf=False,
        delta=None,
        fillna=np.nan,
        **solver_kwargs,
    ):
        r"""
        Saddle point approximation of the VaR contributions :math:`\mathbb{E}[X_i\mid L=x]`
        of the coordinates of :math:`X` to the portfolio :math:`L=w^\top X`, e.g., of the
        lines of business to the total loss.

        :math:`L` is the mixture :meth:`ldot` of the portfolios of the components, and
        :meth:`MixtureSaddlePointApprox.var_contributions` averages the contributions of the
        components, each from :meth:`MultivariateSaddlePointApprox.var_contributions`, with
        their densities:

        .. math::
            \mathbb{E}[X_i\mid L=x]
            = \frac{\sum_kp_k\hat f_k(x)\hat c_{ik}(x)}{\sum_kp_k\hat f_k(x)}.

        A fixed coordinate contributes its value. At an atom :math:`a` of :math:`L` the
        contribution is the mean of :math:`X` there, :math:`\mathbb{E}[X\mid L=a]`: of the
        atoms of :math:`X` with :math:`w^\top x=a`, and of the components on which :math:`L` is
        constant. E.g., with :meth:`from_compound`, at a total loss of zero all lines
        contribute zero. For a lattice :math:`L` (``delta``) atoms and components add up.

        Both orders satisfy the Euler allocation, :math:`\sum_iw_i\mathbb{E}[X_i\mid L=x]=x`.

        Parameters
        ----------
        x : array_like
            Values of :math:`L`, e.g., its value at risk.
        weights : array_like, optional
            The portfolio weights :math:`w`, a vector of length :attr:`dim`. Default all ones,
            the sum of the coordinates. A coordinate with weight zero gets its contribution too.
        order : int, optional
            1 (default) or 2, see :meth:`MultivariateSaddlePointApprox.var_contributions`.
            Order 2 needs the third derivative tensor of the components.
        normalize_pdf : bool, optional
            Normalize the component densities, see
            :meth:`MixtureSaddlePointApprox.var_contributions`. Default ``False``.
        delta : float, optional
            Span of a lattice :math:`L`: the densities become probabilities.
        fillna : float, optional
            The value to replace NaNs with.
        **solver_kwargs
            Passed on to the components' saddle point solvers.

        Returns
        -------
        numpy.ndarray or pandas.DataFrame
            Shape ``(dim,)`` for a scalar ``x``, ``(n, dim)`` for ``n`` points, a DataFrame
            with the index of ``x`` if that is a pandas Series.

        Examples
        --------
        Two lines of business, with their atoms at zero:

        >>> import spapprox as spa
        >>> approx = spa.MultivariateMixtureSaddlePointApprox.from_compound(
        ...     spa.bivariate_poisson(mu=[0.5, 1, 0.7]), [spa.gamma(a=2), spa.gamma(a=1.5)]
        ... )
        >>> c = approx.var_contributions(10.0, order=2)
        >>> round(float(c.sum()), 10)  # Euler: they add up to the total loss
        10.0

        See ``examples/example_lines_of_business_atoms.py``.

        References
        ----------
        [1] Martin, Thompson, Browne (2001) - VAR: who contributes and how much? Risk 14(8).

        [2] Kim, Kim (2015) - Saddlepoint methods for conditional expectations with
            applications to risk management. arXiv:1510.01858, Theorem 3.3.
        """
        approx, tilted, means = self._cached_portfolio(self._check_weights(weights))
        return approx.var_contributions(
            x,
            tilted_mean=tilted,
            order=order,
            normalize_pdf=normalize_pdf,
            delta=delta,
            fillna=fillna,
            atom_means=means,
            **solver_kwargs,
        )

    def es_contributions(
        self,
        x=None,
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
        :math:`\mathbb{E}[X_i\mid L\geq x]` of the coordinates of :math:`X` to the portfolio
        :math:`L=w^\top X`, e.g., of the lines of business to the total loss.

        :meth:`MixtureSaddlePointApprox.es_contributions` of the portfolio :meth:`ldot`: tail
        probabilities and tail expectations are summed over the components, each from the
        tilted means of its joint approximation as in
        :meth:`MultivariateSaddlePointApprox.es_contributions`, and over the atoms of
        :math:`L` in the tail, each with the mean of :math:`X` there:

        .. math::
            \mathbb{E}[X_i\mid L\geq x]
            = \frac{\sum_kp_k\hat E_k[X_i1_{L\geq x}]+\sum_{a\geq x}q_am_{ai}}
            {\sum_kp_k\hat P_k(L\geq x)+\sum_{a\geq x}q_a}.

        With ``q`` the point :math:`x` is the value at risk :math:`v` of :math:`L`. If that is
        an atom, as for a compound sum with many years without claims, only the part of its
        mass beyond level :math:`q` counts, as in
        :meth:`MixtureSaddlePointApprox.expected_shortfall`. With the Martin backend the
        contributions add up to :math:`\mathbb{E}[L\mid L\geq x]`, and with ``q`` to the
        expected shortfall of :math:`L` with ``backend="Martin"`` at the same order.

        Parameters
        ----------
        x : array_like, optional (either x or q must be provided)
            Values of :math:`L`, e.g., its value at risk.
        weights : array_like, optional
            The portfolio weights :math:`w`, see :meth:`var_contributions`.
        tail : str, optional
            ``"upper"`` (default) for :math:`\mathbb{E}[X_i\mid L\geq x]`, or ``"lower"`` for
            :math:`\mathbb{E}[X_i\mid L\leq x]`.
        order : int, optional
            1 (default) or 2.
        backend : str, optional
            ``"Martin"`` (default) or ``"Gordy"``, for a nonnegative :math:`X` and weights,
            see :meth:`UnivariateSaddlePointApprox.es_contributions`.
        delta, correction : optional
            Span and continuity correction of a lattice :math:`L`.
        q : array_like, optional
            Levels of the expected shortfall instead of ``x``, see above.
        fillna : float, optional
            The value to replace NaNs with.
        **solver_kwargs
            Passed on to the components' saddle point solvers.

        Returns
        -------
        numpy.ndarray or pandas.DataFrame
            Shape ``(dim,)`` for a scalar ``x`` or ``q``, ``(n, dim)`` for ``n`` points, a
            DataFrame with the index of ``x`` (or ``q``) if that is a pandas Series.

        Examples
        --------
        >>> import spapprox as spa
        >>> approx = spa.MultivariateMixtureSaddlePointApprox.from_compound(
        ...     spa.bivariate_poisson(mu=[0.5, 1, 0.7]), [spa.gamma(a=2), spa.gamma(a=1.5)]
        ... )
        >>> c = approx.es_contributions(q=0.99, order=2)
        >>> es = approx.ldot([1, 1]).expected_shortfall(0.99, order=2)
        >>> bool(abs(c.sum() - es) < 1e-6 * es)
        True

        References
        ----------
        [1] Kim, Kim (2015) - Saddlepoint methods for conditional expectations with
            applications to risk management. arXiv:1510.01858, Theorem 3.7.

        [2] Acerbi, Tasche (2002) - On the coherence of expected shortfall.
        """
        approx, tilted, means = self._cached_portfolio(self._check_weights(weights))
        return approx.es_contributions(
            x=x,
            tilted_mean=tilted,
            tail=tail,
            order=order,
            backend=backend,
            delta=delta,
            correction=correction,
            q=q,
            fillna=fillna,
            atom_means=means,
            **solver_kwargs,
        )

    # Conditional distributions

    def _component_marginal(self, k, local):
        """The marginal approximation of component ``k`` of its coordinates ``local``."""
        c = self.components[k]
        local = list(local)
        if c.dim == 1 or local == list(range(c.dim)):
            return c
        return c[local[0]] if len(local) == 1 else c[local]

    def _conditional_setup(self, given, i, given_delta, need_interest=True):
        """
        Validate the input of the conditional methods. Returns ``(I, J, values, spans)``: the
        variables of interest, the given variables in increasing order, their values (1-d
        arrays, in the order of ``J``), and the lattice spans of the given variables, 0 for a
        continuous one.
        """
        if not isinstance(given, Mapping):
            raise TypeError("given should be a dict {index: value}")

        def index(j):
            j = operator.index(j)
            if not -self._dim <= j < self._dim:
                raise IndexError(f"Index {j} out of bounds for dimension {self._dim}")
            return j % self._dim

        values = {}
        for j, v in given.items():
            j = index(j)
            if j in values:
                raise ValueError(f"Variable {j} is given twice")
            values[j] = np.asarray(v, dtype=float)
            if values[j].ndim > 1:
                raise ValueError("Each given value should be a scalar or a vector")
        J = sorted(values)
        if not J:
            raise ValueError("given should name at least one variable")
        if i is None:
            I = [j for j in range(self._dim) if j not in values]  # noqa: E741
        else:
            scalar = not isinstance(i, (list, tuple, np.ndarray))
            I = [index(j) for j in ([i] if scalar else i)]  # noqa: E741
        if need_interest and not I:
            raise ValueError("No variable of interest is left")
        if len(set(I)) != len(I):
            raise ValueError("A variable of interest is named twice")
        if set(I) & set(J):
            raise ValueError("A variable cannot be both of interest and given")
        given_delta = {} if given_delta is None else dict(given_delta)
        spans = np.zeros(len(J))
        for j, d in given_delta.items():
            j = index(j)
            if j not in values:
                raise ValueError(f"given_delta names variable {j}, which is not given")
            if not (np.isfinite(d) and d > 0):
                raise ValueError("The spans in given_delta should be positive")
            spans[J.index(j)] = float(d)
        return I, J, [values[j].reshape(-1) for j in J], spans

    @staticmethod
    def _given_rows(values, size):
        """
        The number of points ``n``, the larger of ``size`` (of ``x`` or ``q``) and the lengths
        of the given values, and the given values as an array of shape ``(n, len(J))``.
        """
        n = max([size] + [v.size for v in values])
        if any(m not in (1, n) for m in [size] + [v.size for v in values]):
            raise ValueError("x (or q) and the given values should have the same length")
        return n, np.column_stack([np.broadcast_to(v, (n,)) for v in values])

    def _conditional_parts(self, I, J, xJ, spans, order, normalize_pdf, **solver_kwargs):  # noqa: E741
        r"""
        The parts of the mixture that carry the conditional distribution of :math:`X_I` given
        :math:`X_J=x_J`, at one value ``xJ``, with their weights, by Bayes' rule. A part fits if
        its fixed coordinates in :math:`J` equal :math:`x_J` and its free ones lie inside the
        support of its component. Of the fitting parts, only those with the fewest continuous
        free coordinates in :math:`J` keep weight: the others have a density where these have
        a probability. The weight of a component is :math:`p_k` times the density of its free
        coordinates in :math:`J` at :math:`x_J`, times the span of each of them on a lattice
        (for a single one on a lattice, its probability from the lattice cdf instead). With
        ``normalize_pdf``, these densities are of first order: normalizing removes most of the
        second-order correction, and a second-order density costs much more to normalize.

        Returns a list of dicts, empty if no part fits, with keys ``weight``, ``k`` (the
        component, or ``None`` for an atom, with its value ``atom``), ``values`` (the fixed
        values of the coordinates in :math:`I`, a dict), and for a component ``local`` (its
        coordinates in :math:`I` and the free ones in :math:`J`, within the component),
        ``pos_I`` and ``pos_J`` (their positions in ``local``), ``I_free`` (the positions in
        :math:`I` of the free coordinates), and, with free coordinates in :math:`J`,
        ``at_bound`` (whether a given lattice value lies at a bound of the support, where the
        conditional distribution has no saddle point).
        """
        candidates = []
        for a, q in self.atoms.items():
            if all(a[j] == v for j, v in zip(J, xJ)):
                candidates.append((0, q, {"k": None, "atom": a, "values": {i: a[i] for i in I}}))
        for k, (p, c, f) in enumerate(zip(self.weights, self.components, self.fixed)):
            if any(j in f and f[j] != v for j, v in zip(J, xJ)):
                continue
            free = self._free(k)
            J_free = [n for n, j in enumerate(J) if j not in f]
            I_free = [n for n, i in enumerate(I) if i not in f]
            local = sorted(free.index(j) for j in [I[n] for n in I_free] + [J[n] for n in J_free])
            part = {
                "k": k,
                "values": {i: f[i] for i in I if i in f},
                "local": local,
                "pos_I": [local.index(free.index(I[n])) for n in I_free],
                "pos_J": [local.index(free.index(J[n])) for n in J_free],
                "I_free": I_free,
                "J_free": J_free,
            }
            if not J_free:
                candidates.append((0, p, part))
                continue
            locJ = sorted(free.index(J[n]) for n in J_free)
            xs = np.array([xJ[J.index(free[m])] for m in locJ])
            lo, hi = self._supports(c)
            lo, hi = lo[locJ], hi[locJ]
            sp = np.array([spans[J.index(free[m])] for m in locJ])
            inside = np.where(sp > 0, (xs >= lo) & (xs <= hi), (xs > lo) & (xs < hi))
            if not np.all(inside):
                continue
            # A lattice value at a bound of the support has a probability, but the conditional
            # distribution given it has no saddle point
            part["at_bound"] = bool(np.any((xs - lo < sp / 2) | (hi - xs < sp / 2)))
            marginal = self._component_marginal(k, locJ)
            if len(locJ) == 1 and sp[0] > 0:
                # A probability, from the lattice cdf: also at a bound of the support, where
                # the density has no saddle point
                d = float(sp[0])
                below = xs[0] - d
                kw = {"delta": d, "order": order, **solver_kwargs}
                Fb = 0.0 if below + d / 2 <= lo[0] else marginal.cdf(x=below, **kw)
                dens = float(marginal.cdf(x=xs[0], **kw)) - float(Fb)
            else:
                dens = marginal.pdf(
                    x=xs[0] if len(locJ) == 1 else xs,
                    normalize_pdf=normalize_pdf,
                    # Normalizing removes most of the second-order correction, at a high cost
                    order=1 if normalize_pdf else order,
                    **solver_kwargs,
                )
                dens = float(np.asarray(dens, dtype=float).reshape(-1)[0]) * np.prod(sp[sp > 0])
            if not np.isfinite(dens):
                warnings.warn(
                    f"Component {k} fits the given values, but its density there is NaN; "
                    "it is left out",
                    RuntimeWarning,
                    stacklevel=3,
                )
                continue
            if not dens > 0:
                continue
            candidates.append((int(np.sum(sp == 0)), p * dens, part))
        if not candidates:
            return []
        m = min(c[0] for c in candidates)
        parts = [dict(part, weight=w) for rank, w, part in candidates if rank == m]
        total = sum(part["weight"] for part in parts)
        for part in parts:
            part["weight"] /= total
        return parts

    def _part_cdf(self, part, J, xJ, x, delta, order, **solver_kwargs):
        r"""
        :math:`P(X_I\le x_I\mid X_J=x_J)` within one part, at the points ``x``, shape
        ``(n, len(I))``: the fixed coordinates compare their values, the free ones use the
        component's conditional cdf, or its marginal cdf if no given coordinate is free.
        """
        I_fixed = [n for n in range(x.shape[1]) if n not in part.get("I_free", [])]
        vals = list(part["values"].values())
        y = np.all(np.array(vals)[None, :] <= x[:, I_fixed], axis=1).astype(float)
        y[np.any(np.isnan(x), axis=1)] = np.nan
        I_free = part.get("I_free", [])
        rows = y == 1.0
        if part["k"] is None or not I_free or not np.any(rows):
            return y
        k = part["k"]
        xf, df = x[np.ix_(rows, I_free)], delta[I_free]
        if not part["J_free"]:
            marg = self._component_marginal(k, part["local"])
            backend = "Kolassa" if order == 2 and len(I_free) > 1 else None
            kw = {"tail": "lower", "order": order, **solver_kwargs}
            y[rows] = self._component_cdf(marg, xf, df, backend, **kw)
            return y
        if part["at_bound"]:
            y[rows] = np.nan
            return y
        approx = self._component_marginal(k, part["local"])
        free = self._free(k)
        givenJ = {pos: xJ[J.index(free[part["local"][pos]])] for pos in part["pos_J"]}
        # Coordinates of interest above the support drop out, below it the cdf is 0
        lo, hi = self._supports(self.components[k])
        lo = lo[[part["local"][p] for p in part["pos_I"]]]
        hi = hi[[part["local"][p] for p in part["pos_I"]]]
        mid = xf + df / 2
        out = np.where(np.any(mid <= lo, axis=1), 0.0, np.nan)
        above = mid >= hi
        for pattern in itertools.product([False, True], repeat=len(I_free)):
            sel = np.isnan(out) & np.all(above == np.array(pattern), axis=1)
            idx = [n for n, skip in enumerate(pattern) if not skip]
            if not np.any(sel):
                continue
            if not idx:
                out[sel] = 1.0
                continue
            pos = [part["pos_I"][n] for n in idx]
            if len(idx) == 1:
                d = float(df[idx[0]]) or None
                backend = "Kolassa" if order == 2 else "Skovgaard"
                val = [
                    approx.conditional_cdf(
                        v, given=givenJ, i=pos[0], backend=backend, delta=d, **solver_kwargs
                    )
                    for v in xf[sel, idx[0]]
                ]
            else:
                if order == 2:
                    raise NotImplementedError(
                        "order=2 needs a single free variable of interest in each component"
                    )
                dl = df[idx]
                d = list(dl) if np.any(dl > 0) else None
                val = [
                    approx.conditional_cdf(v, given=givenJ, i=pos, delta=d, **solver_kwargs)
                    for v in xf[np.ix_(sel, idx)]
                ]
            out[sel] = np.asarray(val, dtype=float).reshape(-1)
        y[rows] = out
        return y

    def _conditional_rows(self, xJ):
        """The distinct rows of ``xJ`` and, for each, the indices of the points that have it."""
        rows, inverse = np.unique(xJ, axis=0, return_inverse=True)
        return rows, inverse.reshape(-1)

    def conditional_weights(
        self,
        given,
        order=1,
        given_delta=None,
        normalize_pdf=True,
        fillna=np.nan,
        **solver_kwargs,
    ):
        r"""
        The probabilities of the parts of the mixture, its components and atoms, given
        :math:`X_J=x_J`, by Bayes' rule: for component :math:`k`

        .. math::
            P(k\mid X_J=x_J) = \frac{p_k\hat f_k(x_{J\cap C_k})}
            {\sum_lp_l\hat f_l(x_{J\cap C_l})},

        over the parts that fit :math:`x_J` and win, as :meth:`conditional_cdf` explains; the
        others have probability zero. Before :math:`X_J` is known they are :attr:`weights` and
        :attr:`atoms`.

        In a mixture from :meth:`from_compound`, a component is a set of lines with claims, and
        the coordinates of the other lines are fixed at zero (:attr:`fixed`). So these are the
        probabilities of who had claims, given the losses of some lines.

        Parameters
        ----------
        given, order, given_delta, normalize_pdf, **solver_kwargs :
            See :meth:`conditional_cdf`; here ``given`` can name all variables. With
            ``normalize_pdf`` the densities are of first order, whatever ``order``. For
            compound sums, ``order=2, normalize_pdf=False`` is faster and more accurate: in
            the example it is within 0.5%, against 2%.
        fillna : float, optional
            The value of all weights where no part fits :math:`x_J`.

        Returns
        -------
        weights : numpy.ndarray
            The probabilities of :attr:`components`, shape ``(K,)``, or ``(n, K)`` if a given
            value is a vector of length ``n``.
        atoms : dict
            The probabilities ``{a: q}`` of :attr:`atoms`, floats or arrays of shape ``(n,)``.

        Examples
        --------
        Two lines of business with on average 0.5 common claims, 1 of the first line only and
        0.7 of the second line only. The probability that the first line had no claims, a
        priori :math:`e^{-1.5}=0.2231`, given that the second line lost 1 or 10:

        >>> import spapprox as spa
        >>> approx = spa.MultivariateMixtureSaddlePointApprox.from_compound(
        ...     spa.bivariate_poisson(mu=[0.5, 1, 0.7]), [spa.gamma(a=2), spa.gamma(a=1.5)]
        ... )
        >>> weights, atoms = approx.conditional_weights(
        ...     given={1: [1.0, 10.0]}, order=2, normalize_pdf=False
        ... )
        >>> none = [k for k, f in enumerate(approx.fixed) if f.get(0) == 0]
        >>> weights[:, none].sum(axis=1).round(3)  # exact 0.194, 0.064
        array([0.194, 0.064])
        """
        _check_order(order)
        _, J, values, spans = self._conditional_setup(given, None, given_delta, False)
        _, xJ = self._given_rows(values, 1)
        w = np.full((len(xJ), len(self.components)), np.nan)
        atoms = {a: np.full(len(xJ), np.nan) for a in self.atoms}
        rows, inverse = self._conditional_rows(xJ)
        for r, row in enumerate(rows):
            at = np.flatnonzero(inverse == r)
            parts = self._conditional_parts(
                [], J, row, spans, order, normalize_pdf, **solver_kwargs
            )
            if not parts:
                continue
            w[at] = 0.0
            for q in atoms.values():
                q[at] = 0.0
            for part in parts:
                if part["k"] is None:
                    atoms[part["atom"]][at] = part["weight"]
                else:
                    w[at, part["k"]] = part["weight"]
        w = np.where(np.isnan(w), fillna, w)
        atoms = {a: np.where(np.isnan(q), fillna, q) for a, q in atoms.items()}
        if all(np.ndim(v) == 0 for v in given.values()):
            return w[0], {a: float(q[0]) for a, q in atoms.items()}
        return w, atoms

    def conditional_cdf(
        self,
        x,
        given,
        i=None,
        order=1,
        delta=None,
        given_delta=None,
        normalize_pdf=True,
        fillna=np.nan,
        **solver_kwargs,
    ):
        r"""
        The conditional cdf :math:`P(X_I\le x_I\mid X_J=x_J)`, by Bayes' rule over the parts of
        the mixture: its components (with their fixed coordinates) and atoms.

        A part fits :math:`x_J` if its fixed coordinates in :math:`J` equal :math:`x_J` there,
        exactly, and its free ones lie inside its support. Let :math:`m` be the number of
        continuous free coordinates in :math:`J`. A fitting part with a smaller :math:`m` has
        a probability where the others only have a density, so of the fitting parts only those
        with the smallest :math:`m` keep weight:

        .. math::
            P(X_I\le x_I\mid X_J=x_J) = \frac{\sum_k p_k\hat f_k(x_{J\cap C_k})
            \hat F_k(x_I\mid x_{J\cap C_k})}{\sum_k p_k\hat f_k(x_{J\cap C_k})},

        summed over those parts, with :math:`\hat f_k` the saddle point density of the free
        coordinates :math:`J\cap C_k` in component :math:`k` (1 if there are none; an atom
        has weight :math:`q_j`), and :math:`\hat F_k` the conditional cdf of its free
        coordinates in :math:`I`, see :meth:`MultivariateSaddlePointApprox.conditional_cdf`,
        or their marginal cdf if no coordinate of :math:`J` is free. Fixed coordinates in
        :math:`I` compare their values. Coordinates in neither :math:`I` nor :math:`J` are
        integrated out. Exact if the approximations of the components are.

        Parameters
        ----------
        x : array_like
            Values of the variable of interest; for several, a vector of length
            :math:`|I|` or an array of shape ``(n, |I|)``, in the order of ``i``.
        given : dict
            The given variables and their values, ``{index: value}``; a value is a scalar or a
            vector with one entry for each value of ``x``.
        i : int or list of int, optional
            The variable(s) of interest. Default: all variables that are not given.
        order : int, optional
            1 (default), or 2 for the second-order approximations, with
            ``backend="Kolassa"`` for the conditional cdfs of the components. Order 2 needs a
            single free variable of interest in each component.
        delta : float or array_like, optional
            Lattice spans of the variables of interest, see
            :meth:`MultivariateSaddlePointApprox.conditional_cdf`.
        given_delta : dict, optional
            Lattice spans of given variables, ``{index: span}``. Such a variable has a
            probability, not a density, :math:`P(X_j=x_j)\approx\delta_j\hat f(x_j)`, so it
            does not count in :math:`m`; a single one takes its probability from the lattice
            cdf instead. At a bound of the support, e.g., a count of 0, the conditional cdf of
            a component has no saddle point, and the result is NaN.
        normalize_pdf : bool, optional
            Normalize the densities :math:`\hat f_k`, see
            :meth:`MultivariateSaddlePointApprox.pdf`. Default True.
        fillna : float, optional
            The value to replace NaNs with, e.g., where no part fits :math:`x_J`.
        **solver_kwargs
            Passed on to the solver of the saddle point equations.

        Examples
        --------
        Two lines of business with on average 0.5 common claims, 1 of the first line only and
        0.7 of the second line only. Given that the second line has no claims, the first line
        has none with probability :math:`P(N_1=0\mid N_2=0)=e^{-1}`:

        >>> import spapprox as spa
        >>> approx = spa.MultivariateMixtureSaddlePointApprox.from_compound(
        ...     spa.bivariate_poisson(mu=[0.5, 1, 0.7]), [spa.gamma(a=2), spa.gamma(a=1.5)]
        ... )
        >>> round(approx.conditional_cdf(0, given={1: 0}), 4)
        0.3679
        """
        _check_order(order)
        I, J, values, spans = self._conditional_setup(given, i, given_delta)  # noqa: E741
        n_vars = len(I)
        x_arr = np.asarray(x, dtype=float)
        if n_vars == 1:
            pts, shape = x_arr.reshape(-1, 1), x_arr.shape
        else:
            if x_arr.shape[-1:] != (n_vars,):
                raise ValueError(f"The last axis of x should have length {n_vars}")
            pts, shape = x_arr.reshape(-1, n_vars), x_arr.shape[:-1]
        n, xJ = self._given_rows(values, len(pts))
        if len(pts) != n:
            shape = (n,)
        pts = np.broadcast_to(pts, (n, n_vars))
        delta = _parse_delta(delta, n_vars)
        y = np.full(n, np.nan)
        rows, inverse = self._conditional_rows(xJ)
        for r, row in enumerate(rows):
            at = np.flatnonzero(inverse == r)
            parts = self._conditional_parts(
                I, J, row, spans, order, normalize_pdf, **solver_kwargs
            )
            if not parts:
                continue
            y[at] = sum(
                part["weight"]
                * self._part_cdf(part, J, row, pts[at], delta, order, **solver_kwargs)
                for part in parts
            )
        if n_vars == 1:
            wrapper = PandasWrapper(x)
            y = np.where(np.isnan(y), fillna, y).reshape(shape)
            return float(y) if y.ndim == 0 else wrapper.wrap(y)
        return self._out(y, shape, x, fillna)

    def conditional_pdf(
        self,
        x,
        given,
        i=None,
        order=1,
        given_delta=None,
        normalize_pdf=False,
        fillna=np.nan,
        **solver_kwargs,
    ):
        r"""
        The conditional density of :math:`X_i` given :math:`X_J=x_J`, by Bayes' rule over the
        parts of the mixture, as in :meth:`conditional_cdf`: the density of the continuous
        part, :math:`\sum_kw_k\hat f_k(x\mid x_{J\cap C_k})` over the parts in which
        :math:`X_i` is free, with :math:`w_k` the conditional weights of the parts. Parts in
        which :math:`X_i` is fixed are left out, but keep their weight, so that the density
        integrates to the probability of the continuous part.

        Parameters
        ----------
        x : array_like
            Values of the variable of interest.
        given : dict
            See :meth:`conditional_cdf`.
        i : int, optional
            The variable of interest. Default: the one variable that is not given.
        order : int, optional
            1 (default), or 2 for the second-order densities.
        given_delta, fillna, **solver_kwargs :
            See :meth:`conditional_cdf`. The weights of the parts use normalized densities,
            as there.
        normalize_pdf : bool, optional
            Normalize the conditional densities of the components, see
            :meth:`MultivariateSaddlePointApprox.conditional_pdf`. Default False: it
            integrates over a profile of the cgf for every given value, which takes minutes
            for a compound sum. Prefer ``order=2`` instead: for two lines of compound sums
            with gamma claims it was within 1% of the exact density, against 3-8% at order 1.
        """
        _check_order(order)
        wrapper = PandasWrapper(x)
        x_arr = np.asarray(x, dtype=float)
        flat = x_arr.reshape(-1)
        I, J, values, spans = self._conditional_setup(given, i, given_delta)  # noqa: E741
        if len(I) != 1:
            raise ValueError("conditional_pdf needs a single variable of interest")
        n, xJ = self._given_rows(values, flat.size)
        flat = np.broadcast_to(flat, (n,))
        shape = x_arr.shape if x_arr.size == n else (n,)
        y = np.full(n, np.nan)
        rows, inverse = self._conditional_rows(xJ)
        for r, row in enumerate(rows):
            at = np.flatnonzero(inverse == r)
            parts = self._conditional_parts(I, J, row, spans, order, True, **solver_kwargs)
            if not parts:
                continue
            total = np.zeros(at.size)
            for part in parts:
                if part["k"] is None or not part["I_free"]:
                    continue
                total += part["weight"] * self._part_pdf(
                    part, J, row, flat[at], order, normalize_pdf, **solver_kwargs
                )
            total[np.isnan(flat[at])] = np.nan
            y[at] = total
        y = np.where(np.isnan(y), fillna, y).reshape(shape)
        return float(y) if y.ndim == 0 else wrapper.wrap(y)

    def _part_pdf(self, part, J, xJ, x, order, normalize_pdf, **solver_kwargs):
        """The conditional density of the free variable of interest in one part."""
        k = part["k"]
        approx = self._component_marginal(k, part["local"])
        lo, hi = self._supports(self.components[k])
        m = part["local"][part["pos_I"][0]]
        inside = (x > lo[m]) & (x < hi[m])
        y = np.zeros(x.shape)
        if not np.any(inside):
            return y
        if not part["J_free"]:
            val = approx.pdf(
                x=x[inside], normalize_pdf=normalize_pdf, order=order, **solver_kwargs
            )
        elif part["at_bound"]:
            val = np.nan
        else:
            free = self._free(k)
            givenJ = {pos: xJ[J.index(free[part["local"][pos]])] for pos in part["pos_J"]}
            val = approx.conditional_pdf(
                x[inside],
                given=givenJ,
                i=part["pos_I"][0],
                normalize_pdf=normalize_pdf,
                order=order,
                **solver_kwargs,
            )
        y[inside] = np.asarray(val, dtype=float).reshape(-1)
        return y

    def _part_ppf(self, part, J, xJ, q, order, **solver_kwargs):
        """A quantile of the conditional distribution within one part, for a bracket."""
        if part["k"] is None or not part["I_free"]:
            return next(iter(part["values"].values()))
        approx = self._component_marginal(part["k"], part["local"])
        if not part["J_free"]:
            return float(approx.ppf(q))
        free = self._free(part["k"])
        givenJ = {pos: xJ[J.index(free[part["local"][pos]])] for pos in part["pos_J"]}
        backend = "Kolassa" if order == 2 else "Skovgaard"
        return float(
            approx.conditional_ppf(
                q, given=givenJ, i=part["pos_I"][0], backend=backend, **solver_kwargs
            )
        )

    def _part_center(self, part, J, xJ, **solver_kwargs):
        r"""
        The conditional mean of the variable of interest in one part, to first order: its
        value if it is fixed, else :math:`K_i'(\tau_0)`, the singular point of the
        component's conditional cdf, or its mean if no given coordinate is free. NaN where the
        given value has no saddle point.
        """
        if part["k"] is None or not part["I_free"]:
            return next(iter(part["values"].values()))
        approx = self._component_marginal(part["k"], part["local"])
        if not part["J_free"]:
            return float(np.squeeze(approx.cgf.dK0))
        if part["at_bound"]:
            return np.nan
        free = self._free(part["k"])
        given = [xJ[J.index(free[part["local"][pos]])] for pos in part["pos_J"]]
        i = part["pos_I"][0]
        tau0 = approx._conditional_denominator_saddle(i, part["pos_J"], given, **solver_kwargs)
        return float(approx.cgf.dK(tau0)[i])

    def _lattice_conditional_ppf(self, q, parts, J, xJ, delta, order, **solver_kwargs):
        """The lattice quantiles of :meth:`conditional_ppf` at the 1-d ``q``, for one ``xJ``."""
        centers = [self._part_center(p, J, xJ, **solver_kwargs) for p in parts]
        if not np.all(np.isfinite(centers)):
            return np.full(q.shape, np.nan)
        # The lattice: through a fixed value, else through a bound of a support, else through 0
        fixed = [c for p, c in zip(parts, centers) if p["k"] is None or not p["I_free"]]
        if fixed:
            origin = fixed[0]
        else:
            part = parts[0]
            marginal = self._component_marginal(part["k"], [part["local"][part["pos_I"][0]]])
            bounds = UnivariateSaddlePointApprox(marginal.cgf).support()
            origin = next((b for b in bounds if np.isfinite(b)), 0.0)
        span = np.array([delta])
        known = {}

        def G(n):
            if n not in known:
                v = origin + n * delta
                total = 0.0
                for p, c in zip(parts, centers):
                    F = self._part_cdf(p, J, xJ, np.array([[v]]), span, order, **solver_kwargs)[0]
                    # NaN where the saddle point leaves the conditional support of the part
                    total += p["weight"] * (F if np.isfinite(F) else float(v > c))
                known[n] = total
            return known[n]

        mean = sum(p["weight"] * c for p, c in zip(parts, centers))
        n0 = int(np.ceil((mean - origin) / delta))
        step = max(1, int(np.ptp(centers) / delta / 2))
        return np.array([origin + _smallest_index_reaching(G, v, n0, step) * delta for v in q])

    def conditional_ppf(
        self,
        q,
        given,
        i=None,
        order=1,
        delta=None,
        given_delta=None,
        normalize_pdf=True,
        xtol=1e-10,
        fillna=np.nan,
        **solver_kwargs,
    ):
        r"""
        The inverse of :meth:`conditional_cdf` in :math:`x`, for one variable of interest.

        For a continuous variable, the quantile lies between the smallest and the largest
        quantile of the parts at the same probability; between them, Brent's method. Inside the
        jump of a point mass, a part in which :math:`X_i` is fixed, the quantile is its value,
        exactly.

        With ``delta``, :math:`X_i` lies on a lattice in every part, and the quantile is the
        smallest lattice point :math:`v` with :math:`\hat F(v\mid x_J)\geq q`, for the lattice
        :meth:`conditional_cdf`. The lattice runs through a fixed value of :math:`X_i`, e.g., the
        zero loss of a line without claims, else through a finite bound of the support of
        :math:`X_i` in the first part, else through 0. Where the lattice cdf of a part is NaN, as
        its saddle point leaves the conditional support, it is taken to be 1 above the
        conditional mean and 0 below it, as in
        :meth:`MultivariateSaddlePointApprox.conditional_ppf`.

        Parameters
        ----------
        q : array_like
            Probabilities, in :math:`(0, 1)`.
        given : dict
            See :meth:`conditional_cdf`.
        i : int, optional
            The variable of interest. Default: the one variable that is not given.
        order, given_delta, normalize_pdf, fillna, **solver_kwargs :
            See :meth:`conditional_cdf`.
        delta : float, optional
            Lattice span of the variable of interest, see above.
        xtol : float, optional
            Absolute tolerance on the quantile, for a continuous variable.
        """
        _check_order(order)
        wrapper = PandasWrapper(q)
        q_arr = np.asarray(q, dtype=float)
        if np.any((q_arr <= 0) | (q_arr >= 1)):
            raise ValueError("q must lie in (0, 1)")
        flat = q_arr.reshape(-1)
        I, J, values, spans = self._conditional_setup(given, i, given_delta)  # noqa: E741
        if len(I) != 1:
            raise ValueError("conditional_ppf needs a single variable of interest")
        if delta is not None and not (np.isfinite(delta) and delta > 0):
            raise ValueError("delta must be positive")
        n, xJ = self._given_rows(values, flat.size)
        flat = np.broadcast_to(flat, (n,))
        shape = q_arr.shape if q_arr.size == n else (n,)
        y = np.full(n, np.nan)
        rows, inverse = self._conditional_rows(xJ)
        for r, row in enumerate(rows):
            parts = self._conditional_parts(
                I, J, row, spans, order, normalize_pdf, **solver_kwargs
            )
            if not parts:
                continue
            if delta is not None:
                at = np.flatnonzero(inverse == r)
                y[at] = self._lattice_conditional_ppf(
                    flat[at], parts, J, row, float(delta), order, **solver_kwargs
                )
                continue

            def F(v, parts=parts, row=row):
                pt = np.array([[v]])
                return float(
                    sum(
                        p["weight"]
                        * self._part_cdf(p, J, row, pt, np.zeros(1), order, **solver_kwargs)[0]
                        for p in parts
                    )
                )

            points = {}
            for p in parts:
                if p["k"] is None or not p["I_free"]:
                    v = next(iter(p["values"].values()))
                    points[v] = points.get(v, 0.0) + p["weight"]
            for at in np.flatnonzero(inverse == r):
                qq = flat[at]
                ends = [self._part_ppf(p, J, row, qq, order, **solver_kwargs) for p in parts]
                ends = [e for e in ends if np.isfinite(e)]
                if not ends:
                    continue
                a, b = min(ends), max(ends)
                width = max(b - a, 1e-3 * max(1.0, abs(a)))
                fa, fb = F(a), F(b)
                for step in range(60):
                    if fa < qq <= fb or (fa == qq and a in points):
                        break
                    if np.isnan(fa) or np.isnan(fb):
                        break
                    if not fa < qq:
                        a -= width * 2**step
                        fa = F(a)
                    if fb < qq:
                        b += width * 2**step
                        fb = F(b)
                jump = [v for v, w in points.items() if a <= v <= b and F(v) - w < qq <= F(v)]
                if jump:
                    y[at] = jump[0]
                elif np.isfinite(fa) and np.isfinite(fb) and fa < qq <= fb:
                    y[at] = b if fb == qq else spo.brentq(lambda v: F(v) - qq, a, b, xtol=xtol)
        y = np.where(np.isnan(y), fillna, y).reshape(shape)
        return float(y) if y.ndim == 0 else wrapper.wrap(y)
