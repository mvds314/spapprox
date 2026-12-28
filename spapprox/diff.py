"""
Wrappers around the findiff package for fast numerical differentiation
https://pypi.org/project/findiff/
https://findiff.readthedocs.io/en/latest/
"""

import itertools

import numpy as np

try:
    import findiff as fd
except ImportError:
    _has_findiff = False
else:
    _has_findiff = True

# Offsets 1, 1/2, ..., 2^-52 used to locate the nearest NaN of a function, see
# PartialDerivative._length_scale
_PROBES = np.power(2.0, -np.arange(53))


def _transform_axes(T, A):
    """
    Apply the matrix ``A[r]`` to axis ``r`` of ``T``, one axis at a time: for rank :math:`r` in
    :math:`d` dimensions that takes :math:`O(d^{r+1})` operations, a single sum over all indices
    :math:`O(d^{2r})`.
    """
    for Ai in A:
        # Contracts the first axis and appends the new one, so the axes end in their old order.
        # A plain matrix product, as np.tensordot is slow for small tensors
        rest = T.shape[1:]
        T = (T.reshape(T.shape[0], -1).T @ Ai.T).reshape(*rest, Ai.shape[0])
    return T


def transform_rank3_tensor(T, *A):
    r"""
    Transform a rank 3 tensor T with a transformation matrix A, along each axis.

    The transformation is given by:

    .. math::
        T_{ijk} = \sum_{l,m,n} A_{il} A_{jm} A_{kn} T_{lmn},

    which in matrix notation can be written as:

    .. math::
        T = A \cdot T \cdot A^T \cdot A^T \cdot A^T.

    With three matrices :math:`A, B, C`, the transformation is
    :math:`T_{ijk} = \sum_{l,m,n} A_{il} B_{jm} C_{kn} T_{lmn}`.

    Parameters
    ----------
    T : np.ndarray
        Rank 3 tensor
    *A : np.ndarray
        Transformation matrices, one, or three (one for each axis).
        They can also be provided as vectors, in which case they are assumed to be diagonal matrices with the diagonal given.
    """
    T = np.asanyarray(T)
    assert T.ndim == 3, "Input tensor should be rank 3"
    if len(A) == 1:
        A = [A[0]] * 3
    assert len(A) == 3, "Provide either one or three transformation matrices"
    A = [np.diag(Ai) if np.ndim(Ai) == 1 else np.asanyarray(Ai) for Ai in A]
    return _transform_axes(T, A)


def transform_rank4_tensor(T, *A):
    r"""
    Transform a rank 4 tensor T with a transformation matrix A, along each axis:

    .. math::
        T_{ijkl} = \sum_{m,n,o,p} A_{im} A_{jn} A_{ko} A_{lp} T_{mnop}.

    With four matrices, the :math:`r`-th one acts on the :math:`r`-th axis. See
    :func:`transform_rank3_tensor`.

    Parameters
    ----------
    T : np.ndarray
        Rank 4 tensor
    *A : np.ndarray
        Transformation matrices, one, or four (one for each axis). They can also be provided
        as vectors, in which case they are assumed to be diagonal matrices with the diagonal
        given.
    """
    T = np.asanyarray(T)
    assert T.ndim == 4, "Input tensor should be rank 4"
    if len(A) == 1:
        A = [A[0]] * 4
    assert len(A) == 4, "Provide either one or four transformation matrices"
    A = [np.diag(Ai) if np.ndim(Ai) == 1 else np.asanyarray(Ai) for Ai in A]
    return _transform_axes(T, A)


def _block_diag_nd(rank, tensors):
    """
    Block diagonal tensor of the given rank, with the tensors as blocks along the diagonal.
    """
    if len(tensors) == 0:
        raise ValueError("At least one tensor should be provided")
    tensors = [np.asanyarray(tensor) for tensor in tensors]
    if not all(tensor.ndim == rank for tensor in tensors):
        raise ValueError(f"All tensors should be rank {rank}")
    dim = sum(tensor.shape[0] for tensor in tensors)
    result = np.zeros((dim,) * rank, dtype=np.result_type(*tensors))
    start = 0
    for tensor in tensors:
        block = slice(start, start + tensor.shape[0])
        result[(block,) * rank] = tensor
        start += tensor.shape[0]
    return result


def block_diag_3d(*tensors):
    """
    Equivalent to scipy.linalg.block_diag, but for 3d tensors.
    """
    return _block_diag_nd(3, tensors)


def block_diag_4d(*tensors):
    """
    Equivalent to scipy.linalg.block_diag, but for 4d tensors.
    """
    return _block_diag_nd(4, tensors)


class PartialDerivative:
    r"""
    Implements the partial derivative w.r.t. t:

    .. math::
        \partial^{\sum_k \alpha_k}_\alpha f(t),

    where the :math:`\alpha_k` form a tuple :math:`\alpha` with integers,
    indicating to differentiate :math:`\alpha_k` w.r.t. the :math:`k`-th
    component of :math:`t`.

    Based on the findiff package. Which only works for a grid of points.
    This class creates an appropriate grid around a point where to evaluate the derivative.
    And then applies the findiff package to evaluate the derivative.

    The function :math:`f`, to which the derivative is applied, is assumed to be a scalar-valued function.
    The domain of the function can either be field of scalars, i.e., the real numbers or some interval, or a vector space, i.e.,
    :math:`\mathbb{R}^d`, where :math:`d\geq1`.
    For a scalar valued domain, we still assume vector valued evaluation is possible!

    Domains are assumed to be rectangular, i.e., a Cartesian product of intervals.
    Domains are not explicitly defined, but are assumed to be implicitly defined by the function :math:`f`.
    The function should map to NaN if the point is not in the domain.

    The derivative itself can be vector valued, e.g., a gradient, or scalar valued, e.g., a partial derivative.
    Scalar valued derivatives have dimension 0.
    The function :math:`f` is assumed be scalar valued, but should support vector valued evaluation.
    Parameters
    ----------
    f : callable
        Function
    t : vector
        point at which to evaluate the derivative
    *orders : tuple with integers
        Derivatives w.r.t. arguments of f.
    dim : int or None, default None
        Used to prevent the 1-dim to be cast to scalar, i.e., if orders has lenght 1, the default is scalar.
        When None, it is inferred from orders, if set it should be consistent with orders.
    h : scalar, vector or None, default None
        Step size for the derivative. When None, it is chosen per evaluation point, see
        :meth:`_step`.
    acc : int
        Accuracy of the finite difference scheme
    """

    def __init__(self, f, *orders, dim=None, h=None, acc=2):
        self.orders = orders
        self.dim = dim
        if not _has_findiff:
            raise ImportError("The findiff package is required for this functionality")
        if not callable(f):
            raise TypeError("f should be callable")
        self.f = f
        self.h = h
        assert isinstance(acc, (int, np.integer)) and acc >= 2, (
            "accuracy should be an integer >= 2"
        )
        self.acc = int(acc)
        if self.h is not None and not np.isscalar(self.h) and len(self.h) != len(orders):
            raise ValueError(f"h should be a scalar or a vector of length {len(orders)}")

    @property
    def dim_image(self):
        """
        Dimension of the image of the partial derivative is scalar valued
        """
        return 0

    @property
    def orders(self):
        return self._orders

    @orders.setter
    def orders(self, orders):
        # Validation
        if not (np.isscalar(orders) or np.asanyarray(orders).ndim <= 1):
            raise ValueError("orders should be a scalar or vector")
        if not np.all(np.asanyarray(orders) == np.round(np.asanyarray(orders))):
            raise ValueError("orders should be integers")
        if np.any(np.asanyarray(orders) < 0) or np.sum(orders) < 1:
            raise ValueError("orders should be non-negative, with at least one positive order")
        # Set value
        del self.dim
        if np.isscalar(orders) or np.asanyarray(orders).ndim == 0:
            self._orders = int(orders)
        elif np.asanyarray(orders).ndim == 1 and len(orders) == 1:
            self._orders = int(orders[0])
        else:
            self._orders = tuple(int(i) for i in orders)

    @property
    def _half_width(self):
        """
        Number of grid points on each side of the evaluation point.

        Findiff applies the stencil on the whole grid, using forward (backward) stencils
        at the boundaries, which requires a grid of at least ``center_half + forward_max``
        points. The grid also has at least ``order`` points on each side.
        """
        if not hasattr(self, "_half_width_cache"):
            half = 0
            for order in set(np.atleast_1d(self.orders)):
                if order == 0:
                    continue
                coefs = fd.coefficients(int(order), self.acc)
                min_size = max(coefs["center"]["offsets"]) + max(coefs["forward"]["offsets"])
                half = max(half, int(order), int(np.ceil((min_size - 1) / 2)))
            self._half_width_cache = half
        return self._half_width_cache

    @property
    def _grid_size(self):
        if not hasattr(self, "_grid_size_cache"):
            self._grid_size_cache = 2 * self._half_width + 1
        return self._grid_size_cache

    @property
    def h(self):
        """
        Step size for the derivative, None if it is chosen per evaluation point
        """
        return self._h

    @h.setter
    def h(self, h):
        if h is None or np.all(np.asanyarray(h) > 0):
            self._h = h
        else:
            raise ValueError("h should be positive")

    def _step(self, t):
        r"""
        Step size at ``t``, a scalar if ``dim == 0`` and a vector of length ``dim`` otherwise.

        A user supplied ``h`` is returned as is. Otherwise the step balances the truncation
        error :math:`O(h^{acc})` against the rounding error :math:`O(\epsilon/h^n)` of an
        ``n``-th order derivative, :math:`h=\epsilon^{1/(n+acc)}L`, for a function that
        varies on the length scale :math:`L`. Near a boundary of the (implicit) domain, the
        function typically varies on the scale of the distance to that boundary, e.g.,
        :math:`-\log(1-t)` near one, so :math:`L` is the minimum of one and the distance from
        ``t`` to the nearest NaN of ``f`` along the axis, estimated up to a factor two. A
        boundary that ``t`` lies on is ignored, it is handled by one-sided stencils.
        """
        if self.h is not None:
            h = np.asanyarray(self.h, dtype=float)
            if self.dim == 0:
                assert h.ndim == 0, "h should be scalar if for scalar valued input"
                return float(h)
            if h.ndim == 0:
                return np.full(self.dim, float(h))
            assert h.ndim == 1 and len(h) == self.dim, (
                "h should be a scalar or a vector of length dim"
            )
            return h
        base = np.power(np.finfo(float).eps, 1 / (int(np.sum(self.orders)) + self.acc))
        if self.dim == 0:
            return base * self._length_scale(t, 1.0)
        return base * np.array([self._length_scale(t, e) for e in np.eye(self.dim)])

    def _length_scale(self, t, e):
        """
        Minimum of one and the distance from ``t`` to the nearest non-finite value of ``f`` along
        the direction ``e``, up to a factor two. A side where ``f`` is not finite arbitrarily
        close to ``t`` is ignored.
        """

        def finite(pts):
            return np.isfinite(np.asarray(self.f(pts), dtype=float))

        ok = finite(np.array([t + e, t - e]))
        if ok.all():
            return 1.0
        dist = []
        for sign in np.where(ok, 0, [1, -1]):
            if sign == 0:
                continue
            # The domain is convex, so the finite probes are those closer than the boundary
            side = finite(t + sign * np.multiply.outer(_PROBES, e))
            if side.any():
                dist.append(_PROBES[np.argmax(side)])
        return min([1.0] + dist)

    def _build_grid(self, t, h):
        # Initialize
        t = np.asanyarray(t)
        assert not np.isnan(self.f(t)).any(), "t should be in the domain"
        if not (t.ndim == self.dim == 0 or len(t) == self.dim):
            raise ValueError("Dimensions do not match")
        # Use central differences by default
        sel = [self._half_width] * self.dim if self.dim > 0 else [self._half_width]
        x = np.array(
            [t + i * h for i in range(-self._half_width, self._half_width + 1)]
        ).T
        # But adjust if t-h or t+h is not in the domain (for any of the components)
        if np.isnan(self.f(x.T)).any():
            assert not np.isnan(self.f(np.zeros_like(t))), "Zeros is asserted to be in the domain"
            if self.dim == 0:
                fx = self.f(x)
                if np.isnan(fx[self._half_width]):
                    raise AssertionError("Cannot be none at point to be evaluated")
                if np.isnan(fx[: self._half_width]).any():
                    # Shift to the right
                    if np.isnan(fx[self._half_width :]).any():
                        raise AssertionError(
                            f"Either t - {self._half_width}h up to t, or t up to t + {self._half_width}h should be in the domain"
                        )
                    shift = next(
                        i
                        for i in range(self._half_width + 1)
                        if not np.isnan(fx[i : self._half_width]).any()
                    )
                    sel[0] += -shift
                    x += h * shift
                elif np.isnan(fx[-1]):
                    # Shift to the left
                    if np.isnan(fx[: self._half_width]).any():
                        raise AssertionError(
                            f"Either t - {self._half_width}h up to t, or t up to t + {self._half_width}h should be in the domain"
                        )
                    shift = next(
                        i
                        for i in range(self._half_width + 1)
                        if not np.isnan(fx[self._half_width : self._grid_size - i]).any()
                    )
                    # Shift to the left
                    sel[0] += shift
                    x += -h * shift
                else:
                    raise RuntimeError("This should never happen, all cases should be handled")
            else:
                for i in range(self.dim):
                    xx = np.zeros((self._grid_size, self.dim))
                    xx[:, i] = x[i]
                    fxx = self.f(xx)
                    assert len(fxx) == self._grid_size, (
                        f"f is assumed to be scalar, {self._grid_size} retvals are expected when feeding t-{self._half_width}h,.., t,.. t+{self._half_width}h"
                    )
                    if not np.isnan(fxx).any():
                        continue
                    if np.isnan(fxx[self._half_width]).any():
                        raise AssertionError("Domain is assumed to be rectangular")
                    if np.isnan(fxx[: self._half_width]).any():
                        # Shift to the right
                        if np.isnan(fxx[self._half_width :]).any():
                            raise AssertionError(
                                f"Either t - {self._half_width}h up to t, or t up to t + {self._half_width}h should be in the domain"
                            )
                        shift = next(
                            i
                            for i in range(self._half_width + 1)
                            if not np.isnan(fxx[i : self._half_width]).any()
                        )
                        sel[i] += -shift
                        x[i] += h[i] * shift
                    elif np.isnan(fxx[-1]).any():
                        if np.isnan(fxx[: self._half_width]).any():
                            raise AssertionError(
                                f"Either t - {self._half_width}h up to t, or t up to t + {self._half_width}h should be in the domain"
                            )
                        shift = next(
                            i
                            for i in range(self._half_width + 1)
                            if not np.isnan(fxx[self._half_width : self._grid_size - i]).any()
                        )
                        # Shift to the left
                        sel[i] += shift
                        x[i] += -h[i] * shift
                    else:
                        raise RuntimeError("This should never happen, all cases should be handled")
                    if np.isnan(self.f(x[i])).any():
                        raise AssertionError("Shifts are assumed to fix any domain issues")
            if np.isnan(self.f(x.T)).any():
                raise AssertionError("Shifts are assumed to fix any domain issues")
        if self.dim == 0:
            return x, sel
        else:
            return (
                np.array(np.meshgrid(*[x[i] for i in range(self.dim)], indexing="ij"))
                .reshape((self.dim, self._grid_size**self.dim))
                .T
            ), sel

    def __call__(self, t):
        t = np.asanyarray(t)
        assert t.ndim <= 2, (
            "Only scalar, vector, or vectorized, as in lists with scalars or lists with vectors, evaluations are supported"
        )
        # Handle vectorized evaluation
        if t.ndim > 1:
            return np.array([self(tt) for tt in t])
        elif t.ndim == 1 and self.dim == 0:
            return np.array([self(tt) for tt in t])
        if self.dim == 0:
            if t.ndim not in [0, 1]:
                raise ValueError(
                    "Only scalar or vector input is supported for scalar valued functions"
                )
        elif t.ndim == 0 or len(t) != self.dim:
            raise ValueError("Dimensions do not match")
        if np.isnan(self.f(t)).any():
            retval = np.nan if self.dim_image == 0 else np.full(self.dim_image, np.nan)
        else:
            h = self._step(t)
            Xis, sel = self._build_grid(t, h)
            if self.dim == 0:
                retval = self.f(Xis)
                retval = self._findiff(retval)
            elif self.dim == 1:
                retval = self.f(Xis).reshape((self._grid_size, 1))
                retval = self._findiff(retval).squeeze()
            else:
                retval = self.f(Xis).reshape(tuple([self._grid_size] * self.dim))
                retval = self._findiff(retval)
            retval = retval.T[*sel] / np.prod(np.power(h, self.orders))
            assert t.ndim > 0 or retval.ndim == 0, "Return value should be scalar for scalar input"
        return retval

    @property
    def dim(self):
        if not hasattr(self, "_dim"):
            if np.isscalar(self.orders):
                dim = 0
            else:
                dim = len(self.orders)
                # For 1 dim case, we assume scalar instead of vector input
                dim = 0 if dim == 1 else dim
            self.dim = dim
        return self._dim

    @dim.setter
    def dim(self, dim):
        if dim is None:
            del self.dim
        else:
            if not isinstance(dim, int) or dim < 0:
                raise ValueError("dim should be a positive integer")
            if not hasattr(self, "_orders"):
                raise AssertionError("Cannot set dim before orders are specified")
            if np.isscalar(self.orders):
                if dim not in [0, 1]:
                    raise ValueError("Cannot set dim to value inconsistent with orders")
            elif len(self.orders) != dim:
                raise ValueError("Cannot set dim to value inconsistent with orders")
            if dim == 1 and np.isscalar(self.orders):
                self._orders = (self.orders,)
            self._dim = dim

    @dim.deleter
    def dim(self):
        if hasattr(self, "_dim"):
            delattr(self, "_dim")

    @property
    def _findiff(self):
        """
        See the documentation: https://findiff.readthedocs.io/en/latest/source/examples-basic.html#general-linear-differential-operators
        """
        if not hasattr(self, "_findiff_cache"):
            if self.dim == 0:
                if not np.isscalar(self.orders):
                    raise RuntimeError("Scalar valued input should have scalar valued orders")
                # Unit spacing, __call__ divides by the product of the steps
                self._findiff_cache = fd.Diff(0, 1.0, acc=self.acc) ** self.orders
            else:
                terms = [
                    fd.Diff(i, 1.0, acc=self.acc) ** order
                    for i, order in enumerate(self.orders)
                    if order > 0
                ]
                op = terms[0]
                for term in terms[1:]:
                    op = op * term
                self._findiff_cache = op
        return self._findiff_cache


class TensorDerivative:
    r"""
    Tensor derivative of order n for a function :math:`f` with a :math:`d`-dimensional domain.
    First order would be gradient, second order a Hessian, Tressian, etc.

    The tensor derivative is a symmetric tensor :math:`T(x)` of order :math:`n`, and has components:

    .. math::
        T(x)_{i_0,\ldots,i_{n-1}} = \partial^n_{i_0,\ldots,i_{n-1}} f(t),

    where :math:`0\leq i_0,\ldots,i_{n-1} < d` are the indices of the tensor and refer to the components of the
    domain of :math:`f`, :math:`\partial^n_{i_0,\ldots,i_{n-1}}` indicates differentiation to both components,
    :math:`i_0,\ldots,i_{n-1}` a number of times equal to their multiplicity.
    So, particularly, :math:`\partial^n_{0,\ldots,0}` indicates differentiating :math:`n` times w.r.t
    to the first component.
    """

    def __init__(self, f, dim, order, h=None, acc=2):
        if not isinstance(dim, int) or dim <= 0:
            raise ValueError("dim should be a positive integer")
        if h is None or np.asanyarray(h).ndim == 0:
            h = np.full((dim,) * order, h)
        else:
            h = np.asanyarray(h)
        if h.ndim != order or h.shape != (dim,) * order:
            raise ValueError(f"h should be a scalar or a matrix of size {dim}^{order}")
        if np.asanyarray(acc).ndim == 0:
            acc = np.full((dim,) * order, acc, dtype=int)
        else:
            acc = np.asanyarray(acc, dtype=int)
        if acc.ndim != order or acc.shape != (dim,) * order:
            raise ValueError(f"acc should be a scalar or a matrix of size {dim}^{order}")
        assert isinstance(order, int) and order >= 1, "order should be an integer >= 2"
        self.f = f
        self._partials = np.full(tuple([dim] * order), None, dtype=object)
        for ijk in itertools.product(*[range(dim)] * order):
            if self._partials[ijk] is not None:
                continue
            # Note, it is a symmetric tensor, so we only have to instantiate one of the equivalent components
            sorted_ijk = tuple(np.sort(ijk).tolist())
            if self._partials[sorted_ijk] is None:
                orders = [int(np.equal(ijk, i).sum()) for i in range(dim)]
                pd = PartialDerivative(f, *orders, dim=dim, h=h[ijk], acc=acc[ijk])
                self._partials[sorted_ijk] = pd
            self._partials[ijk] = self._partials[sorted_ijk]

    @property
    def order(self):
        return self._partials.ndim

    @property
    def dim(self):
        if self._partials.shape[0] == 0:
            raise AssertionError("Tensor derivatives cannot have dimension 0")
        return self._partials.shape[0]

    @property
    def f(self):
        if not hasattr(self, "_f_cache"):
            self.f = self._partials[(0,) * self.order].f
            assert all(p.f is self.f for p in self), "All functions should be the same"
        return self._f_cache

    @f.setter
    def f(self, f):
        if not callable(f):
            raise TypeError("f should be callable")
        self._f_cache = f

    @property
    def h(self):
        if not hasattr(self, "_h_cache"):
            self._h_cache = np.array([p.h for p in self]).reshape(self._partials.shape)
        return self._h_cache

    @property
    def acc(self):
        if not hasattr(self, "_acc_cache"):
            self._acc_cache = np.array([p.acc for p in self]).reshape(self._partials.shape)
        return self._acc_cache

    @property
    def shape(self):
        if not hasattr(self, "_shape_cache"):
            assert self._partials.ndim == self.order
            assert self._partials.shape == tuple([self.dim] * self.order)
            self._shape_cache = self._partials.shape
        return self._shape_cache

    def __getitem__(self, ijk):
        return self._partials[*ijk]

    def __iter__(self):
        for p in np.nditer(self._partials, flags=["refs_ok"]):
            yield p.tolist()

    def values(self, gen=False):
        if gen:
            return (v for v in self)
        else:
            return list(self.values(gen=True))

    def keys(self, gen=False, unique=False):
        """
        Return the keys of the tensor derivative

        Parameters
        ----------
        gen : bool
            If True, return a generator
        unique : bool
            If True, return the keys are unique upon permutation of the indices
        """
        if gen:
            if unique:
                return itertools.combinations_with_replacement(range(self.dim), self.order)
            else:
                return (k for k in itertools.product(*[range(self.dim)] * self.order))
        else:
            return list(self.keys(gen=True, unique=unique))

    def __len__(self):
        if not hasattr(self, "_len_cache"):
            self._len_cache = len(self._partials)
        return self._len_cache

    def __call__(self, t):
        t = np.asanyarray(t)
        # Handle vectorized evaluation
        if t.ndim > 1:
            return np.array([self(tt) for tt in t])
        elif t.ndim == 1 and self.dim == 0:
            return np.array([self(tt) for tt in t])
        # Some checks
        if self.dim == 0:
            if t.ndim not in [0, 1]:
                raise ValueError(
                    "Only scalar or vector input is supported for scalar valued functions"
                )
        elif t.ndim == 0 or len(t) != self.dim:
            raise ValueError("Dimensions do not match")
        # Evaluate
        retval = np.full(self.shape, np.nan)
        for ijk in self.keys(unique=True):
            val = self[ijk](t)
            # Set all the symmetrically equivalent values
            for ijkp in set(itertools.permutations(ijk, self.order)):
                retval[ijkp] = val
        return retval


class Gradient(TensorDerivative):
    r"""
    Implements the gradient derivative w.r.t. t:

    .. math::
        [\partial_1 f(t), \partial_2 f(t), \ldots, \partial_d f(t)],

    where :math:`d` is the dimension of :math:`t`.

    Parameters
    ----------
    f : callable
        Function
    dim : int
        Dimension of the domain of the function
    h : scalar or vector
        Step size for the derivative
    acc : int
        Accuracy of the finite difference scheme
    """

    def __init__(self, f, dim, h=None, acc=2):
        super().__init__(f, dim, 1, h=h, acc=acc)


class Hessian(TensorDerivative):
    r"""
    Implements the Hessian :math:`H(x)`, i.e., the second order tensor derivative of a
    function :math:`f` with a :math:`d`-dimensional domain.
    The Hessian is a (symmetric) matrix of dimension :math:`d` with components:

    .. math::
        H(x)_{ij} = \partial^2_{ij} f(t),

    where :math:`0\leq i,j < d` are the indices of the matrix and refer to the components of the
    domain of :math:`f`, :math:`\partial^2_{ij}` indicates differentiation to both component :math:`i`,
    and :math:`j`, and, particularly, :math:`\partial^2_{ii}` indicates differentiating twice w.r.t
    to component :math:`i`.

    Parameters
    ----------
    f : callable
        Function
    dim : int
        Dimension of the domain of the function
    h : scalar or vector
        Step size for the derivative
    acc : int
        Accuracy of the finite difference scheme
    """

    def __init__(self, f, dim, h=None, acc=2):
        super().__init__(f, dim, 2, h=h, acc=acc)


class Tressian(TensorDerivative):
    r"""
    Implements the third order tensor derivative :math:`T(x)` of a
    function :math:`f` with a :math:`d`-dimensional domain.

    On math.stackexchange, this derivative is, jokingly, referred to as the Tressian.
    https://math.stackexchange.com/questions/556951/third-order-term-in-taylor-series

    The Tressian is symmetric tensor :math:`T(x)` of order 3 with components:

    .. math::
        T(x)_{ijk} = \partial^3_{ijk} f(t),

    where :math:`0\leq i,j,k < d` are the indices of the tensor and refer to the components of the
    domain of :math:`f`, :math:`\partial^3_{ijk}` indicates differentiation w.r.t. components :math:`i`,
    :math:`j` and :math:`k`. So, for example, both :math:`\partial^3_{010}` and :math:`\partial_{100}`
    indicate differentiating twice w.r.t. the first component, and once w.r.t. to the second component
    in the domain of :math:`f`.

    Parameters
    ----------
    f : callable
        Function
    dim : int
        Dimension of the domain of the function
    h : scalar or vector
        Step size for the derivative
    acc : int
        Accuracy of the finite difference scheme
    """

    def __init__(self, f, dim, h=None, acc=2):
        super().__init__(f, dim, 3, h=h, acc=acc)


class Quadressian(TensorDerivative):
    r"""
    Implements the fourth order tensor derivative :math:`Q(x)` of a function :math:`f` with a
    :math:`d`-dimensional domain, the next one after the :class:`Tressian`.

    The Quadressian is a symmetric tensor of order 4 with components

    .. math::
        Q(x)_{ijkl} = \partial^4_{ijkl} f(t),

    where :math:`0\leq i,j,k,l < d` refer to the components of the domain of :math:`f`. Only one
    component per multiset of indices is computed, e.g., 35 for :math:`d=4`.

    Parameters
    ----------
    f : callable
        Function
    dim : int
        Dimension of the domain of the function
    h : scalar or vector
        Step size for the derivative
    acc : int
        Accuracy of the finite difference scheme
    """

    def __init__(self, f, dim, h=None, acc=2):
        super().__init__(f, dim, 4, h=h, acc=acc)
