"""
Tests for the fourth derivative tensor of a multivariate cumulant generating function,
``MultivariateCumulantGeneratingFunction.d4K`` and ``d4K0``, and ``diff.Quadressian``.
"""

import itertools

import numpy as np
import pytest

import spapprox as spa
from spapprox import MultivariateCumulantGeneratingFunction as MCGF
from spapprox.cgf_base import has_numdifftools
from spapprox.diff import _has_findiff as has_findiff
from spapprox.diff import block_diag_4d, transform_rank4_tensor

_rng = np.random.default_rng(3)
_S3 = np.array([[1, 0.3, 0.1], [0.3, 1, 0.2], [0.1, 0.2, 1.0]])
_G1, _G2 = _rng.normal(size=(3, 3)), _rng.normal(size=(3, 3))
_A1, _A2 = _G1 @ _G1.T, _G2 @ _G2.T - 1
_X = _rng.normal(size=(15, 3))


def _without_d4K(cgf):
    """The same cgf with its d4K dropped, so d4K falls back to differencing d3K."""
    return MCGF(
        cgf._K,
        dim=cgf.dim,
        loc=cgf.loc,
        scale=cgf.scale,
        dK=cgf._dK,
        d2K=cgf._d2K,
        d3K=cgf._d3K,
        domain=cgf.domain,
    )


def _is_symmetric(T):
    return all(
        np.allclose(T, np.transpose(T, p), rtol=1e-12, atol=1e-12 * np.max(np.abs(T)))
        for p in itertools.permutations(range(4))
    )


# (factory, points inside the domain)
_FACTORIES = {
    "multivariate_norm": (
        lambda: spa.multivariate_norm(loc=[1, 2], scale=[1, 2]),
        [[0.1, -0.3]],
    ),
    "bivariate_gamma": (
        lambda: spa.bivariate_gamma(a=[0.7, 1.3, 2.1]),
        [[0.1, 0.2], [-0.5, 0.3], [0, 0]],
    ),
    "bivariate_gamma_a0_zero": (lambda: spa.bivariate_gamma(a=[0, 1.3, 2.1]), [[0.1, 0.2]]),
    "bivariate_poisson": (lambda: spa.bivariate_poisson(mu=[1, 2, 0.5]), [[0.1, -0.2], [0, 0]]),
    "jensen_multivariate_gamma": (
        lambda: spa.jensen_multivariate_gamma(a=2, sigma=_S3),
        [[0.1, 0.2, -0.1], [0, 0, 0]],
    ),
    "multinomial": (
        lambda: spa.multinomial(n=7, p=[0.2, 0.3, 0.1, 0.4]),
        [[0.1, -0.4, 0.3], [0, 0, 0]],
    ),
    "multivariate_empirical": (
        lambda: spa.multivariate_empirical(_X),
        [[0.1, -0.2, 0.3], [0, 0, 0]],
    ),
    "multivariate_quadratic_form": (
        lambda: spa.multivariate_quadratic_form(
            [_A1, _A2], mu=[0.5, -1, 0.3], b=[[1, 0, 2], [0, 1, -1]]
        ),
        [[0.005, 0.002], [0, 0], [-0.01, 0.004]],
    ),
    # Eigenvalues near 10 and more: a fixed difference step of 1e-3 is off by percents here
    "multivariate_quadratic_form_large": (
        lambda: spa.multivariate_quadratic_form([10 * _A1, 5 * _A2], mu=[0.5, -1, 0.3]),
        [[0.001, 0.0005], [0, 0]],
    ),
    "multivariate_sample_mean": (
        lambda: spa.multivariate_sample_mean(spa.bivariate_gamma(a=[0.7, 1.3, 2.1]), 5),
        [[0.5, 1.0]],
    ),
}


@pytest.mark.parametrize("name", list(_FACTORIES))
def test_exact_d4K_matches_difference_of_d3K(name):
    make, ts = _FACTORIES[name]
    cgf = make()
    assert cgf._d4K is not None
    ts = np.asarray(ts, dtype=float)
    exact = np.asarray(cgf.d4K(ts))
    assert exact.shape == (len(ts),) + (cgf.dim,) * 4
    numerical = np.asarray(_without_d4K(cgf).d4K(ts))
    scale = max(np.max(np.abs(exact)), 1e-300)
    assert np.max(np.abs(exact - numerical)) / scale < 1e-8
    for T in exact:
        assert _is_symmetric(T)


@pytest.mark.parametrize("name", list(_FACTORIES))
def test_d4K0_matches_d4K_at_zero(name):
    cgf = _FACTORIES[name][0]()
    assert np.allclose(cgf.d4K0, cgf.d4K(np.zeros(cgf.dim)), rtol=1e-12, atol=1e-12)


def test_d4K0_empirical_is_sample_cumulant():
    cgf = spa.multivariate_empirical(_X)
    z = (_X - _X.mean(0)) / _X.std(0) * _X.std(0)  # the cgf's d4K0 is of the unscaled data
    c = z - z.mean(0)
    m4 = np.einsum("oi,oj,ok,ol->ijkl", c, c, c, c) / len(c)
    m2 = c.T @ c / len(c)
    k4 = (
        m4
        - np.einsum("ij,kl->ijkl", m2, m2)
        - np.einsum("ik,jl->ijkl", m2, m2)
        - np.einsum("il,jk->ijkl", m2, m2)
    )
    assert np.allclose(cgf.d4K0, k4)


def test_transform_rank4_tensor_and_block_diag():
    A = _rng.normal(size=(2, 3))
    T = _rng.normal(size=(3,) * 4)
    ref = np.zeros((2,) * 4)
    for i, j, k, l in itertools.product(range(2), repeat=4):  # noqa: E741
        for m, n, o, p in itertools.product(range(3), repeat=4):
            ref[i, j, k, l] += A[i, m] * A[j, n] * A[k, o] * A[l, p] * T[m, n, o, p]
    assert np.allclose(transform_rank4_tensor(T, A), ref)
    assert np.allclose(transform_rank4_tensor(T, np.ones(3)), T)
    B = block_diag_4d(np.ones((1,) * 4), 2 * np.ones((2,) * 4))
    assert B.shape == (3,) * 4
    assert B[0, 0, 0, 0] == 1 and B[1:, 1:, 1:, 1:].sum() == 32 and B.sum() == 33


@pytest.mark.skipif(not has_findiff, reason="No findiff")
def test_quadressian():
    from spapprox.diff import Quadressian

    c = np.array([1, 2, 3.0])
    t = np.array([0.1, 0.2, 0.05])
    Q = Quadressian(lambda t: np.log(1 + np.asarray(t) @ c), 3)(t)
    exact = -6 * np.einsum("i,j,k,l->ijkl", c, c, c, c) / (1 + t @ c) ** 4
    assert np.allclose(Q, exact, rtol=1e-3)


@pytest.mark.parametrize(
    "scale",
    [2.0, np.array([1.0, 3.0]), np.array([[1.0, 0.5], [0.2, 1.0]]), np.array([[1.0, 0.5]])],
)
def test_loc_and_scale(scale):
    base = spa.bivariate_gamma(a=[0.7, 1.3, 2.1])
    cgf = MCGF(
        base._K,
        dim=np.atleast_2d(scale).shape[0] if np.ndim(scale) == 2 else 2,
        loc=1.0,
        scale=scale,
        d3K=base._d3K,
        d4K=base._d4K,
        domain=base.domain,
    )
    t = np.full(cgf.dim, 0.05)
    A = np.diag(scale) if np.ndim(scale) == 1 else np.atleast_2d(scale)
    A = scale * np.eye(2) if np.ndim(scale) == 0 else A
    ref = transform_rank4_tensor(base.d4K(A.T @ t), A)
    assert np.allclose(cgf.d4K(t), ref)
    assert np.allclose(cgf.d4K0, transform_rank4_tensor(base.d4K0, A))


def test_algebra():
    g1, g2 = spa.gamma(2), spa.gamma(3, scale=2)
    m = MCGF.from_univariate(g1, g2)
    t = np.array([0.1, 0.2])
    T = m.d4K(t)
    assert np.isclose(T[0, 0, 0, 0], g1.d4K(0.1)) and np.isclose(T[1, 1, 1, 1], g2.d4K(0.2))
    assert np.count_nonzero(T) == 2
    assert np.allclose(m.d4K0[[0, 1], [0, 1], [0, 1], [0, 1]], [g1.d4K0, g2.d4K0])
    # Shift, scaling, vector scaling
    assert np.allclose((m + 1).d4K(t), T)
    assert np.allclose((2 * m).d4K(t / 2), 16 * T)
    assert np.allclose(m.mul(np.array([1.0, 2.0])).d4K(t * [1, 0.5]), T * np.einsum(
        "i,j,k,l->ijkl", *[np.array([1.0, 2.0])] * 4
    ))
    # Sum of independent random vectors, and with a univariate variable added to each
    assert np.allclose((m + m).d4K(t), 2 * T)
    mu = m + spa.gamma(1)
    assert np.allclose(mu.d4K(t), T + spa.gamma(1).d4K(t.sum()))
    # Marginals
    assert np.isclose(m[1].d4K(0.2), g2.d4K(0.2))
    assert np.allclose(m[[1]].d4K(np.array([0.2])), g2.d4K(0.2))
    s = m.ldot(np.array([1.0, 1.0]))
    assert np.isclose(s.d4K(0.1), g1.d4K(0.1) + g2.d4K(0.1))
    # Stacking with a multivariate block
    st = MCGF.from_cgfs(m, spa.exponential())
    T3 = st.d4K(np.array([0.1, 0.2, 0.3]))
    assert np.allclose(T3[:2, :2, :2, :2], T) and np.isclose(T3[2, 2, 2, 2], 6 / 0.7**4)
    assert np.allclose(st.d4K0[:2, :2, :2, :2], m.d4K0)


def test_vectorized_and_fillna():
    cgf = spa.bivariate_gamma(a=[0.7, 1.3, 2.1])
    ts = np.array([[0.1, 0.2], [0.6, 0.6], [-0.2, 0.1]])  # the middle one is outside
    T = cgf.d4K(ts)
    assert T.shape == (3, 2, 2, 2, 2)
    assert np.all(np.isnan(T[1])) and np.all(np.isfinite(T[[0, 2]]))
    assert np.allclose(T[0], cgf.d4K(ts[0]))
    assert np.all(cgf.d4K(ts[1], fillna=0) == 0)


def test_fallback_with_exact_d3K_near_boundary():
    cgf = spa.bivariate_gamma(a=[0.7, 1.3, 2.1])
    t = np.array([0.49, 0.49])  # t1 + t2 < 1 is close to its bound
    assert np.allclose(_without_d4K(cgf).d4K(t), cgf.d4K(t), rtol=1e-6)


def test_fallback_step_in_empirical_tail():
    # K_mm is about 1e-5 here; the curvature step 1e-3 / sqrt(K_mm) alone would be 0.3, and the
    # difference off by 2e-4
    x = np.random.default_rng(1).standard_normal((40, 2))
    x[:, 0] = np.exp(x[:, 0])
    cgf = spa.multivariate_empirical(x)
    for t in ([5.0, 5.0], [8.0, -6.0]):
        exact = np.asarray(cgf.d4K(t, loc=0, scale=1))
        numerical = np.asarray(_without_d4K(cgf).d4K(t, loc=0, scale=1))
        assert np.max(np.abs(numerical - exact)) / np.max(np.abs(exact)) < 1e-7


@pytest.mark.skipif(not has_findiff, reason="No findiff")
def test_fallback_K_only_findiff():
    base = MCGF.from_univariate(spa.gamma(2), spa.gamma(3))
    cgf = MCGF(lambda t: base.K(t), dim=2, domain=base.domain, numdiff_backend="findiff")
    t = np.array([0.1, 0.2])
    assert np.allclose(cgf.d4K(t), base.d4K(t), rtol=1e-2, atol=1e-2)


@pytest.mark.slow
@pytest.mark.skipif(not has_numdifftools, reason="No numdifftools")
def test_fallback_K_only_numdifftools():
    cgf = MCGF(lambda t: np.sum(np.asarray(t) ** 2, axis=-1) / 2 + np.exp(t[..., 0]), dim=2)
    T = cgf.d4K(np.array([0.1, 0.2]))
    ref = np.zeros((2,) * 4)
    ref[0, 0, 0, 0] = np.exp(0.1)
    assert np.allclose(T, ref, atol=1e-4)


def _old_d4K_central(cgf, t):
    """The difference of the transformed d3K that the Kolassa cdf used before d4K existed."""
    t = np.asarray(t, dtype=float)
    T4 = np.empty((cgf.dim,) * 4)
    for m in range(cgf.dim):
        h = 1e-3 * max(1.0, abs(t[m]))
        e = np.zeros(cgf.dim)
        e[m] = h
        f = {j: np.asarray(cgf.d3K(t + j * e)) for j in (-2, -1, 1, 2)}
        T4[..., m] = (8 * (f[1] - f[-1]) - (f[2] - f[-2])) / (12 * h)
    return T4


def test_kolassa_tensor_unchanged():
    cgf = spa.bivariate_gamma(a=[0.7, 1.3, 2.1]).ldot(np.array([[1.0, 0.5], [0.2, 1.0]]))
    t = np.array([0.1, 0.05])
    new = np.asarray(cgf.d4K(t))
    assert np.allclose(new, _old_d4K_central(cgf, t), rtol=1e-6)
    assert np.allclose(np.asarray(_without_d4K(cgf).d4K(t)), new, rtol=1e-8)
