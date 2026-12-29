"""Sums of many cgfs: each addition used to nest one more call, a RecursionError from about 400."""

import numpy as np
import pytest

import spapprox as spa

NAMES = ["K", "dK", "d2K", "d3K", "d4K"]


def chain(cgf, n):
    out = cgf
    for _ in range(n - 1):
        out = out + cgf
    return out


@pytest.mark.parametrize("build", ["left", "right", "sum", "shift", "scale"])
def test_long_univariate_sum(build):
    n, x = 1000, spa.gamma(a=2)
    if build == "left":
        cgf, a, b = chain(x, n), 1, 0
    elif build == "right":
        cgf, a, b = x, 1, 0
        for _ in range(n - 1):
            cgf = x + cgf
    elif build == "sum":
        cgf, a, b = sum(x for _ in range(n)), 1, 0
    elif build == "shift":  # a shift between the additions
        cgf, a, b = x, 1, n - 1
        for _ in range(n - 1):
            cgf = cgf + x + 1
    else:  # a scale and a shift between the additions
        cgf, a, b = x, 1, 0
        for i in range(n - 1):
            s = 2 if i % 2 == 0 else 0.5
            cgf, a, b = s * (cgf - 1) + s * a * x, s * a, s * (b - 1)
    exact = a * spa.gamma(a=2 * n) + b
    t = np.array([-1.0, -0.1, 0.0, 0.1, 0.3]) / a
    for name in NAMES:
        np.testing.assert_allclose(
            getattr(cgf, name)(t), getattr(exact, name)(t), rtol=1e-9, atol=1e-8, err_msg=name
        )
    q = exact.dK0 + np.array([-2, 0.5, 2]) * np.sqrt(exact.d2K0)
    got = spa.UnivariateSaddlePointApprox(cgf).cdf(q)
    np.testing.assert_allclose(got, spa.UnivariateSaddlePointApprox(exact).cdf(q), rtol=1e-6)


def test_long_multivariate_sum():
    n, scale = 600, np.array([2.0, 0.5])
    x = spa.MultivariateCumulantGeneratingFunction.from_univariate(spa.gamma(2), spa.poisson(3))
    exact = spa.MultivariateCumulantGeneratingFunction.from_univariate(
        spa.gamma(2 * n), spa.poisson(3 * n)
    )
    t = np.array([[0.1, -0.2], [-0.3, 0.1], [0.0, 0.0]])
    for cgf, ref in [
        (chain(x, n), exact),
        (chain(x, n // 2).mul(scale) + chain(x, n // 2).mul(scale) + 1, exact.mul(scale) + 1),
    ]:
        for name in NAMES:
            np.testing.assert_allclose(
                getattr(cgf, name)(t), getattr(ref, name)(t), rtol=1e-9, err_msg=name
            )


def test_multivariate_matrix_scale():
    A = np.array([[1.0, 0.5], [-0.3, 2.0]])
    x = spa.MultivariateCumulantGeneratingFunction.from_univariate(spa.gamma(2), spa.poisson(3))
    y = spa.multivariate_norm(loc=[1.0, 2.0], cov=np.array([[1.0, 0.3], [0.3, 2.0]]))
    v = np.array([2.0, 0.5])
    t = np.array([[0.05, -0.2], [-0.3, 0.1]])
    cgf = ((x + y).ldot(A) + x.ldot(A) + 1).mul(v) + y
    exact = (x + x + y).K(t * v @ A) + (t * v).sum(axis=1) + y.K(t)
    np.testing.assert_allclose(cgf.K(t), exact, rtol=1e-12)


def test_sum_keeps_its_terms():
    """Changing an operand in place afterwards does not change the sum, nor the other way around."""
    x, y = spa.gamma(a=2) + 1, spa.norm(loc=1, scale=2)
    s = x + y
    total = s + x
    t = np.array([-0.5, 0.2])
    before = s.K(t), total.K(t)
    x.mul(3, inplace=True)
    y.add(5, inplace=True)
    np.testing.assert_array_equal(s.K(t), before[0])
    s.mul(2, inplace=True)
    np.testing.assert_array_equal(total.K(t), before[1])
    np.testing.assert_allclose(s.K(t / 2), before[0])
    np.testing.assert_allclose((s + spa.norm()).K(t / 2), before[0] + spa.norm().K(t / 2))


def test_domain_of_a_long_sum():
    cgf = chain(spa.gamma(a=2), 500) + 2 * spa.gamma(a=1)
    assert np.isfinite(cgf.K(0.49))
    assert np.isnan(cgf.K(0.51))
