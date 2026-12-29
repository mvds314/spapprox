"""Tests of noncentral_chi2, weighted_chi2 and quadratic_form, see docs/quadratic_forms_plan.md."""

import numpy as np
import pytest
import scipy.stats as sps

from spapprox import (
    RatioSaddlePointApprox,
    UnivariateSaddlePointApprox,
    chi2,
    multivariate_norm,
    multivariate_quadratic_form,
    multivariate_sample_mean,
    noncentral_chi2,
    quadratic_form,
    weighted_chi2,
)
from spapprox.cgf_base import has_numdifftools

if has_numdifftools:
    from spapprox.cgf_base import nd

from quadratic_form_data import KUONEN_FORMS, D, F, S, imhof_sf

# An indefinite form with a mean, a correlated covariance and a linear term
A_IND = np.array([[1.0, 0.5, 0.0], [0.5, -2.0, 0.3], [0.0, 0.3, 0.5]])
MU = np.array([0.5, -1.0, 0.2])
COV = np.array([[1.0, 0.3, 0.1], [0.3, 2.0, -0.4], [0.1, -0.4, 0.5]])
B = np.array([1.0, 0.0, -2.0])
C = 0.7


def trace_cumulants(A, mu, cov, b, c):
    """The first three cumulants of x^T A x + b^T x + c, x ~ N(mu, cov), by matrix algebra."""
    AS = A @ cov
    v = 2 * A @ mu + b
    k1 = np.trace(AS) + mu @ A @ mu + b @ mu + c
    k2 = 2 * np.trace(AS @ AS) + v @ cov @ v
    k3 = 8 * np.trace(AS @ AS @ AS) + 6 * v @ cov @ A @ cov @ v
    return k1, k2, k3


@pytest.mark.parametrize("df, nc", [(1, 0), (3, 2), (0.5, 4), (10, 0.1)])
def test_noncentral_chi2_vs_scipy(df, nc):
    cgf = noncentral_chi2(df=df, nc=nc)
    mean, var, skew = sps.ncx2(df, nc).stats(moments="mvs")
    assert np.allclose([cgf.dK0, cgf.d2K0, cgf.d3K0], [mean, var, skew * var**1.5])
    assert np.allclose([cgf.dK(0), cgf.d2K(0), cgf.d3K(0)], [mean, var, skew * var**1.5])
    # Analytic inverse of K'
    t = np.array([-3, -0.5, 0, 0.2, 0.45])
    assert np.allclose(cgf.dK_inv(cgf.dK(t)), t)
    # The saddle point cdf is close to the exact one; least so in the lower tail for df = 1,
    # where the density is infinite at zero (0.264 for 0.25)
    x = sps.ncx2(df, nc).ppf([0.05, 0.25, 0.5, 0.75, 0.95])
    approx = UnivariateSaddlePointApprox(cgf)
    assert np.allclose(approx.cdf(x=x), sps.ncx2(df, nc).cdf(x), rtol=0, atol=0.015)


def test_noncentral_chi2_central_is_chi2():
    t = np.linspace(-2, 0.45, 7)
    assert np.allclose(noncentral_chi2(df=3).K(t), chi2(df=3).K(t))
    assert np.allclose(noncentral_chi2(df=3).dK_inv([0.5, 3, 20]), chi2(df=3).dK_inv([0.5, 3, 20]))


def test_weighted_chi2_scaled_noncentral_chi2():
    # 2 * chi2(3, 1.5) - 0.5 * chi2(1, 0.4), as two scaled cgfs added
    cgf = weighted_chi2([2, -0.5], df=[3, 1], nc=[1.5, 0.4])
    ref = noncentral_chi2(3, 1.5)
    ref.scale = 2
    ref2 = noncentral_chi2(1, 0.4)
    ref2.scale = -0.5
    t = np.linspace(-0.9, 0.2, 9)
    assert np.allclose(cgf.K(t), ref.K(t) + ref2.K(t))
    assert np.allclose(cgf.dK(t), ref.dK(t) + ref2.dK(t))
    assert np.allclose(cgf.d2K(t), ref.d2K(t) + ref2.d2K(t))
    assert np.allclose(cgf.d3K(t), ref.d3K(t) + ref2.d3K(t))


def test_domain():
    cgf = weighted_chi2([2, -0.5, 0.1])
    # 1 / (2 * -0.5) < t < 1 / (2 * 2)
    assert np.isfinite(cgf.K([-0.99, 0, 0.24])).all()
    assert np.isnan(cgf.K([-1.01, 0.26])).all()
    # One-sided for definite forms: a negative definite form has t > 1 / (2 min lam)
    cgf = quadratic_form(-S(4))
    bound = 1 / (2 * np.linalg.eigvalsh(-S(4)).min())
    assert np.isfinite(cgf.K([bound + 1e-3, 0, 1e3])).all()
    assert np.isnan(cgf.K(bound - 1e-3))


def test_cumulants():
    cgf = quadratic_form(A_IND, mu=MU, cov=COV, b=B, c=C)
    k = trace_cumulants(A_IND, MU, COV, B, C)
    assert np.allclose([cgf.dK0, cgf.d2K0, cgf.d3K0], k)
    assert np.allclose([cgf.dK(0), cgf.d2K(0), cgf.d3K(0)], k)


@pytest.mark.skipif(not has_numdifftools, reason="No numdifftools")
def test_derivatives_numerically():
    cgf = quadratic_form(A_IND, mu=MU, cov=COV, b=B, c=C)
    # Inside the domain, -0.124 < t < 0.433, with room for the finite difference steps
    t = np.array([-0.06, -0.02, 0, 0.1, 0.3])
    assert np.isfinite(cgf.K(t)).all()
    for n, dnK in [(1, cgf.dK), (2, cgf.d2K), (3, cgf.d3K)]:
        num = np.array([nd.Derivative(cgf.K, n=n)(ti) for ti in t])
        assert np.allclose(dnK(t), num, rtol=1e-6), n


def test_matrix_form_is_canonical_form():
    # x ~ N(mu, I), x^T A x = sum lam_i chi2(1, nu_i^2), nu = P^T mu
    lam, P = np.linalg.eigh(A_IND)
    cgf = quadratic_form(A_IND, mu=MU)
    ref = weighted_chi2(lam, nc=(P.T @ MU) ** 2)
    t = np.linspace(-0.2, 0.4, 7)
    for f, g in [(cgf.K, ref.K), (cgf.dK, ref.dK), (cgf.d2K, ref.d2K), (cgf.d3K, ref.d3K)]:
        assert np.allclose(f(t), g(t))
    # Only the symmetric part of A matters
    upper = np.triu(A_IND) + np.triu(A_IND, k=1)
    assert np.allclose(quadratic_form(upper, mu=MU).K(t), cgf.K(t))


def test_singular_forms():
    # Rank-one A, with the linear term partly in its null space: x1^2 + 2 x2 + 1, x ~ N(0, I),
    # is chi2(1) plus N(1, 4)
    cgf = quadratic_form(np.diag([1.0, 0.0]), b=[0.0, 2.0], c=1)
    t = np.linspace(-3, 0.45, 8)
    assert np.allclose(cgf.K(t), chi2(1).K(t) + t + 2 * t**2)
    # Singular covariance: x = (z, z), x^T I x = 2 z^2
    cgf = quadratic_form(np.eye(2), cov=np.ones((2, 2)))
    assert np.allclose(cgf.K(t / 2), chi2(1).K(t))


def test_monte_carlo():
    rng = np.random.default_rng(0)
    x = rng.multivariate_normal(MU, COV, size=200_000)
    q = np.einsum("ij,jk,ik->i", x, A_IND, x) + x @ B + C
    cgf = quadratic_form(A_IND, mu=MU, cov=COV, b=B, c=C)
    approx = UnivariateSaddlePointApprox(cgf)
    pts = np.quantile(q, [0.01, 0.1, 0.5, 0.9, 0.99])
    assert np.allclose(approx.cdf(x=pts), [0.01, 0.1, 0.5, 0.9, 0.99], atol=3e-3, rtol=0.05)


@pytest.mark.parametrize(
    "kwargs, msg",
    [
        ({"A": np.ones((2, 3))}, "square"),
        ({"A": np.eye(2), "mu": [1, 2, 3]}, "mu"),
        ({"A": np.eye(2), "b": [1]}, "b"),
        ({"A": np.eye(2), "cov": np.eye(3)}, "cov"),
        ({"A": np.eye(2), "cov": [[1, 0.5], [0, 1]]}, "symmetric"),
        ({"A": np.eye(2), "cov": [[1, 2], [2, 1]]}, "semidefinite"),
        ({"A": np.zeros((2, 2)), "c": 3}, "degenerate"),
        ({"A": np.diag([1.0, 0.0]), "cov": np.diag([0.0, 1.0])}, "degenerate"),
    ],
)
def test_quadratic_form_validation(kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        quadratic_form(**kwargs)


@pytest.mark.parametrize(
    "args, msg",
    [
        (([1, 2], -1), "df"),
        (([1, 2], 1, -0.1), "nc"),
        ((np.eye(2),), "one-dimensional"),
        (([0, 0],), "degenerate"),
    ],
)
def test_weighted_chi2_validation(args, msg):
    with pytest.raises(ValueError, match=msg):
        weighted_chi2(*args)


def test_kuonen_matrices():
    assert np.allclose(F(4), [[1, -1, 0, 0], [-1, 2, -1, 0], [0, -1, 2, -1], [0, 0, -1, 1]])
    assert np.allclose(S(5)[0], [7, 2, 1, 0, 0])
    assert np.allclose(S(5)[2], [1, 2, 7, 2, 1])
    assert np.allclose(D(4), [[10, -1, 0, -1], [-1, 10, -1, -1], [0, -1, 10, -1], [-1, -1, -1, 10]])


@pytest.mark.parametrize("form", KUONEN_FORMS)
def test_imhof_reproduces_davies(form):
    # Kuonen's exact column uses Davies' method with accuracy 1e-4
    (w, h, d), rows = KUONEN_FORMS[form]
    q, ref = np.array([r[:2] for r in rows]).T
    assert np.allclose([imhof_sf(qi, w, h, d) for qi in q], ref, rtol=0, atol=1e-4)


@pytest.mark.parametrize("backend", ["LR", "BN"])
@pytest.mark.parametrize("form", KUONEN_FORMS)
def test_kuonen_accuracy(form, backend):
    # Both cdf approximations are within 4% of the exact P(Q > q) on all of Kuonen's forms,
    # positive, negative and indefinite, up to Davies' accuracy of 1e-4
    (w, h, d), rows = KUONEN_FORMS[form]
    q, ref = np.array([r[:2] for r in rows]).T
    sf = 1 - UnivariateSaddlePointApprox(weighted_chi2(w, h, d)).cdf(x=q, backend=backend)
    assert np.allclose(sf, ref, rtol=0.04, atol=1e-4)


# Rows of Kuonen's saddle point column we do not reproduce, see docs/quadratic_forms_plan.md.
# Q8 uses a misprinted noncentral cgf; Q5 at 75 and 100 are off by a factor 10; the others are
# unexplained. Our errors against Imhof are within 4% on all of them (test_kuonen_accuracy).
KUONEN_COLUMN_MISMATCH = {
    ("Q1", 1.4), ("Q5", 50), ("Q5", 75), ("Q5", 100), ("Q6", 25), ("Q6", 75), ("Q6", 100),
    ("Q6", 125), ("Q13", 200),
} | {("Q8", r[0]) for r in KUONEN_FORMS["Q8"][1]}


@pytest.mark.parametrize("form", KUONEN_FORMS)
def test_kuonen_saddle_point_column(form):
    # Kuonen's saddle point approximation is the Barndorff-Nielsen form (his eq. 3.3.1); his
    # relative error is against the unrounded Davies value, which has an error up to 1e-4
    # itself, so allow for that in percentage points
    (w, h, d), rows = KUONEN_FORMS[form]
    rows = [r for r in rows if (form, r[0]) not in KUONEN_COLUMN_MISMATCH]
    if not rows:
        pytest.skip("No rows to compare")
    q, ref, rel = np.array(rows).T
    sf = 1 - UnivariateSaddlePointApprox(weighted_chi2(w, h, d)).cdf(x=q, backend="BN")
    ours = 100 * (sf / ref - 1)
    assert np.all(np.abs(ours - rel) <= 0.05 + 100 * 2e-5 / ref), (ours, rel)


# Several quadratic forms in the same normal vector, and their ratios, see
# docs/ratio_quadratic_forms_plan.md


def random_forms(d=2, n=4, seed=0):
    rng = np.random.default_rng(seed)
    C = rng.normal(size=(n, n))
    return {
        "A": rng.normal(size=(d, n, n)),
        "mu": rng.normal(size=n),
        "cov": C @ C.T / n,
        "b": rng.normal(size=(d, n)),
        "c": rng.normal(size=d),
    }


@pytest.mark.skipif(not has_numdifftools, reason="No numdifftools")
@pytest.mark.parametrize("d", [2, 3])
def test_multivariate_quadratic_form_derivatives(d):
    cgf = multivariate_quadratic_form(**random_forms(d=d))
    t = np.array([0.03, -0.05, 0.02][:d])
    assert cgf.dK(t) == pytest.approx(nd.Gradient(cgf.K)(t), rel=1e-8)
    assert cgf.d2K(t) == pytest.approx(nd.Hessian(cgf.K)(t), rel=1e-5)
    jac = nd.Jacobian(cgf.d2K)(t).reshape(d, d, d)
    assert cgf.d3K(t) == pytest.approx(jac, rel=1e-6, abs=1e-6 * np.max(np.abs(jac)))
    # The cumulants are the derivatives at zero
    z = np.zeros(d)
    assert cgf.dK0 == pytest.approx(cgf.dK(z), rel=1e-12)
    assert cgf.d2K0 == pytest.approx(cgf.d2K(z), rel=1e-12)
    assert cgf.d3K0 == pytest.approx(cgf.d3K(z), rel=1e-12)


def test_multivariate_quadratic_form_cumulants():
    kw = random_forms()
    A = (kw["A"] + np.swapaxes(kw["A"], 1, 2)) / 2
    cgf = multivariate_quadratic_form(**kw)
    for k in range(2):
        k1, k2, k3 = trace_cumulants(A[k], kw["mu"], kw["cov"], kw["b"][k], kw["c"][k])
        assert cgf.dK0[k] == pytest.approx(k1)
        assert cgf.d2K0[k, k] == pytest.approx(k2)
        assert cgf.d3K0[k, k, k] == pytest.approx(k3)
    # Covariance of the two forms, against Monte Carlo
    rng = np.random.default_rng(1)
    x = rng.multivariate_normal(kw["mu"], kw["cov"], 400_000)
    Q = np.einsum("ni,kij,nj->nk", x, A, x) + x @ kw["b"].T + kw["c"]
    assert cgf.d2K0[0, 1] == pytest.approx(np.cov(Q.T)[0, 1], rel=0.03)


def test_multivariate_quadratic_form_many_observations():
    # The fourth cumulants took O(n^4) operations: 5 s for n = 44, many minutes for this n
    kw = random_forms(d=3, n=150)
    kw["A"] /= 150
    cgf = multivariate_quadratic_form(**kw)
    t = np.array([[0.0, 0.0, 0.0], [0.02, -0.01, 0.03]])
    d3K, d4K = cgf.d3K(t), cgf.d4K(t)
    assert np.all(np.isfinite(d4K))
    assert cgf.d4K0 == pytest.approx(d4K[0], rel=1e-10)
    # Along a line t = s w, the joint cgf is that of a single quadratic form
    w = t[1]
    ref = quadratic_form(np.einsum("k,kij", w, kw["A"]), kw["mu"], kw["cov"], w @ kw["b"])
    for i, s in enumerate([0.0, 1.0]):
        assert np.einsum("ijk,i,j,k", d3K[i], w, w, w) == pytest.approx(ref.d3K(s), rel=1e-8)
        assert np.einsum("ijkl,i,j,k,l", d4K[i], w, w, w, w) == pytest.approx(
            ref.d4K(s), rel=1e-8
        )


def test_multivariate_quadratic_form_reduces_to_quadratic_form():
    kw = random_forms()
    cgf = multivariate_quadratic_form(**kw)
    t = np.array([-0.04, -0.02, 0.0, 0.01, 0.03])
    for k in range(2):
        ref = quadratic_form(kw["A"][k], kw["mu"], kw["cov"], kw["b"][k], kw["c"][k])
        assert cgf[k].K(t) == pytest.approx(ref.K(t), rel=1e-10)
        assert cgf[k].dK(t) == pytest.approx(ref.dK(t), rel=1e-10)
    # The linear combination X - rY is the quadratic form with matrix A - rB
    r = 0.7
    lin = cgf.ldot(np.array([1.0, -r]))
    ref = quadratic_form(
        kw["A"][0] - r * kw["A"][1], kw["mu"], kw["cov"], kw["b"][0] - r * kw["b"][1],
        kw["c"][0] - r * kw["c"][1],
    )
    assert lin.K(t) == pytest.approx(ref.K(t), rel=1e-10)
    assert lin.d3K(t) == pytest.approx(ref.d3K(t), rel=1e-10)
    # d = 1
    one = multivariate_quadratic_form(kw["A"][:1], kw["mu"], kw["cov"], kw["b"][:1], kw["c"][:1])
    ref = quadratic_form(kw["A"][0], kw["mu"], kw["cov"], kw["b"][0], kw["c"][0])
    assert one.K(t[:, None]) == pytest.approx(ref.K(t), rel=1e-10)


def test_multivariate_quadratic_form_linear_is_normal():
    kw = random_forms()
    cgf = multivariate_quadratic_form(np.zeros((2, 4, 4)), kw["mu"], kw["cov"], kw["b"], kw["c"])
    mean = kw["b"] @ kw["mu"] + kw["c"]
    cov = kw["b"] @ kw["cov"] @ kw["b"].T
    ref = multivariate_norm(loc=mean, scale=np.linalg.cholesky(cov))
    t = np.array([[0.3, -0.2], [1.0, 2.0]])
    assert cgf.K(t) == pytest.approx(ref.K(t), rel=1e-10)
    assert cgf.d2K(t) == pytest.approx(ref.d2K(t), rel=1e-10)


def test_multivariate_quadratic_form_domain_and_validation():
    cgf = multivariate_quadratic_form([np.eye(2), np.diag([1.0, -1.0])])
    # Finite where I - 2M is positive definite: t1 + t2 < 1/2 and t1 - t2 < 1/2
    assert np.isfinite(cgf.K(np.array([0.2, -0.1])))
    assert np.isnan(cgf.K(np.array([0.4, 0.2])))
    assert np.all(np.isnan(cgf.dK(np.array([0.4, 0.2]))))
    # A singular covariance
    cgf = multivariate_quadratic_form([np.eye(2), np.ones((2, 2))], cov=np.diag([1.0, 0.0]))
    assert cgf.d2K0 == pytest.approx(np.full((2, 2), 2.0))  # both forms are x_1^2
    with pytest.raises(ValueError, match="degenerate"):
        multivariate_quadratic_form([np.eye(2), np.zeros((2, 2))])
    with pytest.raises(ValueError, match="square"):
        multivariate_quadratic_form(np.ones((2, 2, 3)))
    with pytest.raises(ValueError, match="b should"):
        multivariate_quadratic_form([np.eye(2), np.eye(2)], b=np.ones(2))


@pytest.mark.parametrize(
    "B, b, c, sign",
    [
        (np.eye(3), None, 0.0, 1),
        (-np.eye(3), None, 0.0, -1),
        (np.diag([1.0, -1.0, 0.0]), None, 0.0, 0),
        # w1^2 + w1 + c has minimum c - 1/4
        (np.diag([1.0, 0.0, 0.0]), [1.0, 0.0, 0.0], 1.0, 1),
        (np.diag([1.0, 0.0, 0.0]), [1.0, 0.0, 0.0], 0.0, 0),
        # A linear term outside the range of B is unbounded
        (np.diag([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], 5.0, 0),
    ],
)
def test_ratio_of_quadratic_forms_sign(B, b, c, sign):
    bb = None if b is None else np.array([np.zeros(3), b])
    R = RatioSaddlePointApprox.from_quadratic_forms(np.eye(3), B, b=bb, c=[0.0, c])
    expected = None if sign == 0 else (np.inf, 1 if sign > 0 else 0)
    assert R.definite_pair == expected


def durbin_watson(n=20):
    X = np.column_stack([np.ones(n), np.arange(n)])
    M = np.eye(n) - X @ np.linalg.solve(X.T @ X, X.T)
    A = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    A[0, 0] = A[-1, -1] = 1
    return A, M


def test_durbin_watson_ratio():
    """D = e^T A e / e^T e for the residuals e = M eps, i.e., x = e ~ N(0, M), singular."""
    A, M = durbin_watson()
    n = len(A)
    R = RatioSaddlePointApprox.from_quadratic_forms(A, np.eye(n), cov=M)
    assert R.definite_pair == (np.inf, 1)
    d = np.array([1.0, 1.5, 2.0, 2.5, 3.0])
    # The cdf equals that of the quadratic form M (A - dI) M at zero
    ref = [
        UnivariateSaddlePointApprox(quadratic_form(M @ (A - di * np.eye(n)) @ M)).cdf(x=0)
        for di in d
    ]
    assert np.asarray(R.cdf(d)) == pytest.approx(ref, abs=1e-10)

    def exact_cdf(di):
        return 1 - imhof_sf(0.0, np.linalg.eigvalsh(M @ (A - di * np.eye(n)) @ M), tol=1e-9)

    assert np.asarray(R.cdf(d)) == pytest.approx([exact_cdf(di) for di in d], abs=2e-3)
    # The density, against the derivative of the exact cdf
    h = 1e-3
    exact_pdf = [(exact_cdf(di + h) - exact_cdf(di - h)) / (2 * h) for di in d]
    # First order, not normalized: about 2% off at n = 20
    assert np.asarray(R.pdf(d)) == pytest.approx(exact_pdf, rel=0.03, abs=1e-3)


def weak_instrument(n=10, pi=0.3, beta=1.0, rho=0.8):
    """Per observation (z, x, y), x = pi z + v, y = beta x + u, corr(u, v) = rho."""
    T = np.array([[1.0, 0.0, 0.0], [pi, 1.0, 0.0], [beta * pi, beta, 1.0]])
    S = T @ np.array([[1.0, 0.0, 0.0], [0.0, 1.0, rho], [0.0, rho, 1.0]]) @ T.T
    E1, E2 = np.zeros((3, 3)), np.zeros((3, 3))
    E1[0, 2] = E2[0, 1] = 1  # z y and z x
    return E1, E2, S, n


def test_weak_instrument_ratio():
    """
    The IV estimator sum z_i y_i / sum z_i x_i: both forms are indefinite, and the denominator
    is negative 18% of the time.
    """
    E1, E2, S, n = weak_instrument()
    one = RatioSaddlePointApprox(
        multivariate_sample_mean(multivariate_quadratic_form([E1, E2], cov=S), n)
    )
    assert one.definite_pair is None
    r = np.array([-2.0, 0.5, 1.2, 2.0, 4.0])
    F, f = np.asarray(one.cdf(r)), np.asarray(one.pdf(r))
    # The forms of all n observations at once give the same
    full = RatioSaddlePointApprox.from_quadratic_forms(
        np.kron(np.eye(n), E1), np.kron(np.eye(n), E2), cov=np.kron(np.eye(n), S)
    )
    assert np.asarray(full.cdf(r)) == pytest.approx(F, abs=1e-8)
    assert np.asarray(full.pdf(r)) == pytest.approx(f, rel=1e-8)
    # Against simulation
    rng = np.random.default_rng(1)
    xi = rng.multivariate_normal(np.zeros(3), S, (200_000, n))
    den = np.sum(xi[..., 0] * xi[..., 1], axis=1)
    bh = np.sum(xi[..., 0] * xi[..., 2], axis=1) / den
    assert one._prob_Y_negative("LR") == pytest.approx(np.mean(den < 0), abs=5e-3)
    assert F == pytest.approx([np.mean(bh < rr) for rr in r], abs=0.012)
    sim_pdf = [np.mean(np.abs(bh - rr) < 0.05) / 0.1 for rr in r]
    assert f == pytest.approx(sim_pdf, rel=0.08, abs=3e-3)
