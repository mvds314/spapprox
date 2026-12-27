"""
The second-order conditional cdf of Kolassa in many dimensions, where a sum over all indices of
the third and fourth cumulants at once would take minutes.
"""

import numpy as np
import pytest
import scipy.stats as sps

import spapprox as spa


def test_kolassa_conditional_many_dimensions():
    """Exact for a normal; the time grows like dim^5, not dim^8."""
    dim = 19
    cov = 0.5 * np.eye(dim) + 0.5
    approx = spa.MultivariateSaddlePointApprox(spa.multivariate_norm(np.zeros(dim), cov=cov))
    beta = np.linalg.solve(cov[1:, 1:], cov[1:, 0])
    exact = sps.norm.cdf((0.7 - 0.3 * beta.sum()) / np.sqrt(1 - cov[0, 1:] @ beta))
    p = approx.conditional_cdf(0.7, given={j: 0.3 for j in range(1, dim)}, i=0, backend="Kolassa")
    np.testing.assert_allclose(p, exact, rtol=1e-10)


@pytest.mark.parametrize("J", [None, [0, 2]])
def test_invariants_against_the_defining_sums(J):
    x = np.random.default_rng(1).exponential(size=(50, 3)) @ np.array(
        [[1.0, 0.3, 0.0], [0.0, 1.0, 0.5], [0.2, 0.0, 1.0]]
    )
    cgf = spa.multivariate_empirical(x)
    t = np.array([0.1, -0.2, 0.05])
    H, T3, T4 = np.asarray(cgf.d2K(t)), np.asarray(cgf.d3K(t)), np.asarray(cgf.d4K(t))
    if J is not None:
        H, T3, T4 = H[np.ix_(J, J)], T3[np.ix_(J, J, J)], T4[np.ix_(J, J, J, J)]
    Hi = np.linalg.inv(H)
    expected = (
        np.einsum("ijkl,ij,kl->", T4, Hi, Hi),
        np.einsum("ijk,lmn,ij,kl,mn->", T3, T3, Hi, Hi, Hi),
        np.einsum("ijk,lmn,il,jm,kn->", T3, T3, Hi, Hi, Hi),
    )
    result = spa.MultivariateSaddlePointApprox(cgf)._conditional_invariants(t, J)
    np.testing.assert_allclose(result, expected, rtol=1e-10)
