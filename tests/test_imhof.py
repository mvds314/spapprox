"""Tests for ``spa.imhof_sf``, Imhof's (1961) exact tail of a weighted sum of chi-squares."""

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sps

import spapprox as spa
from spapprox.imhof import _imhof_sf_fourier, _imhof_sf_scalar


@pytest.mark.parametrize("df", [1, 2, 3, 7])
def test_imhof_chi2(df):
    q = np.array([0.1, 1.0, df, 3.0 * df])
    np.testing.assert_allclose(spa.imhof_sf(q, [1.0], df=df), sps.chi2(df).sf(q), atol=1e-7)


def test_imhof_noncentral_and_scaled():
    q = np.array([0.5, 4.0, 12.0])
    np.testing.assert_allclose(
        spa.imhof_sf(q, [2.0], df=3, nc=1.5), sps.ncx2(3, 1.5).sf(q / 2), atol=1e-7
    )


def test_imhof_fourier_fallback_agrees():
    """The Fourier-quadrature fallback against the truncated integral, on a mixed form."""
    lam, h, d = np.array([1.0, -0.5, 2.0]), np.array([1.0, 2.0, 1.0]), np.array([0.0, 1.0, 0.5])
    for q in (-1.0, 0.0, 0.5, 4.0):
        assert _imhof_sf_fourier(q, lam, h, d) == pytest.approx(
            _imhof_sf_scalar(q, lam, h, d), abs=1e-7
        )


def test_imhof_against_saddle_point():
    cgf = spa.weighted_chi2([0.6, 0.3, 0.1])
    approx = spa.UnivariateSaddlePointApprox(cgf)
    q = np.array([0.1, 0.7, 2.0])
    # Kuonen (2001), Table 3.2: the Lugannani-Rice tail is 0.3-3.5% off on Q1
    np.testing.assert_allclose(1 - approx.cdf(q), spa.imhof_sf(q, [0.6, 0.3, 0.1]), rtol=4e-2)


def test_imhof_shapes_and_errors():
    assert spa.imhof_sf(0.0, [1.0, -1.0]) == pytest.approx(0.5)
    assert isinstance(spa.imhof_sf(1.0, [1.0]), float)
    s = pd.Series([1.0, 2.0], index=["a", "b"])
    out = spa.imhof_sf(s, [1.0, 0.5])
    assert isinstance(out, pd.Series) and list(out.index) == ["a", "b"]
    with pytest.raises(ValueError):
        spa.imhof_sf(1.0, [0.0, 0.0])
