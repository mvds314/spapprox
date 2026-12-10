import warnings

import numpy as np
import pandas as pd
import pytest

from spapprox import multivariate_norm
from spapprox.util import ROOT_METHODS, PandasWrapper, cov2corr, root_with_fallback


def test_pandas_wrapper():
    s = pd.Series([1.0, 2.0], index=["a", "b"], name="x")
    y = PandasWrapper(s).wrap(np.array([3.0, 4.0]))
    pd.testing.assert_series_equal(y, pd.Series([3.0, 4.0], index=["a", "b"], name="x"))
    df = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], index=["a", "b"], columns=["u", "v"])
    y = PandasWrapper(df).wrap(np.eye(2))
    pd.testing.assert_frame_equal(y, pd.DataFrame(np.eye(2), index=df.index, columns=df.columns))
    y = PandasWrapper(df).wrap(np.array([5.0, 6.0]))
    pd.testing.assert_series_equal(y, pd.Series([5.0, 6.0], index=["a", "b"]))
    assert isinstance(PandasWrapper([1, 2]).wrap([3, 4]), np.ndarray)
    with pytest.raises(ValueError):
        PandasWrapper(s).wrap(np.zeros(3))
    with pytest.raises(ValueError):
        PandasWrapper(s).wrap(np.zeros((2, 2, 2)))


def test_cov2corr():
    cov = np.array([[4.0, 1.0], [1.0, 9.0]])
    assert np.allclose(cov2corr(cov), [[1.0, 1 / 6], [1 / 6, 1.0]])
    assert np.allclose(multivariate_norm(loc=[0, 0], cov=cov).cor, cov2corr(cov))


def test_root_with_fallback():
    # The Jacobian is passed only to the methods that use it, so no method warns about it
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for method in ROOT_METHODS:
            res = root_with_fallback(
                lambda t: t**3 - 8.0, [1.0], jac=lambda t: np.diag(3 * t**2), methods=[method]
            )
            assert res is None or np.allclose(res.x, 2.0, atol=1e-4)
        # No solution: every method fails, quietly
        assert root_with_fallback(lambda t: t**2 + 1.0, [0.5]) is None
    assert not caught
    res = root_with_fallback(lambda t: t - 1.0, [0.0], accept=lambda r: False)
    assert res is None


def test_root_with_fallback_give_up():
    tried = []

    def give_up(method, res):
        tried.append(method)
        return method == "lm"

    assert root_with_fallback(lambda t: t**2 + 1.0, [0.5], give_up=give_up) is None
    assert tried == ["hybr", "lm"]
