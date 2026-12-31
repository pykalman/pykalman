import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal

from pykalman import KalmanFilter

from ..bierman import BiermanKalmanFilter
from ..cholesky import CholeskyKalmanFilter


@pytest.mark.parametrize("cls", [CholeskyKalmanFilter, BiermanKalmanFilter])
def test_em_default_em_vars(cls):
    """em() without em_vars estimates the same variables as KalmanFilter."""
    X = np.random.default_rng(0).normal(size=20)

    expected = KalmanFilter(n_dim_state=2, n_dim_obs=1).em(X, n_iter=2)
    actual = cls(n_dim_state=2, n_dim_obs=1).em(X, n_iter=2)

    assert_array_almost_equal(actual.filter(X)[0], expected.filter(X)[0])
