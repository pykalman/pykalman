import pickle
from io import BytesIO

import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal


from ..datasets import load_robot
from ..sqrt import BiermanKalmanFilter, CholeskyKalmanFilter
from ..standard import KalmanFilter

KALMAN_FILTERS = [KalmanFilter, BiermanKalmanFilter, CholeskyKalmanFilter]


@pytest.fixture(params=KALMAN_FILTERS)
def kf_cls(request):
    return request.param


@pytest.fixture
def data():
    return load_robot()


class TestKalmanFilter:
    """All of the actual tests to check against an implementation of the usual
    Kalman Filter. Abstract so that sister implementations can reuse these
    tests.
    """

    def test_kalman_sampling(self, kf_cls, data):
        kf = kf_cls(
            data.transition_matrix,
            data.observation_matrix,
            data.transition_covariance,
            data.observation_covariance,
            data.transition_offsets,
            data.observation_offset,
            data.initial_state_mean,
            data.initial_state_covariance,
        )

        (x, z) = kf.sample(100)
        assert x.shape == (100, data.transition_matrix.shape[0])
        assert z.shape == (100, data.observation_matrix.shape[0])

    def test_kalman_filter_update(self, kf_cls, data):
        kf = kf_cls(
            data.transition_matrix,
            data.observation_matrix,
            data.transition_covariance,
            data.observation_covariance,
            data.transition_offsets,
            data.observation_offset,
            data.initial_state_mean,
            data.initial_state_covariance,
        )

        # use Kalman Filter
        (x_filt, V_filt) = kf.filter(X=data.observations)

        # use online Kalman Filter
        n_timesteps = data.observations.shape[0]
        n_dim_obs, n_dim_state = data.observation_matrix.shape
        kf2 = kf_cls(n_dim_state=n_dim_state, n_dim_obs=n_dim_obs)
        x_filt2 = np.zeros((n_timesteps, n_dim_state))
        V_filt2 = np.zeros((n_timesteps, n_dim_state, n_dim_state))
        for t in range(n_timesteps - 1):
            if t == 0:
                x_filt2[0] = data.initial_state_mean
                V_filt2[0] = data.initial_state_covariance
            (x_filt2[t + 1], V_filt2[t + 1]) = kf2.filter_update(
                x_filt2[t],
                V_filt2[t],
                observation=data.observations[t + 1],
                transition_matrix=data.transition_matrix,
                transition_offset=data.transition_offsets[t],
                transition_covariance=data.transition_covariance,
                observation_matrix=data.observation_matrix,
                observation_offset=data.observation_offset,
                observation_covariance=data.observation_covariance,
            )
        assert_array_almost_equal(x_filt, x_filt2)
        assert_array_almost_equal(V_filt, V_filt2)

    def test_kalman_filter(self, kf_cls, data):
        kf = kf_cls(
            data.transition_matrix,
            data.observation_matrix,
            data.transition_covariance,
            data.observation_covariance,
            data.transition_offsets,
            data.observation_offset,
            data.initial_state_mean,
            data.initial_state_covariance,
        )

        (x_filt, V_filt) = kf.filter(X=data.observations)
        assert_array_almost_equal(
            x_filt[:500], data.filtered_state_means[:500], decimal=7
        )
        assert_array_almost_equal(
            V_filt[:500], data.filtered_state_covariances[:500], decimal=7
        )

    def test_kalman_predict(self, kf_cls, data):
        kf = kf_cls(
            data.transition_matrix,
            data.observation_matrix,
            data.transition_covariance,
            data.observation_covariance,
            data.transition_offsets,
            data.observation_offset,
            data.initial_state_mean,
            data.initial_state_covariance,
        )

        x_smooth = kf.smooth(X=data.observations)[0]
        assert_array_almost_equal(
            x_smooth[:501], data.smoothed_state_means[:501], decimal=7
        )

    def test_kalman_fit(self, kf_cls, data):
        # check against MATLAB dataset
        kf = kf_cls(
            data.transition_matrix,
            data.observation_matrix,
            data.initial_transition_covariance,
            data.initial_observation_covariance,
            data.transition_offsets,
            data.observation_offset,
            data.initial_state_mean,
            data.initial_state_covariance,
            em_vars=["transition_covariance", "observation_covariance"],
        )

        loglikelihoods = np.zeros(5)
        for i in range(len(loglikelihoods)):
            loglikelihoods[i] = kf.loglikelihood(data.observations)
            kf.em(X=data.observations, n_iter=1)

        assert np.allclose(loglikelihoods, data.loglikelihoods[:5])

        # check that EM for all parameters is working
        kf.em_vars = "all"
        n_timesteps = 30
        for i in range(len(loglikelihoods)):
            kf.em(X=data.observations[0:n_timesteps], n_iter=1)
            loglikelihoods[i] = kf.loglikelihood(data.observations[0:n_timesteps])
        for i in range(len(loglikelihoods) - 1):
            assert (loglikelihoods[i] < loglikelihoods[i + 1]).all()

    def test_em_single_timestep_no_zerodiv(self, kf_cls):
        # test for ZeroDivisionError when n_timesteps == 1
        kf = kf_cls(
            [[1.0]],
            [[1.0]],
            [[0.1]],
            [[0.1]],
            [0.0],
            [0.0],
            [0.0],
            [[1.0]],
            em_vars="all",
        )
        kf.em(X=np.array([[1.0]]), n_iter=1)

    def test_kalman_initialize_parameters(self, kf_cls):
        self.check_dims(5, 1, {"transition_matrices": np.eye(5)}, kf_cls)
        self.check_dims(1, 3, {"observation_offsets": np.zeros(3)}, kf_cls)
        self.check_dims(
            2,
            3,
            {"transition_covariance": np.eye(2), "observation_offsets": np.zeros(3)},
            kf_cls,
        )
        self.check_dims(3, 2, {"n_dim_state": 3, "n_dim_obs": 2}, kf_cls)
        self.check_dims(4, 1, {"initial_state_mean": np.zeros(4)}, kf_cls)

    def check_dims(self, n_dim_state, n_dim_obs, kwargs, kf_cls):
        kf = kf_cls(**kwargs)
        (
            transition_matrices,
            transition_offsets,
            transition_covariance,
            observation_matrices,
            observation_offsets,
            observation_covariance,
            initial_state_mean,
            initial_state_covariance,
        ) = kf._initialize_parameters()
        assert transition_matrices.shape == (n_dim_state, n_dim_state)
        assert transition_offsets.shape == (n_dim_state,)
        assert transition_covariance.shape == (n_dim_state, n_dim_state)
        assert observation_matrices.shape == (n_dim_obs, n_dim_state)
        assert observation_offsets.shape == (n_dim_obs,)
        assert observation_covariance.shape == (n_dim_obs, n_dim_obs)
        assert initial_state_mean.shape == (n_dim_state,)
        assert initial_state_covariance.shape == (n_dim_state, n_dim_state)

    def test_kalman_pickle(self, kf_cls, data):
        kf = kf_cls(
            data.transition_matrix,
            data.observation_matrix,
            data.transition_covariance,
            data.observation_covariance,
            data.transition_offsets,
            data.observation_offset,
            data.initial_state_mean,
            data.initial_state_covariance,
            em_vars="all",
        )

        # train and get log likelihood
        X = data.observations[0:10]
        kf = kf.em(X, n_iter=5)
        loglikelihood = kf.loglikelihood(X)

        # pickle Kalman Filter
        store = BytesIO()
        pickle.dump(kf, store)

        # check that parameters came out already
        np.testing.assert_almost_equal(loglikelihood, kf.loglikelihood(X))

    def test_em_symmetric_covariances(self, kf_cls):
        # regression test for gh-47: EM updates should preserve covariance symmetry
        dt = 1.0
        transition_matrix = np.array(
            [
                [1, dt, dt**2 / 2.0, dt**3 / 6.0, 0, 0, 0, 0],
                [0, 1, dt, dt**2 / 2.0, 0, 0, 0, 0],
                [0, 0, 1, dt, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, dt, dt**2 / 2.0, dt**3 / 6.0],
                [0, 0, 0, 0, 0, 1, dt, dt**2 / 2.0],
                [0, 0, 0, 0, 0, 0, 1, dt],
                [0, 0, 0, 0, 0, 0, 0, 1],
            ]
        )
        observation_matrix = np.array(
            [
                [1, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 1, 0, 0],
            ]
        )
        measurements = np.array(
            [
                [527477.4322553697, 5037645.402284729, 0.0, 6.21999979019165],
                [527477.4143316377, 5037649.497261171, 0.0, 6.090000152587891],
                [527477.3890671185, 5037655.269358851, 0.0, 6.070000171661377],
                [527477.3580175567, 5037662.363138234, 0.0, 6.039999961853027],
                [
                    527477.3707522918,
                    5037668.770819461,
                    0.09776696045153159,
                    6.029207589039609,
                ],
                [
                    527477.4403412560,
                    5037674.621790204,
                    0.09971256968162082,
                    6.149191701066646,
                ],
                [
                    527477.5089138853,
                    5037680.389277718,
                    0.09971256968162082,
                    6.149191701066646,
                ],
                [
                    527477.5628120599,
                    5037684.920941571,
                    0.09841549686156133,
                    6.069202293048621,
                ],
                [
                    527477.5705360273,
                    5037685.570300010,
                    0.09841549686156133,
                    6.069202293048621,
                ],
                [
                    527477.5705360273,
                    5037685.570300010,
                    0.09825335889347198,
                    6.059203378659127,
                ],
            ]
        )
        initial_state_mean = np.array(
            [
                measurements[0, 0],
                measurements[0, 2],
                0.0,
                0.0,
                measurements[0, 1],
                measurements[0, 3],
                0.0,
                0.0,
            ]
        )
        if kf_cls is not CholeskyKalmanFilter:
            kf = kf_cls(
                n_dim_state=8,
                n_dim_obs=4,
                transition_matrices=transition_matrix,
                observation_matrices=observation_matrix,
                transition_covariance=np.eye(8) * 10.0,
                observation_covariance=np.diag([200.0, 200.0, 8.0, 8.0]),
                initial_state_mean=initial_state_mean,
                em_vars=[
                    "transition_covariance",
                    "initial_state_mean",
                    "initial_state_covariance",
                ],
            )
            kf = kf.em(measurements, n_iter=50)
            np.testing.assert_array_equal(
                kf.transition_covariance, kf.transition_covariance.T
            )
            np.testing.assert_array_equal(
                kf.initial_state_covariance, kf.initial_state_covariance.T
            )

        kf_obs = kf_cls(
            n_dim_state=8,
            n_dim_obs=4,
            transition_matrices=transition_matrix,
            observation_matrices=observation_matrix,
            transition_covariance=np.eye(8) * 10.0,
            observation_covariance=np.diag([200.0, 200.0, 8.0, 8.0]),
            initial_state_mean=initial_state_mean,
            em_vars=[
                "transition_covariance",
                "observation_covariance",
                "initial_state_covariance",
            ],
        )
        kf_obs = kf_obs.em(measurements, n_iter=10)
        np.testing.assert_array_equal(
            kf_obs.transition_covariance, kf_obs.transition_covariance.T
        )
        np.testing.assert_array_equal(
            kf_obs.observation_covariance, kf_obs.observation_covariance.T
        )
        np.testing.assert_array_equal(
            kf_obs.initial_state_covariance, kf_obs.initial_state_covariance.T
        )
