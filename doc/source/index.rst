
=======================================================
`pykalman <https://github.com/pykalman/pykalman>`_
=======================================================

Welcome to `pykalman <https://github.com/pykalman/pykalman>`_, the dead-simple Kalman Filter, Kalman Smoother, and EM library for Python::

    >>> from pykalman import KalmanFilter
    >>> import numpy as np
    >>> kf = KalmanFilter(transition_matrices = [[1, 1], [0, 1]], observation_matrices = [[0.1, 0.5], [-0.3, 0.0]])
    >>> measurements = np.asarray([[1,0], [0,0], [0,1]])  # 3 observations
    >>> kf = kf.em(measurements, n_iter=5)
    >>> (filtered_state_means, filtered_state_covariances) = kf.filter(measurements)
    >>> (smoothed_state_means, smoothed_state_covariances) = kf.smooth(measurements)

Also included is support for missing measurements::

    >>> from numpy import ma
    >>> measurements = ma.asarray(measurements)
    >>> measurements[1] = ma.masked   # measurement at timestep 1 is unobserved
    >>> kf = kf.em(measurements, n_iter=5)
    >>> (filtered_state_means, filtered_state_covariances) = kf.filter(measurements)
    >>> (smoothed_state_means, smoothed_state_covariances) = kf.smooth(measurements)

And for the non-linear dynamics via the :class:`UnscentedKalmanFilter`::

    >>> from pykalman import UnscentedKalmanFilter
    >>> ukf = UnscentedKalmanFilter(lambda x, w: x + np.sin(w), lambda x, v: x + v, observation_covariance=0.1)
    >>> (filtered_state_means, filtered_state_covariances) = ukf.filter([0, 1, 2])
    >>> (smoothed_state_means, smoothed_state_covariances) = ukf.smooth([0, 1, 2])

And for online state estimation::

    >>> for t in range(1, 3):
    ...     filtered_state_means[t], filtered_state_covariances[t] = \
    ...         kf.filter_update(filtered_state_means[t-1], filtered_state_covariances[t-1], measurements[t])

And for numerically robust "square root" filters::

    >>> from pykalman.sqrt import CholeskyKalmanFilter, AdditiveUnscentedKalmanFilter
    >>> kf = CholeskyKalmanFilter(transition_matrices = [[1, 1], [0, 1]], observation_matrices = [[0.1, 0.5], [-0.3, 0.0]])
    >>> ukf = AdditiveUnscentedKalmanFilter(lambda x, w: x + np.sin(w), lambda x, v: x + v, observation_covariance=0.1)

------------
Installation
------------

For a quick installation::

    $ python -m pip install pykalman

To install from source, clone the repository and run pip from its root::

    $ git clone https://github.com/pykalman/pykalman.git
    $ cd pykalman
    $ python -m pip install .

To include the dependencies for running the tests or building the
documentation, use the corresponding extra from the repository root::

    $ python -m pip install ".[tests]"
    $ python -m pip install ".[docs]"


--------------------------
Kalman Filter User's Guide
--------------------------

.. include:: kf_users_guide.rst

------------------------------------
Unscented Kalman Filter User's Guide
------------------------------------

.. include:: ukf_users_guide.rst

-----------------------------
Dealing with Numerical Errors
-----------------------------

.. include:: numerical_stability.rst

---------------
Class Reference
---------------

.. include:: class_docs.rst

-----------------
Example Notebooks
-----------------

Following section contains various examples of using pykalman in notebooks.

.. toctree::
   :maxdepth: 1

   plot_em
   plot_filter
   plot_missing
   plot_online
   sine_wave
   unscented_kalman_filter
   unscented_kalman_filter_and_smoother
