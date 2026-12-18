# Copyright 2020-2026 The Emukit Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from emukit.bayesian_optimization.acquisitions import ExpectedImprovement, LogExpectedImprovement


class StubModel:
    """Mean is the first coordinate, unit variance; best observed value is 0."""

    Y = np.array([[0.0]])

    def predict(self, x):
        x = np.atleast_2d(x)
        return x[:, :1].copy(), np.ones((len(x), 1))

    def get_prediction_gradients(self, x):
        x = np.atleast_2d(x)
        dmean = np.zeros((len(x), 1, x.shape[1]))
        dmean[:, 0, 0] = 1.0
        return dmean, np.zeros_like(dmean)


@pytest.mark.parametrize("mean", [-1.0, 0.0, 1.0, 3.0, 8.0])
def test_log_ei_matches_log_of_ei(mean):
    x = np.array([[mean]])
    ei = ExpectedImprovement(StubModel()).evaluate(x)
    log_ei = LogExpectedImprovement(StubModel()).evaluate(x)
    assert log_ei == pytest.approx(np.log(ei))


def test_log_ei_is_finite_where_ei_underflows():
    x = np.array([[50.0]])
    assert ExpectedImprovement(StubModel()).evaluate(x) == 0.0
    log_ei = LogExpectedImprovement(StubModel()).evaluate(x)
    assert np.isfinite(log_ei)
    assert log_ei[0, 0] == pytest.approx(-1258.74418287, rel=1e-9)


@pytest.mark.parametrize("mean", [-1.0, 0.0, 2.0, 20.0])
def test_log_ei_gradient(mean):
    acquisition = LogExpectedImprovement(StubModel())
    x = np.array([[mean]])
    _, gradient = acquisition.evaluate_with_gradients(x)
    eps = 1e-6
    numerical = (acquisition.evaluate(x + eps) - acquisition.evaluate(x - eps)) / (2 * eps)
    assert gradient[0, 0, 0] == pytest.approx(numerical[0, 0], rel=1e-5, abs=1e-8)


def test_log_ei_zero_variance():
    class DeterministicModel(StubModel):
        def predict(self, x):
            x = np.atleast_2d(x)
            return x[:, :1].copy(), np.zeros((len(x), 1))

    acquisition = LogExpectedImprovement(DeterministicModel())
    assert acquisition.evaluate(np.array([[-2.0]]))[0, 0] == pytest.approx(np.log(2.0))
    assert acquisition.evaluate(np.array([[2.0]]))[0, 0] == -np.inf
