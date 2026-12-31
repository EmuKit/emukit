# Copyright 2020-2027 The Emukit Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

# Copyright 2018-2020 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pytest

from emukit.core.initial_designs import RandomDesign
from emukit.test_functions.multi_fidelity import (
    multi_fidelity_borehole_function,
    multi_fidelity_branin_function,
    multi_fidelity_currin_function,
    multi_fidelity_hartmann_3d,
    multi_fidelity_park_function,
)


@pytest.mark.parametrize(
    "fcn",
    [
        multi_fidelity_borehole_function,
        multi_fidelity_branin_function,
        multi_fidelity_currin_function,
        multi_fidelity_hartmann_3d,
        multi_fidelity_park_function,
    ],
)
def test_multi_fidelity_function_shapes(fcn):
    n_points = 10
    fcn, space = fcn()
    random = RandomDesign(space)
    samples = random.get_samples(n_points)

    # There are only 2 or 3 fidelity functions in set of functions we are testing
    n_fidelities = len(space.parameters[-1].domain)
    if n_fidelities == 2:
        samples[:5, -1] = 0
        samples[5:, -1] = 1
    elif n_fidelities == 3:
        samples[:5, -1] = 0
        samples[5:8, -1] = 1
        samples[8:, -1] = 2
    else:
        raise ValueError("Please add a case for functions with {:.0f} fidelity levels".format(n_fidelities))

    # Check shapes when calling through function wrapper
    results = fcn.evaluate(samples)
    assert len(results) == n_points
    for result in results:
        assert result.Y.shape == (1,)

    # Also check shape when calling each fidelity function individually
    for f in fcn.f:
        assert f(samples[:, :-1]).shape == (n_points, 1)


def test_park_high_fidelity_value():
    # Value of f(x) = x1 / 2 * (sqrt(1 + (x2 + x3^2) * x4 / x1^2) - 1) + (x1 + 3 * x4) * exp(1 + sin(x3))
    # at x = (0.3, 0.6, 0.8, 0.4), see https://www.sfu.ca/~ssurjano/park91a.html
    fcn, _ = multi_fidelity_park_function()
    high = fcn.f[1]
    assert np.isclose(high(np.array([[0.3, 0.6, 0.8, 0.4]])), 8.587427654325507)
