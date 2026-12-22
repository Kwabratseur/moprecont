"""Numerical interval regressions for the FMU's second-order fan filter."""
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
_spec = importlib.util.spec_from_file_location(
    "mpc_core_fan_interval_copy", os.path.join(ROOT, "src", "moprecont", "core", "mpc_core.py"))
mc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mc)

RATE = 5.0 / (30.0 * np.sqrt(10.0 ** (3.0 / 20.0) - 1.0))


def _fine_reference(state, u0, u1, hours, n=12000):
    """Independent RK4 integration of the two filter states and their means."""
    x = np.asarray(state, float).copy()
    dt = hours / n
    integral = np.zeros(2)

    def derivative(y, t):
        u = u0 + (u1 - u0) * t / hours
        return np.array([RATE * (u - y[0]), RATE * (y[0] - y[1])])

    for j in range(n):
        t = j * dt
        k1 = derivative(x, t)
        k2 = derivative(x + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = derivative(x + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = derivative(x + dt * k3, t + dt)
        integral += 0.5 * dt * (x + x + dt * k4)
        x += dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    return x, integral / hours


def test_exact_filter_interval_handles_fast_shutdown():
    end, mean = mc._fan_filter_linear_step((1.0, 1.0), 0.0, 0.0, 180.0, RATE)
    expected_end, expected_mean = _fine_reference((1.0, 1.0), 0.0, 0.0, 180.0)
    np.testing.assert_allclose(end, expected_end, atol=1e-9, rtol=0)
    np.testing.assert_allclose(mean, expected_mean, atol=2e-7, rtol=0)
    # The old endpoint trapezoid would return 0.5; the true mean is small.
    assert mean[1] < 0.05


def test_linear_command_and_quadrature_match_independent_reference():
    state = (0.2, 0.8)
    end, mean = mc._fan_filter_linear_step(state, 0.1, 0.9, 180.0, RATE)
    expected_end, expected_mean = _fine_reference(state, 0.1, 0.9, 180.0)
    np.testing.assert_allclose(end, expected_end, atol=1e-9, rtol=0)
    np.testing.assert_allclose(mean, expected_mean, atol=2e-7, rtol=0)

    flows = []
    for fraction, weight in zip(mc._FAN_GL_T, mc._FAN_GL_W):
        command = 0.1 + fraction * 0.8
        trajectory, _ = mc._fan_filter_linear_step(
            state, 0.1, command, fraction * 180.0, RATE)
        flows.append((weight, trajectory[1]))
    quadrature_mean = sum(weight * flow for weight, flow in flows)
    assert abs(quadrature_mean - mean[1]) < 2e-7
