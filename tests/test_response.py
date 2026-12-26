"""Tests for the psychometric response model."""

import pytest
import numpy as np
from src.response import floored_exponential_vrf

@pytest.mark.parametrize("x, k0, k1, tau, c, expected", [
    pytest.param(10.0, 10.0, 20.0, 0.5, 0.2, 0.2, id="at_k0"),
    pytest.param(20.0, 10.0, 20.0, 0.5, 0.2, 0.5, id="at_k1"),
    pytest.param(0.0, 10.0, 20.0, 0.5, 0.2, 0.2, id="below_k0_clamped"),
    pytest.param(15.0, 10.0, 20.0, 0.64, 0.0, 0.4, id="midpoint_exact"),
    pytest.param(
        np.array([5.0, 10.0, 20.0]),
        10.0,
        20.0,
        0.5,
        0.2,
        np.array([0.2, 0.2, 0.5]),
        id="numpy_array_input",
    ),
])
def test_vrf(x, k0, k1, tau, c, expected) :
    """Verify response values across the threshold range and NumPy input."""
    result = floored_exponential_vrf(
        x, k0, k1, tau, c
    )

    np.testing.assert_allclose(result, expected)

def test_invalid_parameter_order():
    """Reject thresholds in which k1 does not exceed k0."""
    with pytest.raises(ValueError, match="K1 must be greater than K0"):
        floored_exponential_vrf(
            x=10.0,
            k0=12.0,
            k1=10.0,
            tau=0.80,
            c=0.2
        )

def test_invalid_probability_parameters():
    """Reject a floor probability above the target probability."""
    with pytest.raises(ValueError):
        floored_exponential_vrf(
            x=15.0,
            k0=10.0,
            k1=20.0,
            tau=0.2,
            c=0.5
        )