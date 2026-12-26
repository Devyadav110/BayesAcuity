"""Tests for likelihood probability and validation helpers."""

import numpy as np
import pytest

from src.likelihood import (
    bernoulli_likelihood,
    calculate_likelihood_matrix,
    slip_adjusted_probability,
)

@pytest.mark.parametrize("vrf, c, slip, expected", [
    pytest.param(0.9, 0.2, 0.0, 0.9, id="at slip zero"),
    pytest.param(0.6, 0.1, 1.0, 0.1, id="at slip one"),
    pytest.param(0.8, 0.25, 0.1, 0.745),
])
def test_slip_adjusted_probability(vrf, c, slip, expected):
    """Check slip adjustment at a normal value and both boundaries."""
    result = slip_adjusted_probability(vrf, c, slip)
    assert result == pytest.approx(expected)


def test_slip_adjusted_probability_numpy_array():
    """Verify that slip adjustment supports NumPy arrays."""
    result = slip_adjusted_probability(
        np.array([0.2, 0.8]),
        c=0.25,
        slip=0.1,
    )
    np.testing.assert_allclose(result, np.array([0.205, 0.745]))


@pytest.mark.parametrize(
    "q, k, expected",
    [
        (0.8, 1, 0.8),
        (0.8, 0, 0.2),
        (np.array([0.2, 0.8]), np.array([0, 1]), np.array([0.8, 0.8])),
    ],
)
def test_bernoulli_likelihood(q, k, expected):
    """Compare scalar and array Bernoulli likelihood calculations."""
    np.testing.assert_allclose(bernoulli_likelihood(q, k), expected)


@pytest.mark.parametrize("name, value", [
    ("vrf", -0.1),
    ("vrf", 1.1),
    ("c", "0.2"),
    ("slip", np.nan),
])
def test_slip_adjusted_probability_rejects_invalid_values(name, value):
    """Reject out-of-range, nonnumeric, or nonfinite slip inputs."""
    args = {"vrf": 0.8, "c": 0.25, "slip": 0.1}
    args[name] = value
    with pytest.raises((TypeError, ValueError)):
        slip_adjusted_probability(**args)


@pytest.mark.parametrize("k", [2, -1, 0.5, np.array([0, 2])])
def test_bernoulli_likelihood_rejects_invalid_k(k):
    """Reject observations that are not numeric binary values."""
    with pytest.raises(ValueError):
        bernoulli_likelihood(0.8, k)


@pytest.mark.parametrize("q", [-0.1, 1.1, "0.8", np.array([])])
def test_bernoulli_likelihood_rejects_invalid_q(q):
    """Reject invalid probability inputs to Bernoulli likelihood."""
    with pytest.raises((TypeError, ValueError)):
        bernoulli_likelihood(q, 1)


def test_calculate_likelihood_matrix_without_sized_loop():
    """Calculate a matrix directly with matching threshold matrices."""
    result = calculate_likelihood_matrix(
        x=15.0,
        y=1,
        k0=np.array([[10.0, 10.0], [10.0, 10.0]]),
        k1=np.array([[20.0, 20.0], [20.0, 20.0]]),
        tau=0.5,
        c=0.2,
        slip=0.1,
    )

    np.testing.assert_allclose(result, np.full((2, 2), 0.35079002116969166))


def test_calculate_likelihood_matrix_rejects_mismatched_shapes():
    """Reject threshold matrices with different shapes."""
    with pytest.raises(ValueError, match="same shape"):
        calculate_likelihood_matrix(
            x=15.0,
            y=1,
            k0=np.array([[10.0, 10.0]]),
            k1=np.array([[20.0], [20.0]]),
            tau=0.5,
            c=0.2,
            slip=0.1,
        )

@pytest.mark.parametrize("y, slip, expected", [
    (
        1, 
        0.05, 
        np.array([
            [0.86438442, 0.80143555, 0.74565135, 0.69810002],
            [0.89199334, 0.81006604, 0.73836612, 0.68003608]
        ])
    ),
    (
        0,
        0.05,
        np.array([
            [0.13561558, 0.19856445, 0.25434865, 0.30189998],
            [0.10800666, 0.18993396, 0.26163388, 0.31996392]
        ])
    ),
    (
        1,
        1.0,
        np.array([
            [0.25, 0.25, 0.25, 0.25],
            [0.25, 0.25, 0.25, 0.25]
        ])
    ),
    (
        0,
        1.0,
        np.array([
            [0.75, 0.75, 0.75, 0.75],
            [0.75, 0.75, 0.75, 0.75]
        ]) 
    )
])
def test_calculate_likelihood_matrix(y, slip, expected) :
    K0 = np.array([
        [0.2, 0.2, 0.2, 0.2],
        [0.3, 0.3, 0.3, 0.3]
    ])

    K1 = np.array([
        [0.5, 0.6, 0.7, 0.8],
        [0.5, 0.6, 0.7, 0.8]
    ])

    result = calculate_likelihood_matrix(
        x = 0.65,
        y = y,
        k0 = K0,
        k1 = K1,
        tau = 0.80,
        c = 0.25,
        slip = slip
    )

    np.testing.assert_allclose(result, expected, atol=1e-7)
    assert result.shape == K0.shape
    assert np.all((result > 0) & (result < 1))