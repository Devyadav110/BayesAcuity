import pytest
import numpy as np

from src.grid import create_parameter_grid, create_uniform_prior


def test_create_parameter_grid_supports_lists():
    k0, k1 = create_parameter_grid([0.2, 0.3], [0.5, 0.6])

    assert k0.shape == (2, 2)
    assert k1.shape == (2, 2)
    np.testing.assert_array_equal(k0, [[0.2, 0.2], [0.3, 0.3]])
    np.testing.assert_array_equal(k1, [[0.5, 0.6], [0.5, 0.6]])


@pytest.mark.parametrize("k0, k1", [
    ([], [0.5]),
    ([0.0], [0.5]),
    ([np.nan], [0.5]),
    ([0.2], [1.0 + 1j]),
    ([[0.2]], [0.5]),
])
def test_create_parameter_grid_rejects_invalid_values(k0, k1):
    with pytest.raises((TypeError, ValueError)):
        create_parameter_grid(k0, k1)


def test_create_parameter_grid_rejects_invalid_order():
    with pytest.raises(ValueError):
        create_parameter_grid([0.5, 0.6], [0.4, 0.5])


def test_create_uniform_prior():
    k0 = np.array([[0.2, 0.2], [0.3, 0.3]])
    k1 = np.array([[0.5, 0.6], [0.5, 0.6]])

    prior = create_uniform_prior(k0, k1)
    prior_sum = np.sum(prior)

    assert prior.shape == k0.shape
    np.testing.assert_allclose(prior, 0.25)
    assert prior.dtype == np.float32
    np.testing.assert_approx_equal(prior_sum, 1.0)
    


def test_create_uniform_prior_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="same shape"):
        create_uniform_prior(
            np.array([[0.2, 0.2]]),
            np.array([[0.5], [0.6]]),
        )


@pytest.mark.parametrize("k0, k1", [
    (np.array([]), np.array([])),
    (np.array([[0.2]]), np.array([[0.1]])),
    (np.array([[True]]), np.array([[0.5]])),
    (np.array([[np.inf]]), np.array([[1.0]])),
])
def test_create_uniform_prior_rejects_invalid_values(k0, k1):
    with pytest.raises((TypeError, ValueError)):
        create_uniform_prior(k0, k1)