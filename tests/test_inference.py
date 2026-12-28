import pytest
import numpy as np

from src.inference import update_posterior

def test_update_posterior() :
    weights = np.array([[0.10, 0.15, 0.10], [0.20, 0.15, 0.30]])
    likelihoods = np.array([[0.80, 0.50, 0.30], [0.40, 0.70, 0.90]])
    expected = np.array([[0.08, 0.075, 0.03], [0.08, 0.105, 0.27]])

    result = update_posterior(prior_weights = weights, likelihood_matrix = likelihoods)
    posterior_sum = np.sum(result)

    np.testing.assert_almost_equal(posterior_sum, 1.0)
    np.testing.assert_allclose(result, expected)
    assert weights.shape == result.shape


@pytest.mark.parametrize("weights, likelihoods", [
    (
        np.array([[0.10, 0.15], [0.20, 0.15]]).
        np.array([[0.80, 0.50, 0.30], [0.40, 0.70, 0.90]])
    ),
    (
        np.array([[0.10, 0.15, -0.10], [0.20, 0.15, 0.30]]).
        np.array([[0.80, 0.50, 0.30], [0.40, 0.70, 0.90]])
    ),
    (
        np.array([[0.10, 0.15, -0.10], [0.20, 0.15, 0.30]]).
        np.array([[0.00, 0.00, 0.00], [0.00, 0.00, 0.00]])
    ),
])
def test_update_posterior_invalid_input(weights, likelihoods) :
    with pytest.raises(ValueError) :
        update_posterior(weights, likelihoods)