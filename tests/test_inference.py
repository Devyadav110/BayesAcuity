import pytest
import numpy as np

from src.inference import marginalized_k0, update_posterior

def test_update_posterior() :
    weights = np.array([[0.10, 0.15, 0.10], [0.20, 0.15, 0.30]])
    likelihoods = np.array([[0.80, 0.50, 0.30], [0.40, 0.70, 0.90]])
    const = 0.64

    result = update_posterior(prior_weights = weights, likelihood_matrix = likelihoods)
    posterior_sum = np.sum(result)

    np.testing.assert_allclose(posterior_sum, 1.0)
    assert weights.shape == result.shape


@pytest.mark.parametrize("weights, likelihoods", [
    (
        np.array([[0.10, 0.15], [0.20, 0.15]]),
        np.array([[0.80, 0.50, 0.30], [0.40, 0.70, 0.90]])
    ),
    (
        np.array([[0.10, 0.15, -0.10], [0.20, 0.15, 0.30]]),
        np.array([[0.80, 0.50, 0.30], [0.40, 0.70, 0.90]])
    ),
    (
        np.array([[0.10, 0.15, -0.10], [0.20, 0.15, 0.30]]),
        np.array([[0.00, 0.00, 0.00], [0.00, 0.00, 0.00]])
    ),
])
def test_update_posterior_invalid_input(weights, likelihoods) :
    with pytest.raises(ValueError) :
        update_posterior(weights, likelihoods)

@pytest.mark.parametrize("joint_posterior, expected", [
    (np.array([[0.20, 0.30, 0.50]]), np.array([0.20, 0.30, 0.50])),
    (
        np.array([[0.10, 0.10, 0.20], [0.10, 0.20, 0.30]]),
        np.array([0.20, 0.30, 0.50])
    )
])
def test_marginalized_k0(joint_posterior, expected) :
    result = marginalized_k0(joint_posterior)
    marginal_sum = np.sum(result)

    np.testing.assert_allclose(result, expected) 
    assert result.shape[0] == joint_posterior.shape[1]
    assert marginal_sum == pytest.approx(1.0)


@pytest.mark.parametrize("joint_posterior", [
    np.array([]),
    np.array([0.2, 0.8]),
    np.array([[0.2, -0.1], [0.8, 0.1]]),
    np.array([[0.2, np.nan], [0.8, 0.0]]),
    np.array([[0.2, 0.2], [0.2, 0.2]]),
    np.array([["0.2", "0.3"], ["0.3", "0.2"]]),
])
def test_marginalized_k0_rejects_invalid_input(joint_posterior) :
    with pytest.raises((TypeError, ValueError)) :
        marginalized_k0(joint_posterior)