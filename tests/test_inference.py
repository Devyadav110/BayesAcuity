import pytest
import numpy as np

from src.inference import (
    marginalized_k0,
    update_posterior,
    update_sequential_posterior,
)
from src.likelihood import calculate_likelihood_matrix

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


def test_update_sequential_posterior_accepts_multiple_observations():
    k0 = np.array([[0.2, 0.2], [0.3, 0.3]])
    k1 = np.array([[0.5, 0.6], [0.5, 0.6]])
    prior = np.full(k0.shape, 0.25)

    X = [0.65, 0.7, 0.55]
    Y = [1, 0, 1]
    tau = 0.8
    c = 0.25
    slip = 0.05
    posterior = update_sequential_posterior(
        prior=prior,
        x=X,
        y=Y,
        k0=k0,
        k1=k1,
        tau=tau,
        c=c,
        slip=slip,
    )

    combined_likelihood = np.ones_like(prior)

    for x, y in zip(X, Y):
        combined_likelihood *= calculate_likelihood_matrix(
            x, y, k0, k1, tau, c, slip
        )

    posterior_batch = update_posterior(
        prior, combined_likelihood
    )

    np.testing.assert_allclose(posterior, posterior_batch)
    assert posterior.shape == prior.shape
    np.testing.assert_allclose(np.sum(posterior), 1.0)


@pytest.mark.parametrize("prior", [
    np.array([]),
    np.array([0.5, 0.5]),
    np.array([[0.2, np.nan], [0.3, 0.5]]),
    np.array([[0.2, -0.1], [0.4, 0.5]]),
    np.array([[0.2, 0.2], [0.2, 0.2]]),
    np.array([["0.25", "0.25"], ["0.25", "0.25"]]),
])
def test_update_sequential_posterior_rejects_invalid_prior(prior):
    with pytest.raises((TypeError, ValueError)):
        update_sequential_posterior(
            prior=prior,
            x=[0.65],
            y=[1],
            k0=np.array([[0.2, 0.2], [0.3, 0.3]]),
            k1=np.array([[0.5, 0.6], [0.5, 0.6]]),
            tau=0.8,
            c=0.25,
            slip=0.05,
        )


@pytest.mark.parametrize("x, y", [
    ([], []),
    ([0.65, 0.7], [1]),
    ([np.nan], [1]),
    ([[0.65]], [1]),
    ([0.65], [2]),
])
def test_update_sequential_posterior_rejects_invalid_observations(x, y):
    with pytest.raises((TypeError, ValueError)):
        update_sequential_posterior(
            prior=np.full((2, 2), 0.25),
            x=x,
            y=y,
            k0=np.array([[0.2, 0.2], [0.3, 0.3]]),
            k1=np.array([[0.5, 0.6], [0.5, 0.6]]),
            tau=0.8,
            c=0.25,
            slip=0.05,
        )