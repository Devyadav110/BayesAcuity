"""Bayesian posterior update utilities."""

import numpy as np

def update_posterior(
    prior_weights: list | np.ndarray,
    likelihood_matrix: list | np.ndarray
) -> np.ndarray :
    """Multiply priors by likelihoods and normalize the result."""
    if prior_weights.shape != likelihood_matrix.shape :
        raise ValueError("Shape of both the arrays should be same")

    if not (np.all(np.isfinite(prior_weights)) or np.all(np.isfinite(likelihood_matrix))) :
        raise ValueError("Both the array should have finite value")
    if np.any((prior_weights < 0) | (likelihood_matrix < 0)) :
        raise ValueError("Cannot have non-negative weights")
    
    unnormalized_weights = np.multiply(prior_weights, likelihood_matrix)

    normalization_const = sum(unnormalized_weights)
    if normalization_const <= 0 :
        raise ValueError("Normalization constant cannot be negative or zero")

    normalized = unnormalized_weights * normalization_const

    return normalize
