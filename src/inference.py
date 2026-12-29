"""Bayesian posterior update utilities."""

import numpy as np

def update_posterior(
    prior_weights: list | np.ndarray,
    likelihood_matrix: list | np.ndarray
) -> np.ndarray :
    """Multiply priors by likelihoods and normalize the result."""

    prior_weights = np.asarray(prior_weights)
    likelihood_matrix = np.asarray(likelihood_matrix)

    if prior_weights.shape != likelihood_matrix.shape :
        raise ValueError("Shape of both the arrays should be same")

    if not (np.all(np.isfinite(prior_weights)) or np.all(np.isfinite(likelihood_matrix))) :
        raise ValueError("Both the array should have finite value")
    if np.any((prior_weights < 0) | (likelihood_matrix < 0)) :
        raise ValueError("Cannot have non-negative weights")
    
    unnormalized_weights = np.multiply(prior_weights, likelihood_matrix)

    normalization_const = np.sum(unnormalized_weights)
    if normalization_const <= 0 :
        raise ValueError("Normalization constant cannot be negative or zero")

    normalized = unnormalized_weights / normalization_const

    return normalized 

def marginalized_k0(joint_posterior: list | np.ndarray) -> np.ndarray :
    """Sum a valid joint posterior over k0 to obtain the k1 marginals."""

    if isinstance(joint_posterior, (bool, np.bool_)):
        raise TypeError("joint_posterior must be a numeric 2D array")
    if not isinstance(joint_posterior, (list, tuple, np.ndarray)):
        raise TypeError("joint_posterior must be a numeric 2D array")

    joint_posterior = np.asarray(joint_posterior)

    if joint_posterior.ndim != 2:
        raise ValueError("joint_posterior must be a 2D matrix")
    if joint_posterior.size == 0:
        raise ValueError("joint_posterior cannot be empty")
    if not np.issubdtype(joint_posterior.dtype, np.number) or np.iscomplexobj(joint_posterior):
        raise TypeError("joint_posterior must contain only numeric values")
    if not np.all(np.isfinite(joint_posterior)):
        raise ValueError("joint_posterior must contain only finite values")
    if np.any(joint_posterior < 0) or np.any(joint_posterior > 1):
        raise ValueError("joint_posterior values must be between zero and 1")

    total = np.sum(joint_posterior)
    if not np.isclose(total, 1.0):
        raise ValueError("joint_posterior must sum to 1")

    marginal_prob = np.sum(joint_posterior, axis=0)
    return marginal_prob

