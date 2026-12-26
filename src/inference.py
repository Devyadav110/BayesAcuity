"""Bayesian posterior update utilities."""

import numpy as np

def update_posterior(prior_weights: list|np.ndarray, likelihoods: list|np.ndarray) :
    """Multiply priors by likelihoods and normalize the result."""
    if len(prior_weights) != len(likelihoods) :
        raise ValueError("Length of both the arrays should be same")
    unnormalized_weights = []
    for i in range(len(likelihoods)) :
        weight = prior_weights[i] * likelihoods[i]
        unnormalized_weights.append(weight)

    normalization_const = sum(unnormalized_weights)
    if normalization_const == 0 :
        raise ValueError("Cannot divide by zero")

    normalized = []
    for weight in unnormalized_weights :
        normalized.append(weight / normalization_const)

    return normalize
