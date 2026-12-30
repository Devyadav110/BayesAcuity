"""Bayesian posterior update utilities."""

import numpy as np
from numbers import Real
from . import likelihood as likelihood

def update_posterior(
    prior_weights: list | np.ndarray,
    likelihood_matrix: list | np.ndarray,
    constant: bool = False
) -> np.ndarray | tuple[np.ndarray, float]:
    """Multiply prior weights by likelihoods and normalize the posterior.

    Set ``constant`` to also return the normalization constant for applications
    that weight posterior entropy by the probability of an observation.
    """

    if not isinstance(constant, (bool, np.bool_)):
        raise TypeError("constant must be a boolean")
    if isinstance(prior_weights, (bool, np.bool_)) or not isinstance(prior_weights, (list, tuple, np.ndarray)):
        raise TypeError("prior_weights must be a numeric array")
    if isinstance(likelihood_matrix, (bool, np.bool_)) or not isinstance(likelihood_matrix, (list, tuple, np.ndarray)):
        raise TypeError("likelihood_matrix must be a numeric array")

    prior_weights = np.asarray(prior_weights)
    likelihood_matrix = np.asarray(likelihood_matrix)

    if prior_weights.shape != likelihood_matrix.shape:
        raise ValueError("Shape of both the arrays should be same")
    if not np.issubdtype(prior_weights.dtype, np.number) or not np.issubdtype(likelihood_matrix.dtype, np.number):
        raise TypeError("prior_weights and likelihood_matrix must contain numeric values")
    if np.iscomplexobj(prior_weights) or np.iscomplexobj(likelihood_matrix):
        raise TypeError("prior_weights and likelihood_matrix must contain real values")
    if not np.all(np.isfinite(prior_weights)) or not np.all(np.isfinite(likelihood_matrix)):
        raise ValueError("Both arrays must contain only finite values")
    if np.any(prior_weights < 0) or np.any(likelihood_matrix < 0):
        raise ValueError("Prior weights and likelihoods cannot be negative")
    
    unnormalized_weights = np.multiply(prior_weights, likelihood_matrix)

    normalization_const = np.sum(unnormalized_weights)
    if normalization_const <= 0 :
        raise ValueError("Normalization constant cannot be negative or zero")

    normalized = unnormalized_weights / normalization_const
    if constant : 
        return normalized, normalization_const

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

def update_sequential_posterior(
    *,
    prior: list | np.ndarray,
    x: float | list | np.ndarray,
    y: int | list | np.ndarray,
    k0: list | np.ndarray,
    k1: list | np.ndarray,
    tau: float,
    c: float,
    slip: float
) -> np.ndarray :

    if isinstance(prior, (bool, np.bool_)) or not isinstance(prior, (list, tuple, np.ndarray)):
        raise TypeError("prior must be a numeric 2D array")
    prior = np.asarray(prior)
    if prior.ndim != 2 or prior.size == 0:
        raise ValueError("prior must be a non-empty 2D matrix")
    if not np.issubdtype(prior.dtype, np.number) or np.iscomplexobj(prior):
        raise TypeError("prior must contain only numeric values")
    if not np.all(np.isfinite(prior)):
        raise ValueError("prior must contain only finite values")
    if np.any((prior < 0) | (prior > 1)):
        raise ValueError("prior values must be between zero and 1")
    if not np.isclose(np.sum(prior), 1.0):
        raise ValueError("prior must sum to 1")

    likelihood._validate_array("k0", k0)
    likelihood._validate_array("k1", k1)
    k0 = np.asarray(k0)
    k1 = np.asarray(k1)

    likelihood._validate_probability("tau", tau, allow_array=False)
    likelihood._validate_probability("c", c, allow_array=False)
    likelihood._validate_probability("slip", slip, allow_array=False)

    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (Real, np.generic, list, tuple, np.ndarray)):
        raise TypeError("x must contain finite real numbers")
    x = np.asarray(x)
    if x.ndim == 0:
        x = x.reshape(1)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("x must be a non-empty one-dimensional array")
    if not np.issubdtype(x.dtype, np.number) or np.iscomplexobj(x):
        raise TypeError("x must contain only real numbers")
    if not np.all(np.isfinite(x)):
        raise ValueError("x must contain only finite values")

    likelihood._validate_binary("y", y)
    y = np.asarray(y)
    if y.ndim == 0:
        y = y.reshape(1)
    if y.ndim != 1:
        raise ValueError("y must be a one-dimensional array")

    if x.size != y.size :
        raise ValueError("Parameters x and y should have the same length")
    if k0.shape != k1.shape :
        raise ValueError("Parameter k0 and k1 should have the same shape")
    if prior.shape != k0.shape:
        raise ValueError("prior, k0, and k1 must have the same shape")

    for i in range(y.size) :
        l_matrix = likelihood.calculate_likelihood_matrix(
            x[i],
            y[i],
            k0,
            k1,
            tau,
            c,
            slip
        )

        prior = update_posterior(prior, l_matrix)

    return prior