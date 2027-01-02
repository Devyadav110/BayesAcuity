import numpy as np
from .selection import _validate_numeric_vector

def _validate(
        k1_values: np.ndarray,
        marginal_posterior: np.ndarray,
        credibility: float = None
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, float] :
    # return both the k1 values and marginal posterior array after validating them

    k1_values = np.asarray(k1_values)
    marginal_posterior = np.asarray(marginal_posterior)

    k1_values = _validate_numeric_vector("k1_values", k1_values)
    if np.any(k1_values <= 0) :
        raise ValueError("K1 values cannot be less than zero")

    marginal_posteior = _validate_numeric_vector("marginal_posterior", marginal_posterior)
    if np.any((marginal_posterior < 0) | (marginal_posterior > 1)) :
        raise ValueError("Marginal probabilities cannot be outside the interval [0, 1]")
    if k1_values.size != marginal_posterior.size :
        raise ValueError("both the arrays should have the same length")
    if not np.isclose(np.sum(marginal_posterior), 1.0) :
        raise ValueError("Marginal probabilities should sum to 1")

    if credibility is not None :
        if not isinstance(credibility, float) :
            raise TypeError("credibility interval must be float")
        if (credibility <= 0.0) or (credibility > 1.0) :
            raise ValueError("credible interval must be between 0 and 1")

        return (k1_values, marginal_posterior, credibility)

    return (k1_values, marginal_posterior)

def estimate_k1_mean(
        k1_values: list | np.ndarray,
        marginal_posterior: list | np.ndarray
) -> float :

    k1_values, marginal_posterior = _validate(k1_values, marginal_posterior)

    posterior_mean = np.sum(np.multiply(k1_values, marginal_posterior))
    return posterior_mean

def estimate_k1_map(
        k1_values: list | np.ndarray,
        marginal_posterior: list | np.ndarray
) -> tuple[float, float] :

    k1_values, marginal_posterior = _validate(k1_values, marginal_posterior)

    index = np.argmax(marginal_posterior)
    map_estimate = (k1_values[index], marginal_posterior[index])
    return map_estimate

def calculate_equal_tailed_interval(
        k1_values: list | np.ndarray,
        marginal_posterior: list | np.ndarray,
        credibility: float = 0.90
) -> tuple[float, float] :

    k1_values, marginal_posterior, credibility = _validate(k1_values, marginal_posterior, credibility)

    cdf = np.cumsum(marginal_posterior)
    percentile = (1.000 - credibility)/2
    lower, upper = np.interp([percentile, 1.000 - percentile], cdf, k1_values)

    return (lower, upper)

def calculate_hdi(
        k1_values: list | np.ndarray,
        marginal_posterior: list | np.ndarray,
        credibility: float = 0.90
) -> tuple[list, float] :

    k1_values, marginal_posterior, credibility = _validate(k1_values, marginal_posterior, credibility)
    sort_index = np.argsort(marginal_posterior, descending=True)
    
    hdi_points = []
    acu_prob = 0.0
    for index in sort_index :
        if np.isclose(acu_prob, credibility) or acu_prob > credibility :
            break
        else :
            acu_prob += marginal_posterior[index]
            hdi_points.append(k1_values[index])

    return (np.sort(hdi_points), acu_prob)

