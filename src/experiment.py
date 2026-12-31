import numpy as np
import warnings
from .likelihood import calculate_likelihood_matrix
from .inference import (
    update_posterior,
    marginalized_k0,
    update_sequential_posterior
)
from .selection import select_next_size_eig, select_next_size_ppm
from .simulator import simulate_patient_response

def run_adaptive_test(
    initial_posterior: list | np.ndarray,
    K0: list | np.ndarray,
    K1: list | np.ndarray,
    k1_values: list | np.ndarray,
    candidate_sizes: list | tuple | np.ndarray,
    true_k0: float,
    true_k1: float,
    tau: float,
    c: float,
    slip: float,
    strategy: str,
    n_trials: int,
    selection_rng: np.random.Generator | None = None,
    patient_rng: np.random.Generator | None = None
) -> dict :

    if strategy not in ["eig", "ppm"] :
        raise ValueError("Invalid stragegy")
    if n_trials == 0 :
        n_trails = 1
        warnings.warn("There should atleast be one trial, if n_trials = 0, it will automaically be changed to 1")

    posterior = initial_posterior.copy()
    posterior_history = [initial_posterior]
    letter_sizes = np.zeros(shape=n_trials)
    responses = np.zeros(shape=n_trials)
    marginal = marginalized_k0(posterior)

    for trial in range(n_trials) :
        marginal = marginalized_k0(posterior)

        if strategy == "eig" :
            x, _ = select_next_size_eig(candidate_sizes, posterior, K0, K1, tau, c, slip)
        else :
            x = select_next_size_ppm(
                k1_values,
                marginal,
                selection_rng
            )

        response = simulate_patient_response(x, true_k0, true_k1, tau, c, slip, patient_rng)
        likelihood = calculate_likelihood_matrix(x, response, K0, K1, tau, c, slip)
        posterior = update_posterior(posterior, likelihood)
        marginal = marginalized_k0(posterior)

        letter_sizes[trial] = x
        responses[trial] = response
        posterior_history.append(posterior.copy())

    result = {
        "letter_sizes" : letter_sizes,
        "responses" : responses,
        "joint_posterior" : posterior,
        "marginal_posterior" : marginal,
        "posterior_history" : posterior_history
    }

    return result