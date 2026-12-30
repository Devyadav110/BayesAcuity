import numpy as np
from .likelihood import calculate_likelihood_matrix
from .inference import update_posterior, marginalized_k0


def _validate_numeric_vector(name: str, values) -> np.ndarray:
    """Return a validated, non-empty one-dimensional real numeric array."""

    if isinstance(values, (bool, np.bool_)) or not isinstance(values, (list, tuple, np.ndarray)):
        raise TypeError(f"{name} must be a numeric array")

    values = np.asarray(values)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
        raise TypeError(f"{name} must contain only real numeric values")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values")

    return values


def select_next_size_ppm(
    k1_values: list | tuple | np.ndarray,
    marginal_posterior: list | tuple | np.ndarray,
    rng: np.random.Generator | None = None
) -> float:
    """Choose a k1 candidate using a validated marginal posterior."""

    k1_values = _validate_numeric_vector("k1_values", k1_values)
    if np.any(k1_values <= 0):
        raise ValueError("k1_values must contain only positive values")

    marginal_posterior = _validate_numeric_vector("marginal_posterior", marginal_posterior)
    if np.any((marginal_posterior < 0) | (marginal_posterior > 1)):
        raise ValueError("marginal_posterior values must be between zero and 1")
    if marginal_posterior.size != k1_values.size:
        raise ValueError("k1_values and marginal_posterior must have the same length")
    if not np.isclose(np.sum(marginal_posterior), 1.0):
        raise ValueError("marginal_posterior must sum to 1")

    if rng is None:
        rng = np.random.default_rng()
    elif not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")

    x_next = rng.choice(k1_values, p=marginal_posterior)
    return x_next

def calculate_entropy(probabilities: list | tuple | np.ndarray) -> float:
    """Calculate Shannon entropy in bits for a valid probability distribution."""

    probabilities = _validate_numeric_vector("probabilities", probabilities)
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("probabilities must be between zero and 1")
    if not np.isclose(np.sum(probabilities), 1.0):
        raise ValueError("probabilities must sum to 1")

    if probabilities.size == 1:
        return 0.0

    log_p = np.zeros_like(probabilities, dtype=float)
    np.log2(probabilities, out=log_p, where=(probabilities > 0))

    entropy = -np.sum(probabilities * log_p)
    return entropy

def calculate_eig_k1(
    x: float,
    joint_posterior: np.ndarray,
    k0: np.ndarray,
    k1: np.ndarray,
    tau: float,
    c: float,
    slip: float
) -> float:
    """Return the expected information gain of observing a stimulus ``x``."""

    marginalized_k0(joint_posterior)
    calculate_likelihood_matrix(x, 0, k0, k1, tau, c, slip)

    prior_entropy = calculate_entropy(marginalized_k0(joint_posterior))
    expected_entropy = 0
    for i in (0, 1):
        likelihood_matrix = calculate_likelihood_matrix(x, i, k0, k1, tau, c, slip)
        posterior, norm_const = update_posterior(joint_posterior, likelihood_matrix, constant=True)

        marginalized_k1 = marginalized_k0(posterior)
        entropy = calculate_entropy(marginalized_k1)
        expected_entropy += norm_const * entropy

    eig_x = prior_entropy - expected_entropy
    return eig_x

def select_next_size_eig(
    candidates_sizes: list | tuple | np.ndarray,
    joint_posterior: np.ndarray,
    k0: np.ndarray,
    k1: np.ndarray,
    tau: float,
    c: float,
    slip: float
) -> tuple[float, float]:
    """Choose the candidate size with the largest expected information gain."""

    candidates_sizes = _validate_numeric_vector("candidates_sizes", candidates_sizes)
    if np.any(candidates_sizes <= 0):
        raise ValueError("candidates_sizes must contain only positive values")

    marginalized_k0(joint_posterior)

    candidate_eig = np.zeros(shape=candidates_sizes.shape)
    for i, x in enumerate(candidates_sizes):
        eig = calculate_eig_k1(x, joint_posterior, k0, k1, tau, c, slip)
        candidate_eig[i] = eig

    index = np.argmax(candidate_eig)
    return float(candidates_sizes[index]), float(candidate_eig[index])