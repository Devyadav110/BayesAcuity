import numpy as np
import pytest
from src.experiment import run_adaptive_test as adaptive_test
from src.grid import create_parameter_grid, create_uniform_prior
from src.inference import marginalized_k0, update_posterior
from src.likelihood import calculate_likelihood_matrix

k0_values = np.array([0.2, 0.3])
k1_values = np.array([0.5, 0.6, 0.7, 0.8])

K0, K1 = create_parameter_grid(k0_values, k1_values)

initial_posterior = create_uniform_prior(K0, K1)

candidate_sizes = np.array([0.5, 0.6, 0.7, 0.8])

true_k0 = 0.25
true_k1 = 0.65

c = 0.25
tau = 0.80
slip = 0.05

def test_run_adaptive_test_one_trial() :

    result = adaptive_test(
        initial_posterior = initial_posterior,
        K0 = K0,
        K1 = K1,
        k1_values = k1_values,
        candidate_sizes = candidate_sizes,
        true_k0 = true_k0,
        true_k1 = true_k1,
        tau = tau,
        c = c,
        slip = slip,
        strategy = "ppm",
        n_trials = 1,
        selection_rng = np.random.default_rng(42),
        patient_rng = np.random.default_rng(100)
    )

    assert len(result["letter_sizes"]) == 1
    assert len(result["responses"]) == 1

    assert len(result["posterior_history"]) == 2

    assert result["posterior_history"][0].shape == K0.shape
    assert result["posterior_history"][1].shape == K0.shape

    assert result["joint_posterior"].shape == K0.shape
    assert result["marginal_posterior"].shape == (len(k1_values),)

    np.testing.assert_allclose(
        result["posterior_history"][0],
        initial_posterior
    )

    np.testing.assert_allclose(
        result["posterior_history"][-1],
        result["joint_posterior"]
    )

    np.testing.assert_allclose(
        result["marginal_posterior"],
        marginalized_k0(result["joint_posterior"])
    )

    reconstructed_posterior = initial_posterior.copy()

    for x, y in zip(
        result["letter_sizes"],
        result["responses"]
    ):
        likelihood = calculate_likelihood_matrix(
            x, y, K0, K1, tau, c, slip
        )

        reconstructed_posterior = update_posterior(
            reconstructed_posterior,
            likelihood
        )

    np.testing.assert_allclose(
        reconstructed_posterior,
        result["joint_posterior"]
    )

@pytest.mark.parametrize("strategy", [
    ("ppm"),
    ("eig")
])
def test_run_adaptive_test_many_trial_with_both_strategy(strategy) :

    result = adaptive_test(
        initial_posterior = initial_posterior,
        K0 = K0,
        K1 = K1,
        k1_values = k1_values,
        candidate_sizes = candidate_sizes,
        true_k0 = true_k0,
        true_k1 = true_k1,
        tau = tau,
        c = c,
        slip = slip,
        strategy = strategy,
        n_trials = 10,
        selection_rng = np.random.default_rng(42),
        patient_rng = np.random.default_rng(100)
    )

    assert len(result["letter_sizes"]) == 10
    assert len(result["responses"]) == 10
    assert len(result["posterior_history"]) == 11

    for posterior in result["posterior_history"]:

        assert posterior.shape == K0.shape
        assert np.all(posterior >= 0)

        np.testing.assert_allclose(
            np.sum(posterior), 1.0
        )
    
    assert np.all(
        np.isin(result["letter_sizes"], candidate_sizes)
    )

def test_reproducibility() :

    result1 = adaptive_test(
        initial_posterior = initial_posterior,
        K0 = K0,
        K1 = K1,
        k1_values = k1_values,
        candidate_sizes = candidate_sizes,
        true_k0 = true_k0,
        true_k1 = true_k1,
        tau = tau,
        c = c,
        slip = slip,
        strategy = "ppm",
        n_trials = 10,
        selection_rng = np.random.default_rng(42),
        patient_rng = np.random.default_rng(100)
    )

    result2 = adaptive_test(
        initial_posterior = initial_posterior,
        K0 = K0,
        K1 = K1,
        k1_values = k1_values,
        candidate_sizes = candidate_sizes,
        true_k0 = true_k0,
        true_k1 = true_k1,
        tau = tau,
        c = c,
        slip = slip,
        strategy = "ppm",
        n_trials = 10,
        selection_rng = np.random.default_rng(42),
        patient_rng = np.random.default_rng(100)
    )

    np.testing.assert_array_equal(
        result1["letter_sizes"],
        result2["letter_sizes"]
    )

    np.testing.assert_array_equal(
        result1["responses"],
        result2["responses"]
    )

    np.testing.assert_allclose(
        result1["joint_posterior"],
        result2["joint_posterior"]
    )

@pytest.mark.parametrize("strategy, n_trails, true_k0, true_k1", [
    ("tt", 10, 0.25, 0.30),
])
def test_run_adaptive_test_invalid_inputs(strategy, n_trails, true_k0, true_k1) :
    with pytest.raises(ValueError) :
        adaptive_test(
            initial_posterior = initial_posterior,
            K0 = K0,
            K1 = K1,
            k1_values = k1_values,
            candidate_sizes = candidate_sizes,
            true_k0 = true_k0,
            true_k1 = true_k1,
            tau = tau,
            c = c,
            slip = slip,
            strategy = strategy,
            n_trials = n_trails,
            selection_rng = np.random.default_rng(42),
            patient_rng = np.random.default_rng(100)
        )