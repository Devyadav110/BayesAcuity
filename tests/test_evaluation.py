import numpy as np
import pytest

from src.evaluation import (
        estimate_k1_mean,
        estimate_k1_map,
        calculate_equal_tailed_interval,
        calculate_hdi
)

@pytest.fixture
def posterior_data():
    k1_values = np.array([0.5, 0.6, 0.7, 0.8])

    marginal_posterior = np.array([
        0.1, 0.2, 0.3, 0.4
    ])

    return k1_values, marginal_posterior

def test_estimate_k1_mean(posterior_data):
    k1_values, posterior = posterior_data

    result = estimate_k1_mean(k1_values, posterior)

    np.testing.assert_allclose(result, 0.70)   

def test_estimate_k1_map(posterior_data):
    k1_values, posterior = posterior_data

    result = estimate_k1_map(k1_values, posterior)

    assert result[0] == 0.8

def test_equal_tailed_interval(posterior_data):
    k1_values, posterior = posterior_data

    result = calculate_equal_tailed_interval(
        k1_values, posterior, credibility=0.90
    )

    np.testing.assert_allclose(result, (0.5, 0.7875))

def test_hdi(posterior_data):
    k1_values, posterior = posterior_data

    result = calculate_hdi(
        k1_values, posterior, credibility=0.90
    )

    np.testing.assert_allclose(
        result[0], np.array([0.6, 0.7, 0.8])
    )

def test_hdi_multimodal():
    k1_values = np.array([0.5, 0.6, 0.7, 0.8, 0.9])

    posterior = np.array([
        0.45, 0.025, 0.025, 0.05, 0.45
    ])

    result = calculate_hdi(
        k1_values, posterior, credibility=0.90
    )

    np.testing.assert_allclose(
        result[0], np.array([0.5, 0.9])
    )

@pytest.mark.parametrize("k1_values, marginal_posterior, credibility", [
    ([0.2, 0.5, 0.1, 1.0], [1.0, 0.1, 0.0, -0.1], 0.90),
    ([0.2, 0.5, 0.1, -0.2], [0.5, 0.2, 0.2, 0.1], 0.90),
    ([0.2, 0.5, 0.1, 1.0], [1.0, 0.1, 0.0, 0.1], 1.90)
])
def test_invalid_inputs(k1_values, marginal_posterior, credibility) :
    with pytest.raises(ValueError) :
        estimate_k1_mean(k1_values, marginal_posterior)
        estimate_equal_tailed_interval(k1_values, marginal_posterior, credibility)
