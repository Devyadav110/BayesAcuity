import numpy as np
import pytest

from src.selection import (
    select_next_size_ppm,
    calculate_eig_k1,
    calculate_entropy,
    select_next_size_eig
)


def test_select_next_size_ppm_uses_probability_weights():
    result = select_next_size_ppm(
        [100.0, 200.0],
        [0.0, 1.0],
        rng=np.random.default_rng(42),
    )

    assert result == 200.0


@pytest.mark.parametrize("k1_values, marginal_posterior", [
    ([], []),
    ([[100.0, 200.0]], [0.5, 0.5]),
    ([100.0, 200.0], [1.0]),
    ([100.0, np.nan], [0.5, 0.5]),
    ([100.0, -200.0], [0.5, 0.5]),
    (["100", "200"], [0.5, 0.5]),
    ([100.0, 200.0], [0.5, np.inf]),
    ([100.0, 200.0], [-0.1, 1.1]),
    ([100.0, 200.0], [0.2, 0.2]),
])
def test_select_next_size_ppm_rejects_invalid_values(k1_values, marginal_posterior):
    with pytest.raises((TypeError, ValueError)):
        select_next_size_ppm(k1_values, marginal_posterior)


@pytest.mark.parametrize("k1_values, marginal_posterior", [
    (None, [1.0]),
    ([100.0], None),
])
def test_select_next_size_ppm_rejects_invalid_types(k1_values, marginal_posterior):
    with pytest.raises(TypeError):
        select_next_size_ppm(k1_values, marginal_posterior)


def test_select_next_size_ppm_rejects_invalid_rng():
    with pytest.raises(TypeError, match="rng"):
        select_next_size_ppm([100.0], [1.0], rng=object())

@pytest.mark.parametrize("probabilities, expected", [
    ([0.1, 0.5, 0.2, 0.1, 0.0, 0.1], 1.9609640474436814),
    ([1.0], 0.0)
])
def test_calculate_entropy(probabilities, expected) :
    result = calculate_entropy(probabilities)
    assert result == pytest.approx(expected)

@pytest.mark.parametrize("probabilities", [
    ([0.0, -0.1]),
    ([0.5, 0.1, 0.6])
]) 
def test_calculate_entropy_invalid_input(probabilities) :
    with pytest.raises(ValueError) :
        calculate_entropy(probabilities)

def test_select_next_size_eig_returns_candidate_and_information_gain():
    k0 = np.array([[0.2, 0.2], [0.3, 0.3]])
    k1 = np.array([[0.5, 0.6], [0.5, 0.6]])
    joint_posterior = np.full(k0.shape, 0.25)

    candidate, eig = select_next_size_eig(
        candidates_sizes=[0.65, 0.70],
        joint_posterior=joint_posterior,
        k0=k0,
        k1=k1,
        tau=0.8,
        c=0.25,
        slip=0.05,
    )

    assert candidate in (0.65, 0.70)
    assert np.isfinite(eig)
    assert eig >= -1e-12

@pytest.mark.parametrize("x, expected", [
    (0.1, 0),
    (0.6, 0.02175931)
])
def test_calculate_eig_k1(x, expected) :
    K0 = np.array([
        [0.2, 0.2, 0.2, 0.2],
        [0.3, 0.3, 0.3, 0.3]
    ])

    K1 = np.array([
        [0.5, 0.6, 0.7, 0.8],
        [0.5, 0.6, 0.7, 0.8]
    ])

    joint_posterior = np.full((2, 4), 1/8)

    c = 0.25
    tau = 0.80
    slip = 0.05

    result = calculate_eig_k1(x, joint_posterior, K0, K1, tau, c, slip)
    
    np.testing.assert_allclose(result, expected, atol=1e-7)
    

def test_select_next_eig() :
    K0 = np.array([
        [0.2, 0.2, 0.2, 0.2],
        [0.3, 0.3, 0.3, 0.3]
    ])
    K1 = np.array([
        [0.5, 0.6, 0.7, 0.8],
        [0.5, 0.6, 0.7, 0.8]
    ])

    joint_posterior = np.full((2, 4), 1/8)
    c = 0.25
    tau = 0.80
    slip = 0.05

    candidate_sizes = np.array([0.5, 0.6, 0.7, 0.8])
    selected_size, best_eig = select_next_size_eig(
        candidate_sizes,
        joint_posterior,
        K0,
        K1,
        tau,
        c,
        slip
    )

    assert selected_size == 0.6

    np.testing.assert_allclose(
        best_eig, 0.02175931, atol=1e-7
    )
