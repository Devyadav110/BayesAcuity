import numpy as np
import pytest

from src.simulator import simulate_patient_response


@pytest.mark.parametrize("rng", [None, np.random.default_rng(42)])
def test_simulate_patient_response_returns_binary(rng):
    response = simulate_patient_response(
        x=15.0,
        true_k0=10.0,
        true_k1=20.0,
        tau=0.8,
        c=0.25,
        slip=0.05,
        rng=rng,
    )

    assert response in (0, 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"x": 0.0, "true_k0": 10.0, "true_k1": 20.0, "tau": 0.8, "c": 0.25, "slip": 0.05},
        {"x": 15.0, "true_k0": 20.0, "true_k1": 10.0, "tau": 0.8, "c": 0.25, "slip": 0.05},
        {"x": np.nan, "true_k0": 10.0, "true_k1": 20.0, "tau": 0.8, "c": 0.25, "slip": 0.05},
        {"x": 15.0, "true_k0": 10.0, "true_k1": 20.0, "tau": 1.1, "c": 0.25, "slip": 0.05},
        {"x": 15.0, "true_k0": 10.0, "true_k1": 20.0, "tau": 0.8, "c": 0.25, "slip": 1.1},
    ],
)
def test_simulate_patient_response_rejects_invalid_values(kwargs):
    with pytest.raises((TypeError, ValueError)):
        simulate_patient_response(**kwargs)


def test_simulate_patient_response_rejects_invalid_rng():
    with pytest.raises(TypeError, match="rng"):
        simulate_patient_response(
            x=15.0,
            true_k0=10.0,
            true_k1=20.0,
            tau=0.8,
            c=0.25,
            slip=0.05,
            rng=object(),
        )