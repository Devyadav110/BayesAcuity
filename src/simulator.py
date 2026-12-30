import numpy as np
from numbers import Real
from .likelihood import (
    slip_adjusted_probability,
    _validate_probability,
)
from .response import floored_exponential_vrf as vrf


def _validate_positive_scalar(name: str, value) -> float:
    """Validate and convert a finite, positive real scalar."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (Real, np.generic)):
        raise TypeError(f"{name} must be a real numeric value")
    if np.iscomplexobj(value) or not np.isfinite(value):
        raise ValueError(f"{name} must be finite and real")
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return float(value)


def simulate_patient_response(
    x: float,
    true_k0: float,
    true_k1: float,
    tau: float,
    c: float,
    slip: float,
    rng: np.random.Generator | None = None
) -> int:
    """Simulate one binary patient response using the psychometric model."""

    x = _validate_positive_scalar("x", x)
    true_k0 = _validate_positive_scalar("true_k0", true_k0)
    true_k1 = _validate_positive_scalar("true_k1", true_k1)
    if true_k1 <= true_k0:
        raise ValueError("true_k1 must be greater than true_k0")

    _validate_probability("tau", tau, allow_array=False)
    _validate_probability("c", c, allow_array=False)
    _validate_probability("slip", slip, allow_array=False)
    
    v = vrf(x, true_k0, true_k1, tau, c)
    q = slip_adjusted_probability(v, c, slip)
    
    if rng is None:
        rng = np.random.default_rng()
    elif not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")

    response = rng.binomial(1, p=float(np.asarray(q).item()))

    return int(response)