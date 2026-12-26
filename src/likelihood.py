"""Likelihood functions for psychometric responses.

This module converts stimulus-response data into Bernoulli likelihoods using
the model response probability and optional slip probability.
"""

import numpy as np
from numbers import Real
from src.response import floored_exponential_vrf as vrf


def _validate_probability(name: str, value, *, allow_array: bool = True) -> None :
    """Validate one or more probabilities on the closed interval [0, 1]."""

    if isinstance(value, (bool, np.bool_)) :
        raise TypeError(f"{name} must be a numeric value")

    if isinstance(value, (Real, np.generic)) :
        values = np.asarray([value])
    elif allow_array and isinstance(value, (list, tuple, np.ndarray)) :
        values = np.asarray(value)
        if values.size == 0 :
            raise ValueError(f"{name} cannot be empty")
    else:
        raise TypeError(f"{name} must be a numeric value")

    if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values) :
        raise TypeError(f"{name} must contain only numeric values")
    if not np.all(np.isfinite(values)) :
        raise ValueError(f"{name} must contain only finite values")
    if np.any((values < 0) | (values > 1)) :
        raise ValueError(f"{name} must be between zero and 1")


def _validate_binary(name: str, value) -> None :
    """Validate that observations contain only numeric zeroes and ones."""

    if isinstance(value, (bool, np.bool_)) :
        raise TypeError(f"{name} must contain only zero or one")

    if isinstance(value, (Real, np.generic)) :
        values = np.asarray([value])
    elif isinstance(value, (list, tuple, np.ndarray)) :
        values = np.asarray(value)
        if values.size == 0:
            raise ValueError(f"{name} cannot be empty")
    else:
        raise TypeError(f"{name} must contain only zero or one")

    if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values) :
        raise TypeError(f"{name} must contain only zero or one")
    if not np.all(np.isfinite(values)) or np.any((values != 0) & (values != 1)) :
        raise ValueError(f"{name} must contain only zero or one")

def _validate_array(name: str, arr) -> None :
    """Validate a non-empty two-dimensional matrix of positive finite values."""

    arr = np.asarray(arr)

    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D matrix")

    if arr.size == 0:
        raise ValueError(f"{name} cannot be empty")

    if not np.issubdtype(arr.dtype, np.number) or np.iscomplexobj(arr):
        raise TypeError(f"{name} must contain only positive real numbers")

    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")

    if np.any(arr <= 0):
        raise ValueError(f"{name} must contain only positive values")


def slip_adjusted_probability(
    vrf: float | list | tuple | np.ndarray,
    c: float,
    slip: float
) -> float | np.ndarray :
    """Mix a model response probability with a random-guess probability.

    ``slip`` controls the proportion of responses attributed to guessing.
    """

    _validate_probability("vrf", vrf)
    _validate_probability("c", c, allow_array=False)
    _validate_probability("slip", slip, allow_array=False)

    prob = (slip * c) + (1 - slip) * vrf
    return prob


def bernoulli_likelihood(
    q: float | list | tuple | np.ndarray,
    k: int | list | tuple | np.ndarray
) -> float | np.ndarray :
    """Return the Bernoulli likelihood for one or more binary observations."""

    _validate_probability("q", q)
    _validate_binary("k", k)

    return np.asarray(q) ** np.asarray(k) * (1 - np.asarray(q)) ** (1 - np.asarray(k))

def calculate_likelihood_matrix(
    x: float,
    y: int, 
    k0: list | np.ndarray, 
    k1: list | np.ndarray, 
    tau: float, 
    c: float, 
    slip: float
) -> np.ndarray :
    """Calculate response likelihoods for a grid of threshold parameters.

    Each output entry corresponds to the ``k0`` and ``k1`` thresholds at the
    same position in their matrices.
    """

    _validate_probability("tau", tau, allow_array=False)
    _validate_probability("c", c, allow_array=False)
    _validate_probability("slip", slip, allow_array=False)

    _validate_binary("y", y)

    _validate_array("k0", k0)
    _validate_array("k1", k1)

    k0 = np.asarray(k0)
    k1 = np.asarray(k1)

    if k0.shape != k1.shape :
        raise ValueError("Both k0 and k1 should have the same shape")

    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (Real, np.generic)):
        raise TypeError("x must be a real numeric value")

    x = np.asarray(x)
    if np.iscomplexobj(x) or not np.all(np.isfinite(x)) or x.ndim != 0:
        raise ValueError("x must contain one finite real number")

    v = vrf(x, k0, k1, tau, c)
    q = slip_adjusted_probability(v, c, slip)
    return bernoulli_likelihood(q, y)