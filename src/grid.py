"""Utilities for constructing parameter grids."""

import numpy as np
from numbers import Real


def _validate_parameter_values(name: str, values) -> np.ndarray:
    """Validate a non-empty, one-dimensional array of positive finite thresholds."""

    if isinstance(values, (bool, np.bool_)) :
        raise TypeError(f"{name} must be a numeric array")
    if not isinstance(values, (Real, np.generic, list, tuple, np.ndarray)) :
        raise TypeError(f"{name} must be a numeric array")

    values = np.asarray(values)
    if values.ndim != 1 :
        raise ValueError(f"{name} must be a one-dimensional array")
    if values.size == 0 :
        raise ValueError(f"{name} cannot be empty")
    if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values) :
        raise TypeError(f"{name} must contain only numeric values")
    if not np.all(np.isfinite(values)) :
        raise ValueError(f"{name} must contain only finite values")
    if np.any(values <= 0) :
        raise ValueError(f"{name} must contain only positive values")

    return values


def _validate_grid_array(name: str, values) -> np.ndarray:
    """Validate a non-empty numerical threshold grid."""

    if isinstance(values, (bool, np.bool_)) :
        raise TypeError(f"{name} must be a numeric array")
    if not isinstance(values, (Real, np.generic, list, tuple, np.ndarray)) :
        raise TypeError(f"{name} must be a numeric array")

    values = np.asarray(values)
    if values.size == 0 :
        raise ValueError(f"{name} cannot be empty")
    if values.ndim not in (1, 2) :
        raise ValueError(f"{name} must be a one- or two-dimensional array")
    if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values) :
        raise TypeError(f"{name} must contain only numeric values")
    if not np.all(np.isfinite(values)) :
        raise ValueError(f"{name} must contain only finite values")
    if np.any(values <= 0) :
        raise ValueError(f"{name} must contain only positive values")

    return values

def create_parameter_grid(
    k0_val: list | tuple | np.ndarray,
    k1_val: list | tuple | np.ndarray
) -> tuple[np.ndarray, np.ndarray] :
    """Create threshold grids whose lower and upper thresholds are ordered.

    Each input is a non-empty one-dimensional array of positive, finite values.
    The returned grids use matrix indexing, so output shapes are
    ``(len(k0_val), len(k1_val))``.
    """

    k0_val = _validate_parameter_values("k0_val", k0_val)
    k1_val = _validate_parameter_values("k1_val", k1_val)

    k0, k1 = np.meshgrid(k0_val, k1_val, indexing="ij")
    if not np.all(k1 > k0) :
        raise ValueError("all values of k0 must be less k1")

    return k0, k1

def create_uniform_prior(
    k0: list | tuple | np.ndarray,
    k1: list | tuple | np.ndarray
) -> np.ndarray :
    """Create a uniform prior over matching, positive threshold grid values.

    The lower and upper threshold arrays must have the same shape, with every
    element of ``k1`` greater than the corresponding element of ``k0``.
    """

    k0 = _validate_grid_array("k0", k0)
    k1 = _validate_grid_array("k1", k1)

    if k0.shape != k1.shape :
        raise ValueError("k0 and k1 must have the same shape")
    if not np.all(k1 > k0) :
        raise ValueError("k1 must be greater than k0 at every position")

    param_combination = k0.size
    prob = 1 / param_combination
    prior = np.full(shape=k0.shape, fill_value=prob, dtype=np.float32)
    return prior
