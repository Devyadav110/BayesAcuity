import numpy as np
from numbers import Real


def _validate_probability(name: str, value, *, allow_array: bool = True) -> None:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a numeric value")

    if isinstance(value, (Real, np.generic)):
        values = np.asarray([value])
    elif allow_array and isinstance(value, (list, tuple, np.ndarray)):
        values = np.asarray(value)
        if values.size == 0:
            raise ValueError(f"{name} cannot be empty")
    else:
        raise TypeError(f"{name} must be a numeric value")

    if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
        raise TypeError(f"{name} must contain only numeric values")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any((values < 0) | (values > 1)):
        raise ValueError(f"{name} must be between zero and 1")


def _validate_binary(name: str, value) -> None:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must contain only zero or one")

    if isinstance(value, (Real, np.generic)):
        values = np.asarray([value])
    elif isinstance(value, (list, tuple, np.ndarray)):
        values = np.asarray(value)
        if values.size == 0:
            raise ValueError(f"{name} cannot be empty")
    else:
        raise TypeError(f"{name} must contain only zero or one")

    if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
        raise TypeError(f"{name} must contain only zero or one")
    if not np.all(np.isfinite(values)) or np.any((values != 0) & (values != 1)):
        raise ValueError(f"{name} must contain only zero or one")


def slip_adjusted_probability(vrf: float | list | tuple | np.ndarray,
                              c: float,
                              slip: float) -> float | np.ndarray:
    _validate_probability("vrf", vrf)
    _validate_probability("c", c, allow_array=False)
    _validate_probability("slip", slip, allow_array=False)

    prob = (slip * c) + (1 - slip) * vrf
    return prob


def bernoulli_likelihood(q: float | list | tuple | np.ndarray,
                         k: float | list | tuple | np.ndarray) -> float | np.ndarray:
    _validate_probability("q", q)
    _validate_binary("k", k)

    return np.asarray(q) ** np.asarray(k) * (1 - np.asarray(q)) ** (1 - np.asarray(k))

    