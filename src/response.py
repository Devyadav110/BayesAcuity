"""Psychometric response probability models."""

import numpy as np
from numbers import Real

def floored_exponential_vrf(x, k0, k1, tau:float, c:float) :
    """Calculate a response probability using a floored exponential curve.

    ``k0`` is the lower threshold, ``k1`` is the upper threshold, ``tau`` is
    the target probability at ``k1``, and ``c`` is the lower guessing floor.
    """
    
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (Real, np.generic, list, tuple, np.ndarray)):
        raise TypeError("x must contain real numeric values")
    x = np.asarray(x)
    if not np.issubdtype(x.dtype, np.number) or np.iscomplexobj(x):
        raise TypeError("x must contain only real numeric values")
    if not np.all(np.isfinite(x)):
        raise ValueError("x must contain only finite values")

    k0 = np.asarray(k0)
    k1 = np.asarray(k1)
    if k0.ndim not in (0, 1, 2) or k1.ndim not in (0, 1, 2):
        raise ValueError("k0 and k1 must be scalar or one-/two-dimensional")
    if not np.issubdtype(k0.dtype, np.number) or not np.issubdtype(k1.dtype, np.number):
        raise TypeError("k0 and k1 must contain only numeric values")
    if np.iscomplexobj(k0) or np.iscomplexobj(k1):
        raise TypeError("k0 and k1 must contain only real numeric values")
    if not np.all(np.isfinite(k0)) or not np.all(np.isfinite(k1)):
        raise ValueError("k0 and k1 must contain only finite values")
    if np.any(k1 <= k0):
        raise ValueError("K1 must be greater than K0.")

    if isinstance(tau, (bool, np.bool_)) or isinstance(c, (bool, np.bool_)):
        raise TypeError("tau and c must be numeric probabilities")
    if not isinstance(tau, (Real, np.generic)) or not isinstance(c, (Real, np.generic)):
        raise TypeError("tau and c must be numeric probabilities")
    if np.iscomplexobj(tau) or np.iscomplexobj(c):
        raise TypeError("tau and c must be real probabilities")
    if not np.isfinite(tau) or not np.isfinite(c):
        raise ValueError("tau and c must be finite")
    if tau < 0 or tau > 1 or c < 0 or c > 1:
        raise ValueError("Probabilities cannot be greater than 1 or less than 0")
    if c > tau:
        raise ValueError("Cannot have the target probability less than the random guessing probability")
    if c == 1:
        return np.ones_like(np.asarray(x, dtype=float) * np.ones_like(k0, dtype=float))

    exponent = (x - k0) / (k1 - k0)

    response = 1 - (1 - c) * (
        (1 - tau) / (1 - c)
    ) ** exponent

    return np.maximum(c, response)