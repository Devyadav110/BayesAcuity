"""Psychometric response probability models."""

import numpy as np

def floored_exponential_vrf(x, k0, k1, tau:float, c:float) :
    """Calculate a response probability using a floored exponential curve.

    ``k0`` is the lower threshold, ``k1`` is the upper threshold, ``tau`` is
    the target probability at ``k1``, and ``c`` is the lower guessing floor.
    """
    
    if np.any(k1 <= k0):
        raise ValueError("K1 must be greater than K0.")

    if (c < 1 and c >= 0) or (tau < 1 and tau >= 0) :
        if c > tau :
            raise ValueError("Cannot have the target probability less than the random guessing probability")
    else :
        raise ValueError("Probabilities cannot be greater than 1 or less than 0")

    exponent = (x - k0) / (k1 - k0)

    response = 1 - (1 - c) * (
        (1 - tau) / (1 - c)
    ) ** exponent

    return np.maximum(c, response)