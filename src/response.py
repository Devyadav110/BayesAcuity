import numpy as np

def floored_exponential_vrf(x, k0, k1, tau) :
    
    if np.any(K1 <= K0):
        raise ValueError("K1 must be greater than K0.")

    exponent = (x - K0) / (K1 - K0)

    response = 1 - (1 - c) * (
        (1 - tau) / (1 - c)
    ) ** exponent

    return np.maximum(c, response)