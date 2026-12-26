import numpy as np
import pytest

from src.likelihood import bernoulli_likelihood, slip_adjusted_probability


def test_slip_adjusted_probability():
    assert slip_adjusted_probability(0.8, 0.25, 0.1) == pytest.approx(0.745)


def test_slip_adjusted_probability_numpy_array():
    result = slip_adjusted_probability(
        np.array([0.2, 0.8]),
        c=0.25,
        slip=0.1,
    )
    np.testing.assert_allclose(result, np.array([0.205, 0.745]))


@pytest.mark.parametrize(
    "q, k, expected",
    [
        (0.8, 1, 0.8),
        (0.8, 0, 0.2),
        (np.array([0.2, 0.8]), np.array([0, 1]), np.array([0.8, 0.8])),
    ],
)
def test_bernoulli_likelihood(q, k, expected):
    np.testing.assert_allclose(bernoulli_likelihood(q, k), expected)


@pytest.mark.parametrize("name, value", [
    ("vrf", -0.1),
    ("vrf", 1.1),
    ("c", "0.2"),
    ("slip", np.nan),
])
def test_slip_adjusted_probability_rejects_invalid_values(name, value):
    args = {"vrf": 0.8, "c": 0.25, "slip": 0.1}
    args[name] = value
    with pytest.raises((TypeError, ValueError)):
        slip_adjusted_probability(**args)


@pytest.mark.parametrize("k", [2, -1, 0.5, np.array([0, 2])])
def test_bernoulli_likelihood_rejects_invalid_k(k):
    with pytest.raises(ValueError):
        bernoulli_likelihood(0.8, k)


@pytest.mark.parametrize("q", [-0.1, 1.1, "0.8", np.array([])])
def test_bernoulli_likelihood_rejects_invalid_q(q):
    with pytest.raises((TypeError, ValueError)):
        bernoulli_likelihood(q, 1)
