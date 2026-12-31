# BayesAcuity

BayesAcuity is a NumPy-based library for Bayesian psychometric parameter
inference and adaptive acuity testing.

## Installation

Install the package and its runtime dependency from the project root:

```bash
python -m pip install .
```

For development, including the test dependencies:

```bash
python -m pip install -e ".[dev]"
```

## Running tests

```bash
python -m pytest
```

## Package layout

- `src/`: Bayesian grid, likelihood, inference, response, selection, simulation,
  and adaptive experiment utilities.
- `tests/`: pytest unit and integration tests.
