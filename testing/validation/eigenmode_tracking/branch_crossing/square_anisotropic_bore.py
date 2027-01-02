"""Validate the persistent doublet crossing using the distributed example."""

from examples.features.eigenmode_tracking.example_11_C4v_square_persistent_pair_crossing.parameter_sweep import (
    EPSILON_T,
    FREQUENCY,
    WIDTH,
    analytical_fields,
    beta,
    main,
    run,
)

__all__ = ["EPSILON_T", "FREQUENCY", "WIDTH", "analytical_fields", "beta", "run"]


if __name__ == "__main__":
    main()
