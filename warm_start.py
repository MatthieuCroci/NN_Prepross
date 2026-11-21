"""Compatibility imports for the original benchmark scripts.

The maintained reference implementation now lives in warmstart.physics.
"""

from warmstart.physics import (
    PAULI,
    SpectralProblem,
    build_problem,
    horizon_weights,
    product_density,
    site_operator,
    trace_distance,
)

__all__ = ["PAULI", "SpectralProblem", "build_problem", "horizon_weights",
           "product_density", "site_operator", "trace_distance"]
