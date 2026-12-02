"""Runtime configuration: the only place besides tests/conftest.py that enables x64."""

import jax


def enable_x64() -> None:
    """Enable 64-bit floats in JAX (verification runs in float64)."""
    jax.config.update("jax_enable_x64", True)
