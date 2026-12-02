"""The pytest jaxtyping hook type-checks every call into eqhazard (criterion P00-C03).

pyproject.toml passes --jaxtyping-packages=eqhazard,beartype.beartype, so shape and dtype
annotations are enforced at runtime in the test session only.
"""

import subprocess
import sys

import jax.numpy as jnp
import jaxtyping
import pytest

from eqhazard.core.interfaces import IMVector
from eqhazard.testing.fixtures import ToyIM
from eqhazard.testing.motions import harmonic

pytestmark = pytest.mark.unit


def _motion():
    return harmonic(amplitude=1.0, frequency=2.0, dt=0.01, n=50)


def test_wrong_rank_function_call_raises():
    """ToyIM.__call__ takes periods as Float[Array, " period"]; a rank-2 array is rejected."""
    with pytest.raises(jaxtyping.TypeCheckError, match="periods"):
        ToyIM()(_motion(), periods=jnp.ones((2, 2)), damping=0.05)


def test_wrong_shape_module_field_raises():
    """IMVector.values is Float[Array, "*batch period"]; a scalar is rejected at construction."""
    with pytest.raises(jaxtyping.TypeCheckError):
        IMVector(
            values=jnp.asarray(1.0),
            periods=jnp.ones(1),
            names=("a",),
            units=("m/s^2",),
            degrees=(1,),
        )


def test_wrong_dtype_raises():
    """Float annotations reject integer arrays."""
    with pytest.raises(jaxtyping.TypeCheckError):
        ToyIM()(_motion(), periods=jnp.ones(3, int), damping=0.05)


def test_correct_call_passes():
    """A conforming call is unaffected by the hook."""
    out = ToyIM()(_motion(), periods=jnp.ones(3), damping=0.05)
    assert out.values.shape == (3,)


def test_hook_is_what_raises():
    """Outside pytest (no import hook) the same wrong-rank call does not raise: the check comes from the hook."""
    code = (
        "import jax.numpy as jnp\n"
        "from eqhazard.testing.fixtures import ToyIM\n"
        "from eqhazard.testing.motions import harmonic\n"
        "m = harmonic(amplitude=1.0, frequency=2.0, dt=0.01, n=50)\n"
        "print(ToyIM()(m, periods=jnp.ones((2, 2)), damping=0.05).values.shape)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "(3,)"
