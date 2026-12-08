"""Provenance rules: the combine() table, after_scaling and a mixed suite.

Prints ``combine`` over every ordered pair of provenance tags (the result is the most synthetic of the two),
the ``after_scaling`` map, and ``MotionSuite.provenance_mix()`` on a suite of analytic fixtures. The suite
holds only synthetic fixtures with their true tag; this repository never builds a motion that carries a MEASURED
tag without being a measured record, even as a demonstration. The table shows what mixing would do.

Run with ``uv run python examples/02_provenance_rules.py``.
"""

from eqhazard.config import enable_x64
from eqhazard.core.interfaces import MotionSuite
from eqhazard.motion.provenance import Provenance, after_scaling, combine, rank
from eqhazard.testing.motions import harmonic, impulse, linear_chirp


def main() -> None:
    """Print the provenance tables."""
    enable_x64()
    tags = sorted(Provenance, key=rank)
    print("Scale, least to most synthetic: " + " < ".join(t.name for t in tags))
    print()
    print("combine(a, b) over all ordered pairs (the most synthetic wins):")
    for a in tags:
        for b in tags:
            print(f"  combine({a.name}, {b.name}) = {combine(a, b).name}")
    print()
    print("after_scaling(tag):")
    for t in tags:
        print(f"  after_scaling({t.name}) = {after_scaling(t).name}")
    print()
    suite = MotionSuite(
        motions=(
            harmonic(amplitude=1.0, frequency=2.0, dt=0.01, n=50),
            linear_chirp(amplitude=1.0, f0=1.0, f1=5.0, dt=0.01, n=200),
            impulse(amplitude=1.0, dt=0.01, n=50, index=10),
        )
    )
    print("MotionSuite.provenance_mix() on a suite of three analytic fixtures:")
    print(f"  {suite.provenance_mix()}")
    print("Every analytic fixture is SYNTHETIC_STOCHASTIC. A suite that held several tags would be reported")
    print("tag by tag, never collapsed to one label; per the table above, combining MEASURED with a synthetic")
    print("tag yields the synthetic tag.")


if __name__ == "__main__":
    main()
