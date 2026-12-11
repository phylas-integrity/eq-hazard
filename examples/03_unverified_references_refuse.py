"""Every reference that is not yet VERIFIED is refused by reference(key).

Iterates over every key in the shipped registry (read through ``eqhazard.testing.provenance.REGISTRY``),
calls ``reference(key)`` and shows that it raises ``UnverifiedReference`` for every entry that is not yet VERIFIED,
printing the primary source each entry is waiting for; verified entries are shown as ACCEPTED. This is deliberate:
no reference value is entered from memory, so a test that needs a
reference fails loudly instead of passing on an unchecked number.

Run with ``uv run python examples/03_unverified_references_refuse.py``.
"""

import tomllib

from eqhazard.testing.provenance import REGISTRY, UnverifiedReference, reference


def main() -> None:
    """Print one refusal per registry key and a summary."""
    keys = list(tomllib.loads(REGISTRY.read_text(encoding="utf-8")))
    refused = 0
    print(f"Registry keys found: {len(keys)}")
    print()
    for key in keys:
        try:
            reference(key)
        except UnverifiedReference as exc:
            refused += 1
            print(f"REFUSED {key}")
            print(f"  {exc}")
        else:
            print(f"ACCEPTED {key}")
    print()
    print(f"Refused {refused} of {len(keys)} references.")
    print()
    print("This is deliberate. A reference becomes usable only after someone reads the value, a verbatim quote")
    print("and its locator from the primary source and sets status = VERIFIED. Until then every test that")
    print("needs it fails by design, and no number recalled from memory ever stands in for a checked one.")


if __name__ == "__main__":
    main()
