#!/usr/bin/env bash
set -euo pipefail
uv sync --frozen
uv run python -c "import jax; jax.config.update('jax_enable_x64', True); print('jax', jax.__version__, jax.default_backend())"
uv run python scripts/license_gate.py
uv run python scripts/protect_manifest.py --check
uv run pytest -m "not slow and not gpu and not network and not oracle and not licensed_data" -x -q
uv run python scripts/gate.py --status
