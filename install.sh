#!/usr/bin/env bash
# Install Durian on Linux, macOS or WSL: Python, the locked packages and the pretrained models.
set -euo pipefail
cd "$(dirname "$0")"

export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --locked --all-extras
uv run --locked python -m durian.weights

echo "Installed. If your shell does not find uv, open a new terminal."
