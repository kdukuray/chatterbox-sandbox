#!/usr/bin/env bash
# Launch the Chatterbox Gradio web UI (opens on http://127.0.0.1:7861).
# The model loads on the first Generate click; the first ever run downloads
# ~2 GB of weights to ~/.cache/huggingface.
set -euo pipefail
cd "$(dirname "$0")"
exec uv run python app.py "$@"
