#!/usr/bin/env bash
# Fetch the model weights (about 2.2 GB) into models/. They are kept on Hugging Face, not in the git repository.
#   bash pull_models.sh                     everything run.sh needs
#   bash pull_models.sh --revision <sha>    a specific revision; other `hf download` options pass through too
# Needs uv. If the Hugging Face repo is private for you, log in first: uvx --from huggingface_hub hf auth login
set -euo pipefail
cd "$(dirname "$0")"
uvx --from huggingface_hub hf download RaccedAI/kitten-qwen3.5-0.8b-s2s --include "models/*" --local-dir . "$@"
