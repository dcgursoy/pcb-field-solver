#!/usr/bin/env bash
# The full check for a machine without a GPU (the laptop and CI): lint, compile the CUDA module,
# run every test that does not need a GPU. The others are run by scripts/gpu_check.sh.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

export PCBFIELD_CUDA=ON # a missing compiler or module is an error here, not a skip

uv sync --locked
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest "$@"
