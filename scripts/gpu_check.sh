#!/usr/bin/env bash
# The check for a machine with an NVIDIA GPU: builds the CUDA module, runs every test with skipping
# of the GPU tests forbidden, and finds out whether the profiler can read the GPU's counters.
# Writes logs and summary.json to gpu_check_output/. notebooks/colab_gpu_check.ipynb runs this.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

export PCBFIELD_CUDA=ON
export PCBFIELD_REQUIRE_GPU=1

uv sync --locked
uv run --no-sync python scripts/gpu_check.py
