#!/usr/bin/env bash
# One session of Phase 5: builds, tests, speeds and profiles on a machine with an NVIDIA GPU.
# notebooks/colab_benchmark.ipynb runs this. scripts/phase5_session.py says what it does.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

# Not the Python of the project, because building the project is one of the stages.
python3 scripts/phase5_session.py "$@"
