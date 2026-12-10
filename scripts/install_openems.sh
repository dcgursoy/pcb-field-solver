#!/usr/bin/env bash
# Builds openEMS, the independent solver that Phase 3 compares with, on Ubuntu 24.04 (WSL).
# The project itself does not need it: only the scripts in crosscheck/ do.
#
# Ubuntu has no package for it, so it is compiled from a fixed release. Without the GUI, which the
# comparison does not need. The Python bindings go into their own environment, $prefix/venv.
# On the 8 cores of the WSL machine in docs/design_log.md (D-012) it took 4 minutes, packages included.
#
# Usage: scripts/install_openems.sh [install directory, default ~/opt/openEMS]
set -euo pipefail

version=v0.37.0  # 2026-10-09
prefix="${1:-$HOME/opt/openEMS}"
source_dir="$HOME/src/openEMS-Project-$version"

# https://docs.openems.de/en/latest/install/requirements.html, Debian/Ubuntu
sudo apt-get update -qq
sudo apt-get install -y build-essential cmake git libhdf5-dev libvtk9-dev libboost-all-dev \
    libcgal-dev libtinyxml-dev python3-pip python3-venv

if [ ! -d "$source_dir" ]; then
    git clone --depth 1 --branch "$version" --recurse-submodules --shallow-submodules \
        https://github.com/thliebig/openEMS-Project.git "$source_dir"
fi
cd "$source_dir"
./update_openEMS.sh "$prefix" --disable-GUI --python --njobs="$(nproc)"

"$prefix/venv/bin/python" -c "import CSXCAD, openEMS; print('openEMS Python bindings work')"
