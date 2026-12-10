#!/usr/bin/env bash
# Installs NVIDIA's CUDA compiler on Ubuntu 24.04 x86-64 (WSL or a CI runner) so that the CUDA
# code can be compiled. It installs no driver and needs no GPU.
#
# The version is the one Google Colab has, because Colab is where the code runs:
# https://github.com/googlecolab/backend-info/blob/main/apt-list-gpu.txt
set -euo pipefail

version=13-0
# NVIDIA's WSL repository holds the same toolkit packages as its Ubuntu one, but no drivers.
repo=https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64

if ! dpkg -s cuda-keyring >/dev/null 2>&1; then
    tmp="$(mktemp -d)"
    trap 'rm -rf "$tmp"' EXIT
    curl -fsSL -o "$tmp/cuda-keyring.deb" "$repo/cuda-keyring_1.1-1_all.deb"
    sudo dpkg -i "$tmp/cuda-keyring.deb"
fi
sudo apt-get update -qq
sudo apt-get install -y --no-install-recommends "cuda-nvcc-$version" "cuda-cudart-dev-$version"
/usr/local/cuda/bin/nvcc --version
