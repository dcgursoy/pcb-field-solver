# Sourced by the other scripts; not meant to be run.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# The installers of uv and of the CUDA toolkit do not put these on the PATH of every shell.
export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"

# In WSL, a virtual environment on the Windows drive is slow, and OneDrive would upload it.
if [[ "$PWD" == /mnt/* ]]; then
    export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/.venvs/pcb-field-solver}"
    export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
fi
