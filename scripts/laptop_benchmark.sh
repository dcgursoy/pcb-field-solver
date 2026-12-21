#!/usr/bin/env bash
# The CPU benchmark on the idle laptop (D-041): the trial of the compiler flags, then the curves of
# the C++ solver and of NumPy. Start it in a WSL terminal, on AC power, with all other programs closed.
# With the argument "sync" it only brings both builds up to date.
# It was never run for the published results (D-051). It stays for anyone who wants the comparison.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
export PCBFIELD_CUDA=ON
normal="${UV_PROJECT_ENVIRONMENT:-$PWD/.venv}"
v3="$normal-v3"
output=results/phase5/laptop

# Every row holds the commit, so the code has to be the code of that commit.
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "There are changes that are not committed. Nothing was started."
    exit 1
fi

# Both builds, or the trial could compare an old C++ solver with a new one.
uv sync --locked
PCBFIELD_X86_64_V3=ON UV_PROJECT_ENVIRONMENT="$v3" uv sync --locked
if [[ "${1:-}" == sync ]]; then exit; fi

# bench ENVIRONMENT ARGUMENTS...: a step that fails is reported, and the next one still runs.
failed=""
bench() {
    local environment="$1"
    shift
    UV_PROJECT_ENVIRONMENT="$environment" uv run --no-sync python scripts/bench_fdtd.py "$@" \
        --session laptop --output "$output" || failed+=" [$*]"
}

log="$(mktemp)"
bench "$normal" flags --device cpu --flags-python "$v3/bin/python" > >(tee "$log") 2>&1
bench "$normal" curves --device cpu
bench "$normal" curves --device numpy

# D-036: a gain of at least 20 % in every case, and the C++ curves are run again with the flags.
gain="$(sed -n 's/^Smallest gain \([0-9]*\.[0-9]*\)\..*/\1/p' "$log" | tail -n 1)"
if [[ -n "$gain" ]] && awk "BEGIN { exit !($gain >= 1.2) }"; then
    bench "$v3" curves --device cpu
fi

echo
if [[ -n "$failed" ]]; then
    echo "DONE, but these steps failed or were refused:$failed"
    exit 1
fi
echo "DONE. Everything ran."
