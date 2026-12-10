# pcb-field-solver

An electromagnetic field solver for PCB transmission lines, written from scratch: a simple NumPy
implementation that serves as the reference, and a CUDA C++ implementation of the same equations.
The goal is to compute characteristic impedance, S-parameters, crosstalk and via behavior from a real
PCB stackup, and to validate the results against analytical solutions and an independent solver.

**Status: Phase 1 in progress.** There is no solver yet. The build system works, and the CUDA smoke test
passes on a Tesla T4.

| Phase | Content | State |
|---|---|---|
| 0 | Repository, build system, CUDA smoke test | done |
| 1 | 2D quasi-static impedance solver | in progress |
| 2 | 3D FDTD core in NumPy and CUDA | not started |
| 3 | Ports, S-parameters, comparison with openEMS | not started |
| 4 | Crosstalk and vias | not started |
| 5 | Performance | not started |
| 6 | Results and figures | not started |

## Motivation

To be written in Phase 6.

## Method

To be written as each solver is added.

## Validation

No results yet. Every number in this section will name the script that produces it.

## Performance

No results yet.

## Building and testing

Linux x86-64, or WSL on Windows. You need [uv](https://docs.astral.sh/uv/); it installs Python 3.13
and everything else in Python.

Without a CUDA compiler, only the Python part:

```
uv sync
uv run pytest
```

With the CUDA compiler, which needs no GPU. The second command lints, compiles the CUDA module and
runs every test that does not need a GPU:

```
scripts/install_cuda_compiler.sh    # Ubuntu 24.04, uses sudo
scripts/check.sh
```

On a machine with an NVIDIA GPU (Turing or newer), all tests including the kernels:

```
scripts/gpu_check.sh
```

Without such a machine, open
[`notebooks/colab_gpu_check.ipynb`](https://colab.research.google.com/github/dcgursoy/pcb-field-solver/blob/main/notebooks/colab_gpu_check.ipynb)
in Google Colab, select a T4 GPU and run all cells. It runs the same script.

## Layout

| Directory | Content |
|---|---|
| `src/pcbfield/` | the Python package, including the NumPy reference |
| `cuda/` | CUDA kernels and their Python bindings |
| `tests/` | pytest suite |
| `examples/` | runnable examples |
| `analysis/` | scripts that produce the published numbers and figures |
| `figures/` | output of those scripts |
| `results/` | recorded output of runs that the documentation quotes |
| `scripts/` | build and check scripts |
| `docs/design_log.md` | decisions, validation results, and bugs with their causes |
