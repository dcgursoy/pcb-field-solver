# pcb-field-solver

An electromagnetic field solver for PCB transmission lines, written from scratch: a simple NumPy
implementation that serves as the reference, and a CUDA C++ implementation of the same equations.
The goal is to compute characteristic impedance, S-parameters, crosstalk and via behavior from a real
PCB stackup, and to validate the results against analytical solutions and an independent solver.

**Status: Phase 1 done.** The 2D solver computes the impedance of microstrips, striplines and
edge-coupled pairs. The 3D solver and its CUDA version come next; so far only a smoke test runs on a GPU.

| Phase | Content | State |
|---|---|---|
| 0 | Repository, build system, CUDA smoke test | done |
| 1 | 2D quasi-static impedance solver | done |
| 2 | 3D FDTD core in NumPy and CUDA | not started |
| 3 | Ports, S-parameters, comparison with openEMS | not started |
| 4 | Crosstalk and vias | not started |
| 5 | Performance | not started |
| 6 | Results and figures | not started |

## Motivation

To be written in Phase 6.

## Method

### 2D impedance solver

The solver computes the electric field in the cross-section of a line and from it the capacitance per
length, once with the dielectrics (C) and once with air in their place (C_air). At low frequency these two
numbers give the impedance and the effective permittivity:

Z0 = 1 / (c sqrt(C C_air)), eps_eff = C / C_air

- **Equation:** div(eps grad phi) = 0, with finite differences derived from Gauss's law, so that
  boundaries between dielectrics need no special treatment.
- **Grid:** non-uniform, with a line on every edge of the geometry and the smallest cells at the edges of
  the conductors.
- **Solution:** sparse LU factorization, reused for each conductor of a coupled pair.
- **Extrapolation:** the field is infinite at a sharp conductor edge, which limits the accuracy of any
  single grid. Theory gives the rate at which this error shrinks, so three grids are enough to remove it.

Conductors are perfect and dielectrics lossless, and the result is the low-frequency limit.

```python
from pcbfield.cross_section import microstrip
from pcbfield.impedance import solve_line

line = solve_line(microstrip(width=0.15, height=0.092, thickness=0.070, eps_r=4.2))  # mm
print(line.z0, line.eps_eff)
```

## Validation

### 2D impedance solver

Largest difference between the solver and each reference, from `analysis/phase1_validation.py`. All
single cases are in [results/phase1/validation.md](results/phase1/validation.md).

| Line | Quantity | Reference | Quoted error | Comparisons | Largest difference |
|---|---|---|---|---|---|
| Square coax | C/eps | conformal mapping | exact | 1 | < 0.0001 % |
| Stripline | Z | Cohn 1954 | exact | 4 | 0.0012 % |
| Stripline pair | Z | Cohn 1955 | exact | 6 | 0.0028 % |
| Thick stripline | Z | Wheeler 1978 | 0.5 % | 5 | 0.5840 % |
| Thick stripline | Z | Cohn 1955, wide strip | exact | 2 | 0.0001 % |
| Microstrip | Z | Hammerstad-Jensen 1980 | 0.03 % / 0.13 % | 7 | 0.0940 % |
| Microstrip | eps | Hammerstad-Jensen 1980 | 0.2 % | 4 | 0.1773 % |
| Thick microstrip | Z | Hammerstad-Jensen 1980 | not known | 3 | 0.4889 % |
| Thick microstrip | eps | Hammerstad-Jensen 1980 | not known | 3 | 0.2590 % |
| Microstrip pair | Z | Kirschning-Jansen 1984 | 0.6 % | 8 | 0.2663 % |
| Microstrip pair | eps | Kirschning-Jansen 1984 | 0.7 % / 0.5 % | 8 | 0.3054 % |

"Quoted error" is the accuracy that the literature gives for the reference itself. The 0.13 % for a
microstrip with a dielectric is derived from two quoted errors: 0.03 % for Z0 in air plus half of the 0.2 %
for eps_eff. All pairs in the table have infinitely thin traces. Closely coupled pairs with real copper
thickness use the same code but have not been compared with a published result.

Two of the five
comparisons with Wheeler's formula exceed it. For one of the two there is also an exact result, which
agrees with the solver and not with the formula ([design log](docs/design_log.md), V-003).

![Error against cell size and box size](figures/phase1_convergence.png)

Left: the error shrinks at the rate expected from theory, and extrapolation removes most of it. Right: the
walls that close the simulated box stop mattering once they are far away
(`analysis/phase1_convergence.py`).

![Impedance against trace width](figures/phase1_impedance_vs_width.png)

Copper thickness cannot be neglected on a thin prepreg (`analysis/phase1_impedance_vs_width.py`).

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
