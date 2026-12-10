# pcb-field-solver

An electromagnetic field solver for PCB transmission lines, written from scratch: a simple NumPy
implementation that serves as the reference, and a CUDA C++ implementation of the same equations.
The goal is to compute characteristic impedance, S-parameters, crosstalk and via behavior from a real
PCB stackup, and to validate the results against analytical solutions and an independent solver.

**Status: Phase 2 done.** The 2D solver computes the impedance of microstrips, striplines and
edge-coupled pairs. The 3D solver is validated in NumPy, and its CUDA version
agrees with NumPy on a Tesla T4. Ports and S-parameters are next.

| Phase | Content | State |
|---|---|---|
| 0 | Repository, build system, CUDA smoke test | done |
| 1 | 2D quasi-static impedance solver | done |
| 2 | 3D FDTD core in NumPy and CUDA | done |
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

### 3D solver

The solver steps Maxwell's equations forward in time on a grid (finite-difference time-domain method, FDTD):
E and H sit at different points of each cell and are updated in turns, each from the differences of the
other.

- **Grid:** Yee cells, unevenly spaced if needed, with a time step just below the stability limit.
- **Materials:** dielectrics with losses, averaged around each edge of the grid, and perfect conductors.
- **Boundaries:** absorbing (convolutional PML, made of equally wide cells), electric walls, and magnetic
  walls, which also serve as symmetry planes.
- **Three implementations:** NumPy as the reference, C++ for the CPU, and CUDA. They get the same
  coefficients from one description of the problem. The C++ and CUDA versions compile the same update
  functions ([cuda/fdtd_update.h](cuda/fdtd_update.h)), so the arithmetic of the GPU kernels is tested even on
  a machine without a GPU.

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

### 3D solver

From `analysis/phase2_validation.py`, with the NumPy solver. The pulses into absorbing layers use the C++
solver, which gives identical numbers.

| Test | Reference | Limit | Largest error |
|---|---|---|---|
| Plane wave, speed, 40 to 100 cells per wavelength | speed of light | 0.1 % | 0.069 % |
| Plane wave, speed, 10 to 100 cells per wavelength | Yee dispersion relation | 0.1 % | 0.0006 % |
| Standing waves of 7 modes, 4 to 17 cells per wavelength | Yee dispersion relation | 1e-9 % | 2.2e-13 % |
| Cavity 30 x 24 x 18 mm, 8 lowest modes, 3 mm cells | analytical frequencies | 2 % | 1.3 % |
| Cavity 30 x 24 x 18 mm, 8 lowest modes, 1.5 mm cells | analytical frequencies | 0.5 % | 0.33 % |
| Cavity 30 x 24 x 18 mm, 8 lowest modes, 0.75 mm cells | analytical frequencies | 0.2 % | 0.081 % |
| The same on all three grids | Yee dispersion relation | 0.001 % | 0.00014 % |
| Cavity with a dielectric, E parallel to its surface, 0.25 mm cells | analytical (transcendental equation) | 0.1 % | 0.021 % |
| Cavity with a dielectric, E crossing its surface, 0.25 mm cells | analytical (transcendental equation) | 0.1 % | 0.012 % |
| CPML of 10 cells of 1 mm, 35 GHz pulse from a point source 10 mm away | grid without reflections | -40 dB | -78 dB |
| CPML of 10 cells of 1 mm, 8.75 GHz pulse from a point source 10 mm away | grid without reflections | -40 dB | -41 dB |
| CPML of 10 cells of 1 mm, plane wave, 50 MHz to 30 GHz | computed from the update equations | -40 dB | -53 dB |

![Dispersion, cavity resonances and absorbing layer](figures/phase2_validation.png)

Left: on a grid, waves are slower than light by an amount that depends on their length and direction. The
solver reproduces the theory for this. Center: the error of the resonances shrinks with the square of the cell
size, also with a dielectric. Right: for plane waves, the absorbing layer works down to a lowest frequency that
depends on its strength α and its thickness.

The absorbing layer has a known limitation: it needs distance from the near field of a source. The 8.75 GHz
pulse in the table passes by only 1 dB, and slower pulses from a source that close miss the limit
([design log](docs/design_log.md), D-011).

The CUDA solver is compared with NumPy on a problem that uses every feature of the solver, started from random
fields. Largest difference of any field value after 1000 steps, relative to the largest field value, on a Tesla
T4 (`analysis/phase2_cuda_vs_numpy.py`, [all cases](results/phase2/colab_t4/cuda_vs_numpy.csv)):

| Precision | Limit | Largest difference |
|---|---|---|
| Single | 1e-4 | 2.2e-5 |
| Double | 1e-12 | 3.6e-14 |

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
| `scripts/` | build, check and benchmark scripts |
| `docs/design_log.md` | decisions, validation results, and bugs with their causes |
