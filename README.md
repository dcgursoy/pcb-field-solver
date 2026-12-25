# pcb-field-solver

An electromagnetic field solver for the traces and vias of printed circuit boards, written from scratch. From the
layers of a board and the sizes of its copper it computes impedance, S-parameters, crosstalk and the behavior of a via.
A 2D solver handles the cross-section of a line, and a 3D solver steps Maxwell's equations in time (FDTD). The 3D solver
exists in NumPy as the simple reference, in C++ and in CUDA for the GPU.

The 2D solver is within 0.0028 % of exact formulas. The S-parameters of a via with return vias agree with openEMS, an
independent open-source solver, within 3.23e-5 on the same mesh (1 to 20 GHz). On a Tesla T4 the CUDA solver updates
1935 million grid points per second on the finest grid of that via and 2363 million on a box of 256³ points, in single
precision. One test fails and is documented: the via's S-parameters still change too much when its grid is refined.

![A pulse goes down a via, without and with return vias](figures/phase6_via_field.gif)

A pulse goes through a via from the top trace to the bottom one. Without return vias (left) it launches a wave between
the planes. With two return vias (right) that wave is about half as strong, more or less depending on the direction. The
color is the vertical electric field; values beyond ±0.3 V/mm are clipped. The
[full caption](#results-a-via-with-and-without-return-vias) has the details.

## Results at a glance

| What | Result |
|---|---|
| [2D solver](#2d-impedance-solver-1) against exact formulas, 14 comparisons | largest difference 0.0028 % |
| [3D solver](#crosstalk-and-vias-1) against openEMS on the same mesh, via with return vias, 1 to 20 GHz | S differs by at most 3.23e-5 |
| [Impedance](#results-the-example-board) of the board's microstrip, 0.144 mm wide, at 1 GHz | 49.94 ohm |
| [Crosstalk](#results-crosstalk) between two of them, one trace width apart, over 100 mm, step with an 80 ps edge | 7.28 % at the near end, -36.1 % at the far end |
| [Via](#results-a-via-with-and-without-return-vias) at 10 GHz, power lost between the planes | 29.0 ± 2.8 % without return vias, 4.2 ± 2.7 % with (± is an estimate of the grid error) |
| [Speed](#performance) on a Tesla T4, the via with return vias on its finest grid, 3.03 million points | 1935 million points per second in single precision, 1036 in double |
| The same, a box of 256³ points with absorbing layers | 2363 in single, 1102 in double |
| [What fails](#crosstalk-and-vias-1): test T28, the via on finer grids | S still changes by up to 1.38e-2 between the two finest grids; the limit is 1e-2 |

**Status:** all [phases](#phases) are done. T28 is accepted as a documented failure, which is why the via's results
carry an uncertainty. All other numbered tests of the 3D solvers (T1 to T35) pass. Two comparisons of the 2D solver with
an approximate formula miss that formula's quoted accuracy. Cohn's formula for wide strips supports the solver in both
([overview of all tests](#overview-of-all-tests)).

## Contents

- [Motivation](#motivation)
- [Method](#method)
- [Validation](#validation): [overview of all tests](#overview-of-all-tests), [2D solver](#2d-impedance-solver-1),
  [3D solver](#3d-solver-1), [lines and ports](#lines-ports-and-s-parameters-1),
  [crosstalk and vias](#crosstalk-and-vias-1), [CUDA solver](#cuda-solver)
- Results: [the example board](#results-the-example-board), [crosstalk](#results-crosstalk),
  [a via with and without return vias](#results-a-via-with-and-without-return-vias)
- [Performance](#performance)
- [Building and testing](#building-and-testing)
- [Phases](#phases) and [layout of the repository](#layout)

## Motivation

At high speed a trace on a board is no longer a plain wire. Three effects then decide whether a signal arrives clean:

- **Impedance.** A trace over a plane is a transmission line. Where its impedance changes, part of the signal is
  reflected. The width that gives the wanted impedance depends on the layers of the board.
- **Crosstalk.** Two traces side by side share a part of their fields, so a signal on one appears on the other. This
  limits how close they can be, and over what length.
- **Vias.** A via takes the signal to another layer, and the return current in the planes has to follow. Without a path
  nearby it crosses between the planes as a wave, which takes power from the signal.

Good tools compute all of this, openEMS among them, and this project does not replace them. It is written from scratch
for two reasons. One is to understand such a solver down to the update of a single grid point. The other is to have full
control over the validation: the grid, the box, the absorbing layers and the ports can each be changed alone, and the
error of each can be measured.

Such a solver does a lot of simple work, which suits a GPU. The via with return vias has 3.03 million points on its
finest grid, and one run takes 32000 time steps. In each step every point is updated from its neighbors only, so many
points can be updated at once. The speed then depends mostly on how fast the memory is, and that is a strength of a GPU.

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

### Lines, ports and S-parameters

A line is its 2D cross-section extruded along z in the 3D solver, inside the same closed box as the 2D
solve, with absorbing layers only at the two ends. Symmetric lines use a half model with a magnetic or
electric wall in the middle.

- **Source:** the line's own mode, from the 2D field of the cross-section, added at one plane as a short
  pulse. On a line filled with one dielectric this is an exact mode of the grid.
- **Ports:** voltage and current are measured at five planes along a uniform piece of line. A least
  squares fit separates the wave toward the device from the wave coming back, and gives the propagation
  constant and the impedance at each frequency. The termination of the line does not enter the result.
- **S-parameters:** one run per port; S = B A^-1 from the waves of all runs, then converted to the
  reference impedance (50 ohm, or 100 ohm differential).
- **Stackup:** a YAML file of layers, materials and lines (`examples/stackups/six_layer.yaml`), read
  with PyYAML's safe loader and checked strictly. Copper is given in mm or as its weight in oz, and a material by its
  permittivity (Dk) and, if known, its loss tangent (Df). Df has one use so far: `stackup.dielectric_loss` gives the
  loss of a stripline in one dielectric by formula. Impedances, crosstalk and the 3D models of the board ignore it.
- **Published values:** the grid across the line gives the 3D solver the same error as the 2D solver on
  that grid. Published values are therefore the extrapolated 2D value times the 3D solver's change with
  frequency ([design log](docs/design_log.md), D-023).

[`examples/line_3d.py`](examples/line_3d.py) is a short start: it loads the board, solves its microstrip in 2D and runs
the same line in 3D.

### Crosstalk and vias

- **Crosstalk:** two equal traces carry an even and an odd mode, which do not mix. Each mode is measured
  in its own half model, and the S-parameters of the four ends follow from the two modes by formula, for any
  coupled length. A pair in one dielectric needs no 3D run: there the 3D solver gives the values of the 2D
  solver.
- **Terminations:** ideal 50 ohm resistors at the ends of the coupled section, put in by formula. There is
  no resistor body, pad or via to ground, and no fan-out of the traces.
- **Waveforms:** computed from the S-parameters, not simulated with a driver. The step has an erf edge of
  80 ps from 10 % to 90 %.
- **Via:** a 3D model of the board around a through via from L1 to L6, with the two microstrips attached.
  Absorbing layers end the planes, so they act as infinite. The ports of Phase 3 measure the waves
  on both lines, 0.25 to 20 GHz. S is not converted to 50 ohm here: it stays referred to the impedance of the
  model's own lines, with both reference planes at the axis of the via.
- **TDR:** the step response of S11, converted to an impedance over time.

The details are in the [design log](docs/design_log.md), D-029 to D-035.

## Validation

### Overview of all tests

One row per group of tests. "Worst result" is the one closest to its limit, with the limit in brackets. The area links to
the detailed table. From T1 on, the limits were fixed before the runs. A few tests missed them at first and passed after
a fix or with a larger model; the limits stayed, and the sections below say which tests these are. "Report" means that
there is no limit, so nothing to pass. The rows of the CUDA solver are from its last session on a GPU, except T30c, which
ran only in the two earlier ones. Every test that ran in the earlier sessions passed there too; T32b was new in the last.
After Phase 6, the whole test suite passed once more on a T4 ([output](results/phase6/colab_t4/), commit 54cd3fb).

| Area | Tests | What is tested | Reference | Worst result (limit) | Result |
|---|---|---|---|---|---|
| [2D solver](#2d-impedance-solver-1) | exact cases | impedance of striplines and pairs, capacitance of a square coax, 14 comparisons | conformal mapping, Cohn | 0.0028 % (0.01 %) | pass |
| | thin microstrips and pairs | impedance and eps_eff, 27 comparisons | Hammerstad-Jensen, Kirschning-Jansen | 0.1773 % (0.21 %) | pass |
| | thick striplines | impedance, 5 comparisons | Wheeler's approximate formula | 0.5840 % (0.51 %) | **2 of 5 fail** |
| | thick microstrips | impedance and eps_eff, 6 comparisons | Hammerstad-Jensen, error not known | 0.4889 % (none) | report |
| | grid | order at which the error shrinks | theory: 1 for thin, 1.333 for thick traces | 1.003; 1.346 (none) | report |
| [3D solver](#3d-solver-1) | waves | wave speed and dispersion | speed of light, theory of the Yee grid | 0.069 % (0.1 %) | pass |
| | cavities | resonances, empty and with a dielectric | analytical frequencies, theory of the Yee grid | 1.3 % (2 %) | pass |
| | absorbing layer | reflection | grid without reflections, update equations | -41 dB (-40 dB) | pass |
| | C++ solver | all fields after 1000 steps | NumPy | identical (identical) | pass |
| [Lines and ports](#lines-ports-and-s-parameters-1) | T1, T7, T12 | impedance and eps_eff of uniform lines and a pair | 2D solver on the same grid | 3.6e-6 (2e-4) | pass |
| | T2 | single precision | double precision | 9.4e-7 (3e-4) | pass |
| | T3 | four mistakes put into the measurement of S | known waves | each is found | pass |
| | T4, T5, T5b, T5c | S of a short and of a section of another dielectric; reciprocity | exact chain of the grid, ideal junctions | 2.53e-4 (2e-3) | pass |
| | T6 | a line with losses | exact lossy line of the grid | 5.41e-10 (1e-8) | pass |
| | T8, T9, T10 | distance of the source, size of the cells, size of the box | the same line with each of them changed | 1.35e-4 (3e-4) | pass |
| | T11 | rise of eps_eff with frequency | Kirschning-Jansen 1982 | 0.514 % (0.7 %) | pass |
| | T13 | impedance, eps_eff and S | openEMS, same mesh, our evaluation | 5.11e-6 (5e-4) | pass |
| | T14 | the same | openEMS, same mesh, its own evaluation | 5.33e-3 (0.02) | pass |
| [Crosstalk and vias](#crosstalk-and-vias-1) | T15, T16 | formulas for S of a pair, crosstalk in time, TDR | exact solutions | in the test suite | pass |
| | T17, T18 | modes of coupled pairs | 2D solver on the same grid | 1.48e-6 (2e-4) | pass |
| | T19, T20 | the same: distance of the source, size of the cells | the same pair with each of them changed | 2.01e-4 (5e-4) | pass |
| | T21 | plateau of NEXT; growth of FEXT with length | exact plateau; twice the length, twice the peak | 0.0103 (0.1) | pass |
| | T22 | geometry of the via model | the specified sizes | in the test suite | pass |
| | T23 | the lines of the via model | farther planes, mirror symmetry, higher frequencies | 5.73e-5 (2e-4) | pass |
| | T24, T25, T26 | S of the via: reciprocity, no gain, position of the ports | S12 = S21, no power gained; nearer planes | 1.43e-4 (1e-3) | pass |
| | T27 | S of the via with return vias towards f = 0 | a perfect wire | 1.75e-4 (5e-3) | pass |
| | T28 | S of the via on finer grids | the next coarser grid | 1.61e-2, on the finest grids 1.38e-2 (1e-2) | **fails** |
| | T29 | S of the via with return vias | openEMS, same mesh | 3.23e-5 (5e-3) | pass |
| [CUDA solver](#cuda-solver) | T30a, T30b, T30c | all fields after 1000 steps, also with other launches | NumPy; the plain kernels | 2.13e-5 (1e-4) | pass |
| | T31 | the same in a build without fused multiply-adds | NumPy | identical (identical) | pass |
| | T32, T32b | S of the via, from the model to S | the C++ solver in double | 1.457e-4 (3e-4) | pass |
| | T33 | all fields in every benchmark | the plain kernels | 5.56e-6 (2e-5) | pass |
| | T34 | the timing: twice the steps, and end against start of a session | twice the time; the same speed | 2.5 % (5 %) | pass |
| | T35 | GPU memory of the plain solver | bytes counted from its arrays | 1.69 % (2 %) | pass |

A reference on the same mesh checks the implementation, not whether the grid is fine enough. That is what T9, T20 and T28
are for. No result has been compared with a measured board.

### 2D impedance solver

Largest difference between the solver and each reference, from `analysis/phase1_validation.py`. All
single cases are in [results/phase1/validation.md](results/phase1/validation.md).

| Line | Quantity | Reference | Quoted error | Comparisons | Largest difference |
|---|---|---|---|---|---|
| Square coax | C/eps | conformal mapping | exact | 1 | < 0.0001 % |
| Stripline | Z | Cohn 1954 | exact | 4 | 0.0012 % |
| Stripline pair | Z | Cohn 1955 | exact | 6 | 0.0028 % |
| Thick stripline | Z | Wheeler 1978 | 0.5 % | 5 | 0.5840 % |
| Thick stripline | Z | Cohn 1955, wide strip | exact for separate edges, see below | 3 | 0.0010 % |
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

The limit of each comparison is the quoted error plus 0.01 % for the solver. Two of the five comparisons with Wheeler's
formula exceed it. For both there is also Cohn's formula for wide strips. It agrees with the solver to 0.0010 % and
0.0001 %, so Wheeler's formula is off there. Cohn's formula is exact except that it takes the two edges of the strip as
independent, which should cost less than 0.01 % at these widths ([design log](docs/design_log.md), V-003).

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

The C++ solver gives the same numbers as NumPy, bit for bit, on a problem that uses every feature of the solver (1000
steps from random fields, both precisions). How far the CUDA solver is from NumPy is [below](#cuda-solver).

### Lines, ports and S-parameters

From `analysis/phase3_validation.py` (T1 to T12) and `analysis/phase3_openems.py` (T13, T14), on the C++
solver in double precision. Every row is a relative difference unless a unit is given. All rows are in
[results/phase3/validation.md](results/phase3/validation.md) and
[results/phase3/openems.md](results/phase3/openems.md).

Cases: SL, a stripline in eps_r 4.2; MS, the board's 50 ohm microstrip on L1; MD, a microstrip on
eps_r 10.2; PR, the board's 100 ohm pair on L3. Band 1 to 20 GHz. The size of the box is given in h, the height of the
dielectric under the trace. "Test" in the last column means that the case runs in the pytest suite.

| Test | Case | Reference | Measure | Limit | Largest difference |
|---|---|---|---|---|---|
| T1 | SL | Laplace on the same grid | Zc; eps_eff | 1e-4 | 3.02e-8; 6.26e-8 |
| T2 | SL | double precision | single precision, Zc; eps_eff | 3e-4 | 8.51e-7; 9.4e-7 |
| T3 | synthetic | known waves | four mistakes in the measurement chain | each > 1e-3 | test |
| T4 | SL, shorted | reflection -1 | \|\|Gamma\| - 1\|; angle | 1e-3; 0.1 degrees | 2.8e-9; 2.51e-7 degrees |
| T5 | SL, 10 mm of eps_r 2.2 | exact chain of the grid | S | 1e-4 | 3.75e-8 |
| T5b | same | ideal junctions | S | 2e-3 | 2.53e-4 |
| T5c | same | reciprocity; no loss | \|S12 - S21\|; \|S11\|^2 + \|S21\|^2 - 1 | 1e-4 | 5.43e-10; 2.78e-8 |
| T6 | SL, lossy | exact lossy line of the grid | gamma; Zc | 1e-8 | 5.41e-10; 5.31e-10 |
| T7 | MS | Laplace on the same grid | Zc; eps_eff at f = 0 | 2e-4 | 1.9e-6; 3.6e-6 |
| T8 | MS | planes 12 mm from the source | planes 1 mm from it | 3e-4 | 1.35e-4 |
| T9 | SL; MS | cells halved | corrected Zc and eps_eff | 5e-4 | 3.61e-8; 1.34e-4 |
| T10 | MS | box at 20 h | box at 15 h, corrected Zc; eps_eff | 5e-4 | 1.8e-4; 1.45e-4 |
| T11 | MD | Kirschning-Jansen 1982 | eps_eff(f) | 0.7 % | 0.514 % |
| T12 | PR | Laplace on the same grid | Z_even, Z_odd | 1e-4 | 8.06e-8 |
| T12 | PR | twice the odd half model | Zdiff of the full model | 1e-6 | 1.34e-14 |
| T13 | SL; MS | openEMS, same mesh, our fit of its records | Zc | 1e-3; 2e-3 | 2.79e-6; 2.01e-6 |
| T13 | SL; MS | same | eps_eff | 5e-4; 1e-3 | 5.11e-6; 4.04e-6 |
| T13 | MS with a wider piece of trace | same | S | 0.005 | 1.72e-6 |
| T14 | SL; MS | openEMS's own port evaluation | Zc | 1 % | 5.62e-5; 1.75e-4 |
| T14 | SL; MS | same | eps_eff | 0.5 % | 3.80e-4; 9.51e-4 |
| T14 | MS with a wider piece of trace | same | S; angle of S21 | 0.02; 2 degrees | 5.33e-3; 0.314 degrees |

T6, T10 and T11 first missed their limits. T6 needed a longer record (B-015), T10 and T11 larger boxes and
longer source gaps. The limits did not change ([design log](docs/design_log.md),
B-015, B-016, B-017, D-025).

![Phase 3 validation](figures/phase3_validation.png)

Top left: a stripline agrees with the 2D solver on the same grid. Top right: how far from the source the
planes of a port must be. The green lines are planes from 1, 2, 3, 4, 6 and 8 mm, from top to bottom. Bottom left: the
rise of eps_eff with frequency against Kirschning and Jansen. The box at 5 h was too small and is up to 0.99 % off, more
than the limit of 0.7 %; the box at 10 h passes. Bottom right: S of a dielectric section against the exact chain of the
grid.

### Crosstalk and vias

From `analysis/phase4_crosstalk.py`, `analysis/phase4_via.py` and `analysis/phase4_openems.py`, on the C++ solver in
double precision. All rows are in [results/phase4](results/phase4). "Test" in the last column means that the case runs
in the pytest suite.

Pairs: two of the board's 50 ohm traces on L1 (microstrip, w = 0.144 mm) or L3 (stripline, w = 0.302 mm), with
gaps s = w, 2 w and 3 w between their edges. The band is 1 to 20 GHz for the pairs and T29, and 0.25 to 20
GHz for the other via tests.

| Test | Case | Reference | Measure | Limit | Largest difference |
|---|---|---|---|---|---|
| T15 | synthetic pairs | coupled telegrapher's equations; Pozar's coupler | S of the four ends | 1e-12 | test |
| T16 | synthetic pairs; a shunt C and a series L | exact responses in time | crosstalk; TDR | 1e-4; 2e-4 of the step | test |
| T17 | small stripline, 0.25 to 1 GHz | Laplace on the same grid | Zc; eps_eff | 1e-4 | test |
| T18 | L1 pairs, both modes | Laplace on the same grid | Zc; eps_eff at f = 0 | 2e-4 | 1.21e-6; 1.48e-6 |
| T19 | same | planes 12 mm from the source | smallest distance that agrees within 3e-4 | 8 mm | 3 mm |
| T20 | L1 pair, s = w, both modes | cells halved | corrected Zc; eps_eff | 5e-4 | 1.37e-4; 2.01e-4 |
| T21 | L3 pairs, 50 mm | exact plateau | NEXT of a step | 1e-4 of the step | 1.91e-6 |
| T21 | L1 pair, s = w | growth in proportion to length | FEXT at 10 mm / at 5 mm, minus 2 | 0.1, FEXT < 0 | 0.0103, FEXT < 0 |
| T22 | via model, no run | the specified geometry | copper, grid, boundaries | exact | test |
| T23 | board's lines without the via | planes 12 mm from the source | smallest distance that agrees within 3e-4 | 8 mm | 1 mm |
| T23 | same | the L1 line, of which L6 is the mirror image | Zc; gamma of L6 | 1e-9 | 1.23e-12; 1.25e-12 |
| T23 | same, 0.25 to 1 GHz | fit over 1 to 4 GHz | Zc; eps_eff | 2e-4 | 3.69e-5; 5.73e-5 |
| T24 | via, both cases, every grid | reciprocity | \|S12 - S21\| | 1e-3 | 6.62e-6 |
| T25 | same | no gain | largest singular value of S, minus 1 | 1e-3 | 1.43e-4 |
| T26 | same | planes 1.5 mm nearer to the via | S | 2e-3 | 1.94e-4 |
| T27 | via with return vias, four grids | a perfect wire | S extrapolated to f = 0 | 5e-3 | 1.75e-4 |
| T28, first grids | via with return vias | cells of 40 µm against 56.6 µm | S | 1e-2 | **1.61e-2, fails** |
| T28, first grids | via without return vias | same | S | 1e-2 | **1.25e-2, fails** |
| T28, second grids | via with return vias | cells of 20 µm against 40 µm | S | 1e-2 | **1.38e-2, fails** |
| T28, second grids | via without return vias | same | S | 1e-2 | **1.02e-2, fails** |
| T29 | via with return vias | openEMS, same mesh, our fit of its records | S, 1 to 20 GHz | 5e-3 | 3.23e-5 |
| T29 | via without return vias | openEMS, same cells, its lines 2 mm longer | S, 1 to 20 GHz | none, report | 1.28e-4 |

T28 fails in S11 at 20 GHz, in both cases and on both sets of grids: 80, 56.6 and 40 µm, whose last step refines only
the height of the cells at the copper, and then 80, 40 and 20 µm, chosen after that miss and before its runs, with the
same limit ([design log](docs/design_log.md), B-020, V-014). Up to 10 GHz the change from 40 to 20 µm is below 7e-3 in
both cases. T23 first failed too and passed with longer records (B-019).

What these tests do not cover: no published reference was used for how the two modes of a microstrip pair
change with frequency. And openEMS gets the sizes of the copper from us, so T29 does not check the geometry.

### CUDA solver

From session 3 on a Tesla T4, commit d118d57, with the final kernels of Phase 5 (see [Performance](#performance)). The
files are in [colab_s3](results/phase5/colab_s3/), the summary of all sessions in
[summary.md](results/phase5/summary.md). Differences of fields are relative to the largest field value. "Test" in the
last column means that the case is a GPU test of the pytest suite.

The model of T30 and T31 uses every feature of the solver and starts from random fields. It runs for 1000 steps with
each of four sets of boundaries.

| Test | Case | Reference | Measure | Limit | Largest difference |
|---|---|---|---|---|---|
| T30a | final solver, single; double | NumPy | every field value | 1e-4; 1e-12 | 2.13e-5; 3.69e-14 |
| T30b | other launches: joined probes, shapes of the blocks | plain kernels | fields and probes | identical | test |
| T30c | coefficients in single, fields in double (sessions 1 and 2, change not kept) | NumPy in double | fields and probes | 1e-4 | test |
| T31 | build without fused multiply-adds, 72 cases | NumPy | fields and probes | identical | identical |
| T32 | `via80`, double; single | published S of the C++ solver in double | S, 0.25 to 20 GHz | 1e-8; 3e-4 | 6.845e-10; 1.457e-4 |
| T32b | `via20`, double | same | S, 0.25 to 20 GHz | 1e-8 | 6.944e-10 |
| T33 | final solver in 27 comparisons, 200 steps, single; double | plain kernels | fields and probes | 2e-5; 5e-14 | 5.56e-6; 1.02e-14 |
| T34 | plain solver, 256³ points | twice the time | time of 2N steps over N steps | 2 within 3 % | 2.004 |
| T34 | same, single; double | speed at the start of the session | time at the end over time at the start | 1 within 5 % | 1.023; 1.025 |
| T35 | plain solver, 256³ points | bytes counted from its arrays | GPU memory | 2 % | 1.69 % |

`via80` and `via20` are the via with return vias on cells of 80 and 20 µm. In double both took the same number of steps
as the published runs, which T32 and T32b also ask for. T35 holds only the plain solver. The final one takes 2.44 % more
than counted on the same box in single, because the same excess is a larger part of fewer bytes. That was known before
session 3 and is reported, not tested (D-049). NVIDIA's compute-sanitizer found no memory errors in the 53 GPU tests, and
it did find a mistake put in on purpose.

## Results: the example board

Two lines of the six-layer example board (`examples/stackups/six_layer.yaml`, eps_r 4.2, lossless), each
as 25 mm of line between two ports, from `analysis/phase3_board.py`. All rows are in
[results/phase3/board.md](results/phase3/board.md), the values per frequency in
`results/phase3/board_*_frequencies.csv`. "Published" values carry the static correction (D-023);
"FDTD" values are those of the 3D grid as it is, whose cells across the line are coarser than Phase 1's
extrapolation.

| Line | Quantity | 1 GHz | 20 GHz | FDTD on its grid, 1 GHz |
|---|---|---|---|---|
| L1, microstrip, 0.144 mm | Z0, published | 49.94 ohm | 50.37 ohm | 48.20 ohm |
| L1, microstrip, 0.144 mm | eps_eff, published | 2.835 | 2.857 | 2.875 |
| L3, pair, 0.149 mm, spacing 0.200 mm | Zdiff, published | 99.97 ohm | 99.97 ohm | 98.79 ohm |
| L3, pair, 0.149 mm, spacing 0.200 mm | eps_eff, published | 4.2 | 4.2 | 4.2 |

As a check against a closed form, the thick microstrip of Hammerstad and Jensen gives 49.69 ohm and an eps_eff of 2.841
for the L1 line at low frequency, where the solver has 49.94 ohm and 2.835. For the L3 pair there is no such row: no
formula was found for close pairs of thick traces. The solver itself is checked on pairs with infinitely thin traces
([above](#2d-impedance-solver-1)).

The largest |S11| of the 25 mm lines is -43.2 dB for L1 in 50 ohm, and the largest |Sdd11| -71.6 dB for L3 in 100 ohm
differential. The lines have no losses, so |S21| is nearly 1: it stays above -0.0003 dB in both cases. It is in the CSV
files and not in the figure. As a check, the S-parameters of the two runs agree with those of an ideal line with the
measured propagation constant and impedance to 2.0e-7 (L1) and 4.8e-9 (L3); the limit was 1e-4.

![The board's lines against frequency](figures/phase3_board.png)

The microstrip's eps_eff rises with frequency, by 0.8 % from 1 to 20 GHz, because more of its field
moves into the dielectric. Its impedance on the grid rises by 0.41 ohm; the cause of that rise was not
examined. The stripline pair lies in one dielectric and does not change.

## Results: crosstalk

Two parallel 50 ohm traces of the example board, 50 ohm at all four ends, from
`analysis/phase4_crosstalk.py`. A step with an edge of 80 ps goes into one trace. The table gives the peak
voltage at the two ends of the other trace, in % of the step: NEXT at the end near the source, FEXT at the far
end. More lengths, and the crosstalk against frequency, are in
[results/phase4/crosstalk.md](results/phase4/crosstalk.md).

| Pair | Gap s | NEXT, 10 mm | NEXT, 100 mm | FEXT, 10 mm | FEXT, 100 mm |
|---|---|---|---|---|---|
| L1, microstrip | w | 6.68 | 7.28 | -4.27 | -36.1 |
| L1, microstrip | 2 w | 2.94 | 3.17 | -2.46 | -23.2 |
| L1, microstrip | 3 w | 1.65 | 1.77 | -1.52 | -14.8 |
| L3, stripline | w | 6.08 | 6.25 | 0.086 | 0.089 |
| L3, stripline | 2 w | 1.74 | 1.79 | 0.0018 | 0.0019 |
| L3, stripline | 3 w | 0.51 | 0.52 | under 0.0001 | under 0.0001 |

![Crosstalk of the board's pairs](figures/phase4_crosstalk.png)

NEXT stops growing once the round trip along the coupled section is longer than the whole edge, not only its
80 ps from 10 % to 90 %; on L1 at s = w that is at about 20 mm.
FEXT on the microstrip keeps growing with length, because the odd mode is faster than the even mode: over
100 mm at s = w they drift 69 ps apart. In the stripline both modes have the same speed, and the small FEXT
that is left comes from the mismatch to 50 ohm.

In the figure the bottom right panel shows how little the change of the modes with frequency matters for FEXT: leaving
it out changes the voltage by less than 0.2 % of the step, even over 100 mm.

The trends agree with the standard theory of weakly coupled lines. For the L1 pair at s = w, with resistors that match
the pair (48.7 ohm), theory gives 7.21 % of NEXT on a long line and -4.33 % of FEXT at 10 mm. The computed peaks are
7.28 % and -4.36 %.

![Peak crosstalk against the gap](figures/phase6_crosstalk_vs_spacing.png)

Peak crosstalk against the gap s between the edges of the two traces, in widths w of the trace, for the same step and
the same resistors. The points are the values of the table. The lines come from the 2D solver alone, so they do not
change with frequency. On L1 the points do include that change, from the 3D solver, and the lines are within 0.1 % of the
step of them. On L3 the points are static too, so there they are no separate check. NEXT is shown at 100 mm; beyond
about 20 mm it no longer depends on the length.

- **Gaps.** The L3 trace is 2.1 times as wide as the L1 trace, so equal s / w is not an equal distance. At a gap of about
  0.3 mm the stripline pair has 6.3 % of NEXT (s = w) and the microstrip pair 3.2 % (s = 2 w).
- **NEXT.** Between two planes it falls exponentially with the gap, on the microstrip only about as a power of the
  distance. So the stripline has less NEXT once the gap is wider than about 0.9 mm: at 0.88 mm it is 0.580 % against
  0.562 % on the microstrip, at 1.0 mm 0.356 % against 0.451 %
  ([crosstalk_equal_gaps.csv](results/phase6/crosstalk_equal_gaps.csv)). At s = 3 w the microstrip still has 1.8 % of
  NEXT, and 15 % of FEXT over 100 mm.
- **FEXT of the stripline** comes only from the small mismatch to 50 ohm. It is not drawn beyond 2.25 w. It passes
  through zero near 3 w, and after that it only shows that the width, rounded to 1 µm, misses 50 ohm by 0.012 %.

The figure is from `analysis/phase6_crosstalk_vs_spacing.py`. The numbers, with their signs and the gaps in mm, are in
[results/phase6/crosstalk_vs_spacing.csv](results/phase6/crosstalk_vs_spacing.csv).

The model has no losses. Their effect on long lines was not computed.

## Results: a via with and without return vias

A through via from the microstrip on L1 to the one on L6, on cells of 20 µm. `analysis/phase4_via.py` runs it;
`analysis/phase4_via_uncertainty.py` writes the uncertainty, the table and the figure from those runs.
The sizes are assumptions, not those of a board maker: a square barrel of 0.25 mm, pads of 0.50 mm on L1 and L6,
openings of 0.80 mm in the planes L2, L4 and L5. "With return vias" adds two equal vias that join the planes,
1.0 mm to either side.

S is referred to the impedance of the model's own lines, 49.1 ohm at 1 GHz on this grid, and not to 50 ohm, in
which the small reflections would have other values. Both reference planes are at the axis of the via. Port 1 is
the line on L1, port 2 the one on L6. The power lost between the planes is 1 - |S11|² - |S21|², for a wave
that comes in on L1.

Because T28 fails, every value has an uncertainty u: twice the change of S from cells of 40 µm to 20 µm, the
error left if it shrinks in proportion to the cells. That rule was fixed before the runs (D-035). It is an
estimate, not a bound, and it covers the grid only. With return vias the changes of S11 and S22 do not shrink in
this way at any frequency, and between about 5 and 19 GHz they even grew from one step to the next. So for these
two u may be too small in the whole table. Much of that comes from the impedance of the model's line, to which S
is referred and which changes with the grid too (B-020). The ranges in brackets are the value plus and minus u.
"Below" means that the reflection is smaller than u, so that only an upper limit is known.

| Quantity | Return vias | 1 GHz | 5 GHz | 10 GHz | 20 GHz |
|---|---|---|---|---|---|
| \|S21\| in dB | with | -0.00 (-0.02 to 0.01) | -0.05 (-0.11 to 0.00) | -0.19 (-0.31 to -0.07) | -0.88 (-1.15 to -0.62) |
| \|S21\| in dB | without | -0.20 (-0.23 to -0.17) | -0.92 (-1.02 to -0.83) | -1.65 (-1.80 to -1.51) | -3.02 (-3.28 to -2.77) |
| \|S11\| in dB | with | below -53.6 | below -39.6 | below -32.4 | -28.8 (-41.2 to -23.9) |
| \|S11\| in dB | without | -26.9 (-27.6 to -26.3) | -18.4 (-19.1 to -17.8) | -15.8 (-16.6 to -15.1) | -13.7 (-14.7 to -12.9) |
| \|S22\| in dB | with | below -53.2 | -41.5 (-55.3 to -36.4) | -30.7 (-36.2 to -27.4) | -19.3 (-21.9 to -17.4) |
| \|S22\| in dB | without | -26.9 (-27.5 to -26.3) | -18.2 (-18.9 to -17.5) | -15.1 (-15.8 to -14.4) | -11.9 (-12.6 to -11.2) |
| Power lost between the planes, % | with | 0.1 ± 0.3 | 1.2 ± 1.3 | 4.2 ± 2.7 | 18.3 ± 5.2 |
| Power lost between the planes, % | without | 4.3 ± 0.7 | 17.7 ± 1.9 | 29.0 ± 2.8 | 45.9 ± 3.7 |

![The via with and without return vias](figures/phase4_via.png)

Without return vias the return current has to cross from plane to plane through the space between them, which
launches a wave there. The return vias give it a path through copper. The difference between the two cases is
larger than the uncertainty at each frequency of the table. A TDR from L1 with an 80 ps edge peaks at
56.6 ± 0.5 ohm without return vias. With them the peak is 50.1 ± 0.2 ohm, which these grids do not tell apart
from the line. The reflection is that on the model's line; it is converted to ohms with the published 49.9 ohm
of the L1 line.

![One frame of the animation of the via](figures/phase6_via_field.png)

One frame of the [animation at the top of this page](figures/phase6_via_field.gif), 62.5 ps after its first one. A pulse
comes in on L1 (from the left), goes down the via and leaves on L6 (to the right). Left: without return vias. Right:
with two return vias, at the same time. The upper pictures are a side view through the traces, with the heights drawn
2.5 times larger; the lower ones are a top view halfway between the planes L2 and L4. L3 has no copper in this model.
The color is the vertical electric field Ey, red up and blue down, for a pulse of 1 V on L1. The pulse has a positive
and a negative half, so the rings change color. The scale is linear and the same everywhere, and it ends at ±0.3 V/mm.
Stronger fields are clipped and get the darkest color: those at the traces (about 11 V/mm under them) and, during the
animation, the wave close to the via (up to 0.63 V/mm without and 0.56 V/mm with return vias).

With return vias the wave is about half as strong. How much they help depends on the direction: 4 mm from the via the
largest field is 29 to 53 % smaller:

| Direction | Without return vias | With |
|---|---|---|
| along the traces, on the side of L1 | 0.26 V/mm | 0.18 V/mm |
| along the traces, on the side of L6 | 0.29 V/mm | 0.17 V/mm |
| across the traces, beyond a return via | 0.27 V/mm | 0.13 V/mm |

The wave does not disappear. The pulse is very short, its spectrum peaks near 12 GHz, and at such frequencies the return
vias help less than at low ones, as the power lost between the planes shows in the first table of this section.
`analysis/phase6_animation.py` makes the animation on cells of 80 µm and writes these field values to
[via_field_80um.csv](results/phase6/via_field_80um.csv). S and the power lost come from the finer runs, on cells of
20 µm.

The model has no losses, and its planes are infinite. On a real board the wave between them comes back from the edges and
from other vias, which this model leaves out. The model also treats the power plane L4 as a ground and lets the return
vias join it to L2 and L5, which on a real board would be a short circuit.

Without return vias S approaches that of a plain wire only slowly towards f = 0, as ω ln ω, and below 0.25 GHz the TDR
uses a straight line between the two. All rows are in
[via_converge_return.md](results/phase4/via_converge_return.md),
[via_converge_none.md](results/phase4/via_converge_none.md) and, with the uncertainties,
[via_converge_uncertainty.md](results/phase4/via_converge_uncertainty.md). Those of the first set of grids are in
[via.md](results/phase4/via.md) and [via_uncertainty.md](results/phase4/via_uncertainty.md).

## Performance

Speeds are in **Mpt/s**, million grid points per second. One point means all six field components advanced by one time
step. Each speed is the median of five timed runs. Building the model is not included, and the source of the vias has
ended before the first timed run, so its two launches per step are not in the times (D-037). The method and the
predictions were written down before the first measurement (D-036).

*Plain* is the direct translation of the update equations to CUDA, the baseline. *Final* is what the solver now does
by default: plain with the two changes that were kept (below).

### Speed on a Tesla T4

From the last of three sessions on Google Colab ([colab_s3](results/phase5/colab_s3/), commit d118d57). `box-cpml` is a
cubic box with absorbing layers on all faces. `via80` and `via20` are the via with return vias on cells of 80 and
20 µm, with the 60 probes of its ports (rows of points where a field is recorded at every step). Gain is the time of
plain over the time of final; the two were timed one after the other. Memory is what the final solver takes on the GPU,
in bytes (B) per point, with plain in brackets.

| Case | Million points | Single: plain | Final | Gain | Double: plain | Final | Gain | B per point, single | B per point, double |
|---|---|---|---|---|---|---|---|---|---|
| `box-cpml` 64³ | 0.26 | 1627 | **1832** | 1.126 | 885 | **959** | 1.083 | 48.0 (64.0) | 88.0 (128.0) |
| `box-cpml` 128³ | 2.10 | 1970 | **2268** | 1.152 | 1049 | **1120** | 1.068 | 39.0 (60.0) | 75.0 (121.0) |
| `box-cpml` 192³ | 7.08 | 2025 | **2352** | 1.162 | 1046 | **1098** | 1.050 | 35.6 (57.2) | 62.2 (107.0) |
| `box-cpml` 256³ | 16.78 | 1997 | **2363** | 1.184 | 1067 | **1102** | 1.033 | 31.5 (52.6) | 58.5 (103.6) |
| `box-cpml` 320³ | 32.77 | 1990 | **2242** | 1.127 | 1043 | **1051** | 1.008 | 30.3 (51.5) | 57.2 (102.2) |
| `via80` | 0.73 | 1234 | **1716** | 1.391 | 796 | **991** | 1.245 | 51.6 (80.3) | 80.3 (129.0) |
| `via20` | 3.03 | 1628 | **1935** | 1.188 | 941 | **1036** | 1.101 | 35.3 (56.7) | 65.0 (110.7) |

Every run is within 2 % of its median. The gain is by far the largest on `via80`, where the 60 launches for the probes
weigh most, and very small on big boxes in double: at 320³ the runs of plain and final overlap, so 1.008 does not count
as a gain. For each case the five runs of plain came before those of final. Plain took 2.3 and 2.5 % longer at the end of
all these runs than at the start, which makes a gain look smaller. The drift within one case was not measured, so gains
of a few percent are uncertain (V-017). 320³ is the largest grid that ran; a larger one was not tried. In double it
takes 1.87 GB of the T4's 15.6 GB.

![Speed against grid size](figures/phase5_speed.png)

Speed on the `box-cpml` grids in the same session, median and range of five runs, on a logarithmic scale. The dotted
and the dashed line are the limits set by the memory bandwidth for plain and final, explained below. The CPU is that of
the Colab machine. Its points are moved a little to the side so that their bars do not cover each other. The bars of the
GPU are too short to see.

![Gain of each change](figures/phase5_changes.png)

The gain of each change on three cases, from sessions 1 and 2. Below 1 means slower. The gray bands are the noise of
the measurement. The black marks are the most that a change could gain by moving fewer bytes, counted from its arrays.
Slabs have none: they save bytes by reuse in the cache, which this count does not see. The last row is not the final
solver: it also has padded rows, which were not kept.

### Compared with a small CPU

The only CPU that was timed is that of the same Colab machine: an **Intel Xeon at 2.00 GHz with 2 vCPUs** (virtual
processors). The C++ solver is plain multithreaded C++, one point at a time, not hand-vectorized. A vectorized code or
a bigger CPU would narrow the gap. The ratios hold for this CPU and this code only. It is a weak CPU: in the validation
runs of Phase 4 the same C++ solver ran `via80` at 47 to 105 million points per second in double on the
author's laptop ([via_runs.csv](results/phase4/via_runs.csv),
[via_repeat80_runs.csv](results/phase4/via_repeat80_runs.csv)). Those runs are a record and not a benchmark, so there is
no ratio for them.

| Case | Precision | T4, final | C++ on the Xeon (range) | T4 over C++ | NumPy on the Xeon (range) | T4 over NumPy |
|---|---|---|---|---|---|---|
| `box-cpml` 64³ | single | 1832 | 14.9 (9.1 to 15.3) | 123 | 18.5 (16.0 to 18.9) | 99 |
| `box-cpml` 64³ | double | 959 | 14.0 (9.1 to 14.1) | 68 | 9.5 (8.4 to 9.6) | 101 |
| `box-cpml` 128³ | single | 2268 | 15.9 (8.1 to 16.3) | 143 | 16.1 (15.7 to 17.0) | 141 |
| `box-cpml` 128³ | double | 1120 | 15.1 (8.4 to 15.3) | 74 | 7.5 (7.1 to 7.6) | 149 |
| `via80` | single | 1716 | 15.7 (9.7 to 16.2) | 109 | not timed | |
| `via80` | double | 991 | 15.6 (10.2 to 15.9) | 64 | not timed | |

- The ratios use the medians. This CPU was not steady: in every row one or two of the five C++ runs were much slower
  than the others. The 64³ cases were timed again at the end of each stage. Those five runs are not in the table; the
  slowest C++ ones reach down to 6.9 in single and 7.3 in double.
- The C++ solver runs the plain arrays, and the T4 the tuned final solver. With plain on both, the T4 over C++ is 109,
  63, 124, 69, 78 and 51 in the order of the table.
- C++ is given with the number of threads that was faster, two on the boxes and one on `via80`. The second thread
  gained 4 % at most. In single, NumPy was at least as fast as the C++ solver on this machine: 1.24 times on 64³ and
  1.01 on 128³.
- There is no ratio for 192³, 256³, 320³ and `via20`, because no CPU was timed there. A comparison with a laptop was
  planned and dropped (D-051).

### What limits the speed

In single it is mainly the memory: it is the busiest unit in every profile. On the vias the final solver reaches only
0.61 and 0.63 of the bandwidth limit, so something else costs time there too. In double the memory is still the busiest
unit in the profile, but the 64-bit units come closer to it in the final solver and may limit the speed too. In single,
a step of the plain solver moves 96 bytes per point, plus the values of the absorbing layers, for only 39 arithmetic
operations (counted with a fused multiply-add as one, D-036). Session 3 measured:

- **Bandwidth.** A simple kernel, a = b + s c on long arrays, reaches 260.4 GB/s. This over the counted bytes of a step
  is an upper limit for the speed. On the cases of the first table the final solver reaches 0.61 to 0.78 of it in
  single and 0.64 to 0.76 in double. On the boxes plain reaches more, 0.78 to 0.84 and 0.82 to 0.89: the final solver
  moves fewer bytes, but it also uses less of the bandwidth.
- **Profile** (Nsight Compute), final solver, kernels for H and E. On `box-cpml` 256³ the memory is busy 84 to 89 % of
  the time. On `via20` it is 64 and 81 % in single, 84 and 86 % in double. In double the 64-bit units are busy 46 and
  47 % of the time in the kernel for H, and 66 and 71 % in the one for E, where plain had 43 %.

No speed on this page comes from the profiler, and these shares hold for the profile only. On `box-cpml` 256³ in double
the final solver moves 20 % fewer bytes than plain. In the profile the time of its two kernels fell nearly as much, by
a factor of 1.24, but the timed runs gained only 1.033. The likely reason is the power limit of the card, 70 W: before
and after every timed run `nvidia-smi` gave it as the reason for a lowered clock. The memory keeps its own clock, so
when the processors run slower, the arithmetic takes a larger part of the time. That is not proved, because the clock
under load was not recorded (V-017).

### What helped and what did not

Each change was timed in pairs with the plain solver, in alternating order on the same GPU, in session 1 (V-015) or
session 2 (V-016). The table gives the median gain of five pairs, single; double. Its rows are in the order of the
figure above.

| Change, alone | Session | `via80` | `via20` | `box-cpml` 256³ | Kept |
|---|---|---|---|---|---|
| One launch for all probes, not 60 | 1 | 1.251; 1.182 | 1.072; 1.055 | 1.001; 1.003 | yes |
| Material table in place of coefficients | 2 | 1.111; 1.111 | 1.110; 1.104 | 1.163; 1.058 | yes |
| Coefficients in single with fields in double (double only) | 2 | 1.053 | 1.022 | 0.989 | no, the table gains more |
| Shared memory in the kernel for H, against plain on the same blocks | 2 | 1.010; 1.001 | 1.014; 1.004 | 1.017; 0.999 | no |
| Padded rows, a multiple of 32 points | 2 | 1.059; 1.029 | 1.105; 1.039 | not measured, its rows are aligned | no, gains 1.145 at most with the others |
| One kernel for H and E | 2 | 0.912; 0.713 | 0.831; 0.645 | 0.736; 0.630 | no |
| Slabs: H, then E, on a few planes at a time, best of four sizes | 1 | not measured | 0.992; 0.978 | 0.979; 0.986 | no |

A change stayed only if, together with the others, it gained at least 15 % on one of these cases and lost no more than
3 % on any. For a change of less than about 30 lines, 10 % would have been enough. What did not stay is removed from
the code (D-048).

- **One launch for all probes** helps where there are many probes and few points, because each launch costs time.
- **The material table** stores one byte per E component and point, which says which pair of coefficients to use, in
  place of the two numbers. On `via20` in single it gained 1.110, where the counted bytes allow 1.249.
- **Slabs** saved up to 25 % of the bytes in the profiler (`box-cpml` 192³ in single, one plane at a time), less with
  thicker slabs. The many small launches cost more time than that saved.
- **One kernel for H and E** was meant to read less. On `via20` it moved more bytes, 10 % in single and 21 % in double.
- **The shape of the thread blocks** matters more than all of these. Blocks that run across the rows of the grid and
  not along them, wrong on purpose, took 3.73 to 4.64 times as long (session 1, in single).

### How the results stayed the same

- **Identical to NumPy in a special build.** By default the GPU computes a * b + c with one rounding in place of two (a
  fused multiply-add), which NumPy does not. Built without it, the GPU gives exactly the numbers of NumPy after 1000
  steps, in all 72 cases of test T31: nine variants of the solver, plain and final among them, with four sets of
  boundaries in two precisions. This build ran at up to 3.4 % lower speed in session 1, measured with the plain
  kernels, so it is used for tests only.
- **The normal build** differs from NumPy by at most 2.13e-5 in single and 3.69e-14 in double after 1000 steps
  ([Validation](#cuda-solver)).
- **The via, from the model to S,** against the published S of the C++ solver. In double the largest change is 6.845e-10
  on `via80` and 6.944e-10 on `via20` (limit 1e-8), with the same number of steps. In single it is 1.457e-4 on `via80`
  (limit 3e-4) and 1.374e-4 on `via20` (reported, no limit). `via20` in double took 235.2 s from the model to S,
  measured once.

### Where the numbers are, and how to repeat them

- [summary.md](results/phase5/summary.md) has every speed with its range, the memory, the profiles and all changes. The
  [design log](docs/design_log.md) discusses the three sessions in V-015 to V-017. D-048 says what was kept, D-051 why
  only this CPU is compared.
- To measure again, run `bash scripts/phase5_session.sh 3` on a Linux machine with an NVIDIA GPU, or the notebook
  [below](#building-and-testing) on a T4. The stages of session 3 took 36.7 minutes. Speeds differ from session to
  session, so no ratio on this page mixes two of them.
- `uv run --no-sync python analysis/phase5_report.py` writes the summary and both figures from the files in
  `results/phase5/`, that is, the numbers on this page. A new session is written to `phase5_output/colab_s3/`. For its
  numbers, add `phase5_output --figures phase5_output` to the command.

## Building and testing

Linux x86-64, or WSL on Windows. You need [uv](https://docs.astral.sh/uv/); it installs Python 3.13
and everything else in Python.

```
git clone https://github.com/dcgursoy/pcb-field-solver
cd pcb-field-solver
```

Without a CUDA compiler, only the Python part:

```
uv sync
uv run pytest
```

Many tests are skipped then, and that is normal: they need the compiled solvers or a GPU.

With the CUDA compiler, which needs no GPU. The second command lints, compiles the CUDA module and
runs every test that does not need a GPU:

```
scripts/install_cuda_compiler.sh    # Ubuntu 24.04, uses sudo
scripts/check.sh
```

To repeat a result, run its script from `analysis/`. The scripts of the 2D solver (`phase1_*`),
`phase6_crosstalk_vs_spacing.py` and `phase5_report.py` need only `uv sync`. Those that run the 3D solver use the C++
one, which is built together with the CUDA module. That needs the CUDA compiler, but no GPU:

```
export PCBFIELD_CUDA=ON
uv sync
uv run --no-sync python analysis/phase6_animation.py
```

Keep the variable set, or use `uv run --no-sync`: without either, `uv run` builds the package again without the module.

On a machine with an NVIDIA GPU (Turing or newer), all tests including the kernels:

```
scripts/gpu_check.sh
```

Without such a machine, open
[`notebooks/colab_gpu_check.ipynb`](https://colab.research.google.com/github/dcgursoy/pcb-field-solver/blob/main/notebooks/colab_gpu_check.ipynb)
in Google Colab, select a T4 GPU and run all cells. It runs the same script.

The measurements of Phase 5 have a notebook of their own,
[`notebooks/colab_benchmark.ipynb`](https://colab.research.google.com/github/dcgursoy/pcb-field-solver/blob/main/notebooks/colab_benchmark.ipynb).
It runs `scripts/phase5_session.sh` one group of stages at a time, for the session and the commit set in its second
cell: session 3, the last of three, as it ran for the results above. Its rehearsal, which CI runs too, needs the CUDA
compiler but no GPU: it uses tiny grids and the C++ solver, and leaves out what only a GPU can do:

```
bash scripts/phase5_session.sh 3 --device cpu --quick
```

The speeds of the CPU solvers come from the same notebook, which times NumPy and the C++ solver on the CPU of the
Colab machine.

## Phases

The project was done in phases, and the text above refers to them.

| Phase | Content | State |
|---|---|---|
| 0 | Repository, build system, CUDA smoke test | done |
| 1 | 2D quasi-static impedance solver | done |
| 2 | 3D FDTD core in NumPy, C++ and CUDA | done |
| 3 | Ports, S-parameters, comparison with openEMS | done |
| 4 | Crosstalk and vias | done, except that test T28 fails |
| 5 | Performance | done |
| 6 | Animation, crosstalk against spacing, documentation | done |

## Layout

| Directory or file | Content |
|---|---|
| `src/pcbfield/` | the Python package, including the NumPy reference |
| `cuda/` | the CUDA and C++ solvers and their Python bindings |
| `tests/` | pytest suite |
| `examples/` | two runnable examples and the stackup of the example board |
| `analysis/` | scripts that produce the published numbers and figures |
| `crosscheck/` | the script that runs our cases in openEMS |
| `figures/` | figures and the animation, output of the scripts in `analysis/` |
| `results/` | recorded output of the runs that the documentation quotes, one folder per phase |
| `scripts/` | build, check, benchmark and profiling scripts |
| `notebooks/` | Colab notebooks for the GPU tests and the benchmark |
| [`docs/design_log.md`](docs/design_log.md) | decisions (D), validation results (V), and bugs with their causes (B) |
| [`docs/resume_notes.md`](docs/resume_notes.md) | resume and interview notes, with the source of each number |

## License

[MIT](LICENSE)
