# pcb-field-solver

An electromagnetic field solver for PCB transmission lines, written from scratch: a simple NumPy
implementation that serves as the reference, and a CUDA C++ implementation of the same equations.
The goal is to compute characteristic impedance, S-parameters, crosstalk and via behavior from a real
PCB stackup, and to validate the results against analytical solutions and an independent solver.

**Status: Phases 0 to 4 done. One Phase 4 test, T28, fails and was accepted as a documented failure.**
The 2D solver computes the impedance of microstrips, striplines and edge-coupled pairs. The 3D solver is
validated in NumPy, and its CUDA version agrees with NumPy on a Tesla T4. Lines from a YAML stackup get
ports, frequency-dependent impedance and S-parameters, checked against exact references and against
openEMS; all Phase 3 tests (T1 to T14) pass. Phase 4 adds crosstalk between two traces and a via with and
without return vias. Of its tests (T15 to T29), T28 fails: the via still changes too much between the two
finest grids of the test, also on a second, finer set of grids. The via's results are therefore given with an
estimated uncertainty, and Phase 4 is closed with that failure on record. Phase 5, performance, is in progress.

| Phase | Content | State |
|---|---|---|
| 0 | Repository, build system, CUDA smoke test | done |
| 1 | 2D quasi-static impedance solver | done |
| 2 | 3D FDTD core in NumPy and CUDA | done |
| 3 | Ports, S-parameters, comparison with openEMS | done |
| 4 | Crosstalk and vias | done, except that test T28 fails (below) |
| 5 | Performance | in progress |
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
  with PyYAML's `safe_load` and checked strictly.
- **Published values:** the grid across the line gives the 3D solver the same error as the 2D solver on
  that grid. Published values are therefore the extrapolated 2D value times the 3D solver's change with
  frequency ([design log](docs/design_log.md), D-023).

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
fields. This run was made in Phase 2, before the defaults of the CUDA solver changed (see
[Performance](#performance)). Largest difference of any field value after 1000 steps, relative to the largest
field value, on a Tesla T4 (`analysis/phase2_cuda_vs_numpy.py`,
[all cases](results/phase2/colab_t4/cuda_vs_numpy.csv)):

| Precision | Limit | Largest difference |
|---|---|---|
| Single | 1e-4 | 2.2e-5 |
| Double | 1e-12 | 3.6e-14 |

### Lines, ports and S-parameters

From `analysis/phase3_validation.py` (T1 to T12) and `analysis/phase3_openems.py` (T13, T14), on the C++
solver in double precision. Every row is a relative difference unless a unit is given. All rows are in
[results/phase3/validation.md](results/phase3/validation.md) and
[results/phase3/openems.md](results/phase3/openems.md). The limits were fixed before the runs.

Cases: SL, a stripline in eps_r 4.2; MS, the board's 50 ohm microstrip on L1; MD, a microstrip on
eps_r 10.2; PR, the board's 100 ohm pair on L3. Band 1 to 20 GHz.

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

T6, T10 and T11 first missed their limits. T6 needed a longer record (B-015); for T10 and T11 the user
chose larger boxes and longer source gaps. The limits did not change ([design log](docs/design_log.md),
B-015, B-016, B-017, D-025). openEMS solves the same
discrete equations on the same mesh, so it confirms the implementation, not the convergence of the grid,
which T9 measures.

![Phase 3 validation](figures/phase3_validation.png)

Top left: a stripline agrees with the 2D solver on the same grid. Top right: how far from the source the
planes of a port must be. Bottom left: the rise of eps_eff with frequency against Kirschning and
Jansen. Bottom right: S of a dielectric section against the exact chain of the grid.

### Crosstalk and vias

From `analysis/phase4_crosstalk.py`, `analysis/phase4_via.py` and `analysis/phase4_openems.py`, on the C++
solver in double precision. All rows are in [results/phase4](results/phase4). The limits were fixed before
the runs. "Test" in the last column means that the case runs in the pytest suite.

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
| T29 | via with return vias | openEMS, same mesh, our fit of its records | S | 5e-3 | 3.23e-5 |

T28 fails in S11 at 20 GHz, in both cases and on both sets of grids. The first set was 80, 56.6 and 40 µm. Its
last step adds cells between the trace and its plane (2 at 56.6 µm, 4 at 40 µm) but none in x and z at the
copper, so it could not show convergence ([design log](docs/design_log.md), B-020). The second set, 80, 40 and 20
µm, was chosen after that miss and before its runs, with the same limit. Its last step refines every direction
at the copper, and it misses the limit as well (D-035, V-014). Up to 10 GHz the change from 40 to 20 µm is below
7e-3 in both cases. T23 first failed too and passed with longer records (B-019).

What these tests do not cover: no published reference was used for how the two modes of a microstrip pair
change with frequency. openEMS gets the same boxes and the same mesh, so T29 confirms the
implementation, not the geometry or the convergence of the grid.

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

The largest |S11| of the 25 mm lines is -43.2 dB for L1 in 50 ohm, and the largest |Sdd11| -71.6 dB for
L3 in 100 ohm differential. As a check, the S-parameters of the two runs agree with those of an ideal line with the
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

The planes of the model are infinite. On a real board the wave between them comes back from the edges and from
other vias, which this model leaves out. Without return vias S approaches that of a plain wire only slowly
towards f = 0, as ω ln ω, and below 0.25 GHz the TDR uses a straight line between the two. All rows are
in [via_converge_return.md](results/phase4/via_converge_return.md),
[via_converge_none.md](results/phase4/via_converge_none.md) and, with the uncertainties,
[via_converge_uncertainty.md](results/phase4/via_converge_uncertainty.md). Those of the first set of grids are in
[via.md](results/phase4/via.md) and [via_uncertainty.md](results/phase4/via_uncertainty.md).

## Performance

Two of the three sessions on Colab have run. The [design log](docs/design_log.md) discusses their results:

- **Session 1** (V-015): [results/phase5/colab_s1/](results/phase5/colab_s1/), summed up in
  [findings.txt](results/phase5/colab_s1/findings.txt) by `analysis/phase5_session1.py`.
- **Session 2** (V-016): [results/phase5/colab_s2/](results/phase5/colab_s2/), summed up in
  [findings.txt](results/phase5/colab_s2/findings.txt) by `analysis/phase5_session2.py`.

Two changes to the plain CUDA solver were kept and are now its defaults (D-048). One launch records all probes
of a step, and a table holds the different pairs of material coefficients, with one byte per E component and point
that says which pair to use. Five other changes were slower or gained too little and were removed: slabs of planes,
mixed precision, shared memory, padded rows, and one kernel for H and E.

As D-036 fixes, only the last session gives the main table of this section, so it follows when Phase 5 is done.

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

The measurements of Phase 5 have a notebook of their own,
[`notebooks/colab_benchmark.ipynb`](https://colab.research.google.com/github/dcgursoy/pcb-field-solver/blob/main/notebooks/colab_benchmark.ipynb).
It runs `scripts/phase5_session.sh` one group of stages at a time, for the session and the commit set in its
second cell. Session 3 is the last of three. Its rehearsal, which CI runs too, needs no
GPU: it uses tiny grids and the C++ solver, and leaves out what only a GPU can do:

```
bash scripts/phase5_session.sh 3 --device cpu --quick
```

The speeds of the CPU solvers come from the same notebook. It times NumPy and the C++ solver on the CPU of the
Colab machine, which in session 1 was an Intel Xeon at 2.00 GHz with 2 vCPUs (virtual processors).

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
| `scripts/` | build, check, benchmark and profiling scripts |
| `docs/design_log.md` | decisions, validation results, and bugs with their causes |
