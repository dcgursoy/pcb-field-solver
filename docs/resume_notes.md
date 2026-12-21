# Resume notes

Four candidate resume bullets and ten interview questions with answers. Every number comes from a file or a log entry
in this repository, named below it. D-, V- and B-numbers are entries of the [design log](design_log.md); T-numbers are
tests, listed in the [README](../README.md).

## Resume bullets

1. **Solver and validation**

   > Wrote 2D Laplace and 3D FDTD solvers for PCB lines and vias: 2D stripline impedance within 0.003 % of exact
   > formulas, S-parameters of a via with return vias within 3.3e-5 of openEMS on the same mesh, 1 to 20 GHz.

   Source: 0.0028 % is the largest of the 14 comparisons with exact references, 13 of them striplines, V-003 and
   `results/phase1/validation.md`. 3.23e-5 is the test T29 (V-013, `results/phase4/via_openems_return.md`). Without
   return vias the difference is 1.28e-4, a report without a limit (`via_openems_none.md`). There the cells are the
   same, but our lines are 2 mm shorter on each side, so it is not quite the same mesh. Both are absolute differences of
   S on cells of 56.6 µm. From 0.25 to 0.95 GHz they reach 2.63e-4 with and 3.23e-4 without return vias.

2. **GPU implementation**

   > Implemented the 3D solver in CUDA C++: 2363 million grid points/s in single precision and 1102 in double on a
   > Tesla T4 (256³ grid); S-parameters of a via with return vias within 1e-9 of the CPU solver in double.

   Source: speeds in V-017 and `results/phase5/summary.md`, folder `colab_s3`. A point is all six field components,
   one time step. The box has absorbing layers. It is the fastest row of the README's main table, and its rows are
   aligned, a multiple of 32 points. The via with return vias runs at 1716 (`via80`) and 1935 (`via20`) in single.
   6.845e-10 and 6.944e-10, absolute, are T32 and T32b, V-017 and `results/phase5/colab_s3/via.csv`. The CPU solver is
   the C++ one, which shares the update functions with the GPU (D-010).

3. **Profiling and optimization**

   > Profiled the CUDA solver on a Tesla T4, timed seven changes and kept two (one launch for all 60 field probes,
   > one-byte material indices): 1.39x over my plain CUDA version on a small via model in single precision, no
   > measurable gain on the largest grid in double.

   Source: the seven changes are the rows of the README's table "What helped and what did not", from V-015 and V-016;
   what was removed is in D-048. 1.391 (`via80`) and 1.008 (`box-cpml` 320³) are in V-017. At 1.008 the runs of plain
   and final overlap, so it does not count as a gain. There, plain and final ran one after the other, not in pairs.
   Block shapes and a build without fused multiply-adds were tried too and are not counted here.

4. **PCB result**

   > Modeled a through via in a six-layer board: at 10 GHz, 29 % of the power leaks between the planes without return
   > vias, 4 % with them (estimated grid error ± 3 points; assumed dimensions, lossless).

   Source: 29.0 ± 2.8 % and 4.2 ± 2.7 %, V-014 and `results/phase4/via_converge_uncertainty.md`. The ± is an estimate
   of the grid error only (D-035), needed because T28 fails. The sizes are assumptions, and all three planes, also the
   power plane L4, are treated as ground (D-021, D-032).

**Which three:** for a hardware or signal integrity role 1, 4 and 2; for a GPU or software role 2, 3 and 1. Bullet 1
has the strongest evidence, so it is in both.

**If someone asks for a speedup,** say the GPU's own speed first and name the CPU: "1716 million points per second on
a Tesla T4. That is 109 times my plain multithreaded C++ solver, not hand-vectorized, on an Intel Xeon at 2.00 GHz
with 2 vCPUs, where one thread was the fastest." This is `via80` in single; in double it is 991 and 64 times (V-017,
D-051).

**If they ask whether that CPU is a fair baseline:** "It is a weak one. In single, even NumPy was as fast as my C++
code there. On my laptop the C++ solver ran several times faster in the validation runs. Those were not benchmarks, so
I give no ratio for it. That is why I quote the GPU's own speed first." NumPy: 1.24 and 1.01 times as fast on the 64³
and 128³ boxes, V-017. Laptop: 47 to 105 million points per second on this via in double,
`results/phase4/via_runs.csv` and `via_repeat80_runs.csv`, against 15.6 on the Xeon.

**Do not say:**

- "100 times faster", or any other speedup without its CPU.
- "Validated against measurements." No board was built or measured. The references are formulas and another solver.
- "openEMS shows that the results are accurate." On the same mesh it confirms the implementation, not the convergence.
- "All tests pass." T28 fails on both sets of grids. In Phase 1, two of five comparisons with Wheeler's formula also
  exceed its quoted error. Cohn's formula for wide strips supports the solver in both (V-003).
- "Optimized the GPU code by 1.39x" as a general claim. That is one small grid in single. Do not quote the 1.557 of
  V-016: it includes padded rows, which were removed.
- "The GPU gives exactly the numbers of NumPy." Only the build without fused multiply-adds does (T31).
- "Faster than openEMS." The times of those runs are a record, not a benchmark (V-009, V-013).
- "The impedance and via results were computed on the GPU." The published via results come from the C++ solver in
  double. The published impedances come from the 2D solver in Python, times the change with frequency from the C++
  solver (D-023). The GPU repeated only the via with return vias.
- "Simulated a real board." The stackup is mostly assumed, the via is square and the planes are infinite.

## Interview questions

### 1. Why FDTD, and how do the Yee grid and the time step limit work?

One run with a short pulse gives the whole band, here up to 20 GHz. Each update needs only neighboring values, which
suits a GPU. On the Yee grid, E sits on the edges of the cells and H on their faces, half a time step apart. So every
difference is centered, and for smooth fields on even cells the error falls with the square of the cell size. At sharp
copper edges the field is infinite, and the error falls more slowly. For my via with return vias, the error of S21
shrinks only about in proportion to the cell size. The scheme is explicit: dt must stay below 1 / (c sqrt(1/dx² +
1/dy² + 1/dz²)), and I use 0.99 of that. The price is that the smallest cell sets the step for the whole grid. On my
20 µm via grid that is 24.4 fs, so a run with return vias takes 32000 steps.

Look up: `src/pcbfield/fdtd_model.py`, `src/pcbfield/fdtd_numpy.py`, D-007, V-005, V-014, B-020.

### 2. How did you validate the solver, and what can each reference show?

Conformal mapping gives the exact answer for the line itself, not for a grid. My 2D solver is within 0.0028 % of it,
which tests the equations, the grid and the extrapolation together. For a line with a section of another dielectric I
have the exact solution of the grid. It agrees with the 3D code to 3.75e-8, which tests the code but says nothing
about the cell size. openEMS is independent code. On the same mesh, from 1 to 20 GHz, S of the via with return vias
agrees to 3.23e-5. Without them it is 1.28e-4, on the same cells but with our lines 2 mm shorter; below 1 GHz the
difference grows to 3.2e-4. This confirms my implementation, but openEMS got the mesh and the geometry from me. Finer
grids test convergence. The raw 3D impedance of my microstrip has an error of 3.5 % from the coarse cross-section. I
remove it with the 2D value, and with halved cells the corrected results change by at most 1.34e-4. The via has no such
correction, and it fails its test. I have no measurements.

Look up: V-003, V-008, V-010, V-013, D-023, `results/phase3/validation.md` (T5, T9).

### 3. How did you check the absorbing boundary, and where does it fail?

It is a convolutional PML of 10 cells. I compared it with a grid so large that no reflection comes back in time. With
1 mm cells and a point source 10 mm away, a 35 GHz pulse reflects at -78 dB and an 8.75 GHz pulse at -41 dB. My limit
was -40 dB, so it passes by 1 dB. Slower pulses fail: at 4.38 GHz it is -24 dB, measured on a component that is almost
zero there, or -43 dB against the whole E field. The parameter alpha is a compromise. A larger alpha absorbs near
fields better, but below some frequency the layer stops absorbing. That frequency rises as the layer gets thinner. My
lines and the via use cells of 0.1 mm along the line, where the default alpha absorbs plane waves well only above 350
MHz, and the layer slowly gave back low-frequency field. So there I set alpha to zero. The price is -31 dB in place of
-41 dB for the 8.75 GHz pulse of the point source. For the line's own source I checked that alpha zero works.

Look up: D-011, D-017, B-009, B-011, B-014, V-005, `results/phase2/cpml_slow_pulses.csv`, `cpml_alpha.csv`.

### 4. How do you get impedance and S-parameters from a time-domain run?

I launch a pulse in the shape of the line's own mode and record voltage and current at five planes. After a Fourier
transform, the voltage is a forward and a backward wave. Neighboring planes give cosh(gamma d), least squares gives
both waves, and the current, taken half a cell further along, gives Zc. With one run per port, S = B A^-1, so the ends
of the line need not be matched. A stripline agrees with the 2D solver on the same grid to 3.02e-8. Two weak points:
the planes must be away from the source's near field, and for the microstrip the raw grid gives 48.20 ohm where I
publish 49.94. I correct that with the extrapolated 2D value.

Look up: `src/pcbfield/transmission.py`, D-013, D-014, D-023, D-025, T1 in V-008, V-010.

### 5. What limits the speed on the GPU, and how do you know?

In single precision, mainly the memory. In the plain version a point needs 96 bytes per step, plus the absorbing
layers, for only 39 operations (a fused multiply-add counts as one). A simple kernel, a = b + s c, reached 260.4 GB/s.
Divided by my bytes, that is roughly the most that the memory allows. On a 256³ box the plain version reaches 0.79 of
it, and the profiler shows the memory busy 84 to 90 % of the time. The final solver reaches 0.61 to 0.78, the least on
the vias, so something else costs time there. I did not find out what. In double, the memory is still the busiest
unit, but my material table saves bytes and no arithmetic. In the kernel for E the 64-bit units went from 43 % busy to
66 % on the box and 71 % on the 20 µm via, so they may limit too. `nvidia-smi` also gave the 70 W power limit as the
reason for a lower clock around every timed run. That is the likely reason why my changes gain 1.24 in the profile of
that box in double, but only 1.03 in the timed runs. I did not record the clock under load, so it is not proved.

**If they multiply the profiler's 135 bytes by the speed and get 270 GB/s:** the profiler empties the caches before
each kernel, and its counter reads about 9 % high. In the timed runs a kernel still finds data of the one before in
the cache. So I compare its bytes only between versions, and use my own count for the limit.

Look up: D-036, V-015, V-017, `results/phase5/summary.md`.

### 6. Which optimizations helped, which failed, and why?

I kept two. One launch now records all 60 field probes, where the plain version needs 60 launches per step. And one byte
per E component and point says which pair of coefficients to use, in place of storing both numbers, so less has to be
read. Together they gain 1.39 on the small via in single. Most of it comes from the probes: without them it is 1.11. The
biggest failure was one kernel for H and E. By my count it needs 72 bytes per point in place of 96 in single, if the
neighbors are still in the cache. It ran at 0.63 to 0.91 of the plain speed. On the 20 µm via it moved 10 % more bytes
in single and 21 % more in double, which fits neighbors that are no longer in the cache but does not explain all of the
loss. Updating a few planes at a time saved up to 25 % of the bytes, but was measurably slower in 18 of 24 cases and
faster in none, because it needs many small launches. Padded rows gained up to 1.145 next to the other changes. My rule,
fixed before, asked for 1.15, so I removed them.

Look up: V-015, V-016, V-017, D-042, D-046 to D-048 (the last commit with the removed kernels is ce81def).

### 7. When is single precision enough?

I tested it on the via with return vias. On the 20 µm grid the error of single on the GPU is largest at 0.25 GHz,
1.37e-4 in S. That is about as large as the change from 40 to 20 µm cells there, 1.6e-4, and more than a third of the
tiny reflection |S22|, 3.8e-4. From 1 GHz up it is at most 4.0e-6, and the grid changes S by 6.7e-4 to 1.4e-2. So from
1 GHz up single is enough, and for very small reflections at the low end I use double. On a 256³ box single runs at
2363 million points per second against 1102 in double, and takes 31.5 bytes of memory per point against 58.5. My
published results are in double, where the GPU and the C++ solver agree to better than 1e-9.

**If they ask why the solver stores eta0 H:** it removes eps0 and mu0 from the equations, and both fields get the unit
of E. It does not make single precision more accurate, because a constant factor does not change the relative rounding
error.

Look up: V-014, V-017, `results/phase5/colab_s3/via20_cuda_float32_s.csv` against
`results/phase4/via_converge_return_frequencies.csv` (columns of S and `return_d2`).

### 8. Which test fails, and what did you do about it?

T28, the convergence of the via's grid. S may change by at most 1e-2 between the two finest grids, and it changed by
1.61e-2 with return vias. I compared the grid lines and saw that the last step refined only the height of the cells at
the via. So I fixed a second set, 80, 40 and 20 µm, with the same limit, before running the 20 µm grid. It missed too:
1.38e-2 with and 1.02e-2 without return vias, both in S11 at 20 GHz. I kept the limit and publish the failure, with an
uncertainty of twice the last change. For an error in proportion to the cells, and cells 1.5 times smaller, as under
the trace, the error left is (1/1.5) / (1 - 1/1.5) = 2 times the change. It is an estimate, not a bound. Next I would
run a finer grid, now on the GPU.

**If they ask why S11 and S22 with return vias do not settle:** much of it is the reference. S is referred to the
impedance of the model's own line, which moves too: 46.62, 48.10 and 49.14 ohm on the three grids. Referred to a fixed
49.94 ohm, the second change of every entry is about a third of the first from 1 to 10 GHz, as for a first-order
error. T28 would still miss, with 1.17e-2 in S21 at 20 GHz. As published, my uncertainty may be too small for S11 and
S22. I did not extrapolate as in 2D. There, theory gives the order of the error. Here I only assume one, and S11 and
S22 as published do not follow it.

Look up: B-020, D-035, V-012, V-014, and the closing entry of Phase 4.

### 9. What was your hardest bug?

One that passed its test. A uniform stripline pair showed |S11| of 5.16e-5, the same at every frequency, and my check
allowed 1e-4. But a uniform line should not reflect. The run had stopped after 30000 steps because every probe was
quiet. The echo of the far absorbing layer was only just reaching the near port. The far port had recorded that echo
and the near port had not, so S = B A^-1 read the missing wave as a reflection. A probe that is quiet between two
waves looks like one that is done. Now each run lasts at least as long as a wave needs for twice the length of the
model. |S11| fell to 1.50e-9.

Look up: B-018. Records that ended too early also caused B-011, B-015 and B-019.

### 10. What does a via without return vias do, and what does your model leave out?

The return current of the top trace flows on plane L2, that of the bottom trace on L5. Without return vias it can only
cross as displacement current between the planes, and that launches a wave there. At 10 GHz, 29.0 ± 2.8 % of the power
leaves that way and S21 is -1.65 dB. With two return vias 1 mm away it is 4.2 ± 2.7 % and -0.19 dB. The ± covers only
the grid. The model has no losses, a square via and assumed sizes. Its planes are infinite, so they have no
resonances. L4 is the power plane in my stackup, but the model treats it as ground, and the return vias join it to L2
and L5. On a real board that would be a short: the vias would have to miss L4, or capacitors would have to connect the
planes. I modeled neither. In this model the difference between the two cases is far larger than the grid error. I
expect the direction to hold on a real board, that return vias cut the loss, but not the numbers.

Look up: D-021, D-032, V-014, `examples/stackups/six_layer.yaml`, `figures/phase4_via.png`,
`results/phase4/via_converge_uncertainty.md`.
