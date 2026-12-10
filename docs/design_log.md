# Design log

Decisions (D), validation results (V) and bugs (B), each numbered in the order they came up.

## Phase 0: setup

### D-001: CUDA code is compiled on the laptop and run on Google Colab (2026-12-09)

The development laptop has an Intel Arc 140V and no NVIDIA GPU, so it can compile CUDA code but not
run it. Considered:

- **Google Colab, free Tesla T4 (chosen).** Its image includes the CUDA toolkit and Nsight Compute.
  The costs: each run is started by hand in a notebook, sessions are limited, and a GPU is not always
  available.
- **A rented GPU machine.** More convenient, but paid by the hour. Remains the fallback for the
  profiling in Phase 5 if Colab does not allow it.
- **SYCL on the Arc GPU.** Runs locally. Rejected because the project is meant to be a CUDA project,
  and because an integrated GPU shares its memory with the CPU, which is expected to limit the speedup
  of a solver that is bound by memory bandwidth.

Open question: can Nsight Compute read the hardware counters on Colab? One public project reports that
it could on 2026-12-02 ([gpu-kernels](https://github.com/aryansahrawat16/gpu-kernels)).
`scripts/gpu_check.py` tests it for this project.

### D-002: the local toolchain copies Colab's versions (2026-12-09)

Google publishes the package list of the Colab image
([googlecolab/backend-info](https://github.com/googlecolab/backend-info)). On 2026-12-09 it showed
Ubuntu 24.04, Python 3.13.18, nvcc 13.0.88 and Nsight Compute 2025.3.1. The laptop (WSL, Ubuntu 24.04)
and CI use CUDA 13.0 and Python 3.13 as well, so that code which compiles locally should compile there.

The compiler and the runtime library are an 87 MB download, so the full toolkit is not installed. The
laptop also has Nsight Compute: it lists the metrics of a T4 without needing one.

### D-003: the CUDA module is optional, and a required test cannot be skipped (2026-12-09)

The NumPy reference has to work on a machine without nvcc, so the CUDA module is built only when asked
for with `PCBFIELD_CUDA=ON`. Tests that need the module or a GPU are skipped where these are missing.
That makes it possible to pass by skipping, so two variables turn the skips into failures:
`PCBFIELD_CUDA=ON` for the module and `PCBFIELD_REQUIRE_GPU=1` for the GPU. `scripts/check.sh` sets the
first, `scripts/gpu_check.sh` sets both.

### D-004: kernels and Python bindings are compiled separately (2026-12-09)

nvcc compiles the `.cu` files and g++ compiles the pybind11 bindings; they share only plain C++ headers.
nvcc never has to parse pybind11, and the kernels can be called from C++ without Python.

### D-005: the smoke test also moves data (2026-12-09)

An empty kernel shows that a launch works. It does not show that a kernel computes anything or that
results come back. A second kernel writes each element's index into an array, which is copied back and
compared. The array lengths lie around the block size of 256, where too few blocks or a wrong index
would show.

What it does not catch is a kernel that writes past the end of its array: only the array itself is
copied back, and the GPU usually reports no error for a few extra elements. NVIDIA's compute-sanitizer
is made for that. It should be added in Phase 2, when the kernels have boundaries to get wrong.

### B-001: the CUDA module stayed missing after nvcc was installed (2026-12-09)

- **Symptom:** the build first had a third mode, `AUTO`, which built the CUDA module if nvcc was found.
  After a build without nvcc, `uv sync` with nvcc on the `PATH` still gave a package without the module.
- **Cause:** uv reuses a built package until one of the files or variables in `cache-keys` changes.
  Installing a compiler changes none of them, so uv saw nothing to rebuild.
- **Found by:** running all build modes one after another in a copy of the repository.
- **Fix:** `AUTO` was removed. The mode is now always explicit and is itself one of the `cache-keys`.

### B-002: the last cell of the Colab notebook would not have run (2026-12-09)

- **Symptom:** `commit = !git rev-parse --short HEAD` is a `SyntaxError` with IPython 7.34.0 on Python
  3.13, which is what Colab lists. The cell that downloads the results would have failed as a whole.
- **Cause:** that IPython version recognises `name = !command` by how Python's tokenizer reports the
  `!`, and Python 3.12 changed that. A plain `!command` line still works.
- **Found by:** a review before the first Colab run that ran the cells through Colab's IPython version.
- **Fix:** the cell calls git through `subprocess`.

### B-003: one CUDA error would have been reported twice (2026-12-09)

- **Symptom:** after a failed `cudaMalloc`, the next kernel launch would be reported as failed as well,
  even if it was fine.
- **Cause:** the CUDA runtime keeps the last error until `cudaGetLastError` is called. `check()` threw an
  exception for the failed call without clearing it, so the check after the next launch found it.
- **Found by:** the same review, from the CUDA documentation. It has not been reproduced on a GPU.
- **Fix:** `check()` clears the stored error before it throws.

### V-001: checks on the laptop, without a GPU (2026-12-09)

`scripts/check.sh`: the CUDA module compiles for the T4 (sm_75) and loads. 9 tests pass. 7 are skipped,
all because they need a GPU. `scripts/gpu_check.sh` fails on the same machine, as it should.

### V-002: smoke test and profiler on a Colab Tesla T4 (2026-12-09)

`notebooks/colab_gpu_check.ipynb` at commit 74c5174; the output is in `results/phase0_colab_t4/`.

- **Tests:** 15 of 16 pass, among them the 7 that need a GPU. The one skipped test checks the error
  message on a machine without a GPU.
- **Profiler:** Nsight Compute can read the hardware counters on Colab. This settles the open question
  in D-001: Phase 5 needs no rented machine, as long as Colab stays this way.
- **Are the counters believable?** The profiled kernel writes 16,777,216 integers of 4 bytes with 65,536
  blocks of 256 threads, which is 524,288 warps of 32 threads.
  - Instructions: 5,242,880 counted, exactly 10 per warp, as expected of a kernel in which every warp
    does the same work.
  - Bytes written to memory: 74,287,680 counted, against 67,108,864 written by the kernel. The counter is
    10.7 % higher. The cause has not been investigated; it has to be understood before Phase 5 uses this
    counter for conclusions about memory bandwidth.

Phase 0 is complete.

## Phase 1: 2D impedance solver

### D-006: a non-uniform grid with a line on every edge (2026-12-09)

The first plan was a uniform grid. Its problem is that the dimensions of a real trace are not multiples
of one cell size. `analysis/phase1_convergence.py` rounds a 0.137 mm wide and 0.070 mm thick trace on
0.092 mm of dielectric to several uniform grids (`results/phase1/rounding.csv`): with 10 µm cells the
rounding alone changes Z0 by 2.2 %, with 2 µm cells still by 0.34 %.

A non-uniform grid has a line exactly on every edge, small cells where the field changes quickly, and large
ones in empty space. The price is one function that places the grid lines. The equations are no harder,
because each is a balance of fluxes through the faces of a box, whatever its size.

### D-007: extrapolation with error orders known from theory (2026-12-09)

Near a sharp conductor edge the potential varies like r^a with a < 1, and the error of the capacitance
shrinks like d^(2a) with the cell size d: d^1 for an infinitely thin strip, d^(4/3) for a right-angled
corner. So every halving of the cells only halves the error of a thin strip.

Three ways to get more out of the same three grids were compared on eight lines
(`analysis/phase1_convergence.py`, `results/phase1/extrapolation.csv`). Largest error of the capacitance:

| Method | Largest error |
|---|---|
| finest of the three grids alone | 0.87 % |
| one error term, order estimated from the results | 0.11 % |
| two error terms, d^(2a) and d^2, with 2a = 1 or 4/3 | 0.061 % |
| the same, with 2a derived for the materials at each corner (chosen) | 0.0012 % |

- Estimating the order does not work well, because the edge error and the ordinary d^2 error are mixed and no
  single order fits. Taking the order from theory leaves nothing to fit.
- The last step matters for thick traces on a dielectric. Two materials meet at their lower corners, which
  changes the exponent. `error_order` derives it.
- For the three thick microstrips there is no exact result. Their errors are relative to the chosen method on
  grids four times as fine, so they show that it has converged, not that it converges to the right value.

### D-008: reference formulas and how far they can be trusted (2026-12-09)

| Reference | Used for | Error quoted for it | Where that error was read |
|---|---|---|---|
| Cohn 1954, conformal mapping | thin stripline | exact | |
| Cohn 1955, conformal mapping | thin stripline pair | exact | |
| Cohn 1955, fringing capacitance | thick stripline, if wide | exact if the edges do not interact | |
| Conformal mapping, [arXiv:0906.1261](https://arxiv.org/abs/0906.1261) | square coax | exact | |
| Wheeler 1978 | thick stripline | 0.5 % | [Wikipedia](https://en.wikipedia.org/wiki/Stripline), citing Rhea 1995 |
| Hammerstad and Jensen 1980 | thin microstrip | 0.03 % for Z0 in air, 0.2 % for eps_eff | [Qucs documentation](https://qucs.sourceforge.net/tech/node75.html) |
| the same, thickness correction | thick microstrip | none found | |
| Kirschning and Jansen 1984, low-frequency part | thin microstrip pair | 0.6 % for Z0 | [Qucs documentation](https://qucs.sourceforge.net/tech/node77.html) |
| | | 0.7 % for eps_even, 0.5 % for eps_odd | [wcalc source code](https://github.com/dmcmahill/wcalc/blob/master/libwcalc/coupled_microstrip.c) |

For Z0 of a microstrip with a dielectric, the limit is 0.13 %. It follows from Z0 = Z_air / sqrt(eps_eff):
0.03 % for Z_air plus half of 0.2 % for eps_eff.

The original papers and Wadell's "Transmission Line Design Handbook" were not accessible. The formulas and
the quoted errors come from secondary sources: the technical documentation of Qucs, the source code of
wcalc, scikit-rf and others, and open textbooks. To guard against copying errors, each formula was
transcribed three times independently, and the three versions agree (`tests/test_formulas.py`). The
exception is Cohn's fringing capacitance, which was checked against a separate numerical integration of the
conformal map instead. Sources that
disagreed were resolved by majority; for example, the Wikipedia article on striplines has an extra factor in
Wheeler's width correction, and KiCad adds a term to Hammerstad and Jensen's thickness correction.

**To do:** compare Wheeler's formula and its range of validity with Wadell's book.

### V-003: comparison with published results (2026-12-09)

`analysis/phase1_validation.py`, all cases in `results/phase1/validation.md`. The limits were an error of
0.01 % against exact results, and otherwise the error quoted for the formula plus 0.01 %.

- **Exact references:** all 13 comparisons pass. The largest difference is 0.0028 %.
- **Hammerstad and Jensen, thin:** all pass, with at most 0.094 % in Z0 and 0.18 % in eps_eff.
- **Kirschning and Jansen:** all pass, with at most 0.27 % in Z0 and 0.31 % in eps_eff.
- **Hammerstad and Jensen, thick:** no error is quoted, so there is nothing to pass. The largest difference
  in Z0 is 0.49 %, for a trace three quarters as thick as the dielectric.
- **Wheeler, thick stripline: 2 of 5 comparisons fail**, with differences of 0.58 % (w/b = 1, t/b = 0.2) and
  0.56 % (w/b = 2, t/b = 0.2) against the quoted 0.5 %. For the second geometry there is also an exact
  result, and the solver agrees with it to 0.0001 %. So the formula is off there, not the solver. The
  comparisons stay in the table; the automated test uses the exact result instead of Wheeler's.

Not covered: closely coupled pairs with thick traces. No reference for them was found.

### V-004: grid and box (2026-12-09)

`analysis/phase1_convergence.py`, `results/phase1/convergence.csv` and `box.csv`.

- **Grid:** the measured order of convergence approaches the expected one: 1.003 against 1 for a thin strip
  and 1.346 against 1.333 for a thick one, between the two finest grids.
- **Box:** a microstrip is open to the sides and above, but the grid has to end somewhere. Grounded walls
  make Z0 too small and open walls make it too large, so the two bracket the result. With walls 300
  dielectric heights away, the default, they differ by 0.001 % for a trace as wide as the dielectric is high
  and by 0.008 % for one 20 times as wide. The non-uniform grid makes such a large box cheap.

### B-004: a commit was pushed although the linter had failed (2026-12-09)

- **Symptom:** CI failed on commit f7d3b08.
- **Cause:** check, commit and push were typed as one command that did not stop when the check failed.
- **Fix:** commit and push now only run if `scripts/check.sh` succeeds.

### B-005: a layer entered upside down was treated as air (2026-12-09)

- **Symptom:** `Layer(0.092, 0, 4.2)` instead of `Layer(0, 0.092, 4.2)` gave an impedance that was far too
  high, without an error. Overlapping layers gave a result that depended on their order in the list.
- **Cause:** a point was looked up with `y0 < y < y1`, which is never true if y0 > y1, and points in no layer
  are air. The traces were checked for such mistakes, the layers were not.
- **Found by:** a review that fed the solver plausible wrong input. `microstrip` and `stripline` always
  build correct layers, so no published result was affected.
- **Fix:** both mistakes are now rejected.

### B-006: a trace could lose its lowest row of grid points (2026-12-09)

- **Symptom:** if the bottom of a trace and the surface of the dielectric differed by a few parts in 10^8,
  for example after rounding to single precision, Z0 could be wrong by up to about 3 %.
- **Cause:** two tolerances that did not fit together. The grid merged the two edges into one line, but the
  function that finds the grid points on a conductor allowed less deviation, and less still on finer grids.
- **Found by:** the same review.
- **Fix:** that function now tolerates more than the grid merges, also after two refinements.

### B-007: tests that were weaker than they looked (2026-12-09)

The review also made deliberate mistakes in the code and looked for those that no test noticed.

- **Copper thickness:** halving the thickness of a microstrip passed every test. All microstrips with a
  reference value were infinitely thin, and the thick ones were only compared with each other.
- **Tolerance:** `pytest.approx(x, rel=1e-12)` also accepts any difference below 1e-12, its default absolute
  tolerance. Capacitances per length are around 1e-11 F/m, so errors of several percent passed. Other tests
  would have caught them, but these looked much stricter than they were.
- **Extrapolation and interface:** nothing checked the averaging of eps at an interface, or the choice of
  error orders for thick traces, to better than about 0.1 %.

New tests cover all three. The same deliberate mistakes now fail.
