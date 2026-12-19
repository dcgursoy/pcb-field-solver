"""T31: do the compiled solvers give exactly the numbers of the NumPy reference? identical.csv

Usage: phase5_identical.py DEVICE [OUTPUT_DIRECTORY], where DEVICE is cuda or cpu.

On the GPU this is only possible if the kernels were compiled without fused multiply-adds. Such a
build can have an environment of its own, next to the normal one:

    export PCBFIELD_CUDA=ON PCBFIELD_FMAD=OFF UV_PROJECT_ENVIRONMENT=/some/directory
    uv sync --locked
    uv run --no-sync python analysis/phase5_identical.py cuda

With cpu the script checks the C++ solver, in any build.

Exit status 0 means that all numbers are equal. It is 1 if one differs, but also after a refused
build or a crash. The last line tells them apart: IDENTICAL TO NUMPY or NOT IDENTICAL TO NUMPY is
only printed when all cases have run.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from output import write_csv

from pcbfield import fdtd_cases
from pcbfield.fdtd_compiled import CompiledFdtd, CompiledProblem
from pcbfield.fdtd_numpy import FIELDS, NumpyFdtd

# T31 asks for 1000 steps in two runs. The second run must continue where the first one stopped.
RUNS = (400, 600)


def run_from_noise(solver, model, runs):
    fdtd_cases.start_from_noise(solver, model)
    for steps in runs:
        solver.run(steps)
    return solver


def compare(solver, reference):
    """Whether all numbers are equal, and the largest differences to tell how far off they are.

    The difference of a field is relative to the largest value of all fields, that of a probe to the
    largest value of this probe. They do not decide, because a tiny one can be rounded to zero.
    """
    fields = [(solver.field(name), reference.field(name)) for name in FIELDS]
    probes = [(solver.probe(name), reference.probe(name)) for name in reference.probes]
    identical = all(np.array_equal(a, b) for a, b in fields + probes)
    scale = max(np.abs(b).max() for _, b in fields)
    field_difference = max(np.abs(a - b).max() for a, b in fields) / scale
    probe_difference = max(np.abs(a - b).max() / np.abs(b).max() for a, b in probes)
    return identical, field_difference, probe_difference


def main(arguments):
    parser = argparse.ArgumentParser()
    parser.add_argument("device", choices=("cuda", "cpu"))
    parser.add_argument("output_directory", type=Path, nargs="?")
    parser.add_argument("--steps", type=int, nargs=2, default=RUNS, help="of the two runs")
    options = parser.parse_args(arguments)

    from pcbfield import _cuda  # also holds the C++ solver

    if options.device == "cuda" and _cuda.fused_multiply_adds:
        sys.exit("T31 needs a build without fused multiply-adds: PCBFIELD_FMAD=OFF")

    # The empty options are the plain version. The C++ solver has no launches to vary, only the
    # arrays. Mixed precision is left out: it rounds ca and cb to single, so it cannot give the
    # numbers of NumPy.
    variants = [{}, *fdtd_cases.LAUNCH_OPTIONS, *fdtd_cases.TABLE_OPTIONS]
    variants += [*fdtd_cases.SHARED_OPTIONS, *fdtd_cases.ONE_KERNEL_OPTIONS]
    variants += fdtd_cases.COMBINED_OPTIONS
    if options.device == "cpu":
        variants = [{}, {"material_table": True}, {"pad_rows": True}, {"one_kernel": True}]
        variants.append({"material_table": True, "pad_rows": True, "one_kernel": True})
    rows = []
    for name, boundaries in fdtd_cases.BOUNDARIES.items():
        model = fdtd_cases.busy_model_with_more_probes(boundaries)
        for dtype in ("float32", "float64"):
            reference = run_from_noise(NumpyFdtd(model, dtype), model, options.steps)
            problem = CompiledProblem(model, dtype)
            for variant in variants:
                solver = CompiledFdtd(model, options.device, dtype, problem=problem, **variant)
                run_from_noise(solver, model, options.steps)
                label = " ".join(f"{key}={value}" for key, value in variant.items()) or "plain"
                case = [options.device, name, dtype, label, sum(options.steps)]
                rows.append([*case, *compare(solver, reference)])
                print(*rows[-1], sep=", ", flush=True)

    if options.output_directory:
        header = ["device", "boundaries", "precision", "variant", "steps", "identical"]
        header += ["field_difference", "probe_difference"]
        write_csv(options.output_directory.resolve() / "identical.csv", header, rows)
    passed = all(row[5] for row in rows)
    print("IDENTICAL TO NUMPY" if passed else "NOT IDENTICAL TO NUMPY")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
