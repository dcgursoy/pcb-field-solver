"""The program that runs under Nsight Compute: one solver, for a few steps.

Usage: python scripts/profile_target.py WHAT [--account FILE] [--device cuda] [--quick]
           [--precision float32] [--options JSON]

WHAT is a case of bench_fdtd.py, "triad", or "fill_index", a kernel that writes 64 MiB and shows
whether the profiler can read the counters at all (gpu_check.py).

The solver writes its own account of what it launched into FILE. profile_fdtd.py compares that with
what the profiler saw. The account also has the bytes of its arrays, the number of pairs in its
material table, whether it keeps ca and cb in single, whether its rows are padded and whether one
kernel updates h and E, which need no GPU:

    python scripts/profile_target.py via20 --device cpu --options '{"material_table": true}' \\
        --account FILE
"""

import argparse
import json
from pathlib import Path

import numpy as np
from bench_fdtd import CASES, SINGLE, TRIAD_POINTS, make_triad

from pcbfield import fdtd_cases
from pcbfield.fdtd_compiled import CompiledFdtd

ELEMENTS = 16 * 1024 * 1024  # int32, so 64 MiB: well above the 4 MiB L2 cache of a T4
STEPS = 10


def run_triad(points):
    make_triad(points).run(STEPS)
    account = {"points": points, "precision": SINGLE, "steps": STEPS}
    account |= {"materials": 0, "mixed_precision": False, "shared_memory": False}
    account |= {"pad_rows": False, "one_kernel": False}
    return account | {"update_launches": [], "probe_launches": 0}


def run_solver(case, device, precision, options, quick):
    """Start from noise as the benchmark does, take a few steps and say what was launched."""
    model = case.quick_build() if quick else case.build()
    solver = CompiledFdtd(model, device, precision, **options)
    fdtd_cases.start_from_noise(solver, model)
    solver.run(STEPS)
    return {
        "points": int(np.prod(solver.shape)),
        "precision": solver.dtype.name,
        "steps": STEPS,
        "bytes": solver.device_bytes(),
        "materials": solver.materials(),
        "mixed_precision": solver.mixed_precision(),
        "shared_memory": solver.shared_memory(),
        "pad_rows": solver.pad_rows(),
        "one_kernel": solver.one_kernel(),
        "update_launches": [[launch.grid, launch.block] for launch in solver.launches()],
        "probe_launches": solver.probe_launches(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["fill_index", "triad", *CASES], metavar="WHAT")
    parser.add_argument("--account", type=Path, help="JSON file to write")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", default=SINGLE)
    parser.add_argument("--options", type=json.loads, default={}, help="of CudaOptions, as JSON")
    parser.add_argument("--quick", action="store_true", help="tiny grids")
    options = parser.parse_args(argv)

    if options.what == "fill_index":
        from pcbfield import _cuda

        _cuda.fill_index(ELEMENTS)
        return
    if options.what == "triad":
        account = run_triad(1024 if options.quick else TRIAD_POINTS)
    else:
        case = CASES[options.what]
        account = run_solver(
            case, options.device, options.precision, options.options, options.quick
        )
    if options.account:
        options.account.write_text(json.dumps(account))


if __name__ == "__main__":
    main()
