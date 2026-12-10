"""How far the CUDA solver is from the NumPy reference: cuda_vs_numpy.csv

Usage: phase2_cuda_vs_numpy.py DEVICE OUTPUT_DIRECTORY, where DEVICE is cuda or cpu.

scripts/gpu_check.sh runs it on a GPU. Exit status 1 means that a difference is above its limit.
"""

import sys
from pathlib import Path

import numpy as np
from output import write_csv

from pcbfield import fdtd_cases
from pcbfield.fdtd_compiled import CompiledFdtd
from pcbfield.fdtd_numpy import FIELDS, NumpyFdtd

# Largest allowed difference, relative to the largest value.
LIMIT = {"float32": 1e-4, "float64": 1e-12}

if __name__ == "__main__":
    device, directory = sys.argv[1], Path(sys.argv[2]).resolve()
    mixed = (("cpml", "pmc"), ("pec", "cpml"), ("pmc", "pec"))
    rows, passed = [], True
    for name, boundaries in (("cpml", "cpml"), ("pec", "pec"), ("pmc", "pmc"), ("mixed", mixed)):
        for dtype in ("float32", "float64"):
            model = fdtd_cases.busy_model(boundaries)
            reference, solver = NumpyFdtd(model, dtype), CompiledFdtd(model, device, dtype)
            for s in (reference, solver):
                fdtd_cases.start_from_noise(s, model)
            for steps in (10, 90, 900):
                for s in (reference, solver):
                    s.run(steps)
                pairs = [(solver.field(f), reference.field(f)) for f in FIELDS]
                scale = max(np.abs(b).max() for _, b in pairs)
                difference = max(np.abs(a - b).max() for a, b in pairs) / scale
                passed &= bool(difference <= LIMIT[dtype])
                rows.append([device, name, dtype, reference.step_count, difference, LIMIT[dtype]])
                print(*rows[-1], sep=", ")
    header = ["device", "boundaries", "precision", "steps", "relative_difference", "limit"]
    write_csv(directory / "cuda_vs_numpy.csv", header, rows)
    sys.exit(0 if passed else 1)
