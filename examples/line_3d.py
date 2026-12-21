"""A line of the example board in 2D and in 3D. Run: uv run --no-sync python examples/line_3d.py

It needs the compiled module (README, Building and testing), but no GPU. With one, "cuda" as the
second argument of CompiledFdtd runs the same model on it.
"""

import numpy as np

from pcbfield import line_cases, stackup
from pcbfield.fdtd_compiled import CompiledFdtd

board = stackup.load_stackup("examples/stackups/six_layer.yaml")
print(f"2D solver: Z0 = {stackup.line_impedance(board, 'se50_L1'):.2f} ohm")

# The same microstrip in a closed box, 15 times the height of its dielectric to each side and above.
section = stackup.line_section(board, "se50_L1", margin=15)
frequencies = np.array([1, 5, 10, 20]) * 1e9
run = line_cases.uniform_line(
    lambda model: CompiledFdtd(model, "cpu", np.float64),
    section,
    frequencies,
    finest=0.04e-3,  # m, the smallest cells across the line
    cap=100_000,  # time steps at most; the run stops when the pulse has left
)
fit = run.fits[0]
print(f"3D solver on {run.line_model.model.shape} points, {run.steps} steps, cells of 0.04 mm:")
for f, zc, eps_eff in zip(frequencies, fit.zc.real, fit.eps_eff_corrected.real, strict=True):
    print(f"  {f / 1e9:4.0f} GHz: Z0 = {zc:.2f} ohm, effective permittivity {eps_eff:.3f}")
print("The coarse cells across the line make this Z0 too low. The published results correct that")
print("with the 2D solver (design log, D-023).")
