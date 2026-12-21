"""Impedance of a microstrip and of a differential pair.

Run: uv run --no-sync python examples/impedance.py
"""

from pcbfield.cross_section import microstrip, stripline
from pcbfield.impedance import solve_line, solve_pair

# All lengths in mm. The relative permittivity of 4.2 is an assumption, typical of FR-4.
line = solve_line(microstrip(width=0.15, height=0.092, thickness=0.070, eps_r=4.2))
print(f"Microstrip:     Z0 = {line.z0:.2f} ohm, effective permittivity {line.eps_eff:.3f}")

pair = solve_pair(
    stripline(width=0.12, plane_distance=0.4, thickness=0.035, eps_r=4.2, spacing=0.2)
)
print(f"Stripline pair: Z_diff = {pair.z_differential:.2f} ohm, Z_common = {pair.z_common:.2f} ohm")
print(f"                Z_odd = {pair.odd.z0:.2f} ohm, Z_even = {pair.even.z0:.2f} ohm")
