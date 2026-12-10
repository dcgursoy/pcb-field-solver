"""Impedance against trace width for a microstrip on a thin prepreg with 2 oz copper.

Writes figures/phase1_impedance_vs_width.png and results/phase1/impedance_vs_width.csv
"""

import numpy as np
from output import BLUE, ORANGE, RESULTS, plt, save_figure, write_csv

from pcbfield.cross_section import microstrip
from pcbfield.formulas import microstrip_hammerstad_jensen
from pcbfield.impedance import solve_line

HEIGHT = 0.092  # mm, the prepreg under the top layer of the example stackup
COPPER = 0.070  # mm, 2 oz
EPS_R = 4.2  # assumed, typical of FR-4 prepreg; not from a datasheet

if __name__ == "__main__":
    widths = np.array([0.08, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30, 0.35, 0.40])  # mm
    fine_widths = np.linspace(widths[0], widths[-1], 200)
    figure, axes = plt.subplots(figsize=(6.4, 4.2))
    rows = []
    for thickness, color, marker, name in (
        (0.0, BLUE, "o", "infinitely thin"),
        (COPPER, ORANGE, "s", "2 oz (70 µm)"),
    ):
        solver = [solve_line(microstrip(w, HEIGHT, thickness, EPS_R)).z0 for w in widths]

        def formula(w, thickness=thickness):
            return microstrip_hammerstad_jensen(w / HEIGHT, thickness / HEIGHT, EPS_R)[0]

        rows += [[thickness, w, z, formula(w)] for w, z in zip(widths, solver, strict=True)]
        axes.plot(fine_widths, [formula(w) for w in fine_widths], color=color, linewidth=1.2)
        axes.plot(widths, solver, marker, color=color, label=name)
    axes.plot([], [], color="black", linewidth=1.2, label="lines: Hammerstad-Jensen")
    axes.set_xlabel("trace width in mm")
    axes.set_ylabel("$Z_0$ in ohm")
    axes.set_ylim(bottom=0)
    axes.set_title(f"Microstrip, {HEIGHT} mm dielectric with $\\varepsilon_r$ = {EPS_R} (assumed)")
    axes.legend(title="Copper (markers: solver)", alignment="left")
    save_figure(figure, "phase1_impedance_vs_width.png")
    header = ["thickness_mm", "width_mm", "z0_solver", "z0_hammerstad_jensen"]
    write_csv(RESULTS / "phase1" / "impedance_vs_width.csv", header, rows)
