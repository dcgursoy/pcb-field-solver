"""Validate the FDTD solver: results/phase2/*.csv, summary.md and figures/phase2_validation.png

Runs the cases of pcbfield.fdtd_cases with the NumPy solver. Only the absorbing layers are studied
with the C++ solver, which gives the same numbers faster. It needs a build with PCBFIELD_CUDA=ON.
All of it takes about 20 minutes on a laptop with 8 cores.
"""

import numpy as np
from output import AQUA, BLUE, GRAY, ORANGE, RESULTS, ROOT, plt, save_figure, write_csv

from pcbfield import fdtd_cases, fdtd_model, fdtd_theory
from pcbfield.fdtd_compiled import CompiledFdtd
from pcbfield.fdtd_model import C0, FdtdModel
from pcbfield.fdtd_numpy import NumpyFdtd

MM = 1e-3
OUT = RESULTS / "phase2"
summary = []


def add(test, reference, limit, result):
    summary.append(f"| {test} | {reference} | {limit} | {result} |")
    print(summary[-1])


def cpp_solver(model):
    return CompiledFdtd(model, "cpu", np.float64)


def percent(values):
    return f"{100 * np.abs(values).max():.2g} %"


def plane_wave():
    """Speed at 10 to 100 cells per wavelength, against c and against the dispersion relation."""
    cells = np.array([100, 80, 60, 40, 30, 20, 15, 10])
    frequencies = C0 / (cells * MM)
    speed, _ = fdtd_cases.plane_wave_speed(NumpyFdtd, frequencies)
    wavelength_in_cells = speed / frequencies / MM  # on the grid, where waves are slower
    theory = np.array(
        [fdtd_theory.yee_phase_velocity(n, (1, 0, 0), courant=0.99) for n in wavelength_in_cells]
    )
    rows = np.column_stack([cells, frequencies, speed / C0, theory])
    header = ["cells_per_free_space_wavelength", "frequency_hz", "speed_over_c", "yee_theory"]
    write_csv(OUT / "plane_wave.csv", header, rows)
    fine = cells >= 40
    add(
        "Plane wave, speed, 40 to 100 cells per wavelength",
        "speed of light",
        "0.1 %",
        percent(speed[fine] / C0 - 1),
    )
    add(
        "Plane wave, speed, 10 to 100 cells per wavelength",
        "Yee dispersion relation",
        "0.1 %",
        percent(speed / C0 / theory - 1),
    )
    return wavelength_in_cells, speed / C0


def dispersion():
    """Standing waves in cavities, which are sums of plane waves in known directions."""
    rows = []
    for mode in [(1, 1, 0), (2, 1, 0), (3, 3, 0), (4, 1, 0), (5, 3, 0), (2, 2, 2), (3, 2, 1)]:
        cells = (12, 12, 12)
        size = np.full(3, MM)
        measured, theory = fdtd_cases.cavity_mode_frequency(NumpyFdtd, cells, size, mode)
        exact = fdtd_theory.cavity_frequency(mode, 12 * size)
        cells_per_wavelength = C0 / exact / MM
        rows.append([*mode, cells_per_wavelength, measured / exact, theory / exact])
    header = ["m", "n", "p", "cells_per_wavelength", "speed_over_c", "yee_theory"]
    write_csv(OUT / "dispersion.csv", header, rows)
    rows = np.array(rows)
    add(
        "Standing waves of 7 modes, 4 to 17 cells per wavelength",
        "Yee dispersion relation",
        "1e-9 %",
        percent(rows[:, 4] / rows[:, 5] - 1),
    )
    return rows


def resonances():
    """The eight lowest modes of a cavity on three grids."""
    size = (30 * MM, 24 * MM, 18 * MM)
    candidates = [(m, n, p) for m in range(4) for n in range(4) for p in range(4)]
    modes = [mode for mode in candidates if fdtd_theory.cavity_mode_exists(mode)]
    modes = sorted(modes, key=lambda mode: fdtd_theory.cavity_frequency(mode, size))[:8]
    errors, grid_errors = [], []
    for refinement in (1, 2, 4):
        cells = tuple(refinement * n for n in (10, 8, 6))
        measured, expected, on_grid = fdtd_cases.cavity_resonances(
            NumpyFdtd, size, cells, modes, steps=5000 * refinement
        )
        errors.append(measured / expected - 1)
        grid_errors.append(measured / on_grid - 1)
    rows = [
        [*mode, frequency, *error]
        for mode, frequency, error in zip(modes, expected, np.array(errors).T, strict=True)
    ]
    header = ["m", "n", "p", "frequency_hz", "error_3_mm", "error_1.5_mm", "error_0.75_mm"]
    write_csv(OUT / "cavity.csv", header, rows)
    for error, cell, limit in zip(
        errors, ("3", "1.5", "0.75"), ("2 %", "0.5 %", "0.2 %"), strict=True
    ):
        test = f"Cavity 30 x 24 x 18 mm, 8 lowest modes, {cell} mm cells"
        add(test, "analytical frequencies", limit, percent(error))
    add("The same on all three grids", "Yee dispersion relation", "0.001 %", percent(grid_errors))
    return errors


def filled_cavity():
    rows = []
    for parallel in (True, False):
        expected = fdtd_theory.filled_cavity_frequency(20 * MM, 12 * MM, 4 * MM, 4.2, parallel)
        for refinement in (1, 2, 4):
            measured = fdtd_cases.filled_cavity_resonance(NumpyFdtd, refinement, expected, parallel)
            rows.append([parallel, 1 / refinement, expected, measured, measured / expected - 1])
        direction = "parallel to" if parallel else "crossing"
        add(
            f"Cavity with a dielectric, E {direction} its surface, 0.25 mm cells",
            "analytical (transcendental equation)",
            "0.1 %",
            percent(rows[-1][-1]),
        )
    header = ["e_parallel_to_surface", "cell_mm", "expected_hz", "measured_hz", "error"]
    write_csv(OUT / "filled_cavity.csv", header, rows)
    return rows


def db(ratio):
    return 20 * np.log10(ratio)


def absorbing_layers():
    """Reflection of pulses from a point source and of plane waves, for several layers."""
    fast, slow = 35e9, 35e9 / 4
    # The walls of this cube are too far away to matter until the pulse has passed. What a layer
    # sends back lasts much longer.
    large = {f: fdtd_cases.radiated_signal(cpp_solver, 125, "pec", 0, 400, f) for f in (fast, slow)}

    def point_source(layer, bandwidth, steps=4000):
        """Largest reflection seen by the two probes. The space inside of the layers is the same."""
        small = fdtd_cases.radiated_signal(cpp_solver, 10 + layer, "cpml", layer, steps, bandwidth)
        return fdtd_cases.reflection_db(small, large[bandwidth]).max()

    def plane_wave(widths, frequencies, layer=10):
        lines = np.append(0, np.cumsum(widths)), *(np.arange(30) * widths[0],) * 2
        model = FdtdModel(*lines, boundaries="cpml", pml_cells=layer)
        return db(np.array([fdtd_theory.cpml_reflection(model, f) for f in frequencies]))

    frequencies = np.geomspace(0.05e9, 30e9, 25)
    uniform = np.full(40, MM)
    rows = []
    for n in (4, 6, 8, 10, 14):
        worst = plane_wave(uniform, frequencies, n).max()
        rows.append([n, point_source(n, fast), point_source(n, slow), worst])
        print(*rows[-1])
    header = ["layer_cells", "fast_pulse_db", "slow_pulse_db", "worst_plane_wave_db"]
    write_csv(OUT / "cpml_thickness.csv", header, rows)

    # Still slower pulses. For a source this close, they are mostly near field.
    rows = []
    for layer in (10, 14, 20):
        for bandwidth in (slow, slow / 2, slow / 4, slow / 8, slow / 16):
            steps = int(8000 * max(1, slow / bandwidth / 4))
            ez, e = fdtd_cases.left_after_pulse_db(cpp_solver, layer, bandwidth, steps)
            rows.append([layer, bandwidth, ez, e])
            print(*rows[-1])
    header = ["layer_cells", "pulse_bandwidth_hz", "relative_to_ez_db", "relative_to_whole_e_db"]
    write_csv(OUT / "cpml_slow_pulses.csv", header, rows)

    chosen = fdtd_model.CPML_ALPHA
    curves, rows = {}, []
    for alpha in (0.0, 0.01, chosen, 0.1, 1.0):
        fdtd_model.CPML_ALPHA = alpha
        curves[alpha] = plane_wave(uniform, frequencies)
        rows.append([alpha, point_source(10, fast), point_source(10, slow), curves[alpha].max()])
        print(*rows[-1])
    fdtd_model.CPML_ALPHA = chosen
    header = ["alpha", "fast_pulse_db", "slow_pulse_db", "worst_plane_wave_db"]
    write_csv(OUT / "cpml_alpha.csv", header, rows)

    simulated = db(fdtd_cases.plane_wave_reflection(cpp_solver, frequencies, steps=40000))
    header = ["frequency_hz", "simulated_db", *(f"theory_alpha_{alpha}_db" for alpha in curves)]
    table = np.column_stack([frequencies, simulated, *curves.values()])
    write_csv(OUT / "cpml_plane_wave.csv", header, table)

    # The lowest frequency a layer is good for depends on its thickness.
    rows = []
    many = np.geomspace(1e6, 10e9, 2000)
    for cell in (1.0, 0.5, 0.2, 0.1):
        reflection = plane_wave(np.full(40, cell * MM), many)
        rows.append([cell, 10 * cell, many[reflection > -40].max()])
        print(*rows[-1])
    header = ["cell_mm", "layer_mm", "lowest_frequency_below_minus_40_db_hz"]
    write_csv(OUT / "cpml_lowest_frequency.csv", header, rows)

    # Cells that change their width inside of the layer, at frequencies that all of them resolve.
    rows = []
    for name, ratio in (("equal", 1), ("growing by 1.2", 1.2), ("shrinking by 1.2", 1 / 1.2)):
        widths = np.append(np.full(30, MM), MM * ratio ** np.arange(1, 11))
        rows.append([name, *plane_wave(widths, (1e9, 4e9))])
        print(*rows[-1])
    write_csv(
        OUT / "cpml_uneven_cells.csv", ["cells_in_the_layer", "at_1_ghz_db", "at_4_ghz_db"], rows
    )

    layer = "CPML of 10 cells of 1 mm"
    for bandwidth in (fast, slow):
        result = f"{point_source(10, bandwidth):.0f} dB"
        test = f"{layer}, {bandwidth / 1e9:.3g} GHz pulse from a point source 10 mm away"
        add(test, "grid without reflections", "-40 dB", result)
    # Not the simulated value: even that long run shows too little reflection of the slowest waves.
    result = f"{curves[chosen].max():.0f} dB"
    test = f"{layer}, plane wave, 50 MHz to 30 GHz"
    add(test, "computed from the update equations", "-40 dB", result)
    return frequencies, simulated, curves, chosen


def plot(wave, standing, cavity_errors, filled, cpml):
    figure, (a, b, c) = plt.subplots(1, 3, figsize=(13, 4.2))

    n = np.linspace(3.5, 100, 400)
    for direction, style, name in (((1, 0, 0), "-", "along x"), ((1, 1, 1), "--", "diagonal")):
        speed = [fdtd_theory.yee_phase_velocity(value, direction, 0.99) for value in n]
        a.semilogx(n, speed, style, color=GRAY, linewidth=1.2, label=f"theory, {name}")
    a.semilogx(*wave, "o", color=BLUE, label="plane wave along x")
    a.semilogx(standing[:, 3], standing[:, 4], "s", color=ORANGE, label="standing waves, 7 modes")
    a.semilogx(standing[:, 3], standing[:, 5], "+", color="black", label="theory for these")
    a.set_xlabel("cells per wavelength")
    a.set_ylabel("wave speed / speed of light")
    a.set_title("Numerical dispersion")
    a.legend(fontsize=8)

    cells = np.array([3, 1.5, 0.75])
    b.loglog(cells, [np.abs(e).max() for e in cavity_errors], "o", color=BLUE, label="empty cavity")
    for parallel, color, marker in ((True, ORANGE, "s"), (False, AQUA, "^")):
        points = [(row[1], abs(row[4])) for row in filled if row[0] == parallel]
        name = "parallel to" if parallel else "crossing"
        b.loglog(
            *zip(*points, strict=True), marker, color=color, label=f"dielectric, E {name} surface"
        )
        x, y = np.array(points).T
        b.loglog(x, y[-1] * (x / x[-1]) ** 2, "--", color=GRAY, linewidth=1, zorder=1)
    last = np.abs(cavity_errors[-1]).max()
    b.loglog(
        cells, last * (cells / cells[-1]) ** 2, "--", color=GRAY, linewidth=1, label="cell size²"
    )
    b.set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    b.minorticks_off()
    b.set_xlabel("cell size in mm")
    b.set_ylabel("relative error of the frequency")
    b.set_title("Cavity resonances")
    b.legend(fontsize=8)

    frequencies, simulated, curves, chosen = cpml
    c.semilogx(frequencies / 1e9, simulated, "o", color=BLUE, label=f"α = {chosen}, simulated")
    for alpha, color, style in ((chosen, BLUE, "-"), (1.0, ORANGE, "--")):
        name = f"α = {alpha}, theory"
        c.semilogx(frequencies / 1e9, curves[alpha], style, color=color, label=name)
    c.axhline(-40, color=GRAY, linewidth=1, linestyle=":")
    c.text(30, -39, "required", ha="right", va="bottom", fontsize=8, color=GRAY)
    c.set_xlabel("frequency in GHz")
    c.set_ylabel("reflection in dB")
    c.set_title("Absorbing layer, 10 cells of 1 mm")
    c.legend(fontsize=8)
    save_figure(figure, "phase2_validation.png")


if __name__ == "__main__":
    wave = plane_wave()
    standing = dispersion()
    cavity_errors = resonances()
    filled = filled_cavity()
    cpml = absorbing_layers()
    plot(wave, standing, cavity_errors, filled, cpml)
    head = ["Written by `analysis/phase2_validation.py`.", ""]
    head += ["| Test | Reference | Limit | Largest error |", "|---|---|---|---|"]
    path = OUT / "summary.md"
    path.write_text("\n".join(head + summary) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")
