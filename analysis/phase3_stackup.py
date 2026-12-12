"""Design the widths of the lines of the example board and write them into its stackup file.

For each line of examples/stackups/six_layer.yaml, brentq finds the width at which Phase 1's
extrapolated solve gives the target impedance: Z0 for a trace, 2 Z_odd for a pair
(stackup.design_width). The width is rounded to 1 um and the line is solved again at the rounded
width; that impedance is the one published, and it must be within 0.5 ohm of the target (design
log, D-022). The widths are written into the YAML file in mm, leaving its comments alone.

Writes examples/stackups/six_layer.yaml (the widths only) and results/phase3/stackup.md, which
also lists the assumptions of the stackup. Takes about 10 seconds.
"""

from output import RESULTS, ROOT

from pcbfield.impedance import solve_line, solve_pair
from pcbfield.stackup import (
    MM,
    design_width,
    line_section,
    load_stackup,
    round_width,
    set_widths,
    target_impedance,
)

STACKUP = ROOT / "examples" / "stackups" / "six_layer.yaml"
TOLERANCE = 0.5  # ohm, the largest |Z - target| at the rounded width


def solve(stackup, line, width):
    """The impedance the target refers to, eps_eff of that mode, and the quantity's name."""
    section = line_section(stackup, line.name, width=width)
    if line.spacing is None:
        result = solve_line(section)
        return result.z0, result.eps_eff, "Z0"
    result = solve_pair(section)
    return result.z_differential, result.odd.eps_eff, "Z_diff (odd mode)"


def write_table(stackup, rows):
    path = RESULTS / "phase3" / "stackup.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"Written by `analysis/phase3_stackup.py` from `{STACKUP.relative_to(ROOT).as_posix()}`"
        f" ({stackup.name}).",
        "Impedances from Phase 1's extrapolated Laplace solve, in the default box of",
        "`stackup.line_section`, at the width rounded to 1 µm.",
        "",
        "| Line | Layer | Quantity | Target (ohm) | Width before rounding (mm) | Width (mm) |"
        " Impedance (ohm) | Impedance - target (ohm) | eps_eff |",
        "|---|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        "Assumptions of the stackup:",
        "",
        *[f"- {text}" for text in stackup.assumptions],
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    stackup = load_stackup(STACKUP)
    widths, rows = {}, []
    for line in stackup.lines:
        target = target_impedance(line)
        exact = design_width(stackup, line.name)
        width = round_width(exact)
        z, eps_eff, quantity = solve(stackup, line, width)
        if abs(z - target) > TOLERANCE:
            raise SystemExit(f"{line.name}: {z:.4f} ohm at {width / MM:.3f} mm, target {target}")
        widths[line.name] = width
        rows.append(
            f"| {line.name} | {line.layer} | {quantity} | {target:g} | {exact / MM:.5f} |"
            f" {width / MM:.3f} | {z:.4f} | {z - target:+.4f} | {eps_eff:.4f} |"
        )
        print(rows[-1])

    STACKUP.write_text(set_widths(STACKUP.read_text(encoding="utf-8"), widths), encoding="utf-8")
    written = load_stackup(STACKUP)
    for name, width in widths.items():  # the file must now read back with these widths
        assert abs(written.line(name).width - width) < 1e-12, name
    print(f"wrote {STACKUP}")
    write_table(stackup, rows)
