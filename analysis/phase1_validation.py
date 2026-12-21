"""Compare the 2D solver with published results: results/phase1/validation.csv and .md

Lengths are ratios: to the dielectric height for microstrips, to the plane distance for striplines.
"""

from output import RESULTS, ROOT, write_csv

from pcbfield import formulas
from pcbfield.cross_section import CrossSection, Rect, microstrip, stripline
from pcbfield.grid import make_grid
from pcbfield.impedance import error_order, extrapolate, mode_capacitances, solve_line, solve_pair
from pcbfield.laplace import EPS0

rows = []


def add(kind, geometry, quantity, reference, accuracy, computed, expected):
    """`accuracy` is the error quoted for the reference in %, 0 if exact, None if none is known."""
    rows.append([kind, geometry, quantity, reference, accuracy, computed, expected])
    print(f"{kind}, {geometry}, {quantity}: {100 * (computed / expected - 1):+.4f} %")


def square_coax():
    section = CrossSection(Rect(0, 4, 0, 4), (Rect(1, 3, 1, 3),), ())
    grid = make_grid(section)
    grids = [grid, grid.refined(), grid.refined().refined()]
    c = extrapolate(*(mode_capacitances(section, g)[0, 0] for g in grids), error_order(section))
    reference = formulas.SQUARE_COAX_HALF
    add("Square coax", "sides 1:2", "C/eps", "conformal mapping", 0, c / EPS0, reference)


def striplines():
    for w, eps_r in [(0.1, 1), (0.5, 1), (1, 1), (2, 4.2)]:
        z0 = solve_line(stripline(w, 1, 0, eps_r)).z0
        geometry = f"w={w} t=0 er={eps_r}"
        add("Stripline", geometry, "Z0", "Cohn 1954", 0, z0, formulas.stripline_exact(w, eps_r))

    for w, s, eps_r in [(0.5, 0.1, 1), (0.5, 0.5, 1), (0.35, 0.2, 4.2)]:
        pair = solve_pair(stripline(w, 1, 0, eps_r, spacing=s))
        z_even, z_odd = formulas.coupled_stripline_exact(w, s, eps_r)
        kind, geometry = "Stripline pair", f"w={w} s={s} t=0 er={eps_r}"
        add(kind, geometry, "Z_even", "Cohn 1955", 0, pair.even.z0, z_even)
        add(kind, geometry, "Z_odd", "Cohn 1955", 0, pair.odd.z0, z_odd)

    for w, t, eps_r in [(0.5, 0.05, 1), (0.5, 0.1, 4.2), (1, 0.2, 4.2), (2, 0.05, 1), (2, 0.2, 1)]:
        z0 = solve_line(stripline(w, 1, t, eps_r)).z0
        kind, geometry = "Thick stripline", f"w={w} t={t} er={eps_r}"
        wheeler = formulas.stripline_wheeler(w, t, eps_r)
        add(kind, geometry, "Z0", "Wheeler 1978", 0.5, z0, wheeler)
        # Cohn's formula takes the two edges as independent. Between the strip and a plane, h =
        # (1 - t) / 2 apart, the field evens out as exp(-pi x / h). Over the width of the strip that
        # is 4e-4 for w = 1, t = 0.2 and less for w = 2. For w = 1, t = 0, where it is 2e-3, the
        # formula is 0.010 % below the exact result, so here its error is well below that.
        if w >= 1:
            exact = formulas.stripline_wide_thick(w, t, eps_r)
            add(kind, geometry, "Z0", "Cohn 1955, wide strip", 0, z0, exact)


def microstrips():
    for w, t, eps_r in [
        (0.1, 0, 1),
        (1, 0, 1),
        (4, 0, 1),
        (0.5, 0, 4.2),
        (1, 0, 4.2),
        (2, 0, 4.2),
        (4, 0, 10.2),
        (1, 0.1, 4.2),
        (2, 0.1, 4.2),
        (1.5, 0.75, 4.2),
    ]:
        line = solve_line(microstrip(w, 1, t, eps_r))
        z0, eps_eff = formulas.microstrip_hammerstad_jensen(w, t, eps_r)
        kind = "Microstrip" if t == 0 else "Thick microstrip"
        geometry, reference = f"w={w} t={t} er={eps_r}", "Hammerstad-Jensen 1980"
        if t > 0:
            z0_accuracy = eps_accuracy = None
        else:
            # Z0 = Z_air / sqrt(eps_eff): 0.03 % for Z_air plus half of the 0.2 % for eps_eff.
            z0_accuracy, eps_accuracy = (0.03 if eps_r == 1 else 0.13), 0.2
        add(kind, geometry, "Z0", reference, z0_accuracy, line.z0, z0)
        if eps_r != 1:
            add(kind, geometry, "eps_eff", reference, eps_accuracy, line.eps_eff, eps_eff)

    for w, s, eps_r in [(1, 0.2, 4.2), (1, 1, 4.2), (2, 0.5, 4.2), (0.5, 3, 10.2)]:
        pair = solve_pair(microstrip(w, 1, 0, eps_r, spacing=s))
        even, odd = formulas.coupled_microstrip_kirschning_jansen(w, s, eps_r)
        kind, geometry = "Microstrip pair", f"w={w} s={s} t=0 er={eps_r}"
        reference = "Kirschning-Jansen 1984"
        add(kind, geometry, "Z_even", reference, 0.6, pair.even.z0, even[0])
        add(kind, geometry, "Z_odd", reference, 0.6, pair.odd.z0, odd[0])
        add(kind, geometry, "eps_even", reference, 0.7, pair.even.eps_eff, even[1])
        add(kind, geometry, "eps_odd", reference, 0.5, pair.odd.eps_eff, odd[1])


def quoted(accuracy):
    return {None: "not known", 0: "exact"}.get(accuracy, f"{accuracy} %")


def write_table():
    """All comparisons, and below them the largest difference for each reference."""
    lines = [
        "Written by `analysis/phase1_validation.py`. Lengths are relative to the dielectric height",
        "(microstrip) or the distance between the planes (stripline).",
        "",
        "| Line | Geometry | Quantity | Reference | Quoted error | Solver | Reference | Diff. |",
        "|---|---|---|---|---|---|---|---|",
    ]
    groups = {}
    for kind, geometry, quantity, reference, accuracy, computed, expected in rows:
        difference = 100 * (computed / expected - 1)
        lines.append(
            f"| {kind} | {geometry} | {quantity} | {reference} | {quoted(accuracy)} "
            f"| {computed:.4f} | {expected:.4f} | {difference:+.4f} % |"
        )
        symbol = quantity.split("_")[0].replace("Z0", "Z")
        groups.setdefault((kind, symbol, reference), []).append((abs(difference), accuracy))

    lines += [
        "",
        "| Line | Quantity | Reference | Quoted error | Comparisons | Largest difference |",
        "|---|---|---|---|---|---|",
    ]
    for (kind, symbol, reference), entries in groups.items():
        accuracies = dict.fromkeys(quoted(accuracy) for _, accuracy in entries)
        largest = max(difference for difference, _ in entries)
        lines.append(
            f"| {kind} | {symbol} | {reference} | {' / '.join(accuracies)} "
            f"| {len(entries)} | {f'{largest:.4f}' if largest >= 1e-4 else '< 0.0001'} % |"
        )
    path = RESULTS / "phase1" / "validation.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    square_coax()
    striplines()
    microstrips()
    header = ["line", "geometry", "quantity", "reference", "quoted_error_percent"]
    write_csv(RESULTS / "phase1" / "validation.csv", [*header, "solver", "reference_value"], rows)
    write_table()
