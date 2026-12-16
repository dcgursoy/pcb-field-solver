"""The stated uncertainty of the via's published S (Phase 4), the results with it, and the figure.

Runs nothing: it reads S of every grid from the files of phase4_via.py --via, --refine and
--converge, and the Zc of the line at 80 um from those of --repeat80. T28 was run on two sets of
grids, and S on each set's finest grid gets an uncertainty u at every frequency, from the largest
|change| over the four entries of S:

- The published S, on cells of 20 um (--converge, design log D-035 and V-014): u = 2 d2, d2 the
  change from 40 to 20 um. For an error in proportion to the cell, and cells whose size falls by 1.5
  times, as under the traces (4 to 6 cells), the error left on the finer grid is twice the change.
  This rule was fixed before the runs. If the error fell only with the square root of the cell,
  4.45 d2 would be left, so u is an estimate, not a bound.
- The first published S, on cells of 40 um (--via, B-020): T28 missed its limit, and its grids do
  not refine all axes in every step. u is the sum of d2 of that set, from 56.6 to 40 um, which
  halves the y cells under the traces and leaves the x and z cells at the copper, and the change
  when only the x and z cells of the 56.6 um grid are about halved, to those at 20 um (--refine).
  These files are kept as they were published.

From u follow the ranges of |S11|, |S21| and |S22|, and to first order in u the uncertainty of the
power into the plane pairs, 2 (|S11| + |S21|) u, and of the delay, u / (omega |S21|). The peak of
Z(t) is computed from S of each grid, and its uncertainty from the changes of Z(t) by the same rule.

It writes results/phase4/via_converge_uncertainty.csv, _frequencies.csv and .md and
figures/phase4_via.png for the published S, and results/phase4/via_uncertainty.csv,
_frequencies.csv and .md for the first one.

Usage: uv run --no-sync python analysis/phase4_via_uncertainty.py
"""

import numpy as np
from output import BLUE, ORANGE, ROOT, plt, save_figure, write_csv
from phase3_validation import read_csv
from phase4_crosstalk import TEST_HEADER, Rows
from phase4_via import (
    BAND,
    OUT,
    TDR_AFTER,
    TDR_BEFORE,
    at,
    read_columns,
    read_s,
    tdr,
    z0_published,
)

from pcbfield import via3d
from pcbfield.transmission import renormalize

SHOWN = (0.25e9, 1e9, 5e9, 10e9, 20e9)  # Hz, the frequencies of the rows
CASES = {"return": "with return vias", "none": "without return vias"}
COLORS = {"return": BLUE, "none": ORANGE}
# The error left on the finer of two grids over the change between them, for an error in proportion
# to the cell and cells 1.5 times smaller: (1 / 1.5) / (1 - 1 / 1.5) = 2 (D-035).
LEFT_PER_CHANGE = 2
S11_FLOOR = -70  # dB, the bottom of the figure's |S11|


def change(s, s_other):
    """The largest |change| over the entries of S, at each frequency."""
    return np.max(abs(s - s_other), axis=(1, 2))


def db(value):
    return 20 * np.log10(value)


def change_rows(record, name, s):
    """What each step of refinement does to S."""
    steps = [
        ("56.6 to 40 um, all axes (d2 of T28)", "56.6um", ""),
        ("80 to 56.6 um, all axes (d1 of T28)", "80.0um", "56.6um"),
        ("56.6 um grid, y alone as at 40 um", "56.6um", "y40"),
        ("y alone as at 40 um, against all axes at 40 um", "y40", ""),
        ("56.6 um grid, y alone as at 20 um", "56.6um", "y20"),
        ("56.6 um grid, y alone from 40 to 20 um", "y40", "y20"),
        ("56.6 um grid, x and z alone as at 20 um", "56.6um", "xz20"),
    ]
    step_rows(record, name, s, steps)
    grids = [
        ("80.0um", "80 um"),
        ("56.6um", "56.6 um"),
        ("", "40 um"),
        ("y40", "56.6 um, y as at 40 um"),
        ("y20", "56.6 um, y as at 20 um"),
        ("xz20", "56.6 um, x and z as at 20 um"),
    ]
    s11_rows(record, name, s, grids)


def step_rows(record, name, s, steps):
    """The largest |change of S| of each step (label, grid before, grid after) that was run."""
    for label, before, after in steps:
        if before not in s or after not in s:
            continue  # without return vias there are fewer runs
        difference = abs(s[after] - s[before])
        n, i, j = np.unravel_index(np.argmax(difference), difference.shape)
        record.check("change", CASES[name], f"{label}: largest |change of S|", difference.max())
        record.check(
            "change",
            CASES[name],
            f"{label}: frequency, GHz; entry",
            f"{BAND[n] / 1e9:g}; S{i + 1}{j + 1}",
        )
        record.check("change", CASES[name], f"{label}: largest of S21", difference[:, 1, 0].max())


def s11_rows(record, name, s, grids):
    for grid, label in grids:
        if grid in s:
            shown = [f"{abs(s[grid][at(f), 0, 0]):.4f}" for f in SHOWN[2:]]
            record.check("S11", CASES[name], f"|S11| at 5; 10; 20 GHz, {label}", "; ".join(shown))


def converge_rows(record, name, s, u_first):
    """What each step of the second set of grids does to S, entry by entry.

    Also two checks of the uncertainties. One is u of the 40 um grid (u_first) against the change
    from 40 to 20 um, d2, and against the error that the rule of the 20 um grid gives for 40 um:
    the change plus what is left after it. The other is how S21 changes when only y is refined, 2
    to 4 to 6 cells under the traces. A first-order error gives a ratio of 3 there, the square root
    of the cell 2.26.
    """
    steps = [
        ("80 to 40 um, all axes (d1 of T28)", "80.0um", "40.0um"),
        ("40 to 20 um, all axes (d2 of T28)", "40.0um", ""),
    ]
    step_rows(record, name, s, steps)
    entry_rows(record, "change", CASES[name], "", s)
    share = change(s[""], s["40.0um"]) / u_first
    record.check(
        "change",
        CASES[name],
        "largest d2 / u of the 40 um grid (B-020), any frequency",
        share.max(),
    )
    error_share = (1 + LEFT_PER_CHANGE) * share
    record.check(
        "change",
        CASES[name],
        "error at 40 um by the rule of D-035, 3 d2, / u of the 40 um grid, largest; at 20 GHz",
        f"{error_share.max():.3g}; {error_share[at(20e9)]:.3g}",
    )
    record.check(
        "change",
        CASES[name],
        "share of the frequencies where 3 d2 is above u of the 40 um grid",
        np.mean(error_share > 1),
    )
    if "y20" in s:
        top = at(20e9)
        first = abs(s["y40"] - s["56.6um"])[top, 1, 0]
        second = abs(s["y20"] - s["y40"])[top, 1, 0]
        record.check(
            "change",
            CASES[name],
            "S21 at 20 GHz, y alone, 2 to 4; 4 to 6 cells under the trace; ratio",
            f"{first:.3g}; {second:.3g}; {first / second:.3g}",
        )
    s11_rows(record, name, s, [("80.0um", "80 um"), ("40.0um", "40 um"), ("", "20 um")])


def entry_rows(record, test, case, prefix, s):
    """d2, and with a grid of 80 um d1 and d2 / d1, of S11, S21 and S22 one by one.

    The largest change over the entries hides an entry whose change does not shrink. For these
    grids d2 / d1 is 0.33 for a first-order error and 0.58 for one that never settles (D-035).
    """
    d2 = abs(s[""] - s["40.0um"])
    d1 = abs(s["40.0um"] - s["80.0um"]) if "80.0um" in s else None
    for i, j in ((0, 0), (1, 0), (1, 1)):
        label = f"{prefix}S{i + 1}{j + 1}"
        for f in SHOWN:
            n = at(f)
            values, shown = "d2", f"{d2[n, i, j]:.4g}"
            if d1 is not None:
                values = "d1; d2; d2 / d1"
                shown = f"{d1[n, i, j]:.4g}; {shown}; {d2[n, i, j] / d1[n, i, j]:.3g}"
            record.check(test, case, f"{label} at {f / 1e9:g} GHz: {values}", shown)
        if d1 is not None:
            ratio = d2[:, i, j] / d1[:, i, j]
            record.check(
                test,
                case,
                f"{label}: smallest; largest d2 / d1 at any frequency",
                f"{ratio.min():.3g}; {ratio.max():.3g}",
            )
            grows = BAND[ratio >= 1] / 1e9
            shown = f"{grows.min():g} to {grows.max():g}" if len(grows) else "none"
            record.check(test, case, f"{label}: frequencies with d2 >= d1, GHz", shown)


def line_zc(results):
    """Zc of the L1 line in the via model at 1 GHz, from a results file of phase4_via.py."""
    _, rows = read_csv(OUT / results)
    return next(float(row[3]) for row in rows if row[2] == "Zc at 1 GHz, ohm")


def reference_rows(record, name, s, z0):
    """The steps of the second set with S on every grid referred to the same impedance, z0.

    S of a run is referred to the Zc of its own line, which the grid changes too. This is a report
    on where d2 comes from, not a T28: it takes Zc as real and the same at every frequency, its
    value at 1 GHz.
    """
    files = {"40.0um": "via.csv", "": "via_converge_return.csv"}
    if "80.0um" in s:
        files = {"80.0um": "via_repeat80.csv"} | files
    zc = {grid: line_zc(results) for grid, results in files.items()}
    fixed = {grid: renormalize(s[grid], zc[grid], z0) for grid in files}
    case = f"{CASES[name]}, not a test"
    sizes = "80; 40; 20" if "80.0um" in s else "40; 20"
    shown = "; ".join(f"{value:.6g}" for value in zc.values())
    record.check("reference", case, f"Zc of the line at 1 GHz, {sizes} um, ohm", shown)
    difference = abs(fixed[""] - fixed["40.0um"])
    n, i, j = np.unravel_index(np.argmax(difference), difference.shape)
    label = f"40 to 20 um, S referred to {z0:.5g} ohm on both"
    record.check("reference", case, f"{label}: largest |change of S|", difference.max())
    record.check(
        "reference",
        case,
        f"{label}: frequency, GHz; entry",
        f"{BAND[n] / 1e9:g}; S{i + 1}{j + 1}",
    )
    entry_rows(record, "reference", case, f"referred to {z0:.5g} ohm, ", fixed)


def result_rows(record, name, s, u, grid):
    """S on the finest grid of a set with its uncertainty u."""
    case = f"{CASES[name]}, {grid}, set F"
    power = via3d.plane_pair_power(s)
    delay = via3d.excess_delay(BAND, s[:, 1, 0])
    power_u = 2 * (abs(s[:, 0, 0]) + abs(s[:, 1, 0])) * u
    delay_u = u / (2 * np.pi * BAND * abs(s[:, 1, 0]))
    for f in SHOWN:
        n = at(f)
        ghz = f"{f / 1e9:g} GHz"
        record.check("result", case, f"uncertainty u of S, {ghz}", u[n])
        for label, value in (("S21", s[n, 1, 0]), ("S11", s[n, 0, 0]), ("S22", s[n, 1, 1])):
            size = abs(value)
            low = f"{db(size - u[n]):.4g}" if size > u[n] else "not resolved"
            record.check("result", case, f"|{label}| in dB, {ghz}", db(size))
            record.check(
                "result",
                case,
                f"|{label}| - u; |{label}| + u in dB, {ghz}",
                f"{low}; {db(size + u[n]):.4g}",
            )
        for label, value in (
            ("power into the plane pairs / incident", f"{power[n]:.3g} +- {power_u[n]:.2g}"),
            (
                "excess delay -angle(S21) / omega, ps",
                f"{delay[n] / 1e-12:.2f} +- {delay_u[n] / 1e-12:.2f}",
            ),
        ):
            record.check("result", case, f"{label}, {ghz}", value)
    for label, value in (("S11", s[:, 0, 0]), ("S22", s[:, 1, 1])):
        unresolved = BAND[abs(value) <= u]
        top = f"{unresolved.max() / 1e9:g}" if len(unresolved) else "none"
        record.check("result", case, f"highest frequency with |{label}| <= u, GHz", top)
    unresolved = BAND[power <= power_u]
    top = f"{unresolved.max() / 1e9:g}" if len(unresolved) else "none"
    record.check("result", case, "highest frequency with the power <= its uncertainty, GHz", top)
    return power_u


def tdr_rows(record, name, s, z0, grids, uncertainty):
    """The peak of Z(t) from S of every grid of grids, {grid: label}.

    uncertainty(waves) gives that of Z(t) on the finest grid, "", from Z(t) on every grid. Returns
    (t, Z(t) on the finest grid, its uncertainty).
    """
    waves = {}
    for grid, label in grids.items():
        if grid not in s:
            continue
        t, waves[grid], _ = tdr(s[grid], z0)
        after = (t >= 0) & (t < TDR_AFTER)
        peak = waves[grid][after].max()
        record.check("TDR", CASES[name], f"highest Z(t), {label}, ohm", peak)
        record.check("TDR", CASES[name], f"highest Z(t) - Z0, {label}, ohm", peak - z0)
    z_u = uncertainty(waves)
    k = np.argmax(np.where(after, waves[""], 0))
    record.check("TDR", CASES[name], "uncertainty of Z(t) at the published peak, ohm", z_u[k])
    record.check("TDR", CASES[name], "largest uncertainty of Z(t), ohm", z_u[after].max())
    return t, waves[""], z_u


def band_db(axis, f, size, u, color):
    """The range size +- u in dB; open downward where u reaches the size."""
    low, high = np.maximum(size - u, 1e-12), size + u
    axis.fill_between(f, db(low), db(high), color=color, alpha=0.25, linewidth=0)


def plot(cases, waves):
    """figures/phase4_via.png: |S21|, |S11|, the power into the plane pairs and the TDR."""
    figure, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(10, 7.5))
    f = BAND / 1e9
    for name, (s, u, power_u) in cases.items():
        color, label = COLORS[name], CASES[name]
        s11, s21, s22 = abs(s[:, 0, 0]), abs(s[:, 1, 0]), abs(s[:, 1, 1])
        a.plot(f, db(s21), color=color, label=label)
        band_db(a, f, s21, u, color)
        b.plot(f, db(s11), color=color, label=f"|S11|, {label}")
        b.plot(f, db(s22), color=color, linestyle="--", linewidth=1.2, label=f"|S22|, {label}")
        band_db(b, f, s11, u, color)
        power = via3d.plane_pair_power(s)
        c.plot(f, 100 * power, color=color, label=label)
        low, high = 100 * np.maximum(power - power_u, 0), 100 * (power + power_u)
        c.fill_between(f, low, high, color=color, alpha=0.25, linewidth=0)
        t, z, z_u = waves[name]
        shown = (t > -TDR_BEFORE) & (t < TDR_AFTER)
        t, z, z_u = t[shown] / 1e-12, z[shown], z_u[shown]
        d.plot(t, z, color=color, label=label)
        d.fill_between(t, z - z_u, z + z_u, color=color, alpha=0.25, linewidth=0)
    a.set_title("Through via L1 to L6, 20 um: |S21|")
    a.set_ylabel("|S21| in dB")
    b.set_title("Reflection from L1 (S11) and L6 (S22)")
    b.set_ylabel("dB")
    b.set_ylim(S11_FLOOR, 0)
    c.set_title("Power into the plane pairs, 1 - |S11|^2 - |S21|^2")
    c.set_ylabel("% of the incident power")
    for axis in (a, b, c):
        axis.set_xlabel("frequency in GHz")
    d.set_title("TDR from L1, 80 ps edge")
    d.set_xlabel("time from the via, round trip, in ps")
    d.set_ylabel("Z(t) in ohm")
    for axis in (a, b, c, d):
        axis.legend(fontsize=7)
    figure.supxlabel("bands: estimated uncertainty of the grid, on |S11| not |S22|", fontsize=8)
    save_figure(figure, "phase4_via.png")


def write(record, name, output):
    """The files of one set of grids: the rows, and the uncertainties per frequency."""
    write_csv(OUT / f"{name}.csv", TEST_HEADER, record.tests)
    rows = np.column_stack(list(output.values()))
    write_csv(
        OUT / f"{name}_frequencies.csv",
        list(output),
        [[f"{v:.6g}" for v in row] for row in rows],
    )
    path = OUT / f"{name}.md"
    header = ["Written by `analysis/phase4_via_uncertainty.py`.", ""]
    path.write_text("\n".join(header + record.table()) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")


def first_set(z0):
    """S at 40 um with u = d2 + the change by x and z alone (B-020). Returns u of each case."""
    record = Rows()
    columns = read_columns("via_frequencies.csv")
    refined = read_columns("via_refine_frequencies.csv")
    grids = {
        "80.0um": "80 um",
        "56.6um": "56.6 um",
        "": "40 um, published",
        "xz20": "56.6 um, x and z as at 20 um",
    }

    def z_uncertainty(waves):
        return abs(waves[""] - waves["56.6um"]) + abs(waves["xz20"] - waves["56.6um"])

    uncertainty, output = {}, {"frequency_ghz": BAND / 1e9}
    for name in CASES:
        s = {"": read_s(columns, name)}
        for source, finest in ((columns, ("80.0um", "56.6um")), (refined, ("y40", "y20", "xz20"))):
            for grid in finest:
                if f"{name}_s11_re_{grid}" in source:
                    s[grid] = read_s(source, name, grid)
        change_rows(record, name, s)
        d2 = change(s[""], s["56.6um"])
        d_xz = change(s["xz20"], s["56.6um"])
        u = d2 + d_xz
        power_u = result_rows(record, name, s[""], u, "40 um")
        tdr_rows(record, name, s, z0, grids, z_uncertainty)
        uncertainty[name] = u
        output |= {f"{name}_d2": d2, f"{name}_d_xz": d_xz, f"{name}_u": u}
        output |= {f"{name}_s22_db": db(abs(s[""][:, 1, 1])), f"{name}_power_u": power_u}
    write(record, "via_uncertainty", output)
    return uncertainty


def second_set(z0, u_first):
    """The published S, at 20 um, with u = 2 d2 (D-035), and the figure."""
    record = Rows()
    columns = read_columns("via_frequencies.csv")
    refined = read_columns("via_refine_frequencies.csv")
    grids = {"80.0um": "80 um", "40.0um": "40 um", "": "20 um, published"}

    def z_uncertainty(waves):
        return LEFT_PER_CHANGE * abs(waves[""] - waves["40.0um"])

    cases, waves, output = {}, {}, {"frequency_ghz": BAND / 1e9}
    for name in CASES:
        s = {"40.0um": read_s(columns, name)}
        s[""] = read_s(read_columns(f"via_converge_{name}_frequencies.csv"), name)
        if name == "return":
            s["80.0um"] = read_s(columns, name, "80.0um")
            s["56.6um"] = read_s(columns, name, "56.6um")
            s |= {grid: read_s(refined, name, grid) for grid in ("y40", "y20")}
        converge_rows(record, name, s, u_first[name])
        reference_rows(record, name, s, z0)
        d2 = change(s[""], s["40.0um"])
        u = LEFT_PER_CHANGE * d2
        power_u = result_rows(record, name, s[""], u, "20 um")
        cases[name] = (s[""], u, power_u)
        waves[name] = tdr_rows(record, name, s, z0, grids, z_uncertainty)
        if "80.0um" in s:
            output[f"{name}_d1"] = change(s["40.0um"], s["80.0um"])
        output |= {f"{name}_d2": d2, f"{name}_u": u}
        output |= {f"{name}_s22_db": db(abs(s[""][:, 1, 1])), f"{name}_power_u": power_u}
    write(record, "via_converge_uncertainty", output)
    plot(cases, waves)


def main():
    z0 = z0_published()
    second_set(z0, first_set(z0))


if __name__ == "__main__":
    main()
