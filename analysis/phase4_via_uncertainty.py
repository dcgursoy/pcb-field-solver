"""The stated uncertainty of the via's published S (Phase 4), the results with it, and the figure.

Runs nothing: it reads S of every grid from the files of phase4_via.py --via and --refine.

T28 missed its limit (design log, B-020), so S is published with an uncertainty. The grids of T28
do not refine all axes in every step, so d2 of T28 alone is not enough: from 56.6 to 40 um only the
y cells under the traces are halved, and the x and z cells at the copper stay as they are. The
uncertainty u at a frequency is the sum of two changes of S, each the largest |change| over its four
entries:

- d2 of T28, from 56.6 to 40 um: the y cells;
- the change when only the x and z cells of the 56.6 um grid are about halved, to those at 20 um.

Halving the cells changes a result by about the error that is left if the error shrinks in
proportion to the cell. The changes may partly cancel, so their sum is on the safe side; it is an
estimate, not a bound.

From u follow the ranges of |S11|, |S21| and |S22|, and to first order in u the uncertainty of the
power into the plane pairs, 2 (|S11| + |S21|) u, and of the delay, u / (omega |S21|). The peak of
Z(t) is computed from S of each grid, and its uncertainty is the sum of its two changes.

It writes results/phase4/via_uncertainty.csv, via_uncertainty_frequencies.csv,
via_uncertainty.md and figures/phase4_via.png.

Usage: uv run --no-sync python analysis/phase4_via_uncertainty.py
"""

import numpy as np
from output import BLUE, ORANGE, ROOT, plt, save_figure, write_csv
from phase3_validation import read_csv
from phase4_crosstalk import TEST_HEADER, Rows
from phase4_via import BAND, OUT, TDR_AFTER, TDR_BEFORE, at, tdr, z0_published

from pcbfield import via3d

SHOWN = (0.25e9, 1e9, 5e9, 10e9, 20e9)  # Hz, the frequencies of the rows
CASES = {"return": "with return vias", "none": "without return vias"}
COLORS = {"return": BLUE, "none": ORANGE}
S11_FLOOR = -70  # dB, the bottom of the figure's |S11|


def read_columns(name):
    header, rows = read_csv(OUT / name)
    return dict(zip(header, np.array(rows, dtype=float).T, strict=True))


def read_s(columns, name, grid=""):
    """S of a run from the columns that phase4_via.s_columns wrote; grid "" is the published one."""
    suffix = f"_{grid}" if grid else ""
    s = np.empty((len(BAND), 2, 2), dtype=complex)
    for i in (0, 1):
        for j in (0, 1):
            entry = f"{name}_s{i + 1}{j + 1}"
            s[:, i, j] = columns[f"{entry}_re{suffix}"] + 1j * columns[f"{entry}_im{suffix}"]
    return s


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
    for grid, label in (
        ("80.0um", "80 um"),
        ("56.6um", "56.6 um"),
        ("", "40 um"),
        ("y40", "56.6 um, y as at 40 um"),
        ("y20", "56.6 um, y as at 20 um"),
        ("xz20", "56.6 um, x and z as at 20 um"),
    ):
        if grid in s:
            shown = [f"{abs(s[grid][at(f), 0, 0]):.4f}" for f in SHOWN[2:]]
            record.check("S11", CASES[name], f"|S11| at 5; 10; 20 GHz, {label}", "; ".join(shown))


def result_rows(record, name, s, u):
    """The published S at 40 um with its uncertainty u."""
    case = f"{CASES[name]}, 40 um, set F"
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


def tdr_rows(record, name, s, z0):
    """The peak of Z(t) from S of every grid. Returns (t, Z(t) at 40 um, its uncertainty)."""
    waves = {}
    for grid, label in (
        ("80.0um", "80 um"),
        ("56.6um", "56.6 um"),
        ("", "40 um, published"),
        ("xz20", "56.6 um, x and z as at 20 um"),
    ):
        if grid not in s:
            continue
        t, waves[grid], _ = tdr(s[grid], z0)
        after = (t >= 0) & (t < TDR_AFTER)
        peak = waves[grid][after].max()
        record.check("TDR", CASES[name], f"highest Z(t), {label}, ohm", peak)
        record.check("TDR", CASES[name], f"highest Z(t) - Z0, {label}, ohm", peak - z0)
    z_u = abs(waves[""] - waves["56.6um"]) + abs(waves["xz20"] - waves["56.6um"])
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
    a.set_title("Through via L1 to L6, 40 um: |S21|")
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
    figure.supxlabel(
        "bands: stated uncertainty of the grid (B-020), on |S11| not |S22|", fontsize=8
    )
    save_figure(figure, "phase4_via.png")


def main():
    record = Rows()
    columns = read_columns("via_frequencies.csv")
    refined = read_columns("via_refine_frequencies.csv")
    z0 = z0_published()
    cases, waves, output = {}, {}, {"frequency_ghz": BAND / 1e9}
    for name in CASES:
        s = {"": read_s(columns, name)}
        for source, grids in ((columns, ("80.0um", "56.6um")), (refined, ("y40", "y20", "xz20"))):
            for grid in grids:
                if f"{name}_s11_re_{grid}" in source:
                    s[grid] = read_s(source, name, grid)
        change_rows(record, name, s)
        d2 = change(s[""], s["56.6um"])
        d_xz = change(s["xz20"], s["56.6um"])
        u = d2 + d_xz
        power_u = result_rows(record, name, s[""], u)
        cases[name] = (s[""], u, power_u)
        waves[name] = tdr_rows(record, name, s, z0)
        output |= {f"{name}_d2": d2, f"{name}_d_xz": d_xz, f"{name}_u": u}
        output |= {f"{name}_s22_db": db(abs(s[""][:, 1, 1])), f"{name}_power_u": power_u}
    write_csv(OUT / "via_uncertainty.csv", TEST_HEADER, record.tests)
    rows = np.column_stack(list(output.values()))
    write_csv(
        OUT / "via_uncertainty_frequencies.csv",
        list(output),
        [[f"{v:.6g}" for v in row] for row in rows],
    )
    path = OUT / "via_uncertainty.md"
    header = ["Written by `analysis/phase4_via_uncertainty.py`.", ""]
    path.write_text("\n".join(header + record.table()) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")
    plot(cases, waves)


if __name__ == "__main__":
    main()
