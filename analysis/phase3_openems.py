"""Cross-check of the lines of Phase 3 with openEMS: tests T13, T13p and T14 of the validation plan.

Two cases of the example board (examples/stackups/six_layer.yaml), each run on the same mesh by the
C++ CPU solver in double precision and by openEMS v0.37.0 (single precision, its default):

- SL: a 50 ohm stripline on L3, uniform. The board has only a pair on L3; the width of a single
  trace is designed as the board's lines are (stackup.design_width, rounded to 1 um, D-022). Its box
  is ground 1 b to the left and right of the trace instead of Phase 1's 5 b: openEMS's port
  excites the line under the trace only, which also excites modes of the box, and with sides at
  5 b line3d.box_cutoff puts them inside the band (a report row gives the number).
- MS: the 50 ohm microstrip on L1 in a box with electric walls 15 heights away (D-025), with a
  wider piece of the trace, 5 mm long, as the device: two runs, one per port, give S.

The planes of every port start 12 mm from the source and from the device (line_cases.REFERENCE_GAP),
so that the near field of openEMS's port, which is not the line's mode, has died out there too.
Our solver runs the half model with its mode source; openEMS the full model with its own MSLPort.

openEMS's records are evaluated in two ways (design log, D-026):

- strict (T13): transmission.fit_port on openEMS's raw probe records, with openEMS's time step;
- native (T14): openEMS's own MSLPort.CalcPort, its line impedance, beta and waves.

T13p checks the preconditions: the mesh openEMS reads back from its XML file equals the case, the
fit of the matched stripline gives a real Zc, and the records end quiet.

It writes results/phase3/openems.csv (a row per measure, with its limit), openems_frequencies.csv
and openems_runs.csv (steps and times), and results/phase3/openems.md. The limits were fixed before
the runs (plan of Phase 3, section 10); a miss is reported as FAIL, never passed with a wider limit.

Usage: uv run --no-sync python analysis/phase3_openems.py [WORK_DIR]

openEMS writes its records to WORK_DIR, by default ~/.cache/pcbfield-openems, which should be on a
Linux file system: on the Windows drive of WSL, openEMS spent most of its time writing them.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from example_board import BOARD, board_stackup, se50_l3_width
from output import RESULTS, write_csv

from pcbfield import line3d, line_cases, openems_export, stackup
from pcbfield.fdtd_compiled import CompiledFdtd
from pcbfield.fdtd_model import C0
from pcbfield.transmission import s_from_runs

MM = 1e-3
OUT = RESULTS / "phase3"
FREQUENCIES = np.arange(1, 20.001, 0.25) * 1e9  # the band of Phase 3
CAP = 400000  # steps of our solver; a run that is not quiet by then raises
G = 0.02 * MM  # the finest cell across the line, as in the validation
FINE_GROWTH = 1.08  # for the stripline on L3, as for the pair on L3 (D-024)
GAP = line_cases.REFERENCE_GAP  # 12 mm from the source and from the device to the planes
SL_MARGIN = 1  # b to the left and right of the trace
MS_MARGIN = 15  # h, the smallest box for the board's microstrips (D-025)
WIDE_LENGTH = 5 * MM
QUIET_CHUNK = 2000  # steps, the chunk of line3d.run_until_quiet

LIMITS = {  # fixed before the runs (plan of Phase 3, section 10)
    "T13 SL Zc": 1e-3,
    "T13 SL eps_eff": 5e-4,
    "T13 MS Zc": 2e-3,
    "T13 MS eps_eff": 1e-3,
    "T13 step S": 0.005,
    "T13p Im Zc": 1e-3,
    # A record has to end ten times below the smallest limit it serves (design log, B-015).
    "T13p quiet": 5e-5,
    "T14 Zc": 1e-2,
    "T14 eps_eff": 5e-3,
    "T14 step S": 0.02,
    "T14 S21 degrees": 2.0,
}
TEST_HEADER = ["test", "case", "measure", "measured", "limit", "result"]
RUN_HEADER = ["run", "solver", "precision", "cells", "steps", "dt_s", "solver_s"]


class TimedSolver:
    """The C++ CPU solver in double precision, with the time and the number of its steps."""

    def __init__(self, model):
        self.solver = CompiledFdtd(model, "cpu", np.float64)
        self.cells, self.dt = model.cells, model.dt
        self.seconds, self.steps = 0.0, 0

    def run(self, steps):
        start = time.perf_counter()
        self.solver.run(steps)
        self.seconds += time.perf_counter() - start
        self.steps += steps

    def probe(self, name):
        return self.solver.probe(name)


class Record:
    """The rows of the tests and of the runs."""

    def __init__(self, frequencies=FREQUENCIES):
        self.tests, self.runs = [], []
        self.columns = {"frequency_ghz": frequencies / 1e9}

    def solver(self, run):
        def make(model):
            timed = TimedSolver(model)
            self.runs.append((run, timed))
            return timed

        return make

    def check(self, test, case, measure, measured, limit=None, passed=None):
        """A row with a measure. With a limit it passes if measured <= limit, or if `passed`."""
        if limit is None:
            result = "report"
        else:
            result = "pass" if (measured <= limit if passed is None else passed) else "FAIL"
        shown = [
            "" if m is None else m if isinstance(m, str) else f"{m:.3g}" for m in (measured, limit)
        ]
        self.tests.append([test, case, measure, *shown, result])
        print(" | ".join(self.tests[-1]), flush=True)


def power_source():
    """ "AC" or "battery" as WSL sees it; on battery the laptop runs slower (design log, V-008)."""
    states = [p.read_text().strip() for p in Path("/sys/class/power_supply").glob("AC*/online")]
    if not states:
        return "unknown"
    return "AC" if "1" in states else "battery"


def run_openems(record, name, line_model, ports, *, sources, excite, work, **case_options):
    """Write the case, run it in openEMS, record its run; returns the folder of its results."""
    case = openems_export.case(
        line_model, ports, FREQUENCIES, sources=sources, excite=excite, name=name, **case_options
    )
    return run_case(record, "T13p", name, case, work)


def run_case(record, test, name, case, work):
    """Run a case in openEMS and check its mesh and that its records end quiet; returns the folder
    of its results. The rows get the name of the test. analysis/phase4_openems.py uses it too."""
    folder = Path(work) / name
    openems_export.write_case(folder / "case.json", case)
    openems_export.run_case(folder / "case.json", folder / "out")
    info = openems_export.read_json(folder / "out" / "run.json")
    record.runs.append((name, info))
    mesh = openems_export.read_json(folder / "out" / "mesh.json")
    same = all(mesh[axis] == case["mesh"][axis] for axis in "xyz")
    record.check(
        test,
        name,
        "mesh openEMS was set up with equals the case",
        "yes" if same else "no",
        "exact",
        passed=same,
    )
    from_xml = openems_export.read_json(folder / "out" / "mesh_xml.json")
    difference = max(
        np.max(abs(np.subtract(from_xml[axis], case["mesh"][axis]))) / np.max(case["mesh"][axis])
        for axis in "xyz"
    )
    record.check(
        test, name, "mesh read back from an XML file of 15 digits, largest difference", difference
    )
    tails = []
    for probe in case["probes"]:
        _, value = openems_export.read_probe(folder / "out" / "sim" / probe["name"])
        tails.append(np.max(abs(value[-QUIET_CHUNK:])) / np.max(abs(value)))
    record.check(
        test,
        name,
        f"largest |value| in the last {QUIET_CHUNK} steps / peak",
        max(tails),
        LIMITS["T13p quiet"],
    )
    return folder / "out"


def relative(a, b):
    return np.max(abs(a / b - 1))


def native_eps_eff(port, frequencies):
    """eps_eff from openEMS's own beta: (c beta / omega)^2, with the dispersion of its grid."""
    return (C0 * port["beta"].real / (2 * np.pi * frequencies)) ** 2


def stripline_case(record, work):
    stack = board_stackup()
    width = se50_l3_width(stack)
    impedance = stackup.line_impedance(stack, "se50_L3", width)
    case = "SL, 50 ohm on L3"
    record.check("setup", case, "width, mm (stackup.design_width, rounded)", width / MM)
    record.check("setup", case, "Z0 of Phase 1 at the width, ohm", impedance)
    section = stackup.line_section(stack, "se50_L3", width=width, margin=SL_MARGIN)
    record.check("setup", case, "estimated box cutoff, GHz", line3d.box_cutoff(section) / 1e9)
    phase1_box = stackup.line_section(stack, "se50_L3", width=width, margin=5)
    record.check(
        "setup",
        case,
        "estimated box cutoff with sides at 5 b, GHz",
        line3d.box_cutoff(phase1_box) / 1e9,
    )

    ours = line_cases.uniform_line(
        record.solver("SL"),
        section,
        FREQUENCIES,
        finest=G,
        cap=CAP,
        gaps=(GAP,),
        growth=FINE_GROWTH,
    )
    (fit,) = ours.fits
    source = line_cases.PML_CELLS + line_cases.GAP_CELLS
    out = run_openems(
        record, "SL", ours.line_model, ours.ports, sources=(source,), excite=0, work=work
    )
    strict = openems_export.fit_records(out / "sim", ours.ports[0], FREQUENCIES)
    zc, eps = abs(strict.zc / fit.zc - 1), abs(strict.eps_eff_corrected / fit.eps_eff_corrected - 1)
    record.check("T13", case, "strict, Zc against ours", zc.max(), LIMITS["T13 SL Zc"])
    record.check(
        "T13", case, "strict, eps_eff_corr against ours", eps.max(), LIMITS["T13 SL eps_eff"]
    )
    record.check(
        "T13p",
        case,
        "strict, |Im Zc / Re Zc|",
        np.max(abs(strict.zc.imag / strict.zc.real)),
        LIMITS["T13p Im Zc"],
    )
    record.check("T13", case, "strict, largest residual", np.max(residual(strict)))
    record.check(
        "T13", case, "ours, Zc at 1 and 20 GHz, ohm", f"{fit.zc[0].real:.4f}, {fit.zc[-1].real:.4f}"
    )

    _, (native,) = openems_export.native_results(out)
    zc_n = abs(native["zc"] / fit.zc - 1)
    eps_n = abs(native_eps_eff(native, FREQUENCIES) / fit.eps_eff_corrected - 1)
    record.check("T14", case, "native, Zc against ours", zc_n.max(), LIMITS["T14 Zc"])
    record.check("T14", case, "native, eps_eff against ours", eps_n.max(), LIMITS["T14 eps_eff"])
    for name, values in (
        ("sl_zc_strict", zc),
        ("sl_eps_strict", eps),
        ("sl_zc_native", zc_n),
        ("sl_eps_native", eps_n),
    ):
        record.columns[name] = values


def residual(fit):
    return np.maximum(fit.residual_v, fit.residual_i)


def microstrip_case(record, work):
    stack = stackup.load_stackup(BOARD)
    section = stackup.line_section(stack, "se50_L1", margin=MS_MARGIN)
    case = f"MS, 50 ohm on L1, box at {MS_MARGIN} h"
    short = line3d.extrude(section, 21, finest=G, f_max=FREQUENCIES[-1], symmetry="even")
    (trace,) = section.signals
    half_width = line_cases.wide_trace_half_width(short, 2 * trace.x1)
    record.check("setup", case, "width of the device, mm", 2 * half_width / MM)

    def build(excite):
        return line_cases.wide_trace_model(
            section,
            FREQUENCIES,
            half_width=half_width,
            length=WIDE_LENGTH,
            finest=G,
            excite=excite,
            gap=GAP,
            device_gap=GAP,
        )

    names = iter(("MS0", "MS1"))  # run j excites port j

    def make_solver(model):
        return record.solver(next(names))(model)

    ours = line_cases.two_port(make_solver, build, FREQUENCIES, cap=CAP)
    faces = ours.faces
    z = ours.runs[0].line_model.model.lines[2]
    device = ((-half_width, half_width), (trace.y0, trace.y1), (z[faces[0]], z[faces[1]]))
    strict_runs, native_dirs = [], []
    for excite, run in enumerate(ours.runs):
        sources = (
            run.ports[0].planes[0] - round(GAP / line3d.DZ),
            run.ports[1].planes[-1] + round(GAP / line3d.DZ),
        )
        out = run_openems(
            record,
            f"MS{excite}",
            run.line_model,
            run.ports,
            sources=sources,
            excite=excite,
            faces=faces,
            conductors=(device,),
            work=work,
        )
        z = run.line_model.model.lines[2]
        strict_runs.append(
            [
                openems_export.fit_records(
                    out / "sim", port, FREQUENCIES, reference_z=z[face], direction=d
                )
                for port, face, d in zip(run.ports, faces, line_cases.DIRECTIONS, strict=True)
            ]
        )
        native_dirs.append(out)

    ours_fits = [fit for run in ours.runs for fit in run.fits]
    strict_fits = [fit for fits in strict_runs for fit in fits]
    zc = max(relative(s.zc, o.zc) for s, o in zip(strict_fits, ours_fits, strict=True))
    eps = max(
        relative(s.eps_eff_corrected, o.eps_eff_corrected)
        for s, o in zip(strict_fits, ours_fits, strict=True)
    )
    record.check("T13", case, "strict, Zc against ours, 4 port fits", zc, LIMITS["T13 MS Zc"])
    record.check("T13", case, "strict, eps_eff_corr against ours", eps, LIMITS["T13 MS eps_eff"])
    s_strict = s_from_runs(strict_runs)
    difference = abs(s_strict - ours.s)
    record.check("T13", case, "strict, max |S - S ours|", difference.max(), LIMITS["T13 step S"])
    record.check(
        "T13", case, "strict, largest residual", max(np.max(residual(f)) for f in strict_fits)
    )
    record.check("T13", case, "ours, largest residual", max(np.max(residual(f)) for f in ours_fits))
    record.check("T13", case, "ours, max |S11| of the device", np.max(abs(ours.s[:, 0, 0])))

    natives = [openems_export.native_results(out)[1] for out in native_dirs]
    zc_n = max(
        relative(natives[r][p]["zc"], ours.runs[r].fits[p].zc) for r in (0, 1) for p in (0, 1)
    )
    eps_n = max(
        relative(native_eps_eff(natives[r][p], FREQUENCIES), ours.runs[r].fits[p].eps_eff_corrected)
        for r in (0, 1)
        for p in (0, 1)
    )
    record.check("T14", case, "native, Zc against ours", zc_n, LIMITS["T14 Zc"])
    record.check("T14", case, "native, eps_eff against ours", eps_n, LIMITS["T14 eps_eff"])
    s_native = openems_export.native_s_parameters(native_dirs)
    record.check(
        "T14",
        case,
        "native, max |S - S ours|",
        np.max(abs(s_native - ours.s)),
        LIMITS["T14 step S"],
    )
    angle = np.degrees(abs(np.angle(s_native[:, [1, 0], [0, 1]] / ours.s[:, [1, 0], [0, 1]])))
    record.check(
        "T14",
        case,
        "native, angle of S21 and S12 against ours, degrees",
        angle.max(),
        LIMITS["T14 S21 degrees"],
    )
    record.columns["ms_s_strict"] = difference.max(axis=(1, 2))
    record.columns["ms_s_native"] = abs(s_native - ours.s).max(axis=(1, 2))
    record.columns["ms_s21_degrees_native"] = angle.max(axis=1)
    record.columns["ms_s11_ours"] = abs(ours.s[:, 0, 0])


HEADING = [
    "# Cross-check with openEMS (Phase 3, T13, T13p, T14)",
    "",
    "Written by `analysis/phase3_openems.py`; see the design log, D-026.",
]


def write(record, power, wall, path=OUT / "openems", heading=HEADING):
    """Write the rows to path.csv, path_frequencies.csv, path_runs.csv and path.md."""
    write_csv(path.with_name(path.name + ".csv"), TEST_HEADER, record.tests)
    names = list(record.columns)
    rows = np.column_stack([record.columns[n] for n in names])
    write_csv(
        path.with_name(path.name + "_frequencies.csv"),
        names,
        [[f"{v:.6g}" for v in row] for row in rows],
    )
    rows = []
    for name, run in record.runs:
        if isinstance(run, dict):
            cells = "x".join(str(c) for c in run["cells"])
            rows.append(
                [
                    name,
                    f"openEMS {run['openems_version']}",
                    "float32",
                    cells,
                    run["steps"],
                    f"{run['dt']:.6g}",
                    f"{run['seconds']:.1f}",
                ]
            )
        else:
            cells = "x".join(str(c) for c in run.cells)
            rows.append(
                [
                    name,
                    "pcbfield C++ CPU",
                    "float64",
                    cells,
                    run.steps,
                    f"{run.dt:.6g}",
                    f"{run.seconds:.1f}",
                ]
            )
    rows.append(
        [f"all, with setup and fits (wall time); power: {power}", "", "", "", "", "", f"{wall:.0f}"]
    )
    write_csv(path.with_name(path.name + "_runs.csv"), RUN_HEADER, rows)

    lines = [
        *heading,
        "",
        "| " + " | ".join(TEST_HEADER) + " |",
        "|" + "---|" * len(TEST_HEADER),
    ]
    lines += [
        "| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |" for row in record.tests
    ]
    lines += ["", "| " + " | ".join(RUN_HEADER) + " |", "|" + "---|" * len(RUN_HEADER)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    path.with_name(path.name + ".md").write_text("\n".join(lines) + "\n")
    print(f"wrote {path}.md")


def main():
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / ".cache" / "pcbfield-openems"
    if not openems_export.openems_available():
        raise SystemExit(f"openEMS is missing: {openems_export.OPENEMS_PYTHON}")
    start = time.perf_counter()
    power = power_source()
    record = Record()
    stripline_case(record, work)
    microstrip_case(record, work)
    power_after = power_source()
    write(
        record,
        power if power == power_after else f"{power}, then {power_after}",
        time.perf_counter() - start,
    )
    print(json.dumps({"failed": sum(row[-1] == "FAIL" for row in record.tests)}))


if __name__ == "__main__":
    main()
