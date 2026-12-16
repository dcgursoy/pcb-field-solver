"""Cross-check of the via with openEMS: test T29 of the validation plan of Phase 4.

The via of analysis/phase4_via.py on the middle grid of T28's first set, 56.6 um, 0.25 to 20 GHz in
steps of 0.05 GHz. openEMS v0.37.0 runs the full width of the board in single precision, excited by
its own MSLPort on the L1 line in one run and on the L6 line in the other. It records V and I at the
planes of our ports, and transmission.fit_port and s_from_runs give S from its records as from ours
(the strict evaluation of D-026; the case is that of design log D-034).

openEMS's port drives the field under the trace only, not the line's mode, so its planes lie GAP
from the source instead of the 1 mm of the production runs. The lines are longer by the difference;
the rest of the mesh is that of the production runs.

--return, with the return vias: our solver runs on the same mesh, and T29 is judged, over 1 to
20 GHz as the plan's tests are unless it says otherwise:

- largest |S - S ours| <= 5e-3, set F;
- the mesh openEMS was set up with equals the case;
- the last 2000 steps of every record are at most 5e-5 of its peak.

--none, without return vias: a report, since the power in the plane pairs ends in the absorbing
layers on x, which the two solvers build differently. Our S is that of the production run on the
same grid (results/phase4/via_frequencies.csv), whose lines are shorter. With --return a row gives
the difference that this makes there.

openEMS's own evaluation of its port (native, T14 in Phase 3) is reported too.

It writes results/phase4/via_openems_return.{csv,md} or via_openems_none.{csv,md}, with
_frequencies.csv and _runs.csv. The limits were fixed before the runs (plan of Phase 4, section 5).

Usage: uv run --no-sync python analysis/phase4_openems.py --return | --none [WORK_DIR]

openEMS writes its records to WORK_DIR, by default ~/.cache/pcbfield-openems (a Linux file system).
"""

import sys
import time
from pathlib import Path

import numpy as np
from output import RESULTS
from phase3_openems import LIMITS, Record, power_source, residual, run_case, write
from phase3_validation import read_csv
from phase4_via import BAND, BOARD, CAP, G56, LINE, MM, at, gain, largest, reciprocity

from pcbfield import line3d, line_cases, openems_export, stackup, via3d
from pcbfield.transmission import s_from_runs

GRID = G56  # the middle grid of T28's first set
GAP = 3 * MM  # from openEMS's source to the planes of set F (design log, D-034)
# openEMS stops when its estimate of the energy in the grid is this fraction of its peak. The 1e-8
# of Phase 3 took three times the steps on a small via, with records quiet long before (D-034).
END_CRITERIA = 1e-6
S_LIMIT = 5e-3  # T29
QUIET_LIMIT = LIMITS["T13p quiet"]
JUDGED = BAND >= 1e9  # the band of the limit


def openems_runs(record, board, return_vias, work):
    """Both runs of openEMS: (S of set F, S of set N, the fits of each run, the result folders)."""
    runs, folders = [], []
    for excite in (0, 1):
        via, ports, faces = via3d.via_case_model(
            board, LINE, BAND, finest=GRID, return_vias=return_vias, gap=GAP, excite=excite
        )
        cells = round(GAP / line3d.DZ)
        case = openems_export.via_case(
            via,
            ports,
            BAND,
            sources=(ports[0].planes[0] - cells, ports[1].planes[-1] + cells),
            excite=excite,
            name=f"via {'with' if return_vias else 'without'} return vias, source {excite}",
            end_criteria=END_CRITERIA,
        )
        name = f"via_{'return' if return_vias else 'none'}{excite}"
        folder = run_case(record, "T29", name, case, work)
        z = via.model.lines[2]
        runs.append(
            [
                openems_export.fit_records(
                    folder / "sim",
                    port,
                    BAND,
                    reference_z=z[faces[n % 2]],
                    direction=line_cases.DIRECTIONS[n % 2],
                    min_beta_spacing=via3d.MIN_BETA_SPACING,
                )
                for n, port in enumerate(ports)
            ]
        )
        folders.append(folder)
    far, near = (s_from_runs([fits[n : n + 2] for fits in runs]) for n in (0, 2))
    return far, near, runs, folders


def production_s(return_vias):
    """S of the production run on this grid, from results/phase4/via_frequencies.csv."""
    header, rows = read_csv(RESULTS / "phase4" / "via_frequencies.csv")
    values = np.array(rows, dtype=float)
    if not np.allclose(values[:, 0], BAND / 1e9, rtol=0, atol=1e-9):
        sys.exit("STOP: via_frequencies.csv has other frequencies")
    s = np.empty((len(BAND), 2, 2), dtype=complex)
    for i in (0, 1):
        for j in (0, 1):
            name = f"{'return' if return_vias else 'none'}_s{i + 1}{j + 1}"
            real, imaginary = (
                values[:, header.index(f"{name}_{part}_{GRID / MM * 1000:.1f}um")]
                for part in ("re", "im")
            )
            s[:, i, j] = real + 1j * imaginary
    return s


def difference_rows(record, case, what, s, reference, limit=None):
    """Rows of |S - reference|: over 1 to 20 GHz, below 1 GHz, and where it is largest."""
    difference = np.max(abs(s - reference), axis=(1, 2))
    record.check("T29", case, f"{what}, 1 to 20 GHz", difference[JUDGED].max(), limit)
    record.check("T29", case, f"{what}, 0.25 to 0.95 GHz", difference[~JUDGED].max())
    worst = BAND[np.argmax(difference)] / 1e9
    record.check("T29", case, f"{what}, frequency of the largest, GHz", worst)
    return difference


def compare(record, case, return_vias, ours, strict, near, runs, folders):
    """The rows of T29 and the report rows of one case."""
    limit = S_LIMIT if return_vias else None
    difference = difference_rows(
        record, case, "strict, largest |S - S ours|, set F", strict, ours, limit
    )
    for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
        entry = abs(strict - ours)[JUDGED, i, j].max()
        record.check("T29", case, f"strict, |S{i + 1}{j + 1} - ours|, 1 to 20 GHz", entry)
    record.check("T29", case, "openEMS, largest |S12 - S21|", reciprocity(strict))
    record.check("T29", case, "openEMS, largest singular value of S - 1", gain(strict))
    record.check("T29", case, "openEMS, largest |S(N) - S(F)|", largest(near - strict))
    record.check(
        "T29", case, "openEMS, largest residual", max(residual(f).max() for r in runs for f in r)
    )
    for port, column in ((0, "S11"), (1, "S22")):
        record.check("T29", case, f"ours, largest |{column}|", largest(ours[:, port, port]))
    power = via3d.plane_pair_power(strict) - via3d.plane_pair_power(ours)
    record.check(
        "T29", case, "largest difference of the power into the plane pairs", largest(power)
    )
    native = openems_export.native_s_parameters(folders)
    native_difference = difference_rows(
        record, case, "native, largest |S - S ours|, set F", native, ours
    )
    record.columns["strict"] = difference
    record.columns["native"] = native_difference
    for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
        for part in ("real", "imag"):
            name = f"openems_s{i + 1}{j + 1}_{part[:2]}"
            record.columns[name] = getattr(strict[:, i, j], part)


def line_rows(record, case, ours, runs):
    """Zc and corrected eps_eff of openEMS's fits against ours, all ports of both runs."""
    pairs = [
        (theirs, mine)
        for fits, run in zip(runs, ours.runs, strict=True)
        for theirs, mine in zip(fits, run.fits, strict=True)
    ]
    for name in ("zc", "eps_eff_corrected"):
        ratios = np.array([getattr(a, name) / getattr(b, name) - 1 for a, b in pairs])
        worst = np.max(abs(ratios), axis=0)
        measure = f"strict, {name} against ours, {len(pairs)} port fits"
        record.check("T29", case, f"{measure}, 1 to 20 GHz", worst[JUDGED].max())
        record.check("T29", case, f"{measure}, 0.25 GHz", worst[at(0.25e9)])


def main():
    flags = {"--return": True, "--none": False}
    if len(sys.argv) not in (2, 3) or sys.argv[1] not in flags:
        sys.exit(__doc__.split("Usage: ")[1].splitlines()[0])
    if not openems_export.openems_available():
        sys.exit(f"openEMS is missing: {openems_export.OPENEMS_PYTHON}")
    return_vias = flags[sys.argv[1]]
    work = Path(sys.argv[2]) if len(sys.argv) == 3 else Path.home() / ".cache/pcbfield-openems"
    start, power = time.perf_counter(), power_source()
    record = Record(BAND)
    board = stackup.load_stackup(BOARD)
    case = f"via {'with' if return_vias else 'without'} return vias, {GRID / MM:g} mm"

    strict, near, runs, folders = openems_runs(record, board, return_vias, work)
    production = production_s(return_vias)
    if return_vias:
        two = via3d.via_case(
            record.solver("via, our solver"),
            board,
            LINE,
            BAND,
            finest=GRID,
            return_vias=True,
            gap=GAP,
            cap=CAP,
        )
        ours = two.s
        line_rows(record, case, two, runs)
        difference_rows(record, case, "ours, |S - S of the production run|", ours, production)
    else:
        ours = production
    compare(record, case, return_vias, ours, strict, near, runs, folders)

    after = power_source()
    heading = [
        f"# The via against openEMS, {case} (T29)",
        "",
        f"Written by `analysis/phase4_openems.py {sys.argv[1]}`; see the design log, D-034.",
    ]
    write(
        record,
        power if power == after else f"{power}, then {after}",
        time.perf_counter() - start,
        RESULTS / "phase4" / f"via_openems_{sys.argv[1][2:]}",
        heading,
    )
    print(f"failed: {sum(row[-1] == 'FAIL' for row in record.tests)}")


if __name__ == "__main__":
    main()
