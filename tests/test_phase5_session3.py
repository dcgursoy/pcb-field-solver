"""The numbers of V-017, computed again from the committed files of the third Colab session.

The tables of V-017 are built here row by row and looked up in docs/design_log.md. The other main
numbers of the entry are pinned one by one. The functions that count bytes and read curves are those
of analysis/phase5_report.py, which has its own tests.
"""

import csv
import importlib.util
import re
from collections import Counter
from pathlib import Path
from statistics import median

import pytest

ROOT = Path(__file__).resolve().parent.parent
SESSION = ROOT / "results" / "phase5" / "colab_s3"
LOG = (ROOT / "docs" / "design_log.md").read_text(encoding="utf-8")
SINGLE, DOUBLE = "float32", "float64"
NAMES = {SINGLE: "single", DOUBLE: "double"}
# Busy 64-bit units as a share of the cycles in which a multiprocessor was active, as in V-015.
OF_ACTIVE = "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active"


@pytest.fixture(scope="module")
def report():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.syspath_prepend(ROOT / "analysis")  # the script imports its neighbors
        spec = importlib.util.spec_from_file_location(
            "phase5_report", ROOT / "analysis" / "phase5_report.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def session(report):
    return report.read_folder(SESSION)


@pytest.fixture(scope="module")
def speeds(report, session):
    """(median, smallest, largest) in Mpt/s by (device, variant, threads, case, precision)."""
    found = report.curve_speeds(session["throughput.csv"])
    return {(c[1], c[2], c[3], case, p): value for (c, case, p), value in found.items()}


@pytest.fixture(scope="module")
def counted(report, session):
    """Counted bytes of one step per point, as a function of case, precision and variant."""
    memory, timed = session["memory.csv"], session["throughput.csv"]
    return lambda case, p, variant: report.step_bytes(memory, case, p, variant, timed)


def gpu(speeds, variant, case, precision):
    return speeds["cuda", variant, "", case, precision]


def name(case):
    """A case as the log writes it: `box-cpml` 256³ for box-cpml-256."""
    box = re.fullmatch(r"(box-\w+)-(\d+)", case)
    return f"`{box[1]}` {box[2]}³" if box else f"`{case}`"


def spread(values, digits=0):
    middle, low, high = (f"{value:.{digits}f}" for value in values)
    return f"{middle} ({low} to {high})"


def in_log(*cells):
    row = "| " + " | ".join(cells) + " |"
    assert row in LOG, row


def test_the_checks(session):
    status = session["status.json"]
    stages = status["stages"].values()
    assert (status["commit"][:7], len(stages)) == ("d118d57", 22)
    assert {stage["state"] for stage in stages} == {"passed"}
    minutes = max(stage["started_minute"] + stage["seconds"] / 60 for stage in stages)
    assert round(minutes, 1) == 36.7
    rows = session["correctness.csv"]
    assert {row["result"] for row in rows} == {"pass", "steady"}
    counts = Counter(row["test"] for row in rows)
    assert (counts["T33"], counts["T35"], counts["profile"]) == (27, 6, 21)

    def values(test, precision, stage=None):
        return [
            float(row["value"])
            for row in rows
            if (row["test"], row["precision"]) == (test, precision)
            and stage in (None, row["stage"])
        ]

    assert [f"{max(values('T33', p)):.2e}" for p in NAMES] == ["5.56e-06", "1.02e-14"]
    assert f"{max(values('T35', SINGLE) + values('T35', DOUBLE)):.2%}" == "1.69%"
    twice = values("T34 2N over N", SINGLE) + values("T34 2N over N", DOUBLE)
    assert [f"{value:.3f}" for value in twice] == ["2.001", "2.002", "2.003", "2.004"]
    assert [f"{values('T34 end over start', p)[0]:.3f}" for p in NAMES] == ["1.023", "1.025"]
    assert f"{values('read over written', SINGLE)[0]:.3f}" == "1.940"
    assert f"{values('counted over known bytes', SINGLE)[0]:.3f}" == "1.092"
    identical = Counter(row["identical"] for row in session["identical.csv"])
    assert identical == {"True": 72}
    timed = [row for row in session["throughput.csv"] if row["device"] == "cuda"]
    clocks = [int(row["sm_mhz_before"]) for row in timed]
    assert (len(timed), min(clocks), median(clocks), max(clocks)) == (315, 645, 1110, 1515)
    # 4 is nvmlClocksThrottleReasonSwPowerCap in NVIDIA's nvml.h.
    for when in ("before", "after"):
        assert {int(row[f"throttle_reasons_{when}"], 16) for row in timed} == {4}
        assert {row[f"memory_mhz_{when}"] for row in timed} == {"5000"}


@pytest.mark.parametrize(
    ("precision", "largest"),
    [(SINGLE, ("2.13e-05", "cpml", "1000")), (DOUBLE, ("3.69e-14", "cpml", "1000"))],
)
def test_the_difference_from_numpy(session, precision, largest):
    rows = [row for row in session["cuda_vs_numpy.csv"] if row["precision"] == precision]
    worst = max(rows, key=lambda row: float(row["relative_difference"]))
    value = f"{float(worst['relative_difference']):.2e}"
    assert (value, worst["boundaries"], worst["steps"]) == largest


def test_the_table_of_vias(session):
    for row in session["via.csv"]:
        change = f"{row['change']} in {row['entry']} at {row['at_ghz']} GHz"
        cells = [f"`{row['via']}` {NAMES[row['precision']]}", row["test"] or "no test"]
        cells += [f"{row['steps_l1']}, {row['steps_l6']}", change, row["limit"] or "none"]
        in_log(*cells, row["run_seconds"], row["model_to_s_seconds"])


def test_the_table_of_speeds(speeds):
    cases = [f"box-cpml-{n}" for n in (64, 128, 192, 256, 320)]
    cases += [f"box-pec-{n}" for n in (64, 128, 256)]
    for case in [*cases, "via80", "via80-no-probes", "via20", "via20-no-probes"]:
        cells = [name(case)]
        for precision in NAMES:
            plain, final = (gpu(speeds, v, case, precision) for v in ("plain", "final"))
            cells += [spread(plain), spread(final), f"{final[0] / plain[0]:.3f}"]
        in_log(*cells)


def test_the_gain_and_its_bound(speeds, counted):
    both = {key[3:] for key in speeds if key[:2] == ("cuda", "final")}
    gain, bound, overlap = {}, {}, []
    for case, p in both:
        plain, final = (gpu(speeds, v, case, p) for v in ("plain", "final"))
        gain[case, p] = final[0] / plain[0]
        bound[case, p] = counted(case, p, "plain") / counted(case, p, "final")
        if final[1] <= plain[2]:
            overlap.append((case, p))
    assert overlap == [("box-cpml-320", DOUBLE)]
    assert {key for key in both if gain[key] > bound[key]} == {("via80", SINGLE)}
    assert {key[0] for key in both if gain[key] < 1.03} == {
        "box-cpml-320",
        "box-pec-128",
        "box-pec-256",
    }
    assert all(gain[case, SINGLE] >= 1.03 for case, p in both if p == SINGLE)
    limits = [f"{f([bound[k] for k in both if k[1] == p]):.2f}" for p in NAMES for f in (min, max)]
    assert limits == ["1.20", "1.28", "1.22", "1.31"]
    rows = {
        (variant, n): gpu(speeds, variant, "rows-256", SINGLE)[0]
        / gpu(speeds, variant, f"rows-{n}", SINGLE)[0]
        for variant in ("plain", "final")
        for n in (255, 257)
    }
    assert [f"{value:.3f}" for value in rows.values()] == ["1.176", "1.223", "1.218", "1.291"]


def test_the_share_of_the_bandwidth_limit(report, session, speeds, counted):
    bandwidth = report.triad_bandwidth(session["throughput.csv"])[0]
    assert f"{bandwidth / 1e9:.1f}" == "260.4"
    share = {
        key[1:2] + key[3:]: value[0] * 1e6 * counted(key[3], key[4], key[1]) / bandwidth
        for key, value in speeds.items()
        if key[0] == "cuda"
    }
    for variant, precision, low, high in [
        ("plain", SINGLE, "0.54", "0.87"),
        ("plain", DOUBLE, "0.69", "0.91"),
        ("final", SINGLE, "0.60", "0.78"),
        ("final", DOUBLE, "0.64", "0.76"),
    ]:
        values = [value for key, value in share.items() if (key[0], key[2]) == (variant, precision)]
        assert (f"{min(values):.2f}", f"{max(values):.2f}") == (low, high)
    boxes = [f"box-cpml-{n}" for n in (64, 128, 192, 256, 320)]  # of the README
    for precision, low, high in ((SINGLE, "0.78", "0.84"), (DOUBLE, "0.82", "0.89")):
        values = [share["plain", case, precision] for case in boxes]
        assert (f"{min(values):.2f}", f"{max(values):.2f}") == (low, high)
    vias = [f"{share['final', case, SINGLE]:.2f}" for case in ("via80", "via20")]
    assert vias == ["0.61", "0.63"]
    plain = [f"{share['plain', case, SINGLE]:.2f}" for case in ("box-cpml-256", "via20")]
    assert plain == ["0.79", "0.66"]


def test_single_against_double(speeds, counted):
    ratio = {
        (variant, case): gpu(speeds, variant, case, SINGLE)[0]
        / gpu(speeds, variant, case, DOUBLE)[0]
        for _, variant, _, case, precision in speeds
        if variant == "final" and precision == DOUBLE
        for variant in ("plain", "final")
    }
    plain = [f"{ratio['plain', f'box-cpml-{n}']:.2f}" for n in (64, 128, 192, 256, 320)]
    assert plain == ["1.84", "1.88", "1.94", "1.87", "1.91"]
    of_plain = [value for (variant, _), value in ratio.items() if variant == "plain"]
    assert (f"{min(of_plain):.2f}", f"{max(of_plain):.2f}") == ("1.55", "1.94")
    large = ["box-cpml-192", "box-cpml-256", "box-cpml-320", "box-pec-128", "box-pec-256"]
    final = [ratio["final", case] for case in large]
    assert (f"{min(final):.2f}", f"{max(final):.2f}") == ("2.13", "2.21")
    counts = {f"{counted(c, DOUBLE, 'final') / counted(c, SINGLE, 'final'):.2f}" for c in large}
    assert counts == {"1.96"}


def test_the_tables_of_memory_and_bytes(report, session, counted):
    memory = [row for row in session["memory.csv"] if row["stage"] == "curves"]
    for case in ("box-pec-256", "box-cpml-256", "box-cpml-320", "via80", "via20"):
        for precision, word in NAMES.items():
            cells = [name(case), word]
            for column in ("counted", "measured"):
                rows = [report.memory_row(memory, case, precision, v) for v in ("plain", "final")]
                plain, final = (int(row[column]) / int(row["points"]) for row in rows)
                cells += [f"{plain:.1f} B", f"{final:.1f} B", f"{1 - final / plain:.1%}"]
            in_log(*[cell.replace("%", " %") for cell in cells])

    measured = measured_bytes(report, session)
    for case in ("box-cpml-192", "box-cpml-256", "box-cpml-320"):
        for precision, word in NAMES.items():
            cells = [name(case), word]
            both = [measured[case, precision, v] for v in ("plain", "final")]
            count = [counted(case, precision, v) for v in ("plain", "final")]
            for plain, final in (both, count):
                cells += [f"{plain:.1f} B", f"{final:.1f} B", f"{1 - final / plain:.1%}"]
            in_log(*[cell.replace("%", " %") for cell in cells])


def measured_bytes(report, session):
    """Bytes per point that the kernels for h and E read and wrote in the stage bytes."""
    return {
        (case, p, variant): sum(report.values_of(metrics, report.READ, report.WRITTEN))
        / int(points)
        for (stage, case, p, variant, _, points), metrics in report.profiles(session).items()
        if stage == "bytes"
    }


@pytest.mark.parametrize(
    ("folder", "single", "double"),
    [("colab_s1", "0.7", ["4.3", "11.0"]), ("colab_s3", "0.9", ["4.7", "11.3"])],
)
def test_the_neighbors_along_x(report, folder, single, double):
    """What D-036 predicted from one size to the next, with the counted bytes of psi taken out."""
    session = report.read_folder(SESSION.parent / folder)
    measured = measured_bytes(report, session)

    def rises(precision):
        without = []
        for n in (192, 256, 320):
            row = report.memory_row(session["memory.csv"], f"box-cpml-{n}", precision, "plain")
            psi = 2 * int(row["psi"]) / int(row["points"])
            without.append(measured[f"box-cpml-{n}", precision, "plain"] - psi)
        return [f"{without[1] - without[0]:.1f}", f"{without[2] - without[1]:.1f}"]

    assert rises(SINGLE)[1] == single  # 8 B predicted
    assert rises(DOUBLE) == double  # 16 B predicted for each


def test_the_table_of_what_the_kernels_are_busy_with(report, session):
    found = {}
    for (stage, case, p, variant, _, _), metrics in report.profiles(session).items():
        if stage == "limits":
            values = report.values_of(metrics, report.MEMORY_BUSY, report.DOUBLE_UNITS)
            found[case, p, variant] = [f"{value:.0f} %" for value in values]
    for case in ("box-cpml-256", "via20"):
        for precision, word in NAMES.items():
            for variant in ("plain", "final"):
                in_log(name(case), word, variant, *found[case, precision, variant])


def test_the_share_of_the_cycles_is_steady_and_that_of_the_active_ones_is_not(report):
    """The 64-bit units in the kernel for h in double, which plain and final share."""
    of_all, of_active = [], []
    for folder in ("colab_s1", "colab_s3"):
        for key, metrics in report.profiles(report.read_folder(SESSION.parent / folder)).items():
            if key[0] == "limits" and key[2] == DOUBLE:
                of_all.append(f"{metrics['h', report.DOUBLE_UNITS]:.0f}")
                of_active.append(f"{metrics['h', OF_ACTIVE]:.0f}")
    assert set(of_all) == {"46", "47"}
    assert (of_active[:2], sorted(of_active[2:])) == (["62", "60"], ["46", "46", "54", "73"])


def profiled(session, case, precision, variant):
    """The metrics of the kernels for h and E in one profile of the stage limits, from ncu."""
    path = SESSION.parent / session / "ncu" / f"limits_{case}_{precision}_{variant}.txt"
    lines = path.read_text(encoding="utf-8").splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith('"ID"'))
    found = {"h": {}, "E": {}}
    for row in csv.DictReader(lines[header:]):
        for kernel, function in (("h", "update_h_kernel"), ("E", "update_e_")):
            if function in row["Kernel Name"]:
                found[kernel][row["Metric Name"]] = row["Metric Value"].replace(",", "")
    return found


def test_the_profile_against_the_timed_runs(report, session, counted):
    """Why the final solver gains less than its bytes, in V-017."""
    runs = {}
    for (curve, case, p), rows in report.curve_runs(session["throughput.csv"]).items():
        if curve[1] == "cuda":
            runs[case, p, curve[2]] = rows
    longer, clocks, h_kernels = {}, [], []
    for case, timed_case in (("box-cpml-256", "box-cpml-256"), ("via20", "via20-no-probes")):
        for precision, word in NAMES.items():
            profile, timed = [], []
            for variant in ("plain", "final"):
                kernels = profiled("colab_s3", case, precision, variant)
                nanoseconds = [float(k["gpu__time_duration.sum"]) for k in kernels.values()]
                profile.append(sum(nanoseconds) / 1e6)
                rows = runs[timed_case, precision, variant]
                timed.append(median(1e3 * float(r["seconds"]) / int(r["steps"]) for r in rows))
                longer[variant, case, word] = f"{timed[-1] / profile[-1] - 1:.0%}"
                mhz = {
                    kernel: float(metrics["gpc__cycles_elapsed.avg.per_second"]) / 1e6
                    for kernel, metrics in kernels.items()
                }
                clocks.append(mhz["E"])
                if (case, precision) == ("box-cpml-256", DOUBLE):
                    h_kernels.append((f"{nanoseconds[0] / 1e6:.2f}", round(mhz["h"])))
            cells = [name(timed_case), word]
            for plain, final in (profile, timed):
                cells += [f"{plain:.2f}", f"{final:.2f}", f"{plain / final:.3f}"]
            in_log(*cells)
    assert sorted(value for key, value in longer.items() if key[0] == "plain") == [
        "1%",
        "3%",
        "3%",
        "3%",
    ]
    final = [longer["final", c, w] for w in NAMES.values() for c in ("via20", "box-cpml-256")]
    assert final == ["9%", "12%", "23%", "21%"]
    assert (round(min(clocks)), round(max(clocks))) == (1491, 1590)
    assert h_kernels == [("5.84", 1313), ("5.85", 929)]
    measured = measured_bytes(report, session)
    for precision, box, via in ((SINGLE, "1.308", "1.249"), (DOUBLE, "1.255", "1.272")):
        both = [measured["box-cpml-256", precision, v] for v in ("plain", "final")]
        assert f"{both[0] / both[1]:.3f}" == box
        both = [counted("via20", precision, v) for v in ("plain", "final")]
        assert f"{both[0] / both[1]:.3f}" == via

    rows = [row for v in ("plain", "final") for row in runs["box-cpml-256", DOUBLE, v]]
    read = [int(row[f"sm_mhz_{when}"]) for row in rows for when in ("before", "after")]
    drawn = [float(row[f"power_w_{when}"]) for row in rows for when in ("before", "after")]
    assert (min(read), max(read), f"{max(drawn):.1f}") == (870, 1185, "67.6")
    gpu_log = (SESSION / "logs" / "gpu.txt").read_text(encoding="utf-8")
    assert re.search(r"Current Power Limit +: 70\.00 W", gpu_log)


def test_the_cycles_of_the_64_bit_units(report):
    """They depend on the arithmetic of a kernel and not on the clock, so sessions 1 and 3 agree."""

    def cycles(session, variant, kernel):
        metrics = profiled(session, "box-cpml-256", DOUBLE, variant)[kernel]
        return float(metrics[OF_ACTIVE]) / 100 * float(metrics["sm__cycles_active.avg"])

    profiles = [("colab_s1", "plain"), ("colab_s3", "plain"), ("colab_s3", "final")]
    assert [f"{cycles(*p, 'h') / 1e6:.2f}" for p in profiles] == ["4.28", "4.28", "4.28"]
    assert [f"{cycles(*p, 'E') / 1e6:.2f}" for p in profiles] == ["6.55", "6.55", "7.02"]
    final = profiled("colab_s3", "box-cpml-256", DOUBLE, "final")["E"]
    seconds = float(final["gpu__time_duration.sum"]) / 1e9
    assert f"{1e3 * seconds:.2f}" == "6.73"
    assert round(cycles("colab_s3", "final", "E") / seconds / 1e6) == 1043  # MHz


def test_the_table_of_the_cpu(session, speeds):
    machine = session["machine.json"]
    assert (machine["cpu"], machine["processors"]) == ("Intel(R) Xeon(R) CPU @ 2.00GHz", 2)
    slow, fast = [], []
    for case in ("box-cpml-64", "box-cpml-128", "via80"):
        for precision, word in NAMES.items():
            plain, final = (gpu(speeds, v, case, precision) for v in ("plain", "final"))
            cpp, threads = max((speeds["cpu", "plain", n, case, precision], n) for n in "12")
            slow.append(final[1] / cpp[2])
            fast.append(final[2] / cpp[1])
            cells = [name(case), word, f"{final[0]:.0f}", f"{spread(cpp, 1)}, {threads}"]
            cells += [f"{plain[0] / cpp[0]:.0f}", f"{final[0] / cpp[0]:.0f}"]
            numpy = speeds.get(("numpy", "plain", "1", case, precision))
            cells += [spread(numpy, 1), f"{final[0] / numpy[0]:.0f}"] if numpy else ["", ""]
            in_log(*cells)
    assert (round(min(slow)), round(max(slow))) == (62, 139)
    assert (round(min(fast)), round(max(fast))) == (98, 281)
    cpp = {key[2:]: value for key, value in speeds.items() if key[0] == "cpu"}
    assert {key[1] for key in cpp} == {"box-cpml-64", "box-cpml-128", "via80"}  # no other speedup
    slowest = sorted(low / middle for middle, low, _ in cpp.values())  # of five runs, over median
    assert [f"{slowest[i]:.2f}" for i in (0, 10, 11)] == ["0.51", "0.68", "0.85"]
    threads = [value[0] / cpp["1", *key[1:]][0] for key, value in cpp.items() if key[0] == "2"]
    assert (f"{min(threads):.2f}", f"{max(threads):.2f}") == ("0.84", "1.04")
    numpy_over_cpp = [
        speeds["numpy", "plain", "1", case, SINGLE][0]
        / speeds["cpu", "plain", "2", case, SINGLE][0]
        for case in ("box-cpml-64", "box-cpml-128")
    ]
    assert [f"{value:.2f}" for value in numpy_over_cpp] == ["1.24", "1.01"]
