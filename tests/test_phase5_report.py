"""Tests of analysis/phase5_report.py on made-up rows, and on the files of the three sessions."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "analysis")  # the script imports its neighbors
    spec = importlib.util.spec_from_file_location(
        "phase5_report", ROOT / "analysis" / "phase5_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(seconds, attempt="", device="cuda", case="box-cpml-64", precision="float32", **other):
    """A row of throughput.csv: 1e6 points and 10 steps, so 10 / seconds Mpt/s."""
    row = {
        "stage": "curves",
        "machine": "GPU" if device == "cuda" else "CPU",
        "device": device,
        "variant": "plain",
        "threads": "" if device == "cuda" else "1",
        "x86_64_v3": "",
        "attempt": attempt,
        "case": case,
        "precision": precision,
        "points": "1000000",
        "steps": "10",
        "seconds": str(seconds),
    }
    return row | other


def memory(variant, fields, coefficients, psi=0, case="box", points=10):
    return {
        "stage": "curves",
        "machine": "GPU",
        "device": "cuda",
        "threads": "",
        "attempt": "",
        "x86_64_v3": "",
        "case": case,
        "precision": "float32",
        "variant": variant,
        "points": str(points),
        "fields": str(fields),
        "coefficients": str(coefficients),
        "psi": str(psi),
        "counted": str(fields + coefficients + psi),
        "measured": "",
        "measured_of": "solver",
    }


def verdict(change, ratios, against=None, case="via80", verdict="helped"):
    row = {
        "stage": "changes",
        "case": case,
        "precision": "float32",
        "change": change,
        "median": str(ratios[1]),
        "smallest": str(ratios[0]),
        "largest": str(ratios[2]),
        "noise_smallest": "0.99",
        "noise_largest": "1.01",
        "verdict": verdict,
    }
    if against is not None:
        row["against"] = against
    return row


def test_a_speed_is_the_median_of_five_runs_with_their_range(report):
    rows = [run(seconds) for seconds in (1, 2, 4, 5, 10)]
    speeds = report.curve_speeds(rows)
    assert speeds == {(("GPU", "cuda", "plain", "", ""), "box-cpml-64", "float32"): (2.5, 1, 10)}


def test_runs_marked_again_are_left_out_and_the_second_attempt_counts(report):
    rows = [run(1, attempt="1", device="cpu") for _ in range(5)]
    rows += [run(0.1, attempt="1 again", device="cpu") for _ in range(5)]
    rows += [run(seconds, attempt="2", device="cpu") for seconds in (2, 2, 5, 5, 5)]
    rows += [run(0.1, attempt="2 again", device="cpu") for _ in range(5)]
    [(curve, case, precision)] = report.curve_speeds(rows)
    assert report.curve_speeds(rows)[curve, case, precision] == (2, 2, 5)
    assert report.solver_name(curve) == "C++, 1 thread"


def test_other_stages_are_not_curves(report):
    rows = [run(1, stage="steady"), run(1, stage="triad")]
    assert report.curve_speeds(rows) == {}


def test_final_over_plain_is_the_ratio_of_the_median_times(report):
    # Ten steps each, in s. The final solver takes 200 ms per step in the median, plain 300 ms.
    rows = [run(seconds) for seconds in (2.9, 3, 3, 3.1, 3.3)]
    rows += [run(seconds, variant="final") for seconds in (1.9, 2, 2, 2, 2.4)]
    rows += [run(1, device="cpu"), run(1, case="via80")]  # nothing to compare them with
    lines = report.final_part({"colab_s3": {"throughput.csv": rows}})
    assert "Same session, not paired, no noise band" in lines[2]
    where = "box-cpml-64 in single"
    assert f"- `colab_s3`: from 1.500 ({where}) to 1.500 ({where})." in lines[4]
    assert lines[4].endswith("The ranges of plain and final overlap on no case.")
    cells = "300 | 290 to 330 | 200 | 190 to 240 | 1.500 |"
    assert [line for line in lines if line.startswith("| colab_s3")] == [
        f"| colab_s3 | GPU | box-cpml-64 | single | {cells}"
    ]
    # One slow run of the final solver, slower than the fastest of plain: the ranges overlap.
    rows[9]["seconds"] = "3.0"
    lines = report.final_part({"colab_s3": {"throughput.csv": rows}})
    assert lines[4].endswith(f"The ranges of plain and final overlap on {where}.")
    # A final solver that is slower in every run does not overlap either.
    rows = [run(seconds) for seconds in (1, 1, 1)]
    rows += [run(seconds, variant="final") for seconds in (2, 2, 2)]
    lines = report.final_part({"colab_s3": {"throughput.csv": rows}})
    assert lines[4].endswith("The ranges of plain and final overlap on no case.")
    # A final solver that failed T33 is not timed, and session 1 had none.
    lines = report.final_part({"colab_s1": {"throughput.csv": [run(1)]}})
    assert lines[-1] == "No folder has curves of the final solver."


def test_the_triad_moves_12_bytes_per_point(report):
    rows = [run(seconds, stage="triad") for seconds in (1e-3, 2e-3, 4e-3)]
    # 1e7 point updates in 1 ms: 1e10 points per second, 12 B each
    assert report.triad_bandwidth(rows) == pytest.approx((60e9, 30e9, 120e9))
    assert report.triad_bandwidth([run(1)]) is None


def test_plain_bytes_are_those_of_the_first_session(report):
    import phase5_session1

    rows = [memory("plain", 240, 240, psi=20)]
    assert report.step_bytes(rows, "box", "float32", "plain") == 100  # 96 B and 2 x 2 B of psi
    assert phase5_session1.counted_bytes(rows, "box", "float32") == 100


def test_the_bounds_from_bytes_of_d042_to_d046(report):
    rows = [
        memory("plain", 240, 240),  # 96 B per point, as in single without psi
        memory("material_table=True", 240, 30),  # one byte per E component
        memory("mixed_precision=True", 240, 120),
        memory("one_kernel=True", 480, 240),  # two copies of the fields
        memory("pad_rows=True", 300, 300),
        memory("material_table=True pad_rows=True", 300, 40),  # padded by a quarter
    ]

    def bound(change, against="plain"):
        return report.bound_from_bytes(rows, "box", "float32", change, against)

    assert bound("material_table=True") == pytest.approx(96 / 75)
    assert bound("mixed_precision=True") == pytest.approx(96 / 84)
    assert bound("one_kernel=True") == pytest.approx(96 / 72)
    # Padding is never read, and blocks, probes and shared memory move the same bytes.
    assert bound("pad_rows=True") == 1
    assert bound("join_probes=True") == 1
    assert bound("block_z=32 block_y=8 shared_memory=True", "block_z=32 block_y=8") == 1
    assert bound("material_table=True pad_rows=True") == pytest.approx(96 / 75.2)
    # Slabs save bytes by reuse in the cache, which the count does not see.
    assert bound("slab=1") is None
    assert bound("join_probes=True slab=4") is None
    # Without the row of the change's own coefficients there is no bound.
    assert bound("material_table=True join_probes=True") is None


def says(variant, materials="0", mixed_precision="False", one_kernel="False"):
    """A row of pairs.csv with what the solver of a variant says about itself."""
    row = {"case": "box", "precision": "float32", "variant": variant, "materials": materials}
    return row | {"mixed_precision": mixed_precision, "one_kernel": one_kernel}


def test_the_bytes_come_from_what_the_solver_says_not_from_its_label(report):
    rows = [memory("plain", 240, 240), memory("final", 240, 30), memory("fused", 480, 30)]

    def bytes_of(variant, timed=()):
        return report.step_bytes(rows, "box", "float32", variant, timed)

    # A label that is not a list of options gets its bytes from the solver's own columns.
    assert bytes_of("final", [says("final", materials="4")]) == 75
    # One kernel keeps two copies of the fields and reads h and E once.
    assert bytes_of("fused", [says("fused", materials="4", one_kernel="True")]) == 51
    # Its own row of memory.csv counts whenever there is one.
    assert bytes_of("final", [says("final")]) == 75
    # Without the columns, as in session 1, such a label gets no bytes rather than plain's.
    assert bytes_of("final") is None
    assert bytes_of("plain") == 96
    # A material table without its own row of memory.csv has no bytes, whatever its label.
    assert bytes_of("default", [says("default", materials="4")]) is None
    assert bytes_of("default", [says("default", mixed_precision="True")]) is None
    assert bytes_of("default", [says("default")]) == 96


def test_the_bytes_of_the_final_solver_with_the_columns_of_session_3(report):
    """bench_fdtd.py lost the columns of the options that D-048 removed, and kept materials."""
    rows = [memory("plain", 240, 240), memory("final", 240, 30)]
    where = {"case": "box", "precision": "float32", "block": "32x4", "probe_launches": "0"}
    timed = [
        where | {"variant": "plain", "materials": "0"},
        where | {"variant": "final", "materials": "4"},
    ]
    assert report.step_bytes(rows, "box", "float32", "plain", timed) == 96
    assert report.step_bytes(rows, "box", "float32", "final", timed) == 75
    # Without its own row of memory.csv the bytes of its table are not known.
    assert report.step_bytes(rows[:1], "box", "float32", "final", timed) is None


def test_bench_fdtd_still_writes_the_columns_that_the_report_reads(report, monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "scripts")
    import bench_fdtd

    assert "materials" in bench_fdtd.COLUMNS["throughput.csv"]
    assert "materials" in bench_fdtd.COLUMNS["pairs.csv"]
    assert {"fields", "coefficients", "psi"} <= set(bench_fdtd.COLUMNS["memory.csv"])


def test_noise_bands_are_left_out_and_the_first_session_compared_with_plain(report):
    rows = [
        verdict("plain again", (0.99, 1.0, 1.01), verdict="noise band"),
        verdict("join_probes=True", (1.2, 1.25, 1.3)),
    ]
    folder = {"name": "colab_s1", "verdicts.csv": rows, "memory.csv": []}
    folder |= {"throughput.csv": [], "pairs.csv": []}
    [gain] = report.gains(folder)
    assert gain["change"] == "join_probes=True"
    assert gain["against"] == "plain"
    assert (gain["median"], gain["smallest"], gain["largest"]) == (1.25, 1.2, 1.3)
    assert gain["band"] == (0.99, 1.01)
    assert gain["bound"] is None  # memory.csv has no row


def test_what_goes_into_the_figure_of_changes(report):
    def added(change, against="plain"):
        return report.added_changes({"change": change, "against": against})

    assert added("join_probes=True") == ["join_probes"]
    assert added("block_z=32 block_y=8 shared_memory=True", "block_z=32 block_y=8") == [
        "shared_memory"
    ]
    assert added("pad_rows=True material_table=True") == ["material_table", "pad_rows"]
    assert added("slab=4") == ["slab=4"]
    assert added("slab=4 join_probes=True") == ["join_probes", "slab=4"]
    assert added("block_z=64 block_y=4") is None
    assert added("PCBFIELD_FMAD=OFF") is None
    assert added("material_table=True", "join_probes=True material_table=True") is None


def test_the_figure_has_changes_alone_first_and_only_the_cases_of_the_rule(report):
    def gain(change, case, folder="colab_s2", stage="changes"):
        return {
            "folder": folder,
            "stage": stage,
            "change": change,
            "against": "plain",
            "case": case,
            "precision": "float32",
        }

    groups = report.figure_gains(
        [
            gain("join_probes=True material_table=True", "via80", stage="combination"),
            gain("material_table=True", "via80"),
            gain("material_table=True", "via80", stage="combination"),
            gain("pad_rows=True", "rows-255"),
            gain("join_probes=True", "via20", "colab_s1"),
            gain("slab=16", "via20", "colab_s1"),
            gain("slab=2", "via20", "colab_s1"),
        ]
    )
    assert list(groups) == [
        ("join_probes", "colab_s1", "changes"),
        ("material_table", "colab_s2", "changes"),
        ("material_table", "colab_s2", "combination"),  # the same comparison, another stage
        ("slab=2", "colab_s1", "changes"),
        ("slab=16", "colab_s1", "changes"),
        ("join_probes + material_table", "colab_s2", "combination"),
    ]


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check(test, result, value="0.1", limit="0.02"):
    row = {"test": test, "case": "via80", "precision": "float32", "variant": "final"}
    return row | {"value": value, "limit": limit, "result": result}


def checked(report, **files):
    """A folder with the given files; the others have no rows."""
    return {name: [] for name in report.FILES} | {"status.json": None} | files


def test_failures_have_a_section_of_their_own(report):
    pytest_skips = "SKIPPED [1] tests/test_cuda_smoke.py:24: this machine has a GPU"
    stages = {
        "smoke": {"state": "passed", "skipped": [pytest_skips]},
        "curves": {"state": "not finished", "skipped": ["SKIPPED box-cpml-320: no memory"]},
        "cpu": {"state": "not started", "reason": "46 minutes after the first stage"},
        "gpu": {"state": "needs a GPU"},
    }
    rows = [check("T33", "pass"), check("T33", "FAIL")]
    folder = checked(report, **{"status.json": {"stages": stages}, "correctness.csv": rows})
    text = "\n".join(report.failures_part({"colab_s3": folder}))
    assert text.splitlines()[2:] == [
        "- `colab_s3`, stage curves: not finished.",
        "- `colab_s3`, stage curves: SKIPPED box-cpml-320: no memory.",
        "- `colab_s3`, stage cpu: not started, 46 minutes after the first stage.",
        "- `colab_s3`, T33, via80, single, final: FAIL, 0.1 against the limit 0.02.",
    ]
    assert "| colab_s3 | T33 | **FAIL** | 1 |" in report.correctness_part({"colab_s3": folder})
    folder = checked(report, **{"correctness.csv": [check("T33", "pass")]})
    assert "No stage and no check failed" in report.failures_part({"laptop": folder})[2]


def via(name, precision, change, result, steps=("32000", "32000"), quiet="True", **other):
    row = {"via": name, "precision": precision, "materials": "4", "probe_launches_per_step": "1"}
    row |= {"steps_l1": steps[0], "steps_l6": steps[1], "quiet": quiet, "change": change}
    row |= {"published_steps_l1": "32000", "published_steps_l6": "32000", "at_ghz": "2.6"}
    row |= {"entry": "S21", "limit": "1e-08", "test": "T32b", "result": result}
    return row | {"model_to_s_seconds": "300.0"} | other


def test_the_vias_of_session_3_with_a_failure_and_a_report(report):
    rows = [
        via("via20", "float64", "2e-07", "FAIL"),
        via("via20", "float32", "0.0002", "report", ("64000", "32000"), "False", test="", limit=""),
    ]
    folder = checked(report, **{"via.csv": rows})
    lines = report.via_part({"colab_s3": folder, "colab_s2": {"via.csv": []}})
    assert lines[-2:] == [
        "| colab_s3 | via20 | double | 4 | 1 | 32000, 32000 | 32000, 32000 | yes | 2e-07"
        " | S21 at 2.6 GHz | 1e-08 | T32b | **FAIL** | 300.0 |",
        "| colab_s3 | via20 | single | 4 | 1 | 64000, 32000 | 32000, 32000 | no | 0.0002"
        " | S21 at 2.6 GHz |  |  | report | 300.0 |",
    ]
    steps = "32000 and 32000 steps, published 32000 and 32000"
    slow = "64000 and 32000 steps, published 32000 and 32000, stopped before the probes were quiet"
    assert report.failures(folder) == [
        f"T32b, via20, double: FAIL, S changed by 2e-07, limit 1e-08, {steps}",
        f"via20, single: {slow}",  # no test, but its S is not that of a finished run
    ]


def test_the_vias_of_session_1_have_no_columns_for_their_kernels(report):
    folders, _ = report.read_phase5(ROOT / "results" / "phase5")
    lines = [line for line in report.via_part(folders) if line.startswith("| colab_s1")]
    steps = "14000, 14000 | 14000, 14000 | yes"
    assert lines == [
        f"| colab_s1 | via80 | double |  |  | {steps} | 6.845e-10 | S21 at 2.6 GHz | 1e-08 | T32"
        " | pass | 45.6 |",
        f"| colab_s1 | via80 | single |  |  | {steps} | 9.67e-05 | S11 at 0.25 GHz | 0.0003 | T32"
        " | pass | 34.3 |",
    ]


def test_phase5_via_still_writes_the_columns_that_the_report_reads(report):
    import phase5_via

    assert set(via("via20", "float64", "", "")) <= set(phase5_via.HEADER)


def test_the_variants_that_are_identical_to_numpy(report):
    folders, _ = report.read_phase5(ROOT / "results" / "phase5")
    lines = report.identical_part(folders | {"laptop": {"identical.csv": []}})
    # 96 and 200 cases, as V-015 and V-016 say, and the 72 that D-049 expects of session 3
    assert lines[-3:] == [
        "| colab_s1 | 12 of 12 | 96 of 96 | pass |",
        "| colab_s2 | 25 of 25 | 200 of 200 | pass |",
        "| colab_s3 | 9 of 9 | 72 of 72 | pass |",
    ]


def test_a_variant_that_is_not_identical_is_named(report):
    rows = [{"variant": "plain", "identical": "True"} for _ in range(8)]
    rows += [{"variant": "material_table=True", "identical": str(n > 1)} for n in range(8)]
    folder = checked(report, **{"identical.csv": rows})
    lines = report.identical_part({"colab_s3": folder})
    assert lines[-1] == "| colab_s3 | 1 of 2 | 14 of 16 | **FAIL** |"
    failure = "T31, material_table=True: FAIL, 2 of 8 cases are not identical to NumPy"
    assert report.failures(folder) == [failure]


def difference(precision, steps, value, limit):
    row = {"device": "cuda", "boundaries": "mixed", "precision": precision, "steps": steps}
    return row | {"relative_difference": value, "limit": limit}


def test_the_largest_difference_from_numpy_of_each_precision(report):
    rows = [difference("float32", "10", "2e-07", "0.0001")]
    rows += [difference("float32", "1000", "2.18e-05", "0.0001")]
    rows += [
        difference("float64", "100", "5e-12", "1e-12"),
        difference("float64", "1000", "0", "1"),
    ]
    folder = checked(report, **{"cuda_vs_numpy.csv": rows})
    lines = report.numpy_part({"colab_s2": checked(report), "colab_s3": folder})
    assert lines[-2:] == [
        "| colab_s3 | single | 2.18e-05 | mixed, 1000 steps | 0.0001 | pass |",
        "| colab_s3 | double | 5e-12 | mixed, 100 steps | 1e-12 | **FAIL** |",
    ]
    failure = "difference from NumPy, mixed, double, 100 steps: FAIL, 5e-12 against the limit 1e-12"
    assert report.failures(folder) == [failure]
    # A NaN is a failure, wherever it is in the file.
    rows = [difference("float32", "10", value, "0.0001") for value in ("1e-07", "nan", "2e-07")]
    lines = report.numpy_part({"colab_s3": checked(report, **{"cuda_vs_numpy.csv": rows})})
    assert lines[-1] == "| colab_s3 | single | nan | mixed, 10 steps | 0.0001 | **FAIL** |"


def test_the_difference_from_numpy_is_read_from_the_file_of_phase_2(report):
    rows = report.read_rows(ROOT / "results" / "phase2" / "colab_t4", "cuda_vs_numpy.csv")
    lines = report.numpy_part({"colab_s3": {"cuda_vs_numpy.csv": rows}})
    assert lines[-2:] == [
        "| colab_s3 | single | 2.18e-05 | cpml, 1000 steps | 0.0001 | pass |",
        "| colab_s3 | double | 3.58e-14 | mixed, 1000 steps | 1e-12 | pass |",
    ]


def profile(variant, kernel, metric, value, stage="bytes", case="box"):
    row = {"stage": stage, "case": case, "points": "10", "precision": "float32"}
    row |= {"variant": variant, "caches": "emptied before each kernel", "kernel": kernel}
    return row | {"metric": metric, "value": str(value)}


def test_the_bytes_from_memory_are_those_of_both_kernels_per_point(report):
    rows = [
        profile("plain", "update_h_kernel", report.READ, 300),
        profile("plain", "update_h_kernel", report.WRITTEN, 130),
        profile("plain", "update_e_kernel", report.READ, 500),
        profile("plain", "update_e_kernel", report.WRITTEN, 120),
        profile("plain", "record_kernel", report.READ, 1e6),  # not an update
        profile("final", "update_h_kernel", report.READ, 300),
        profile("final", "update_h_kernel", report.WRITTEN, 130),
        profile("final", "update_e_table_kernel", report.READ, 310),
        profile("final", "update_e_table_kernel", report.WRITTEN, 120),
        profile("pad_rows=True", "update_h_kernel", report.READ, 1),
        profile("plain", "triad_kernel", report.READ, 1, stage="triad"),
        profile("plain", "update_h_kernel", "another metric", 1, stage="limits"),
        profile("plain", "update_h_kernel", report.READ, 1, case="stopped"),  # half a profile
    ]
    counted = [memory("plain", 240, 240), memory("final", 240, 30)]
    timed = [{"case": "box", "precision": "float32", "variant": "final", "materials": "4"}]
    files = {"profile.csv": rows, "memory.csv": counted, "throughput.csv": timed}
    lines = report.bytes_part({"colab_s3": checked(report, **files)})
    assert [line for line in lines if line.startswith("| colab_s3")] == [
        "| colab_s3 | bytes | box | single | plain | emptied | 80.0 | 25.0 | 105.0 | 96.0 |",
        "| colab_s3 | bytes | box | single | final | emptied | 61.0 | 25.0 | 86.0 | 75.0 |",
    ]


def test_the_bytes_of_the_first_session_are_those_of_v015(report):
    import phase5_session1

    folders, _ = report.read_phase5(ROOT / "results" / "phase5")
    lines = report.bytes_part(folders)
    where = ("bytes", "box-cpml-256", "float32", "plain")
    rows = folders["colab_s1"]["profile.csv"]
    both = phase5_session1.bytes_from_memory(rows, *where) / 256**3
    [line] = [x for x in lines if x.startswith("| colab_s1 | bytes | box-cpml-256 | single")]
    assert line.split(" | ")[-2] == f"{both:.1f}"


def test_how_busy_the_kernels_of_the_first_session_were(report):
    folders, _ = report.read_phase5(ROOT / "results" / "phase5")
    rows = [line for line in report.busy_part(folders) if line.startswith("| colab_s1")]
    # The memory as in findings.txt of session 1. The 64-bit units are a share of all cycles here:
    # 47.07 and 42.65 % in profile.csv, where findings.txt has 60 % of the active cycles for h.
    assert len(rows) == 4
    assert "| colab_s1 | via20 | double | plain | 88 % | 90 % | 47 % | 43 % |" in rows


def test_without_a_profile_there_is_no_table(report):
    folders = {"laptop": {"profile.csv": [], "memory.csv": [], "throughput.csv": []}}
    assert report.bytes_part(folders)[-1] == "No folder has a profile of these bytes."
    assert report.busy_part(folders)[-1] == "No folder has a profile of the busy units."


def test_profile_fdtd_still_names_the_metrics_and_kernels_as_the_report(report, monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "scripts")
    import profile_fdtd

    assert (report.READ, report.WRITTEN) == (profile_fdtd.READ, profile_fdtd.WRITTEN)
    assert (report.MEMORY_BUSY, report.DOUBLE_UNITS) == (
        profile_fdtd.SECTIONS["SpeedOfLight"],
        profile_fdtd.DOUBLE_UNITS.replace("sustained_active", "sustained_elapsed"),
    )
    assert profile_fdtd.KERNELS == "h|e|e_table"


def test_missing_folders_are_named_and_the_rest_is_reported(report, tmp_path):
    session = tmp_path / "colab_s1"
    session.mkdir()
    throughput = [run(s, case=f"box-cpml-{n}") for n in (64, 128) for s in (1, 1, 2, 2, 2)]
    throughput += [run(1e-3, stage="triad", case="triad") for _ in range(5)]
    write(session / "throughput.csv", throughput)
    rows = [memory("plain", 240, 240, case=f"box-cpml-{n}") for n in (64, 128)]
    write(session / "memory.csv", rows)
    write(session / "verdicts.csv", [verdict("join_probes=True", (1.2, 1.25, 1.3))])
    (session / "machine.json").write_text(json.dumps({"gpu": {"name": "GPU"}, "commit": "abc"}))
    figures = tmp_path / "figures"

    report.main([str(tmp_path), "--figures", str(figures)])

    text = (tmp_path / "summary.md").read_text()
    for name in ("colab_s2", "colab_s3"):
        assert f"- `{name}`: not there yet" in text
    assert "laptop" not in text  # not missing: its run was dropped (D-051)
    missing = "`pairs.csv`, `profile.csv`, `correctness.csv`, `via.csv`, `identical.csv`"
    missing += ", `status.json`"
    assert f"- `colab_s1` has no {missing}." in text
    assert "- `colab_s1`, triad: 120.0 GB/s (120.0 to 120.0)." in text
    # 5 Mpt/s (range 5 to 10) at 96 B per point against 120 GB/s: a limit of 1250 Mpt/s
    assert (
        "| colab_s1 | GPU, plain | box-cpml-64 | single | 5.0 | 5.0 to 10.0 | 1250 | 0.00 |" in text
    )
    # 480 B counted on 10 points, nothing measured
    assert "| colab_s1 | GPU, plain | box-cpml-64 | single | 48.0 |  | solver |" in text
    assert "| colab_s1 | changes | via80 | single | join_probes=True | plain | 1.250 |" in text
    assert "No folder has a choice.csv." in text
    assert (figures / "phase5_speed.png").exists()
    assert (figures / "phase5_changes.png").exists()


def test_only_files_that_a_session_was_meant_to_write_are_missing(report, tmp_path):
    for name in ("colab_s1", "colab_s2"):  # the committed files are complete
        assert report.read_folder(ROOT / "results" / "phase5" / name)["missing"] == []
    for name in report.FOLDERS:
        (tmp_path / name).mkdir()
    folders, _ = report.read_phase5(tmp_path)
    every = ["throughput.csv", "memory.csv", "correctness.csv", "machine.json"]
    # The laptop has no profiler and no status.json. Session 3 compares no changes.
    assert sorted(folders["laptop"]["missing"]) == sorted([*every, "verdicts.csv"])
    assert set(folders["colab_s2"]["missing"]) > {"choice.csv", "pairs.csv"}
    assert not {"choice.csv", "pairs.csv", "verdicts.csv"} & set(folders["colab_s3"]["missing"])
    assert set(folders["colab_s3"]["missing"]) > {"profile.csv", "status.json", "via.csv"}
    assert "via.csv" not in folders["colab_s2"]["missing"]


def test_the_report_agrees_with_v015_on_the_first_session(report):
    folders, _ = report.read_phase5(ROOT / "results" / "phase5")
    text = "\n".join(report.summary(folders, [], {}))
    assert "- `colab_s1`, triad: 257.4 GB/s" in text  # as in findings.txt
    assert "- The CPU of `colab_s1`: Intel Xeon CPU @ 2.00GHz, 2 vCPUs." in text
    # The speed and the share of the limit in V-015, on the row of box-cpml-256 in single
    row = "| colab_s1 | Tesla T4, plain | box-cpml-256 | single |"
    row += " 2062 | 2062 to 2065 | 2487 | 0.83 |"
    assert row in text


def test_the_memory_of_a_curve_is_that_of_its_last_attempt_and_its_own_build(report):
    def row(counted, attempt="", x86_64_v3="False", stage="curves"):
        values = memory("plain", 0, 0)
        values |= {"device": "cpu", "machine": "CPU", "threads": "8", "x86_64_v3": x86_64_v3}
        return values | {"stage": stage, "attempt": attempt, "counted": str(counted)}

    rows = [row(100, "1"), row(110, "1"), row(200, "1 again"), row(300, "2"), row(310, "2")]
    rows += [row(400, x86_64_v3="True"), row(500, stage="steady")]
    lines = report.memory_part({"laptop": {"memory.csv": rows}})
    cells = [line.split(" | ")[1:5] for line in lines if line.startswith("| laptop")]
    assert cells == [
        ["C++, 8 threads", "box", "single", "30.0"],
        ["C++, 8 threads, x86-64-v3", "box", "single", "40.0"],
    ]


def test_the_gpu_is_compared_with_the_best_thread_count_here_and_on_the_laptop(report):
    def runs(seconds, **other):
        return [run(seconds, **other) for _ in range(5)]

    colab = runs(0.01)  # 1000 Mpt/s on the GPU
    colab += runs(1, device="cpu", threads="1") + runs(0.5, device="cpu", threads="2")
    colab += runs(2, device="numpy")
    laptop = runs(0.4, device="cpu", threads="4") + runs(0.25, device="cpu", threads="8")
    folders = {"laptop": {"throughput.csv": laptop}, "colab_s1": {"throughput.csv": colab}}
    lines = report.speedup_part(folders)
    # From the third column of the table: CPU from, CPU, case, precision, GPU Mpt/s, CPU Mpt/s with
    # its range, ratio
    rows = [line[2:-2].split(" | ")[2:] for line in lines if line.startswith("| colab_s1 |")]
    assert rows == [
        [
            "colab_s1",
            "C++, 2 threads",
            "box-cpml-64",
            "single",
            "1000",
            "20.0",
            "20.0 to 20.0",
            "50",
        ],
        ["colab_s1", "NumPy", "box-cpml-64", "single", "1000", "5.0", "5.0 to 5.0", "200"],
        ["laptop", "C++, 8 threads", "box-cpml-64", "single", "1000", "40.0", "40.0 to 40.0", "25"],
    ]
    assert not any(line.startswith("| laptop |") for line in lines)  # the laptop has no GPU


def test_the_figure_of_speeds_shows_the_last_session_with_curves(report):
    boxes = {"throughput.csv": [run(1)]}
    others = {"throughput.csv": [run(1, case="via80"), run(1, stage="triad")]}
    folders = {"colab_s1": boxes, "colab_s2": boxes, "colab_s3": others}
    assert report.last_with_boxes(folders) == "colab_s2"
    assert report.last_with_boxes({"colab_s3": others}) is None


def test_the_figure_of_speeds_on_the_committed_files(report):
    folders, _ = report.read_phase5(ROOT / "results" / "phase5")
    assert report.last_with_boxes(folders) == "colab_s3"
    figure = report.speed_figure(folders)
    [legend] = figure.legends
    assert legend.get_title().get_text() == "GPU: Tesla T4. CPU: Intel Xeon CPU @ 2.00GHz, 2 vCPUs."
    solvers = ["GPU, plain solver", "GPU, final solver"]
    limits = [f"GPU, limit of memory bandwidth, {name}" for name in ("plain", "final")]
    others = ["CPU, C++, 1 thread", "CPU, C++, 2 threads", "CPU, NumPy"]
    assert [text.get_text() for text in legend.get_texts()] == solvers + limits + others
    figure.canvas.draw()
    for panel in figure.axes:
        assert len(panel.containers) == len(solvers + others)  # curves with their ranges
        markers = {curve.lines[0].get_marker() for curve in panel.containers}
        assert len(markers) == len(panel.containers)  # told apart without color
        assert not legend.get_window_extent().overlaps(panel.get_tightbbox())
    report.plt.close(figure)


def test_the_words_for_the_changes(report):
    assert set(report.CHANGE_NAMES) == set(report.FIGURE_CHANGES)
    assert set(report.FIGURE_CASES) == set(report.RULE_CASES)
    groups = [("slab=1", "colab_s1", "changes"), ("slab=16", "colab_s1", "changes")]
    groups += [("join_probes + pad_rows", "colab_s2", "combination")]
    assert report.change_labels(groups) == [
        "slabs of 1 plane",
        "slabs of 16 planes",
        "one launch for all probes\n+ padded rows",
    ]
    # The same change measured twice: only then the label says where.
    groups = [("join_probes", "colab_s2", stage) for stage in ("changes", "combination")]
    assert report.change_labels(groups) == [
        "one launch for all probes\n(colab_s2, changes)",
        "one launch for all probes\n(colab_s2, combination)",
    ]


def test_the_figure_of_changes_shows_every_point_of_the_committed_files(report):
    folders, _ = report.read_phase5(ROOT / "results" / "phase5")
    all_gains = [gain for folder in folders.values() for gain in report.gains(folder)]
    groups = report.figure_gains(all_gains)
    figure = report.changes_figure(all_gains)
    for panel, precision in zip(figure.axes, report.PRECISIONS, strict=True):
        points = [key for by_case in groups.values() for key in by_case if key[1] == precision]
        assert len(panel.containers) == len(points)
        # Every point but those of slabs has a black mark at its bound.
        marks = [line for line in panel.lines if line.get_marker() == "|" and len(line.get_xdata())]
        marks = [line for line in marks if line.get_color() == "black"]
        slabs = [
            name
            for (name, _, _), by_case in groups.items()
            for key in by_case
            if key[1] == precision and name.startswith("slab")
        ]
        assert (len(slabs), len(marks)) == (8, len(points) - 8)
    # No label lies on the next one, and the legend lies on nothing.
    figure.canvas.draw()
    labels = [label.get_window_extent() for label in figure.axes[0].get_yticklabels()]
    assert len(labels) == len(groups)
    assert all(low.y1 < high.y0 for high, low in zip(labels, labels[1:], strict=False))
    [legend] = figure.legends
    for panel in figure.axes:
        assert not legend.get_window_extent().overlaps(panel.get_tightbbox())
    report.plt.close(figure)


def test_the_report_on_the_committed_files_of_session_3(report):
    """Numbers computed by hand from colab_s3/throughput.csv: the five seconds of a curve sorted,
    the third is the median, and the speed is points * steps / seconds."""
    folders, missing = report.read_phase5(ROOT / "results" / "phase5")
    assert missing == []
    text = "\n".join(report.summary(folders, missing, {}))
    # box-cpml-128 has 2097152 points. Final in single, 937 steps: median 0.866387217 s, slowest
    # 0.867186785 s, fastest 0.865513362 s.
    assert "| colab_s3 | Tesla T4, final | box-cpml-128 | single | 2268 | 2266 to 2270 |" in text
    # C++ on 2 threads, 8 steps: median 1.056193579 s, slowest 2.075068923 s, fastest 1.027959854 s,
    # so 15.88, 8.085 and 16.32 Mpt/s, and 2268.1 / 15.88 = 142.8.
    assert "| C++, 2 threads | box-cpml-128 | single | 2268 | 15.9 | 8.1 to 16.3 | 143 |" in text
    slowest = (
        "took up to 1.965 times as long as their median (C++, 2 threads, box-cpml-128, single)"
    )
    assert slowest in text  # 2.075068923 / 1.056193579
    # via80 in single, 1681 steps: median 0.996498928 s for plain and 0.716504977 s for final, so
    # 0.5928 and 0.4262 ms per step and a gain of 1.3908.
    assert (
        "| via80 | single | 0.5928 | 0.5919 to 0.593 | 0.4262 | 0.4248 to 0.4317 | 1.391 |" in text
    )
    assert "- `colab_s3`: from 1.008 (box-cpml-320 in double) to 1.391 (via80 in single)." in text
    # The triad: 67108864 points of 12 B, 323 times, in a median of 0.998931310 s.
    assert "- `colab_s3`, triad: 260.4 GB/s" in text
    # The limit of final on box-cpml-128, from its fields, coefficients and psi in memory.csv:
    # 3 * 50331648 + 6300668 + 2 * 15728640 = 188752892 B, 90.004 per point.
    # 260.39e9 / 90.004 = 2893e6.
    assert "| single | 2268 | 2266 to 2270 | 2893 | 0.78 |" in text
    # The CPU ran the two small boxes and via80, so the others have no ratio.
    assert "Not timed on it, so without a ratio: box-cpml-192, box-cpml-256, box-cpml-320," in text
    ratios = [line for line in report.speedup_part(folders) if line.startswith("| colab_s3")]
    cases = {line.split(" | ")[4] for line in ratios}
    assert cases == {"box-cpml-64", "box-cpml-128", "via80"}
    assert "\n\n\n" not in text


def test_the_gpu_hands_out_memory_in_pieces_of_2_mib(report):
    """The part Memory says so, as the reason why a small solver measures less than it counts."""
    for name in ("colab_s1", "colab_s3"):
        rows = report.read_rows(ROOT / "results" / "phase5" / name, "memory.csv")
        measured = [int(r["measured"]) for r in rows if r["device"] == "cuda" and r["measured"]]
        assert measured
        assert all(value % 2**21 == 0 for value in measured)
