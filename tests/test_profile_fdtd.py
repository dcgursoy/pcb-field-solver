"""Tests of scripts/profile_fdtd.py and profile_target.py.

There is no GPU here, and the tests have to choose which launches ncu sees. So a stand-in takes
the place of ncu and of the CUDA solver. It runs the program that ncu would run, notes every launch,
applies the filters of the command line itself and prints a table in the format of the real output,
whose header is that of the first Colab session's files in results/phase5/colab_s1/ncu/. The tests
can then say which launches were profiled. They cannot say that ncu takes the options in the same
way.
"""

import argparse
import csv
import importlib
import json
import re
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pcbfield.fdtd_model import FdtdModel

ROOT = Path(__file__).resolve().parent.parent
RECORDED = ROOT / "results" / "phase0_colab_t4" / "profiler.txt"
HEADER = next(line for line in RECORDED.read_text().splitlines() if line.startswith('"ID"'))
HEADER = HEADER.replace('"Section Name",', '"Section Name","Body Item Label",')

BYTES = ["dram__bytes_read.sum", "dram__bytes_write.sum"]
HIT_RATES = ["l1tex__t_sector_hit_rate.pct", "lts__t_sector_hit_rate.pct"]
# One metric of each section, read in the section files of ncu 2025.3.1.
SECTIONS = {
    "SpeedOfLight": ("gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed", "%"),
    "MemoryWorkloadAnalysis": ("lts__t_sector_hit_rate.pct", "%"),
    "WarpStateStats": (
        "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
        "inst",
    ),
    "InstructionStats": ("smsp__inst_executed.sum", "inst"),
    "Occupancy": ("sm__warps_active.avg.pct_of_peak_sustained_active", "%"),
}
SHAPE = (5, 6, 70)  # so that blocks of every shape need another grid
PLAIN = [("update_h_kernel", (3, 2, 5), (32, 4, 1)), ("update_e_kernel", (3, 2, 5), (32, 4, 1))]

# What decides how ncu prints. With any other value the table lacks metrics, has their descriptions
# in place of their names, has scaled units, or has lines that are shorter than the header.
PRINTING = {
    "csv": True,
    "page": "details",
    "print_details": "all",
    "print_metric_name": "name",
    "print_units": "base",
    "apply_rules": "no",
    "force_overwrite": True,
}


def ncu_options(words):
    """The options of ncu that the script uses, with the defaults of ncu 2025.3.1 (ncu --help)."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--csv", action="store_true")
    parser.add_argument("--page")
    parser.add_argument("--print-details", default="header")
    parser.add_argument("--print-metric-name", default="label")
    parser.add_argument("--print-units", default="auto")
    parser.add_argument("--apply-rules", default="yes")
    parser.add_argument("--force-overwrite", action="store_true")
    parser.add_argument("--export", type=Path)
    parser.add_argument("--clock-control", default="base")
    parser.add_argument("--replay-mode", default="kernel")
    parser.add_argument("--cache-control", default="all")
    parser.add_argument("--kernel-name", required=True)
    parser.add_argument("--launch-skip", type=int, default=0)
    parser.add_argument("--launch-count", type=int, required=True)
    parser.add_argument("--section", action="append", default=[], dest="sections")
    parser.add_argument("--metrics", type=lambda text: text.split(","), required=True)
    return parser.parse_args(words)


class StandIn:
    """Takes the place of ncu and of the solver that runs under it."""

    def __init__(self, profile_target, module):
        self.profile_target, self.module = profile_target, module
        self.launches = []  # (step, kernel, grid, block) of the program that runs now
        self.programs = []  # one entry per profile
        self.change_launch = lambda launch: launch
        self.ignored_options = "none"  # the options whose names begin like this have no effect
        self.wrong_precision = None
        self.values = {}  # metric: what ncu prints in place of the number
        self.lost = 0  # so many launches are missing at the end of the table
        self.status = 0

    def solver(stand_in, model, device, precision, **options):
        """Launches kernels in the order of CudaFdtd::run in cuda/fdtd_cuda.cu."""
        assert device == "cuda"
        program = {"options": options, "precision": precision, "steps": 0, "start": set()}
        stand_in.programs.append(program)
        used = stand_in.module.CudaOptions()
        for name, value in options.items():
            if not name.startswith(stand_in.ignored_options):
                setattr(used, name, value)
        updates = stand_in.module.make_launches(model.shape, used)
        kernel_for_h = "update_h_shared_kernel" if used.shared_memory else "update_h_kernel"
        kernel_for_e = {
            (False, False): "update_e_kernel",
            (True, False): "update_e_table_kernel",
            (False, True): "update_e_mixed_kernel",
        }[used.material_table, used.mixed_precision]
        kernels = [kernel_for_h, kernel_for_e]
        if used.one_kernel:
            kernels = [
                "update_h_and_e_table_kernel" if used.material_table else "update_h_and_e_kernel"
            ]
        points = [len(probe.weights) for probe in model.probes.values()]
        if used.join_probes and points:
            probes = [("record_joined_kernel", ((sum(points) + 127) // 128, 1, 1))]
        else:
            probes = [("record_kernel", ((count + 127) // 128, 1, 1)) for count in points]

        def launch(step, kernel, grid, block):
            stand_in.launches.append(stand_in.change_launch((step, kernel, grid, block)))

        def run(steps):
            program["steps"] += steps
            for step in range(1, steps + 1):
                for u in updates:
                    for kernel in kernels:
                        launch(step, kernel, tuple(u.grid), tuple(u.block))
                launch(step, "add_source_kernel", (1, 1, 1), (128, 1, 1))
                for kernel, grid in probes:
                    launch(step, kernel, grid, (128, 1, 1))

        return SimpleNamespace(
            dtype=np.dtype(stand_in.wrong_precision or precision),
            shape=model.shape,
            run=run,
            set_field=lambda name, values: program["start"].add(name),
            launches=lambda: updates,
            probe_launches=lambda: len(probes) * program["steps"],
            materials=lambda: 5 if used.material_table else 0,
            mixed_precision=lambda: used.mixed_precision,
            shared_memory=lambda: used.shared_memory,
            pad_rows=lambda: used.pad_rows,
            one_kernel=lambda: used.one_kernel,
            device_bytes=dict,
        )

    def make_triad(self, b, c, s):
        self.programs.append({"triad": (b.nbytes, c.nbytes)})
        launch = "triad_kernel", (len(b) // 256, 1, 1), (256, 1, 1)
        return SimpleNamespace(
            run=lambda steps: self.launches.extend((n + 1, *launch) for n in range(steps))
        )

    def run(self, command):
        """ncu. The bytes it prints tell the step: n bytes read and 100 n written in step n."""
        script = next(i for i, word in enumerate(command) if word.endswith("profile_target.py"))
        self.launches = []
        try:
            self.profile_target.main(command[script + 1 :])
        except ValueError as error:  # shared memory without its blocks; a program would end here
            return 1, str(error)
        assert command[0] == "ncu"
        options = ncu_options(command[1 : script - 1])
        assert {name: getattr(options, name) for name in PRINTING} == PRINTING
        options.export.write_text("report")
        self.programs[-1] |= {"ncu": options, "case": command[script + 1]}

        prefix, _, pattern = options.kernel_name.partition("regex:")
        assert prefix == "", "without regex: ncu takes the name literally"
        matching = [launch for launch in self.launches if re.search(pattern, launch[1])]
        profiled = matching[options.launch_skip :][: options.launch_count]
        self.programs[-1]["profiled"] = profiled
        metrics = [(name, "byte" if "bytes" in name else "%") for name in options.metrics]
        metrics += [SECTIONS[section] for section in options.sections]
        metrics += [("gpu__time_duration.sum", "ns"), ("dram__bytes.sum.per_second", "byte/s")]
        metrics += [("gpc__cycles_elapsed.avg.per_second", "hz")]
        lines = ["==PROF== Connected to process 9 (/usr/bin/python3.13)", HEADER]
        for number in range(len(profiled) - self.lost):
            step, kernel, grid, block = profiled[number]
            launch = f'"{number}","9","python","host","void {kernel}<float>(View<float>, int)"'
            launch += f',"1","7","{block}","{grid}","0","7.5"'
            for name, unit in metrics:
                value = {BYTES[0]: step, BYTES[1]: 100 * step}.get(name, 12.5)
                value = self.values.get(name, value)
                lines.append(f'{launch},"Section","","{name}","{unit}","{value}"')
        return self.status, "\n".join(lines)


def small_model(probes):
    model = FdtdModel(*[np.arange(n) * 1e-3 for n in SHAPE], boundaries="pec")
    if probes:
        model.add_probe("small", "Hy", (1, 1, slice(0, 2)))
        model.add_probe("large", "Ez", (1, slice(None), slice(0, 30)))  # 180 points
    return model


@pytest.fixture
def scripts(cuda_module, monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "scripts")
    names = ("bench_fdtd", "profile_target", "profile_fdtd")
    scripts = SimpleNamespace(**{name: importlib.import_module(name) for name in names})
    # What these two find out is tested elsewhere, and on a Windows drive it takes a while.
    monkeypatch.setattr(scripts.bench_fdtd, "run", lambda command: (0, "0123456789ab\n"))
    monkeypatch.setattr(scripts.bench_fdtd, "describe_machine", dict)
    return scripts


@pytest.fixture
def stand_in(scripts, cuda_module, monkeypatch):
    stand_in = StandIn(scripts.profile_target, cuda_module)
    monkeypatch.setattr(scripts.profile_target, "CompiledFdtd", stand_in.solver)
    monkeypatch.setattr(scripts.profile_fdtd, "run", stand_in.run)
    monkeypatch.setattr(scripts.profile_fdtd, "gpu_state", lambda: {"ecc": "Enabled"})
    monkeypatch.setattr(cuda_module, "device_info", lambda: {"name": "stand-in"})
    monkeypatch.setattr(cuda_module, "make_triad", stand_in.make_triad)
    for name, case in scripts.bench_fdtd.CASES.items():
        build = partial(small_model, probes=name.startswith("via"))
        case = replace(case, points=int(np.prod(SHAPE)), build=build)
        monkeypatch.setitem(scripts.bench_fdtd.CASES, name, case)
    return stand_in


def read(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


# ---- what is run ---------------------------------------------------------------------------------

SINGLE, DOUBLE = "float32", "float64"
JOIN = {"join_probes": True}
BLOCKS = [{"block_z": z, "block_y": y} for z, y in ((64, 4), (128, 1), (1, 128))]
SLABS = [{"slab": n} for n in (1, 2, 4, 16)]
TABLE = {"material_table": True}
MIXED = {"mixed_precision": True}
PAD = {"pad_rows": True}
ONE = {"one_kernel": True}
BLOCK = {"block_z": 32, "block_y": 8}
SHARED = [BLOCK, BLOCK | {"shared_memory": True}]  # what it is compared with comes first
# The profiles of D-036 and D-039: case, precision, options.
PROFILES = {
    "limits": [(c, p, {}) for c in ("box-cpml-256", "via20") for p in (SINGLE, DOUBLE)],
    "bytes": [(f"box-cpml-{n}", p, {}) for n in (192, 256, 320) for p in (SINGLE, DOUBLE)],
    "changes": [
        ("via20", SINGLE, options) for options in ({}, JOIN, *BLOCKS, TABLE, PAD, ONE, *SHARED)
    ]
    + [("via20", DOUBLE, options) for options in ({}, JOIN, TABLE, MIXED, PAD, ONE, *SHARED)],
    "reuse": [("box-cpml-192", p, options) for p in (SINGLE, DOUBLE) for options in ({}, *SLABS)],
}


@pytest.mark.parametrize("stage", PROFILES)
def test_profiles_of_a_stage(scripts, stand_in, tmp_path, stage):
    assert scripts.profile_fdtd.main([stage, "--output", str(tmp_path)]) == 0
    programs = stand_in.programs
    assert [(p["case"], p["precision"], p["options"]) for p in programs] == PROFILES[stage]
    for program in programs:
        assert program["steps"] == 10
        assert program["start"] == {"Ex", "Ey", "Ez"}
        assert {step for step, *_ in program["profiled"]} == {3}
        options = program["ncu"]
        assert options.clock_control == "none"
        caches = options.replay_mode, options.cache_control
        assert caches == (("application", "none") if stage == "reuse" else ("kernel", "all"))
        assert options.sections == (list(SECTIONS) if stage == "limits" else [])
        if stage == "limits":
            assert any("fp64" in name for name in options.metrics)
        else:
            assert options.metrics == BYTES + HIT_RATES * (stage == "bytes")
    reports = {program["ncu"].export for program in programs}
    assert reports == set((tmp_path / "ncu").glob("*.ncu-rep"))
    assert len(reports) == len(programs)
    results = read(tmp_path / "correctness.csv")
    assert [(row["test"], row["result"]) for row in results] == [("profile", "pass")] * len(
        programs
    )


def test_chosen_changes_and_all_of_them_together(scripts, stand_in, tmp_path):
    """Session 2 profiles the changes it measures, and what the stage combination put together."""
    together = JOIN | TABLE | PAD
    combined = {SINGLE: {"changes": ["join_probes", "material_table", "pad_rows"]}}
    combined[SINGLE]["options"] = together
    combined[DOUBLE] = {"changes": [], "options": {}}
    (tmp_path / "combination.json").write_text(json.dumps(combined))
    command = ["changes", "--output", str(tmp_path), "--changes", "material_table", "shared_memory"]
    assert scripts.profile_fdtd.main(command) == 0
    expected = [(SINGLE, options) for options in ({}, TABLE, *SHARED, together)]
    expected += [(DOUBLE, options) for options in ({}, TABLE, *SHARED)]
    assert [(p["precision"], p["options"]) for p in stand_in.programs] == expected
    variants = {row["variant"] for row in read(tmp_path / "profile.csv")}
    assert "join_probes=True material_table=True pad_rows=True" in variants


def test_new_kernels_are_profiled_under_their_names(scripts, stand_in, tmp_path):
    """Otherwise their bytes could not be told from those of the plain kernels."""
    command = ["changes", "--output", str(tmp_path), "--precisions", DOUBLE]
    assert scripts.profile_fdtd.main(command) == 0
    rows = read(tmp_path / "profile.csv")
    for variant, kernels in {
        "mixed_precision=True": {"update_h_kernel", "update_e_mixed_kernel"},
        "one_kernel=True": {"update_h_and_e_kernel"},
        "block_z=32 block_y=8": {"update_h_kernel", "update_e_kernel"},
        "block_z=32 block_y=8 shared_memory=True": {"update_h_shared_kernel", "update_e_kernel"},
    }.items():
        found = {row["kernel"] for row in rows if row["variant"] == variant}
        assert found == kernels | {"record_kernel"}


def test_every_launch_of_the_third_step_is_profiled(scripts, stand_in, tmp_path):
    for stage in ("changes", "reuse"):
        command = [stage, "--output", str(tmp_path), "--precisions", SINGLE]
        assert scripts.profile_fdtd.main(command) == 0
    profiled = {
        str(program["options"]): [launch[1:] for launch in program["profiled"]]
        for program in stand_in.programs[
            1:
        ]  # the plain kernels of "reuse" replace those of "changes"
    }
    probes = [("record_kernel", (n, 1, 1), (128, 1, 1)) for n in (1, 2)]
    assert [launch[1:] for launch in stand_in.programs[0]["profiled"]] == PLAIN + probes

    def updates(grid, block):
        return [("update_h_kernel", grid, block), ("update_e_kernel", grid, block)]

    assert (
        profiled
        == {
            str({}): PLAIN,
            str(JOIN): [*PLAIN, ("record_joined_kernel", (2, 1, 1), (128, 1, 1))],
            str(TABLE): [PLAIN[0], ("update_e_table_kernel", *PLAIN[1][1:]), *probes],
            str(PAD): PLAIN + probes,  # the same kernels on other arrays
            str(ONE): [("update_h_and_e_kernel", *PLAIN[0][1:]), *probes],
            str(SHARED[0]): updates((3, 1, 5), (32, 8, 1)) + probes,
            str(SHARED[1]): [
                ("update_h_shared_kernel", (3, 1, 5), (32, 8, 1)),
                ("update_e_kernel", (3, 1, 5), (32, 8, 1)),
                *probes,
            ],
            str(BLOCKS[0]): updates((2, 2, 5), (64, 4, 1)) + probes,
            str(BLOCKS[1]): updates((1, 6, 5), (128, 1, 1)) + probes,
            str(BLOCKS[2]): updates((70, 1, 5), (1, 128, 1)) + probes,
            str(SLABS[0]): updates((3, 2, 1), (32, 4, 1)) * 5,
            str(SLABS[1]): updates((3, 2, 2), (32, 4, 1)) * 2 + updates((3, 2, 1), (32, 4, 1)),
            str(SLABS[2]): updates((3, 2, 4), (32, 4, 1)) + updates((3, 2, 1), (32, 4, 1)),
            str(SLABS[3]): PLAIN,
        }
    )


# ---- what is written -----------------------------------------------------------------------------


def test_launches_are_added_up_per_kernel(scripts, stand_in, tmp_path):
    command = ["reuse", "--output", str(tmp_path), "--precisions", DOUBLE, "--session", "s1"]
    assert scripts.profile_fdtd.main(command) == 0
    rows = [row for row in read(tmp_path / "profile.csv") if row["variant"] == "slab=2"]
    assert [(r["kernel"], r["launches"], r["metric"], r["unit"], r["value"]) for r in rows] == [
        (kernel, "3", metric, "byte", value)
        for kernel in ("update_e_kernel", "update_h_kernel")
        for metric, value in zip(BYTES, ("9.0", "900.0"), strict=True)  # 3 launches in step 3
    ]
    for name, value in {
        "case": "box-cpml-192",
        "precision": DOUBLE,
        "points": "2100",
        "session": "s1",
        "stage": "reuse",
        "ecc": "Enabled",
        "caches": "kept",
    }.items():
        assert {row[name] for row in rows} == {value}
    assert (tmp_path / "ncu" / "reuse_box-cpml-192_float64_slab=2.txt").exists()


def test_no_time_and_no_speed_is_written(scripts, stand_in, tmp_path):
    assert scripts.profile_fdtd.main(["limits", "--output", str(tmp_path)]) == 0
    rows = read(tmp_path / "profile.csv")
    assert {row["unit"] for row in rows} == {"%", "inst"}
    assert {name for name, _ in SECTIONS.values()} < {row["metric"] for row in rows}
    assert {row["caches"] for row in rows} == {"emptied before each kernel"}


# ---- profiles that cannot be used ----------------------------------------------------------------


def wrong_grid(launch):
    step, kernel, grid, block = launch
    return (step, kernel, (grid[0] + 1, *grid[1:]), block) if kernel[7] == "e" else launch


def wrong_block(launch):
    step, kernel, grid, block = launch
    return step, kernel, grid, (block[1], block[0], block[2])


def other_kernel(launch):
    step, kernel, *shape = launch
    return (step, kernel.replace("_e_", "_h_"), *shape)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"change_launch": wrong_grid}, "not asked for: [('update_e_kernel', (4, 2, 5)"),
        ({"change_launch": wrong_block}, "not asked for: [('update_e_kernel', (3, 2, 5), (4, 32"),
        ({"change_launch": other_kernel}, "not seen: [('update_e_kernel'"),
        ({"wrong_precision": DOUBLE}, "the solver has precision float64, not float32"),
        ({"values": {BYTES[1]: "n/a"}}, "update_h_kernel has no value of dram__bytes_write.sum"),
        ({"status": 1}, "exit status 1"),
    ],
)
def test_profile_of_something_else_is_refused(
    scripts, stand_in, tmp_path, capsys, monkeypatch, change, message
):
    for name, value in change.items():
        monkeypatch.setattr(stand_in, name, value)
    command = ["bytes", "--output", str(tmp_path), "--cases", "box-cpml-192"]
    assert scripts.profile_fdtd.main([*command, "--precisions", SINGLE]) == 1
    assert message in capsys.readouterr().out
    assert [row["result"] for row in read(tmp_path / "correctness.csv")] == ["FAIL"]
    assert not (tmp_path / "profile.csv").exists()


@pytest.mark.parametrize("metric", [name for name, _ in SECTIONS.values()])
def test_profile_without_a_section_is_refused(scripts, stand_in, tmp_path, capsys, metric):
    """ncu only warns if it cannot collect a section."""
    stand_in.values = {metric: "n/a"}
    command = ["limits", "--output", str(tmp_path), "--cases", "via20", "--precisions", SINGLE]
    assert scripts.profile_fdtd.main(command) == 1
    assert f"update_e_kernel has no value of {metric}\n" in capsys.readouterr().out
    assert not (tmp_path / "profile.csv").exists()


def test_profile_that_lacks_a_launch_is_refused(scripts, stand_in, tmp_path, capsys):
    """Slabs have equal launches. With one too few, the bytes of a step would be too low."""
    stand_in.lost = 1
    command = ["reuse", "--output", str(tmp_path), "--precisions", SINGLE]
    assert scripts.profile_fdtd.main(command) == 1
    assert "ncu saw 9 launches in place of 10" in capsys.readouterr().out  # slab=1
    results = {row["variant"]: row["result"] for row in read(tmp_path / "correctness.csv")}
    assert results == dict.fromkeys(("plain", "slab=1", "slab=2", "slab=4", "slab=16"), "FAIL")
    assert not (tmp_path / "profile.csv").exists()


def test_case_that_does_not_fit_is_a_failure(scripts, stand_in, tmp_path, monkeypatch):
    """The other cases are still profiled."""
    monkeypatch.setattr(
        scripts.bench_fdtd, "fits_in_host_memory", lambda case: case.name != "box-cpml-256"
    )
    command = ["bytes", "--output", str(tmp_path), "--precisions", SINGLE]
    assert scripts.profile_fdtd.main(command) == 1
    assert [p["case"] for p in stand_in.programs] == ["box-cpml-192", "box-cpml-320"]


@pytest.mark.parametrize(
    ("option", "stage", "precision"),
    [
        ("block", "changes", SINGLE),
        ("join_probes", "changes", SINGLE),
        ("material_table", "changes", SINGLE),
        ("mixed_precision", "changes", DOUBLE),
        ("shared_memory", "changes", SINGLE),
        ("pad_rows", "changes", SINGLE),
        ("one_kernel", "changes", SINGLE),
        ("slab", "reuse", SINGLE),
    ],
)
def test_solver_that_ignores_an_option_is_refused(
    scripts, stand_in, tmp_path, option, stage, precision
):
    """The other profiles are still made and kept."""
    stand_in.ignored_options = option
    command = [stage, "--output", str(tmp_path), "--precisions", precision]
    assert scripts.profile_fdtd.main(command) == 1
    for row in read(tmp_path / "correctness.csv"):
        # A slab of 16 planes is the whole grid of this test.
        wrong = option in row["variant"] and row["variant"] != "slab=16"
        assert row["result"] == ("FAIL" if wrong else "pass"), row["variant"]


def test_account_of_an_older_profile_is_not_used(scripts, stand_in, tmp_path, monkeypatch):
    command = ["bytes", "--output", str(tmp_path), "--cases", "box-cpml-192"]
    command += ["--precisions", SINGLE]
    assert scripts.profile_fdtd.main(command) == 0
    old_output = (tmp_path / "ncu" / "bytes_box-cpml-192_float32_plain.txt").read_text()
    monkeypatch.setattr(scripts.profile_fdtd, "run", lambda command: (0, old_output))
    assert scripts.profile_fdtd.main(command) == 1


def test_account_of_the_solver_is_compared(scripts):
    """Each entry alone: what the solver says about itself against what was asked for."""
    where = {"points": 2100, "precision": SINGLE}
    asked = [*PLAIN, ("record_kernel", (1, 1, 1), (128, 1, 1))]
    account = where | {"steps": 10, "update_launches": [[[3, 2, 5], [32, 4, 1]]]}
    account |= {"probe_launches": 10, "materials": 0}
    account |= {"mixed_precision": False, "shared_memory": False, "pad_rows": False}
    account |= {"one_kernel": False}
    options = {}
    assert scripts.profile_fdtd.why_solver_differs(account, where, asked, options) == []
    for name, value in {
        "points": 2101,
        "precision": DOUBLE,
        "update_launches": [[[3, 2, 5], [4, 32, 1]]],
        "probe_launches": 1,
        "materials": 5,
        "mixed_precision": True,
        "shared_memory": True,
        "pad_rows": True,
        "one_kernel": True,
    }.items():
        differs = scripts.profile_fdtd.why_solver_differs(account | {name: value}, where, asked, {})
        assert len(differs) == 1
    asked[1] = ("update_e_table_kernel", *PLAIN[1][1:])
    assert len(scripts.profile_fdtd.why_solver_differs(account, where, asked, options)) == 1
    account["materials"] = 5
    assert scripts.profile_fdtd.why_solver_differs(account, where, asked, options) == []
    asked[1] = ("update_e_mixed_kernel", *PLAIN[1][1:])
    assert len(scripts.profile_fdtd.why_solver_differs(account, where, asked, options)) == 2
    account |= {"materials": 0, "mixed_precision": True}
    assert scripts.profile_fdtd.why_solver_differs(account, where, asked, options) == []
    asked[0] = ("update_h_shared_kernel", *PLAIN[0][1:])
    assert len(scripts.profile_fdtd.why_solver_differs(account, where, asked, options)) == 1
    account["shared_memory"] = True
    assert scripts.profile_fdtd.why_solver_differs(account, where, asked, options) == []
    options = {"pad_rows": True}  # which no launch shows
    assert len(scripts.profile_fdtd.why_solver_differs(account, where, asked, options)) == 1
    account["pad_rows"] = True
    assert scripts.profile_fdtd.why_solver_differs(account, where, asked, options) == []
    asked[:2] = [("update_h_and_e_kernel", *PLAIN[0][1:])]
    account |= {"mixed_precision": False, "shared_memory": False}
    assert len(scripts.profile_fdtd.why_solver_differs(account, where, asked, options)) == 1
    account["one_kernel"] = True
    assert scripts.profile_fdtd.why_solver_differs(account, where, asked, options) == []
    asked[0] = ("update_h_and_e_table_kernel", *PLAIN[0][1:])
    assert len(scripts.profile_fdtd.why_solver_differs(account, where, asked, options)) == 1
    account["materials"] = 5
    assert scripts.profile_fdtd.why_solver_differs(account, where, asked, options) == []


# ---- triad ---------------------------------------------------------------------------------------


def test_triad_is_profiled(scripts, stand_in, tmp_path):
    written = 256 * 1024**2
    stand_in.values = {BYTES[0]: 2 * written, BYTES[1]: written}
    assert scripts.profile_fdtd.main(["triad", "--output", str(tmp_path)]) == 0
    (program,) = stand_in.programs
    assert program["triad"] == (256 * 1024**2, 256 * 1024**2)
    assert program["profiled"] == [(3, "triad_kernel", (262144, 1, 1), (256, 1, 1))]
    rows = read(tmp_path / "correctness.csv")
    assert [(row["test"], float(row["value"]), row["result"]) for row in rows] == [
        ("profile", 0, "pass"),
        ("read over written", 2, "pass"),
        ("counted over known bytes", 1, "pass"),
    ]
    rows = read(tmp_path / "profile.csv")
    assert {row["metric"]: float(row["value"]) for row in rows} == stand_in.values


@pytest.mark.parametrize(
    ("read_bytes", "written_bytes", "results"),
    [
        (800, 400, ["pass", "pass"]),
        (800, 384, ["pass", "pass"]),  # 4 % more than twice as much
        (800, 424, ["compare", "pass"]),
        (800, 376, ["compare", "pass"]),
        (912, 456, ["pass", "pass"]),  # 14 % too much
        (928, 464, ["pass", "compare"]),
        (752, 376, ["pass", "compare"]),  # 6 % too little
        (800, 600, ["compare", "compare"]),  # 17 % too much, all of it written
        (0, 0, ["compare", "compare"]),
    ],
)
def test_known_bytes_of_the_triad(scripts, stand_in, tmp_path, read_bytes, written_bytes, results):
    """100 points, so 1200 bytes. A miss has no influence on the exit status."""
    options = scripts.profile_fdtd.parse(["triad", "--output", str(tmp_path)])
    bench = scripts.bench_fdtd.Bench(options)
    metrics = dict(zip(BYTES, ((read_bytes, "byte"), (written_bytes, "byte")), strict=True))
    where = {"case": "triad", "points": 100, "precision": SINGLE}
    scripts.profile_fdtd.compare_with_known_bytes(bench, where, SimpleNamespace(metrics=metrics))
    rows = read(tmp_path / "correctness.csv")
    assert [row["result"].split()[0] for row in rows] == results
    assert not bench.failed


# ---- without a GPU -------------------------------------------------------------------------------


def test_rehearsal(scripts, tmp_path):
    """The real program in a process of its own, with the C++ solver and without ncu."""
    command = ["changes", "--output", str(tmp_path), "--device", "cpu", "--quick"]
    assert scripts.profile_fdtd.main([*command, "--precisions", DOUBLE]) == 0
    account = json.loads((tmp_path / "ncu" / "changes_via20_float64_plain.json").read_text())
    assert (account["precision"], account["steps"]) == (DOUBLE, 10)
    assert not (tmp_path / "profile.csv").exists()


@pytest.mark.parametrize(
    "arguments",
    [
        ["limits", "--device", "cpu"],
        ["reuse", "--cases", "via20"],
        ["reuse", "--changes", "slabs"],
        ["changes", "--changes", "no_such_change"],
    ],
)
def test_arguments_that_make_no_sense_are_refused(scripts, tmp_path, arguments):
    with pytest.raises(SystemExit):
        scripts.profile_fdtd.main([*arguments, "--output", str(tmp_path)])
