"""What limits the CUDA kernels: hardware counters from Nsight Compute (design log, D-036, D-039).

Usage: uv run --no-sync python scripts/profile_fdtd.py STAGE --output DIRECTORY [--session NAME]
           [--cases NAME ...] [--precisions float32 float64] [--changes NAME ...] [--quick]
           [--device cpu]

STAGE is one of
    triad    do the counters of bytes agree with a kernel whose bytes are known?
    limits   the plain kernels: how busy the parts of the GPU are and what the threads wait for
    bytes    the plain kernels on three sizes: bytes read and written, and cache hit rates
    changes  bytes of each change that does not depend on what the kernel before left in the cache.
             --changes chooses them by their names in CHANGES of bench_fdtd.py, all by default.
             If the directory has the combination.json of bench_fdtd.py, also all of them together
    reuse    bytes of the plain kernels and of slabs, with the caches kept from kernel to kernel

Each profile is a process of its own, profile_target.py under ncu. It takes ten time steps, and the
launches of the third one are profiled. A profile only counts if grid and block size of all these
launches are those that were asked for.

The files are
    profile.csv      a row per kernel and metric, launches of the same kernel added up
    correctness.csv  was the right thing profiled, and does the triad give the known bytes?
    ncu/             for each profile the output of ncu, its report, and what the solver launched
    machine.json     what it ran on

No time and no speed is written: a kernel under the profiler does not run as it does alone. Speeds
come from bench_fdtd.py.

--quick takes tiny grids. With --device cpu it is a rehearsal without a GPU: the C++ solver takes
the steps, without ncu, so there is nothing to read.

Exit status 1 means that a profile is missing or not of what was asked for. The others stay.
"""

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from bench_fdtd import (
    CHANGES,
    DOUBLE,
    NAMES,
    SINGLE,
    TRIAD_BYTES,
    TRIAD_POINTS,
    Bench,
    gpu_state,
    label,
    prepare_output,
)
from gpu_check import read_launches, run

ROOT = Path(__file__).resolve().parent.parent
PROFILED_STEP = 3

READ, WRITTEN = "dram__bytes_read.sum", "dram__bytes_write.sum"
HIT_RATES = ("l1tex__t_sector_hit_rate.pct", "lts__t_sector_hit_rate.pct")
# How busy the 64-bit units are. D-036 needs it to say what limits the kernels in double.
DOUBLE_UNITS = "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active"
# The sections of D-036, each with one of its metrics. ncu only warns if it cannot collect a
# section, so a profile without this metric is refused.
SECTIONS = {
    "SpeedOfLight": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "MemoryWorkloadAnalysis": "lts__t_sector_hit_rate.pct",
    "WarpStateStats": "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "InstructionStats": "smsp__inst_executed.sum",
    "Occupancy": "sm__warps_active.avg.pct_of_peak_sustained_active",
}

RATIO_LIMIT = 0.05  # read over written bytes of the triad, which has to be 2
COUNTED_OVER_KNOWN = (0.95, 1.15)

KERNELS = "h|h_shared|h_and_e|h_and_e_table|e|e_table|e_mixed"
UPDATES = f"update_({KERNELS})_kernel"
UPDATES_AND_PROBES = f"(update_({KERNELS})|record|record_joined)_kernel"


@dataclass(frozen=True)
class Stage:
    kernels: str  # regular expression for the names of the kernels to profile
    cases: tuple
    metrics: tuple
    sections: tuple = ()
    changes: bool = False  # also each change of bench_fdtd.py, next to the plain kernels
    keep_caches: bool = False


STAGES = {
    "triad": Stage("triad_kernel", ("triad",), (READ, WRITTEN)),
    "limits": Stage(UPDATES, ("box-cpml-256", "via20"), (DOUBLE_UNITS,), tuple(SECTIONS)),
    "bytes": Stage(
        UPDATES, ("box-cpml-192", "box-cpml-256", "box-cpml-320"), (READ, WRITTEN, *HIT_RATES)
    ),
    "changes": Stage(UPDATES_AND_PROBES, ("via20",), (READ, WRITTEN), changes=True),
    "reuse": Stage(UPDATES, ("box-cpml-192",), (READ, WRITTEN), changes=True, keep_caches=True),
}


def variants(stage, case, precision, names=NAMES, together=None):
    """The options of each profile. What slabs save only shows if the caches are kept.

    What a change is compared with comes before it. together are the options of all changes
    together, or None.
    """
    options = [{}]
    for change in CHANGES if stage.changes else ():
        if change.name not in names:
            continue
        if case not in change.cases or precision not in change.precisions:
            continue
        if ("slab" in change.options) == stage.keep_caches:
            options += [o for o in (change.against, change.options) if o not in options]
    if together and together not in options:
        options.append(together)
    return options


def combined_options(bench, stage, precision):
    """All changes together, as the stage combination of bench_fdtd.py chose them, or None."""
    path = bench.options.output / "combination.json"
    if not stage.changes or stage.keep_caches or not path.exists():
        return None
    return json.loads(path.read_text()).get(precision, {}).get("options")


# ---- the launches that have to be there ----------------------------------------------------------


def launches_of_a_step(module, shape, points_of_probes, options):
    """(kernel, grid, block) of each launch that updates the fields or records probes."""
    cuda_options = module.CudaOptions()
    for name, value in options.items():
        setattr(cuda_options, name, value)
    kernel_for_h, kernel_for_e = "update_h_kernel", "update_e_kernel"
    if options.get("shared_memory"):
        kernel_for_h = "update_h_shared_kernel"
    if options.get("material_table"):
        kernel_for_e = "update_e_table_kernel"
    if options.get("mixed_precision"):
        kernel_for_e = "update_e_mixed_kernel"
    kernels = [kernel_for_h, kernel_for_e]
    if options.get("one_kernel"):
        table = "_table" if options.get("material_table") else ""
        kernels = [f"update_h_and_e{table}_kernel"]
    launches = []
    for launch in module.make_launches(shape, cuda_options):
        grid, block = tuple(launch.grid), tuple(launch.block)
        launches += [(kernel, grid, block) for kernel in kernels]
    if options.get("join_probes") and points_of_probes:
        launches.append(("record_joined_kernel", *in_blocks(sum(points_of_probes), 128)))
    else:
        launches += [("record_kernel", *in_blocks(count, 128)) for count in points_of_probes]
    return launches


def in_blocks(points, per_block):
    return (-(-points // per_block), 1, 1), (per_block, 1, 1)  # rounded up


def why_solver_differs(account, where, asked, options):
    """Compare what the solver says about itself (profile_target.py) with what was asked for.

    asked are the launches of a step. Padded rows do not show in them, so they are taken from the
    options.
    """
    reasons = []
    for name in ("points", "precision"):
        if account[name] != where[name]:
            reasons.append(f"the solver has {name} {account[name]}, not {where[name]}")
    updates = [(tuple(grid), tuple(block)) for grid, block in account["update_launches"]]
    asked_updates = [launch[1:] for launch in asked if launch[0].startswith("update_h")]
    if updates != asked_updates:
        reasons.append(f"the solver updated the fields with other launches: {updates}")
    kernels = {kernel for kernel, *_ in asked}
    tables = {"update_e_table_kernel", "update_h_and_e_table_kernel"}
    if (account["materials"] > 0) != bool(tables & kernels):
        reasons.append(f"the solver has a material table of {account['materials']} pairs")
    if account["mixed_precision"] != ("update_e_mixed_kernel" in kernels):
        reasons.append(f"the solver has mixed_precision={account['mixed_precision']}")
    if account["shared_memory"] != ("update_h_shared_kernel" in kernels):
        reasons.append(f"the solver has shared_memory={account['shared_memory']}")
    if account["one_kernel"] != any(kernel.startswith("update_h_and_e") for kernel in kernels):
        reasons.append(f"the solver has one_kernel={account['one_kernel']}")
    if account["pad_rows"] != options.get("pad_rows", False):
        reasons.append(f"the solver has pad_rows={account['pad_rows']}")
    probes = account["steps"] * sum(kernel.startswith("record") for kernel, *_ in asked)
    if account["probe_launches"] != probes:
        reasons.append(f"it launched {account['probe_launches']} kernels for probes, not {probes}")
    return reasons


def why_profile_differs(launches, wanted, stage):
    """Compare what ncu saw with what was asked for. The order does not matter."""
    reasons = []
    seen = [(launch.kernel, launch.grid, launch.block) for launch in launches]
    if sorted(seen) != sorted(wanted):
        reasons.append(f"ncu saw {len(seen)} launches in place of {len(wanted)}")
        reasons.append(f"not asked for: {sorted(set(seen) - set(wanted))}")
        reasons.append(f"not seen: {sorted(set(wanted) - set(seen))}")
    metrics = {*stage.metrics, *(SECTIONS[section] for section in stage.sections)}
    for launch in launches:
        if missing := metrics - launch.metrics.keys():
            reasons.append(f"{launch.kernel} has no value of {', '.join(sorted(missing))}")
    return reasons


# ---- ncu -----------------------------------------------------------------------------------------


def ncu_command(stage, launches_per_step, report):
    """Profile one step. Launches of other kernels do not count for --launch-skip and -count.

    read_launches needs the first two lines of options as they are. ncu by default leaves out the
    body of a section, prints descriptions in place of names, and scales units. The advice of its
    rules would add columns that the lines of the metrics do not have.
    """
    command = ["ncu", "--csv", "--page", "details", "--print-details", "all"]
    command += ["--print-metric-name", "name", "--print-units", "base", "--apply-rules", "no"]
    command += ["--force-overwrite", "--export", str(report), "--clock-control", "none"]
    if stage.keep_caches:
        # To read all counters, ncu by default repeats each kernel, which would then find its own
        # data in the cache. So the whole program is repeated.
        command += ["--replay-mode", "application", "--cache-control", "none"]
    command += ["--kernel-name", f"regex:{stage.kernels}"]
    command += ["--launch-skip", str((PROFILED_STEP - 1) * launches_per_step)]
    command += ["--launch-count", str(launches_per_step)]
    for section in stage.sections:
        command += ["--section", section]
    return [*command, "--metrics", ",".join(stage.metrics)]


def profile(bench, stage, case, where, options, asked):
    """Run one profile and check it. Returns its launches, none if it cannot be used."""
    name = "_".join([bench.options.stage, case, where["precision"], label(options)])
    folder = bench.options.output / "ncu"
    folder.mkdir(exist_ok=True)
    account, output, report = (
        folder / (name.replace(" ", "_") + ending) for ending in (".json", ".txt", ".ncu-rep")
    )
    account.unlink(missing_ok=True)  # an old one would speak for a program that failed

    command = [sys.executable, str(ROOT / "scripts" / "profile_target.py"), case]
    command += ["--account", str(account), "--device", bench.device]
    command += ["--precision", where["precision"], "--options", json.dumps(options)]
    command += ["--quick"] * bench.options.quick
    wanted = [launch for launch in asked if re.search(stage.kernels, launch[0])]
    if bench.device == "cuda":
        command = ncu_command(stage, len(wanted), report) + command
    status, text = run(command)
    output.write_text(text)

    launches = []
    if status != 0 or not account.exists():
        reasons = [f"exit status {status}", text.strip()]
    else:
        reasons = why_solver_differs(json.loads(account.read_text()), where, asked, options)
        if bench.device == "cuda":
            try:
                launches = read_launches(text)
                reasons += why_profile_differs(launches, wanted, stage)
            except ValueError as error:
                reasons.append(str(error))
    if reasons:
        print("NOT USED:", *reasons, sep="\n    ")
    bench.check("profile", where, label(options), len(reasons), 0, not reasons)
    return [] if reasons else launches


# ---- what is kept --------------------------------------------------------------------------------


def add_up(launches):
    """The metrics of one kernel. Of several launches only the sums: ratios cannot be added up."""
    if len(launches) == 1:
        return launches[0].metrics
    return {
        name: (sum(launch.metrics[name][0] for launch in launches), unit)
        for name, (_, unit) in launches[0].metrics.items()
        if name.endswith(".sum")
    }


def write_profile(bench, stage, where, variant, launches, ecc):
    where = where | {"variant": variant, "ecc": ecc}
    where["caches"] = "kept" if stage.keep_caches else "emptied before each kernel"
    for kernel in sorted({launch.kernel for launch in launches}):
        same = [launch for launch in launches if launch.kernel == kernel]
        metrics = add_up(same)
        for name, (value, unit) in metrics.items():
            if not {"ns", "s", "hz"} & set(unit.split("/")):  # no time and no speed
                values = {"metric": name, "unit": unit, "value": value}
                bench.write("profile.csv", **where, kernel=kernel, launches=len(same), **values)
        if READ in metrics:
            read, written = (metrics[name][0] / where["points"] for name in (READ, WRITTEN))
            print(f"    {kernel}: {read:.4g} B read and {written:.4g} B written per point")


def compare_with_known_bytes(bench, where, launch):
    """D-036: if one of the two fails, bytes are only compared between variants.

    That is no mistake of the code, so it does not change the exit status.
    """
    read, written = (launch.metrics[name][0] for name in (READ, WRITTEN))
    ratio = read / written if written else math.inf
    excess = (read + written) / (TRIAD_BYTES * where["points"])
    low, high = COUNTED_OVER_KNOWN
    for test, value, limit, passed in (
        ("read over written", ratio, RATIO_LIMIT, abs(ratio / 2 - 1) <= RATIO_LIMIT),
        ("counted over known bytes", excess, f"{low} to {high}", low <= excess <= high),
    ):
        result = "pass" if passed else "compare bytes only between variants"
        if bench.options.quick:
            result = "not judged"
        values = {"test": test, "variant": "", "value": value, "limit": limit, "result": result}
        bench.write("correctness.csv", **where, **values)
        print(f"    {test}: {value:.4g}, {result}")


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--output", type=Path, required=True, help="directory for the files")
    parser.add_argument("--session", default="trial", help="written into every row")
    parser.add_argument("--cases", nargs="+", metavar="NAME")
    parser.add_argument("--precisions", nargs="+", choices=(SINGLE, DOUBLE))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--changes", nargs="+", choices=NAMES, metavar="NAME", help="for changes")
    parser.add_argument("--quick", action="store_true", help="tiny grids")
    parser.set_defaults(any_load=False, child="")  # for Bench
    options = parser.parse_args(argv)
    if options.device == "cpu" and not options.quick:
        parser.error("without a GPU there is only a rehearsal: add --quick")
    options.cases = options.cases or STAGES[options.stage].cases
    if unknown := set(options.cases) - set(STAGES[options.stage].cases):
        parser.error(f"{options.stage} has no case {', '.join(sorted(unknown))}")
    options.precisions = options.precisions or [SINGLE, DOUBLE]
    if options.changes and options.stage != "changes":
        parser.error("--changes is only for the stage changes")
    options.changes = options.changes or NAMES
    options.output = options.output.resolve()
    return options


def profile_triad(bench, stage, ecc):
    if bench.device == "cpu":
        print("SKIPPED triad: it is a kernel and needs a GPU")
        return
    points = 1024 if bench.options.quick else TRIAD_POINTS
    where = {"case": bench.name("triad"), "points": points, "precision": SINGLE}
    asked = [("triad_kernel", *in_blocks(points, 256))]
    launches = profile(bench, stage, "triad", where, {}, asked)
    if launches:
        write_profile(bench, stage, where, "plain", launches, ecc)
        compare_with_known_bytes(bench, where, launches[0])


def profile_solver(bench, stage, ecc):
    missing = set(bench.options.cases)
    for case, precisions in bench.cases():
        missing.discard(case.name)
        model, names = bench.build(case)
        shape = model.shape
        points_of_probes = [len(probe.weights) for probe in model.probes.values()]
        del model  # the profiled program needs the memory
        for precision in precisions:
            where = names | {"precision": precision}
            if bench.device == "cpu":
                print("REHEARSAL: the C++ solver takes the steps, without ncu")
                profile(bench, stage, case.name, where, {}, [])
                continue
            together = combined_options(bench, stage, precision)
            for options in variants(stage, case.name, precision, bench.options.changes, together):
                asked = launches_of_a_step(bench.module, shape, points_of_probes, options)
                launches = profile(bench, stage, case.name, where, options, asked)
                write_profile(bench, stage, where, label(options), launches, ecc)
    if missing:  # bench.cases() has said why
        print("NO PROFILE of", *sorted(missing))
        bench.failed = True


def main(argv):
    options = parse(argv)
    prepare_output(options.output)
    bench = Bench(options)
    ecc = gpu_state()["ecc"] if bench.device == "cuda" else ""
    work = profile_triad if options.stage == "triad" else profile_solver
    work(bench, STAGES[options.stage], ecc)
    return 1 if bench.failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
