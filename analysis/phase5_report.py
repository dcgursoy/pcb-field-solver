"""Phase 5 in one place: results/phase5/summary.md, figures/phase5_speed.png and phase5_changes.png

Usage: uv run --no-sync python analysis/phase5_report.py [PHASE5_DIRECTORY] [--figures DIRECTORY]

The script reads the files that scripts/phase5_session.sh wrote in the folders colab_s1, colab_s2
and colab_s3 of PHASE5_DIRECTORY (by default results/phase5) and runs nothing. A folder or file that
is not there yet is named in the summary and left out. Each folder is only asked for the files that
its session was meant to write (WRITTEN_BY). A folder laptop from scripts/laptop_benchmark.sh is
read too, but not asked for: that run was dropped (D-051).

A speed is the median of the five timed runs of a curve, with the smallest and largest of them as
its range (D-036). The figure of speeds draws only the last session that has curves. As in
phase5_session1.py, a CPU's runs of the first case at the end, marked "again", only check that the
machine was steady and are left out. If a CPU's curves had to be measured a second time because the
machine was not steady, the second attempt counts.

The bandwidth limit of a GPU curve is the triad's bandwidth of the same session over the bytes of
one step per point, counted from the columns of memory.csv: fields F, coefficients C and psi P, of
the plain solver of the case. The plain kernels move 3 F + C + 2 P: h and E are each read twice and
written once, ca and cb are read once, psi is read and written (D-036, V-015). The changes of
D-042 to D-046 move

    material table, mixed precision   3 F + C' + 2 P, C' the coefficients of their own solver
    one kernel for h and E            2 F + C + 2 P, because h and E are read only once
    shared memory, padded rows        3 F + C + 2 P: neither changes what is read

and joined probes and blocks move the same bytes by this count. Padding adds values at the
end of each row that no thread reads (D-045), so it is taken out of C' in the same proportion as
it adds to the fields. The bound from bytes of a change is the bytes of what it was compared with
over its own. Slabs get no bound: they save bytes when one kernel finds in the cache what the
kernel before left there, which this count does not see (up to 25 % measured, V-015). A ratio and
its bound are never formed across sessions.

Which of these rules a variant follows is read from what its solver wrote about itself in
throughput.csv and pairs.csv, not from its label: the column materials, from session 2 on, and in
session 2 also mixed_precision and one_kernel, options that were removed after it (D-048). C' is
taken from the variant's own row of memory.csv whenever there is one. Only the files of session 1,
which have no such columns, are read by the label, and a label with a word that this script does
not know, such as "final", then gets no bytes at all.
"""

import argparse
import json
from pathlib import Path
from statistics import median

from output import AQUA, BLUE, FIGURES, GRAY, ORANGE, RESULTS, plt
from phase5_session1 import TRIAD_BYTES, read_rows, speed

PHASE5 = RESULTS / "phase5"
FOLDERS = ("laptop", "colab_s1", "colab_s2", "colab_s3")
FILES = (
    "throughput.csv",
    "pairs.csv",
    "profile.csv",
    "memory.csv",
    "correctness.csv",
    "verdicts.csv",
    "choice.csv",
    "via.csv",
    "identical.csv",
    "cuda_vs_numpy.csv",
)
# The files that each session was meant to write (D-041, D-047, D-049). Only these are reported as
# missing: session 1 had no choice to make, session 2 ran no via, and session 3 compares no changes.
EVERYWHERE = {"throughput.csv", "memory.csv", "correctness.csv", "machine.json"}
ON_COLAB = EVERYWHERE | {"profile.csv", "identical.csv", "status.json"}
WRITTEN_BY = {
    "laptop": EVERYWHERE | {"verdicts.csv"},  # the verdicts of the trial of compiler flags
    "colab_s1": ON_COLAB | {"pairs.csv", "verdicts.csv", "via.csv"},
    "colab_s2": ON_COLAB | {"pairs.csv", "verdicts.csv", "choice.csv"},
    "colab_s3": ON_COLAB | {"via.csv", "cuda_vs_numpy.csv"},
}
# The metrics of profile.csv for the bytes from and to the GPU's memory, as in profile_fdtd.py.
READ, WRITTEN = "dram__bytes_read.sum", "dram__bytes_write.sum"
# How busy the GPU's memory and its 64-bit units are, both as a share of all cycles (V-017).
MEMORY_BUSY = "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"
DOUBLE_UNITS = "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_elapsed"
PRECISIONS = {"float32": "single", "float64": "double"}
RULE_CASES = ("via80", "via20", "box-cpml-256")  # the cases of the rule of D-036
# The changes that session 2 chose from (D-047), in the order of the figure.
CHANGES = (
    "join_probes",
    "material_table",
    "mixed_precision",
    "shared_memory",
    "pad_rows",
    "one_kernel",
)
BLOCK_OPTIONS = ("block_z", "block_y")  # the block that a change ran on, no change by itself
# The options in the labels of sessions 1 and 2. A label with any other word is not read. Most of
# these options are gone (D-048), so they are named here and not taken from bench_fdtd.py.
KNOWN_OPTIONS = (*CHANGES, *BLOCK_OPTIONS, "slab", "PCBFIELD_FMAD")
# The figure of changes shows the slabs of session 1 too: they hurt, and what did not help is a
# result as well.
FIGURE_CHANGES = (*CHANGES, "slab")
# What the figure calls them, for a reader who does not know the options of the solver. The first
# line is a name of its own.
CHANGE_NAMES = {
    "join_probes": "one launch for all probes",
    "material_table": "material table\nin place of coefficients",
    "mixed_precision": "coefficients in single\nwith fields in double",
    "shared_memory": "shared memory\nin the kernel for H",
    "pad_rows": "padded rows\n(a multiple of 32 points)",
    "one_kernel": "one kernel for H and E",
    "slab": "slabs of {} planes",
}
FIGURE_CASES = {  # label, color and marker
    "via80": ("via, cells of 80 µm", BLUE, "o"),
    "via20": ("via, cells of 20 µm", ORANGE, "s"),
    "box-cpml-256": ("box of 256³ points", AQUA, "D"),
}
BAND = "#a8a8a8"  # the noise bands and the line at 1, lighter than the black marks on them
SOLVER_NAMES = {"cpu": "C++", "numpy": "NumPy"}
DEVICES = ("cuda", "cpu", "numpy")  # the order of the curves in the figure of speeds


# ---- reading the files ---------------------------------------------------------------------------


def read_folder(directory):
    """The files of one folder as lists of rows, and its JSON files as dictionaries.

    None if the folder is not there. A file that is not there gives no rows. If the session was
    meant to write it, its name is kept under "missing".
    """
    if not directory.is_dir():
        return None
    folder = {"name": directory.name}
    for name in FILES:
        folder[name] = read_rows(directory, name) if (directory / name).exists() else []
    for name in ("machine.json", "status.json"):
        path = directory / name
        folder[name] = json.loads(path.read_text()) if path.exists() else None
    folder["missing"] = [
        name
        for name in (*FILES, "machine.json", "status.json")
        if name in WRITTEN_BY[directory.name] and not (directory / name).exists()
    ]
    return folder


def read_phase5(directory):
    """Every folder of FOLDERS that is there, by name, and the names of those that are not."""
    folders, missing = {}, []
    for name in FOLDERS:
        folder = read_folder(directory / name)
        if folder is not None:
            folders[name] = folder
        elif name != "laptop":  # that run was dropped (D-051)
            missing.append(name)
    return folders, missing


def number(text):
    """A float from a cell of a CSV file, None if the cell is empty."""
    return float(text) if text not in ("", None) else None


def spread(values):
    """Median, smallest and largest of a list."""
    return median(values), min(values), max(values)


# ---- speeds --------------------------------------------------------------------------------------


def curve_of(row):
    """What a row of the curves was measured with: machine, solver, variant, threads, build."""
    return row["machine"], row["device"], row["variant"], row["threads"], row["x86_64_v3"]


def curve_runs(throughput):
    """The timed runs of every curve and point of it, those of the last attempt.

    The keys are (curve, case, precision), with curve as in curve_of. Only the stage curves counts.
    """
    runs = {}
    for row in throughput:
        if row["stage"] != "curves" or row["attempt"].endswith("again"):
            continue
        key = (curve_of(row), row["case"], row["precision"])
        attempt = int(row["attempt"] or 1)
        runs.setdefault(key, {}).setdefault(attempt, []).append(row)
    return {key: attempts[max(attempts)] for key, attempts in runs.items()}


def curve_speeds(throughput):
    """Median, smallest and largest speed in Mpt/s, with the keys of curve_runs."""
    return {
        key: spread([speed(row) for row in runs]) for key, runs in curve_runs(throughput).items()
    }


def solver_name(curve):
    machine, device, variant, threads, x86_64_v3 = curve
    if device == "cuda":
        return f"{machine}, {variant}"
    name = SOLVER_NAMES.get(device, device)
    if device == "cpu":
        name += f", {threads} thread" + ("s" if threads != "1" else "")
    if x86_64_v3 == "True":
        name += ", x86-64-v3"
    return name


def triad_bandwidth(throughput):
    """Median, smallest and largest bandwidth of the triad in B/s, None if it did not run."""
    values = [speed(row) * 1e6 * TRIAD_BYTES for row in throughput if row["stage"] == "triad"]
    return spread(values) if values else None


def cpu_name(machine):
    """The CPU of a machine.json, such as "Intel Xeon CPU @ 2.00GHz, 2 vCPUs"."""
    cpu = machine.get("cpu", "?").replace("(R)", "")
    return f"{cpu}, {machine.get('processors', '?')} vCPUs"


def points_of(case):
    """The grid points of a case of boxes, such as box-cpml-256, else None."""
    if case.startswith("box-cpml-"):
        return int(case.rsplit("-", 1)[1]) ** 3
    return None


# ---- bytes and bounds ----------------------------------------------------------------------------


def options_of(label):
    """The options in a variant's label, such as "material_table=True pad_rows=True", as a dict."""
    if label in ("", "plain"):
        return {}
    return {name: value for name, _, value in (word.partition("=") for word in label.split())}


def memory_row(memory, case, precision, variant):
    for row in memory:
        if (row["case"], row["precision"], row["variant"]) == (case, precision, variant):
            if row["fields"]:
                return row
    return None


def solver_columns(timed, case, precision, variant):
    """The row of throughput.csv or pairs.csv in which the solver of a variant says what it does
    (variant_columns of bench_fdtd.py), None if there is none: session 1 wrote no such columns.

    Every session after it wrote materials, 0 without a table. NumPy leaves it empty.
    """
    for row in timed:
        if (row["case"], row["precision"], row["variant"]) == (case, precision, variant):
            if row.get("materials"):
                return row
    return None


def timed_rows(folder):
    """The rows of a folder in which a solver was timed."""
    return folder["throughput.csv"] + folder["pairs.csv"]


def step_bytes(memory, case, precision, variant, timed=()):
    """Bytes of one step per point, counted as in the docstring, None without the rows needed.

    timed are the rows of throughput.csv and pairs.csv of the same folder.
    """
    plain = memory_row(memory, case, precision, "plain")
    if plain is None:
        return None
    fields, coefficients, psi = (int(plain[name]) for name in ("fields", "coefficients", "psi"))
    says = solver_columns(timed, case, precision, variant)
    if says is not None:
        # Only session 2 has the last two columns: their options were removed after it (D-048).
        one_kernel = says.get("one_kernel") == "True"
        own_coefficients = says["materials"] != "0" or says.get("mixed_precision") == "True"
    else:
        options = options_of(variant)
        if any(name not in KNOWN_OPTIONS for name in options):
            return None  # a label such as "final" says nothing about the bytes
        one_kernel = options.get("one_kernel") == "True"
        own_coefficients = "True" in (options.get("material_table"), options.get("mixed_precision"))
    own = memory_row(memory, case, precision, variant)
    if own is not None:
        # The coefficients of the variant's own solver. One kernel keeps two copies of the fields,
        # and padded rows add to its fields and coefficients alike, so this takes the padding out.
        copies = 2 if one_kernel else 1
        coefficients = int(own["coefficients"]) * (copies * fields / int(own["fields"]))
    elif own_coefficients:
        return None
    reads_of_fields = 2 if one_kernel else 3
    return (reads_of_fields * fields + coefficients + 2 * psi) / int(plain["points"])


def bound_from_bytes(memory, case, precision, change, against, timed=()):
    """The largest gain that fewer bytes can give: bytes of against over bytes of change.

    None for slabs, whose saving the count does not see, and without the rows needed.
    """
    if "slab" in options_of(change) or "slab" in options_of(against):
        return None
    mine = step_bytes(memory, case, precision, change, timed)
    theirs = step_bytes(memory, case, precision, against, timed)
    if mine is None or theirs is None:
        return None
    return theirs / mine


# ---- changes -------------------------------------------------------------------------------------


def gains(folder):
    """The rows of verdicts.csv that compare a change, without the noise bands, as dictionaries.

    The first session wrote no column against; it compared everything with plain.
    """
    found = []
    for row in folder["verdicts.csv"]:
        if row["verdict"] == "noise band":
            continue
        against = row.get("against") or "plain"
        values = {name: number(row[name]) for name in ("median", "smallest", "largest")}
        band = (number(row.get("noise_smallest")), number(row.get("noise_largest")))
        bound = bound_from_bytes(
            folder["memory.csv"],
            row["case"],
            row["precision"],
            row["change"],
            against,
            timed_rows(folder),
        )
        found.append(
            {
                "folder": folder["name"],
                "stage": row["stage"],
                "case": row["case"],
                "precision": row["precision"],
                "change": row["change"],
                "against": against,
                **values,
                "band": None if None in band else band,
                "verdict": row["verdict"],
                "bound": bound,
            }
        )
    return found


def added_changes(gain):
    """The changes of FIGURE_CHANGES that a row adds to what it was compared with, None if it adds
    anything else or takes something away. A slab is named with its number, such as "slab=4"."""
    mine, theirs = options_of(gain["change"]), options_of(gain["against"])
    if any(mine.get(name) != value for name, value in theirs.items()):
        return None
    added = [name for name in mine if name not in theirs and name not in BLOCK_OPTIONS]
    if not added or any(name not in FIGURE_CHANGES for name in added):
        return None
    if any(mine[name] != "True" for name in added if name != "slab"):
        return None
    added.sort(key=FIGURE_CHANGES.index)
    return [f"slab={mine[name]}" if name == "slab" else name for name in added]


def figure_gains(all_gains):
    """The rows of the figure of changes: each change on the cases of the rule, alone or together.

    A row is a group of changes and the folder and stage it was measured in, with its gains by case
    and precision. Changes alone come first, in the order of FIGURE_CHANGES and slabs by their
    number, then those together. The stage is part of the row so that the same comparison in two
    stages, such as a change against plain in both changes and combination, makes two rows instead
    of one hiding the other.
    """
    groups = {}
    for gain in all_gains:
        added = added_changes(gain)
        if added is None or gain["case"] not in RULE_CASES:
            continue
        key = (" + ".join(added), gain["folder"], gain["stage"])
        groups.setdefault(key, {})[(gain["case"], gain["precision"])] = gain

    def order(key):
        changes, folder, stage = key
        names = changes.split(" + ")
        first, _, number_of_slabs = names[0].partition("=")
        place = FIGURE_CHANGES.index(first)
        return len(names) > 1, place, int(number_of_slabs or 0), FOLDERS.index(folder), stage

    return {key: groups[key] for key in sorted(groups, key=order)}


# ---- the summary ---------------------------------------------------------------------------------


def mpts(value):
    return f"{value:.0f}" if value >= 100 else f"{value:.1f}"


def ratio(value):
    return "" if value is None else f"{value:.3f}"


def mark(result):
    """The result of a check, with a failure in bold so that nobody overlooks it."""
    return f"**{result}**" if result == "FAIL" else result


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def sessions_part(folders, missing):
    lines = ["## Sessions", ""]
    rows = []
    for name, folder in folders.items():
        machine, status = folder["machine.json"] or {}, folder["status.json"]
        gpu = (machine.get("gpu") or {}).get("name", "no GPU")
        commit = (status or machine).get("commit", "?")[:7]
        if status:
            states = [stage["state"] for stage in status["stages"].values()]
            stages = f"{states.count('passed')} of {len(states)} passed"
        else:
            stages = "no status.json"
        rows.append([name, commit, gpu, cpu_name(machine), stages])
    lines += table(["Folder", "Commit", "GPU", "CPU", "Stages"], rows)
    notes = [f"- `{name}`: not there yet, left out of every table and figure." for name in missing]
    for name, folder in folders.items():
        if folder["missing"]:
            files = ", ".join(f"`{file}`" for file in folder["missing"])
            notes.append(f"- `{name}` has no {files}.")
    return lines + ["", *notes] if notes else lines


def failures(folder):
    """A line for everything in a folder that failed, or that did not run though it should have."""
    found = []
    for name, stage in (folder["status.json"] or {"stages": {}})["stages"].items():
        if stage["state"] not in ("passed", "needs a GPU"):
            reason = stage.get("reason")
            found.append(f"stage {name}: {stage['state']}" + (f", {reason}" if reason else ""))
        # pytest writes "SKIPPED [1] file: reason", the benchmark "SKIPPED case: reason".
        skipped = [line for line in stage.get("skipped", ()) if not line.startswith("SKIPPED [")]
        found += [f"stage {name}: {line}" for line in skipped]
    for row in folder["correctness.csv"]:
        if row["result"] == "FAIL":
            precision = PRECISIONS.get(row["precision"], row["precision"])
            where = f"{row['test']}, {row['case']}, {precision}, {row['variant']}"
            found.append(f"{where}: FAIL, {row['value']} against the limit {row['limit']}")
    for row in folder["via.csv"]:
        where = f"{row['via']}, {PRECISIONS[row['precision']]}"
        if row["result"] == "FAIL":
            change = f"S changed by {row['change']}, limit {row['limit']}"
            found.append(f"{row['test']}, {where}: FAIL, {change}, {steps_of(row)}")
        elif row["quiet"] == "False":
            found.append(f"{where}: {steps_of(row)}")
    for variant, results in identical_cases(folder).items():
        if not all(results):
            count = f"{results.count(False)} of {len(results)} cases"
            found.append(f"T31, {variant}: FAIL, {count} are not identical to NumPy")
    for row in folder["cuda_vs_numpy.csv"]:
        if not within_limit(row):
            where = f"{row['boundaries']}, {PRECISIONS[row['precision']]}, {row['steps']} steps"
            difference = f"{row['relative_difference']} against the limit {row['limit']}"
            found.append(f"difference from NumPy, {where}: FAIL, {difference}")
    return found


def failures_part(folders):
    lines = ["## Failures", ""]
    found = [
        f"- `{name}`, {line}." for name, folder in folders.items() for line in failures(folder)
    ]
    return lines + (found or ["No stage and no check failed in the files that are there."])


def correctness_part(folders):
    lines = ["## Checks", "", "Every row of correctness.csv, counted by test and result.", ""]
    rows = []
    for name, folder in folders.items():
        counts = {}
        for row in folder["correctness.csv"]:
            key = (row["test"], row["result"])
            counts[key] = counts.get(key, 0) + 1
        rows += [
            [name, test, mark(result), count] for (test, result), count in sorted(counts.items())
        ]
    return lines + table(["Folder", "Test", "Result", "Rows"], rows)


def identical_cases(folder):
    """For every variant of identical.csv, whether each of its cases gave the numbers of NumPy."""
    variants = {}
    for row in folder["identical.csv"]:
        variants.setdefault(row["variant"], []).append(row["identical"] == "True")
    return variants


def identical_part(folders):
    lines = ["## Identical to NumPy", ""]
    lines.append(
        "T31: in the build without fused multiply-adds every number has to be that of the NumPy"
        " solver. A variant counts if it is identical in all its cases: four sets of boundaries in"
        " two precisions."
    )
    lines.append("")
    rows = []
    for name, folder in folders.items():
        variants = identical_cases(folder)
        if variants:
            cases = [result for results in variants.values() for result in results]
            good = [all(results) for results in variants.values()]
            result = mark("pass" if all(good) else "FAIL")
            counts = [f"{sum(good)} of {len(good)}", f"{sum(cases)} of {len(cases)}"]
            rows.append([name, *counts, result])
    if not rows:
        return [*lines, "No folder has an identical.csv."]
    return lines + table(["Folder", "Variants identical", "Cases identical", "Result"], rows)


def within_limit(row):
    """Whether a row of cuda_vs_numpy.csv passes. A difference that is not a number does not."""
    return float(row["relative_difference"]) <= float(row["limit"])


def numpy_part(folders):
    lines = ["## Difference from NumPy", ""]
    lines.append(
        "The normal build with the defaults of the solver, in session 3 the final kernels, on four"
        " sets of boundaries (`analysis/phase2_cuda_vs_numpy.py`). The largest difference of a"
        " field value from the NumPy solver, relative to the largest value of all fields."
    )
    lines.append("")
    rows = []
    for name, folder in folders.items():
        for precision, word in PRECISIONS.items():
            found = [r for r in folder["cuda_vs_numpy.csv"] if r["precision"] == precision]
            if not found:
                continue
            # A NaN is no number to compare with, so it is put above all others.
            differences = [(float(r["relative_difference"]), r) for r in found]
            largest, worst = max(differences, key=lambda pair: (pair[0] != pair[0], pair[0]))
            rows.append(
                [
                    name,
                    word,
                    f"{largest:.3g}",
                    f"{worst['boundaries']}, {worst['steps']} steps",
                    worst["limit"],
                    mark("pass" if all(within_limit(r) for r in found) else "FAIL"),
                ]
            )
    if not rows:
        return [*lines, "No folder has a cuda_vs_numpy.csv."]
    return lines + table(["Folder", "Precision", "Largest", "At", "Limit", "Result"], rows)


def steps_of(row):
    """The steps of the two runs of a row of via.csv against the published ones, for a failure."""
    steps = f"{row['steps_l1']} and {row['steps_l6']} steps"
    published = f"{row['published_steps_l1']} and {row['published_steps_l6']}"
    stopped = "" if row["quiet"] == "True" else ", stopped before the probes were quiet"
    return f"{steps}, published {published}{stopped}"


def via_part(folders):
    lines = ["## The via, from the model to S", ""]
    lines.append(
        "The via of Phase 4 on the GPU against the published S, which the C++ solver gave in double"
        " (`analysis/phase5_via.py`). Change is the largest one of an entry of S. The steps are"
        " those of the runs with the source on L1 and on L6; in double they have to be the"
        " published ones. Quiet says whether the probes were quiet at the end of both. A row"
        " without a limit is a report, not a test. The seconds are from one run each, so they are"
        " no benchmark. Materials is the size of the material table, 0 without it, and probe"
        " launches are per step. Session 1 did not write these two: it ran the plain kernels."
    )
    lines.append("")
    rows = [
        [
            name,
            row["via"],
            PRECISIONS[row["precision"]],
            row.get("materials", ""),
            row.get("probe_launches_per_step", ""),
            f"{row['steps_l1']}, {row['steps_l6']}",
            f"{row['published_steps_l1']}, {row['published_steps_l6']}",
            "yes" if row["quiet"] == "True" else "no",
            row["change"],
            f"{row['entry']} at {row['at_ghz']} GHz",
            row["limit"],
            row["test"],
            mark(row["result"]),
            row["model_to_s_seconds"],
        ]
        for name, folder in folders.items()
        for row in folder["via.csv"]
    ]
    if not rows:
        return [*lines, "No folder has a via.csv."]
    header = ["Folder", "Via", "Precision", "Materials", "Probe launches", "Steps", "Published"]
    header += ["Quiet", "Change", "At", "Limit", "Test", "Result", "Model to S, s"]
    return lines + table(header, rows)


def speed_part(folders):
    lines = ["## Speed", ""]
    lines.append(
        "Million grid points per second, median of five runs. The range goes from the slowest to"
        " the fastest of the five; it is not an error of the median. The limit is the triad's"
        " bandwidth of the same session over the bytes of one step per point of that solver,"
        " counted from memory.csv."
    )
    lines.append("")
    rows, without = [], []
    for name, folder in folders.items():
        throughput = folder["throughput.csv"]
        speeds = curve_speeds(throughput)
        timed = timed_rows(folder)
        if not speeds:
            without.append(name)
            continue
        bandwidth = triad_bandwidth(throughput)
        if bandwidth:
            low, high = bandwidth[1] / 1e9, bandwidth[2] / 1e9
            lines.append(
                f"- `{name}`, triad: {bandwidth[0] / 1e9:.1f} GB/s ({low:.1f} to {high:.1f})."
            )
        for kind, on_gpu in (("GPU", True), ("CPU", False)):
            slowest = [
                (middle / low, f"{solver_name(curve)}, {case}, {PRECISIONS[precision]}")
                for (curve, case, precision), (middle, low, _) in speeds.items()
                if (curve[1] == "cuda") == on_gpu
            ]
            if slowest:
                times, where = max(slowest)
                lines.append(
                    f"- `{name}`, {kind}: the slowest of five runs took up to {ratio(times)} times"
                    f" as long as their median ({where})."
                )
        for (curve, case, precision), (middle, low, high) in speeds.items():
            limit = share = ""
            per_point = step_bytes(folder["memory.csv"], case, precision, curve[2], timed)
            if curve[1] == "cuda" and bandwidth and per_point:
                limit = mpts(bandwidth[0] / per_point / 1e6)
                share = f"{middle * 1e6 * per_point / bandwidth[0]:.2f}"
            rows.append(
                [
                    name,
                    solver_name(curve),
                    case,
                    PRECISIONS[precision],
                    mpts(middle),
                    f"{mpts(low)} to {mpts(high)}",
                    limit,
                    share,
                ]
            )
    for name in without:
        lines.append(f"- `{name}` has no curves.")
    lines.append("")
    header = ["Folder", "Solver", "Case", "Precision", "Mpt/s", "Range", "Limit", "Of limit"]
    return lines + table(header, rows)


def final_part(folders):
    """The final solver against the plain one, from the times of their curves."""
    lines = ["## Final over plain", ""]
    lines.append(
        "Same session, not paired, no noise band: `curve()` in `scripts/bench_fdtd.py` times five"
        " runs of the plain solver and then five of the final one, with the same number of steps."
        " The final solver has one launch for all probes and the material table (D-048)."
        " Times are milliseconds per step, median with the smallest and largest. The gain is the"
        " ratio of the two medians, t(plain) / t(final)."
    )
    lines.append("")
    rows, notes = [], []
    for name, folder in folders.items():
        runs = curve_runs(folder["throughput.csv"])
        found, overlaps = [], []
        for (curve, case, precision), plain_runs in runs.items():
            machine, device, variant, threads, x86_64_v3 = curve
            final = (machine, device, "final", threads, x86_64_v3)
            if variant != "plain" or (final, case, precision) not in runs:
                continue
            cells, spreads = [], []
            for solver_runs in (plain_runs, runs[final, case, precision]):
                times = [1e3 * float(row["seconds"]) / int(row["steps"]) for row in solver_runs]
                middle, low, high = spread(times)
                spreads.append((middle, low, high))
                cells += [f"{middle:.4g}", f"{low:.4g} to {high:.4g}"]
            (plain, plain_low, plain_high), (own, own_low, own_high) = spreads
            gain, where = plain / own, f"{case} in {PRECISIONS[precision]}"
            rows.append([name, machine, case, PRECISIONS[precision], *cells, ratio(gain)])
            found.append((gain, where))
            if own_high >= plain_low and plain_high >= own_low:
                overlaps.append(where)
        if found:
            (least, at_least), (most, at_most) = min(found), max(found)
            notes.append(
                f"- `{name}`: from {ratio(least)} ({at_least}) to {ratio(most)} ({at_most})."
                f" The ranges of plain and final overlap on {', '.join(overlaps) or 'no case'}."
            )
    if not rows:
        return [*lines, "No folder has curves of the final solver."]
    header = ["Folder", "GPU", "Case", "Precision", "Plain ms", "Range", "Final ms", "Range"]
    return [*lines, *notes, "", *table([*header, "Gain"], rows)]


def profiles(folder):
    """The metrics of the kernels that update h and E, of every profile of plain and final.

    The keys are (stage, case, precision, variant, caches, points) and then (kernel, metric), with
    the kernel as "h" or "E". The table has a kernel of its own for E. The kernels that record
    probes are left out, and so are the changes, whose bytes are in V-015 and V-016.
    """
    kernels = {"update_h_kernel": "h", "update_e_kernel": "E", "update_e_table_kernel": "E"}
    found = {}
    for row in folder["profile.csv"]:
        if row["variant"] in ("plain", "final") and row["kernel"] in kernels:
            names = ("stage", "case", "precision", "variant", "caches", "points")
            metrics = found.setdefault(tuple(row[name] for name in names), {})
            metrics[kernels[row["kernel"]], row["metric"]] = float(row["value"])
    return found


def values_of(metrics, *names):
    """The values of each metric for h and for E. None if one is missing: a stage only asks for some
    of the metrics, and one that was stopped may have written half a profile."""
    keys = [(kernel, name) for name in names for kernel in ("h", "E")]
    return [metrics[key] for key in keys] if all(key in metrics for key in keys) else None


def bytes_part(folders):
    lines = ["## Bytes from memory", ""]
    lines.append(
        "Bytes per point of one step that the kernels for h and E read from the GPU's memory and"
        " wrote to it, measured by Nsight Compute (profile.csv). Counted are the bytes that the"
        " limit in the table of speeds is computed from. The caches were emptied before each"
        " kernel, or kept from one to the next."
    )
    lines.append("")
    rows = []
    for name, folder in folders.items():
        for key, metrics in profiles(folder).items():
            stage, case, precision, variant, caches, points = key
            values = values_of(metrics, READ, WRITTEN)
            if values is None:
                continue
            read_h, read_e, written_h, written_e = (value / int(points) for value in values)
            read, written = read_h + read_e, written_h + written_e
            counted = step_bytes(folder["memory.csv"], case, precision, variant, timed_rows(folder))
            rows.append(
                [
                    name,
                    stage,
                    case,
                    PRECISIONS[precision],
                    variant,
                    caches.split()[0],
                    f"{read:.1f}",
                    f"{written:.1f}",
                    f"{read + written:.1f}",
                    "" if counted is None else f"{counted:.1f}",
                ]
            )
    if not rows:
        return [*lines, "No folder has a profile of these bytes."]
    header = ["Folder", "Stage", "Case", "Precision", "Solver", "Caches", "Read B", "Written B"]
    return lines + table([*header, "Both B", "Counted B"], rows)


def busy_part(folders):
    lines = ["## What the kernels are busy with", ""]
    lines.append(
        "Percent of the time that the GPU's memory and its 64-bit units were busy in the kernels"
        " for h and E, which shows what limits them (stage limits of profile.csv). Both are shares"
        " of all cycles. V-015 and findings.txt of session 1 give the 64-bit units as a share of"
        " the cycles in which a multiprocessor was active. That share can be higher and is not"
        " steady (V-017). The profile runs single launches, and its kernels for E at a higher clock"
        " than was read next to the timed runs, so these shares need not hold there (V-017)."
    )
    lines.append("")
    rows = []
    for name, folder in folders.items():
        for (_, case, precision, variant, _, _), metrics in profiles(folder).items():
            values = values_of(metrics, MEMORY_BUSY, DOUBLE_UNITS)
            if values is not None:
                busy = [f"{value:.0f} %" for value in values]
                rows.append([name, case, PRECISIONS[precision], variant, *busy])
    if not rows:
        return [*lines, "No folder has a profile of the busy units."]
    header = ["Folder", "Case", "Precision", "Solver", "Memory, h", "Memory, E"]
    return lines + table([*header, "64-bit units, h", "64-bit units, E"], rows)


def speedup_part(folders):
    """GPU against the CPU of the same machine, and against the laptop if it is there."""
    lines = ["## GPU against CPU", ""]
    lines.append(
        "Equal precision, case and starting fields. The C++ solver is plain multithreaded C++,"
        " one point at a time, not hand-vectorized. A vectorized code or a larger CPU would narrow"
        " the gap. Of the numbers of threads measured on a CPU, the one at which it was fastest is"
        " taken, not all threads (D-036, D-050). NumPy is a row of its own. The last column is the"
        " ratio of the two medians. The CPU's range goes from the slowest to the fastest of five"
        " runs. That of the C++ solver is wide."
    )
    lines.append("")
    for name, folder in folders.items():
        machine = folder.get("machine.json")
        cases = {True: {}, False: {}}  # the cases of the GPU and of the CPU, in their order
        for curve, case, _ in curve_speeds(folder["throughput.csv"]):
            cases[curve[1] == "cuda"][case] = None
        if machine and cases[True] and cases[False]:
            line = f"- The CPU of `{name}`: {cpu_name(machine)}."
            only_gpu = [case for case in cases[True] if case not in cases[False]]
            if only_gpu:
                line += f" Not timed on it, so without a ratio: {', '.join(only_gpu)}."
            lines.append(line)
    if lines[-1]:
        lines.append("")
    laptop = curve_speeds(folders["laptop"]["throughput.csv"]) if "laptop" in folders else {}
    rows = []
    for name, folder in folders.items():
        speeds = curve_speeds(folder["throughput.csv"])
        for (curve, case, precision), (gpu, _, _) in speeds.items():
            if curve[1] != "cuda":
                continue
            for other_name, other in ((name, speeds), ("laptop", laptop)):
                if other is laptop and name == "laptop":
                    continue
                for device in ("cpu", "numpy"):
                    found = [
                        (value, other_curve)
                        for (other_curve, other_case, other_precision), value in other.items()
                        if (other_curve[1], other_case, other_precision)
                        == (device, case, precision)
                    ]
                    if not found:
                        continue
                    (cpu, low, high), cpu_curve = max(found)
                    rows.append(
                        [
                            name,
                            solver_name(curve),
                            other_name,
                            solver_name(cpu_curve),
                            case,
                            PRECISIONS[precision],
                            mpts(gpu),
                            mpts(cpu),
                            f"{mpts(low)} to {mpts(high)}",
                            f"{gpu / cpu:.0f}",
                        ]
                    )
    header = ["Folder", "GPU", "CPU from", "CPU", "Case", "Precision", "GPU Mpt/s", "CPU Mpt/s"]
    return lines + table([*header, "CPU range", "GPU over CPU"], rows)


def memory_part(folders):
    lines = ["## Memory", ""]
    lines.append(
        "Bytes per point of the solvers of the curves: counted from the arrays of the solver, and"
        " measured as the last column says: on the GPU with cudaMemGetInfo, on a CPU as the peak"
        " resident memory of the process (D-036). NumPy's arrays are not counted. On the GPU every"
        " measured value is a whole number of 2 MiB, so for a small grid it can be far from the"
        " counted one, also below it."
    )
    lines.append("")
    rows, largest = [], {}
    for name, folder in folders.items():
        # The first row of each curve in its last attempt, as for the speeds.
        chosen = {}
        for row in folder["memory.csv"]:
            if row["stage"] != "curves" or row["attempt"].endswith("again"):
                continue
            key = (curve_of(row), row["case"], row["precision"])
            attempt = int(row["attempt"] or 1)
            if key not in chosen or attempt > chosen[key][0]:
                chosen[key] = (attempt, row)
        for (curve, _, _), (_, row) in chosen.items():
            points = int(row["points"])
            counted, measured = number(row["counted"]), number(row["measured"])
            rows.append(
                [
                    name,
                    solver_name(curve),
                    row["case"],
                    PRECISIONS[row["precision"]],
                    "" if counted is None else f"{counted / points:.1f}",
                    "" if measured is None else f"{measured / points:.1f}",
                    row["measured_of"],
                ]
            )
            where = (name, solver_name(curve), row["precision"])
            largest[where] = max(largest.get(where, 0), points)
    header = ["Folder", "Solver", "Case", "Precision", "Counted B", "Measured B", "Measured of"]
    lines += table(header, rows)
    lines.append("")
    for (name, solver, precision), points in largest.items():
        lines.append(
            f"- `{name}`, {solver}, {PRECISIONS[precision]}: largest grid {points:,} points."
        )
    return lines


def changes_part(all_gains):
    lines = ["## Changes", ""]
    lines.append(
        "Each change against what it was compared with, in pairs of five rounds (D-036). Gain is"
        " the median of t(against) / t(change), range its smallest and largest ratio, band the"
        " ratios of the reference against itself. Bound is the gain that fewer bytes could give,"
        " counted as in the script's docstring. A bound of 1.000 means that the change moves the"
        " same bytes by this count: what it gains has another cause, such as fewer launches or"
        " aligned rows. Slabs have no bound: they save bytes by reuse in the cache, which the count"
        " does not see. The profiler measured up to 25 % less (box-cpml-192 in single, slabs of one"
        " plane, V-015)."
    )
    lines.append("")
    names = [f"`{o}` is {n.format('n')}".replace("\n", " ") for o, n in CHANGE_NAMES.items()]
    lines += [f"In the figure {', '.join(names)}.", ""]
    rows = []
    for gain in all_gains:
        band = gain["band"]
        rows.append(
            [
                gain["folder"],
                gain["stage"],
                gain["case"],
                PRECISIONS.get(gain["precision"], gain["precision"]),
                gain["change"],
                gain["against"],
                ratio(gain["median"]),
                f"{ratio(gain['smallest'])} to {ratio(gain['largest'])}",
                "" if band is None else f"{ratio(band[0])} to {ratio(band[1])}",
                gain["verdict"],
                ratio(gain["bound"]),
            ]
        )
    header = ["Folder", "Stage", "Case", "Precision", "Change", "Against", "Gain", "Range"]
    return lines + table([*header, "Band", "Verdict", "Bound"], rows)


def choice_part(folders):
    lines = ["## What was kept", ""]
    rows = []
    for name, folder in folders.items():
        for row in folder["choice.csv"]:
            together = ""
            if row["smallest_gain"]:
                together = f"{ratio(number(row['smallest_gain']))} to "
                together += ratio(number(row["largest_gain"]))
            rows.append(
                [
                    name,
                    row["change"],
                    row["lines"],
                    row["gain_needed"],
                    ratio(number(row["best_alone"])),
                    together,
                    row["kept"],
                    row["reason"],
                ]
            )
    if not rows:
        return lines + ["No folder has a choice.csv."]
    header = ["Folder", "Change", "Lines", "Gain needed", "Best alone", "Together", "Kept"]
    return lines + table([*header, "Reason"], rows)


def speed_caption(folders):
    name = last_with_boxes(folders)
    if name is None:
        return "No folder has curves of the boxes."
    return (
        f"Boxes with absorbing layers in `{name}`, the last session that timed them."
        f" {machines(folders[name])}"
        " A point is the median of five runs, its bar goes from the slowest to the fastest of them."
        " On the GPU the bars are too short to see. The points of the CPU are moved a little to the"
        " side so that their bars do not cover each other. The limits are those of the table of"
        " speeds."
    )


def changes_caption(all_gains):
    groups = figure_gains(all_gains)
    if not groups:
        return "No folder compares changes."
    return (
        "The gain of each change on the three cases of the rule of D-036. The table Changes says in"
        " which session each was measured."
        " Shared memory is compared with the plain solver on its own blocks of 32 x 8, every other"
        " change with the plain solver. A bar goes from the smallest to the largest of five ratios;"
        " most are shorter than the marker. The black mark is the gain that fewer bytes could give,"
        " and is at 1 for a change that moves the same bytes by the count of the table Changes."
        " Slabs, which update H and then E on a few planes at a time, have no mark, because that"
        " count does not see what they save. A point that is"
        " missing was not measured."
    )


def summary(folders, missing, captions):
    """The lines of summary.md. captions are the texts below the figures, by file name."""
    all_gains = [gain for folder in folders.values() for gain in gains(folder)]
    lines = ["# Phase 5: summary of the results", ""]
    lines.append(
        "Written by `analysis/phase5_report.py` from the files in this folder. Nothing here is"
        " edited by hand. Ratios are formed within one session only."
    )
    lines.append("")
    for name, caption in captions.items():
        lines += [f"![{name}](../../figures/{name})", "", caption, ""]
    lines.pop()
    parts = [
        sessions_part(folders, missing),
        failures_part(folders),
        correctness_part(folders),
        identical_part(folders),
        numpy_part(folders),
        via_part(folders),
        speed_part(folders),
        final_part(folders),
        speedup_part(folders),
        memory_part(folders),
        bytes_part(folders),
        busy_part(folders),
        changes_part(all_gains),
        choice_part(folders),
    ]
    for part in parts:
        lines += ["", *part]
    return lines


# ---- the figures ---------------------------------------------------------------------------------


def last_with_boxes(folders):
    """The name of the last folder with curves of the boxes, None if there is none.

    Only this one is drawn: the curves of two sessions on the same kind of GPU lie on each other,
    and D-036 takes the main results from the last session only.
    """
    found = None
    for name, folder in folders.items():
        if any(points_of(case) for _, case, _ in curve_speeds(folder["throughput.csv"])):
            found = name
    return found


def machines(folder):
    """The GPU and the CPU of a folder in one line, for the legend and the summary."""
    machine = folder["machine.json"] or {}
    gpu = (machine.get("gpu") or {}).get("name", "none")
    return f"GPU: {gpu}. CPU: {cpu_name(machine)}."


def look(curve):
    """Label, color, marker and its filling. The markers alone tell the curves apart in gray."""
    _, device, variant, threads, _ = curve
    if device == "cuda":
        # Where both solvers are equally fast, the small diamond of final lies in plain's circle.
        plain = variant == "plain"
        return f"GPU, {variant} solver", *((BLUE, "o", "white") if plain else (AQUA, "D", AQUA))
    color = ORANGE if device == "cpu" else GRAY
    marker = "v" if device == "numpy" else "s" if threads == "1" else "^"
    return f"CPU, {solver_name(curve)}", color, marker, color


def speed_figure(folders):
    """Mpt/s against grid points of the boxes in the last session, one panel per precision."""
    figure, panels = plt.subplots(1, 2, figsize=(9, 6), sharey=True)
    name = last_with_boxes(folders)
    if name is None:
        return figure
    folder = folders[name]
    speeds = {
        key: v for key, v in curve_speeds(folder["throughput.csv"]).items() if points_of(key[1])
    }
    bandwidth = triad_bandwidth(folder["throughput.csv"])
    curves = sorted(
        {curve for curve, _, _ in speeds},
        key=lambda c: (DEVICES.index(c[1]), c[2] != "plain", c[3], c[4]),
    )
    on_cpu = [curve for curve in curves if curve[1] != "cuda"]
    on_gpu, limits, others = {}, {}, {}  # the handles of the legend by label
    for panel, (precision, word) in zip(panels, PRECISIONS.items(), strict=True):
        for curve in curves:
            found = sorted(
                (points_of(case), case, value)
                for (other, case, p), value in speeds.items()
                if (other, p) == (curve, precision)
            )
            if not found:
                continue
            label, color, marker, filling = look(curve)
            # The curves of the CPU are close to each other, so each is moved a little sideways.
            place = on_cpu.index(curve) - (len(on_cpu) - 1) / 2 if curve in on_cpu else 0
            middle = [value[0] for _, _, value in found]
            below = [value[0] - value[1] for _, _, value in found]
            above = [value[2] - value[0] for _, _, value in found]
            handles = others if curve in on_cpu else on_gpu
            handles[label] = panel.errorbar(
                [points * 1.16**place for points, _, _ in found],
                middle,
                yerr=[below, above],
                color=color,
                marker=marker,
                markerfacecolor=filling,
                markersize=9 if filling == "white" else 5.5,
                linewidth=1.5,
                capsize=3,
            )
            if curve in on_cpu or bandwidth is None:
                continue
            bytes_per_point = [
                (
                    points,
                    step_bytes(folder["memory.csv"], case, precision, curve[2], timed_rows(folder)),
                )
                for points, case, _ in found
            ]
            limit = [(points, bandwidth[0] / b / 1e6) for points, b in bytes_per_point if b]
            if limit:
                line = ":" if curve[2] == "plain" else "--"
                label = f"GPU, limit of memory bandwidth, {curve[2]}"
                [limits[label]] = panel.plot(*zip(*limit, strict=True), color=color, linestyle=line)
        panel.set_xscale("log")
        panel.set_yscale("log")
        # Ticks at the boxes that ran, named by the points along an edge.
        sizes = sorted({points_of(case) for _, case, p in speeds if p == precision})
        panel.set_xticks(sizes, [f"{round(points ** (1 / 3))}³" for points in sizes])
        panel.set_xticks([], minor=True)
        panel.set_xlabel("grid points")
        panel.set_title(f"{word} precision")
    panels[0].yaxis.set_major_formatter("{x:g}")
    panels[0].set_ylabel("million grid points per second\n(median and range of five runs)")
    handles = on_gpu | limits | others
    figure.legend(
        handles.values(),
        handles.keys(),
        loc="outside lower center",
        ncols=2,
        title=machines(folder),
    )
    return figure


def change_labels(groups):
    """The rows of the figure of changes in words. A change measured together with others is only
    named, without its second line. Where a row was measured is said if two have the same words."""
    words = []
    for changes, _, _ in groups:
        names = []
        for change in changes.split(" + "):
            option, _, planes = change.partition("=")
            names.append(CHANGE_NAMES[option].format(planes))
        if len(names) > 1:
            names = [name.splitlines()[0] for name in names]
        words.append("\n+ ".join(names).replace(" 1 planes", " 1 plane"))
    return [
        f"{label}\n({folder}, {stage})" if words.count(label) > 1 else label
        for label, (_, folder, stage) in zip(words, groups, strict=True)
    ]


def changes_figure(all_gains):
    """Gain of each change with its range, the noise band and the bound from bytes."""
    groups = figure_gains(all_gains)
    height = max(4, 0.55 * len(groups) + 1.7)
    figure, panels = plt.subplots(1, 2, figsize=(9, height), sharex=True, sharey=True)
    offsets = dict(zip(RULE_CASES, (-0.27, 0, 0.27), strict=True))
    for panel, (precision, word) in zip(panels, PRECISIONS.items(), strict=True):
        for row, by_case in enumerate(groups.values()):
            for case in RULE_CASES:
                gain = by_case.get((case, precision))
                if gain is None:
                    continue
                y = row + offsets[case]
                if gain["band"]:
                    low, high = gain["band"]
                    panel.fill_betweenx(
                        [y - 0.135, y + 0.135], low, high, color=BAND, linewidth=0, zorder=2
                    )
                _, color, marker = FIGURE_CASES[case]
                panel.errorbar(
                    gain["median"],
                    y,
                    xerr=[[gain["median"] - gain["smallest"]], [gain["largest"] - gain["median"]]],
                    color=color,
                    marker=marker,
                    markersize=5,
                    capsize=2,
                    linestyle="none",
                    zorder=4,
                )
                if gain["bound"] is not None:
                    # A change that moves the same bytes has its bound on the line at 1.
                    panel.plot(gain["bound"], y, "|", color="black", markersize=8, zorder=3)
        panel.axvline(1, color=BAND, linewidth=0.8, zorder=1)
        panel.grid(axis="y", visible=False)
        # Thin lines between the changes, so that the three cases of one are read together.
        for row in range(1, len(groups)):
            panel.axhline(row - 0.5, color="#e6e6e6", linewidth=0.8, zorder=0)
        panel.set_xlabel("gain: time without / time with the change")
        panel.set_title(f"{word} precision")
    panels[0].set_yticks(range(len(groups)), change_labels(groups))
    panels[0].set_ylim(max(len(groups), 1) - 0.5, -0.5)
    handles = [
        plt.Line2D([], [], color=color, marker=marker, linestyle="none", label=label)
        for label, color, marker in FIGURE_CASES.values()
    ]
    handles.append(
        plt.Line2D(
            [],
            [],
            color="black",
            marker="|",
            linestyle="none",
            label="gain possible from fewer bytes",
        )
    )
    handles.append(
        plt.Rectangle((0, 0), 1, 1, color=BAND, label="noise: plain solver against itself")
    )
    figure.legend(handles=handles, loc="outside lower center", ncols=3)
    return figure


# ---- main ----------------------------------------------------------------------------------------


def main(arguments):
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=PHASE5)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    options = parser.parse_args(arguments)
    folders, missing = read_phase5(options.directory)
    all_gains = [gain for folder in folders.values() for gain in gains(folder)]
    figures = {
        "phase5_speed.png": speed_figure(folders),
        "phase5_changes.png": changes_figure(all_gains),
    }
    options.figures.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        figure.savefig(options.figures / name)
        plt.close(figure)
        print(f"wrote {options.figures / name}")
    captions = {
        "phase5_speed.png": speed_caption(folders),
        "phase5_changes.png": changes_caption(all_gains),
    }
    lines = summary(folders, missing, captions)
    (options.directory / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {options.directory / 'summary.md'}")


if __name__ == "__main__":
    main(None)
