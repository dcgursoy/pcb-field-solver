"""V-016: what the second session on Colab says about the changes of D-042 to D-046. findings.txt

Usage: phase5_session2.py [SESSION_DIRECTORY], by default results/phase5/colab_s2.

The script reads the files that scripts/phase5_session.sh wrote in the session, and those of the
first session for the time plan of D-047. It runs nothing. Every number in V-016 is printed here,
and the same lines are written to findings.txt in the session directory.

A ratio is t(plain) / t(variant), the median of five paired runs (D-036). The gain of a change in
the combination is the time without it over the time with all changes: 1 / ratio of its pair.
The script checks the files of the session against each other: the ratios and verdicts of
verdicts.csv against the timed runs of pairs.csv, and choice.csv, which bench_fdtd.py wrote during
the session, against the rule of D-047, which it applies again on its own.

Bytes per point and step are counted as in phase5_session1.py, from the columns of memory.csv for
the plain solver: fields F, coefficients C and psi P. The plain kernels move 3 F + C + 2 P: h and E
are each read twice and written once, ca and cb are read once, psi is read and written. Then

    material table, mixed precision   3 F + C' + 2 P, with C' their own coefficients
    one kernel for h and E            2 F + C + 2 P, because h and E are read only once
    shared memory, padded rows        3 F + C + 2 P: neither changes what is read

Padding adds values at the end of each row that no thread reads (D-045).
"""

import argparse
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

from phase5_session1 import holds, read_rows, speed

ROOT = Path(__file__).resolve().parent.parent
SESSION = ROOT / "results" / "phase5" / "colab_s2"
SESSION_1 = ROOT / "results" / "phase5" / "colab_s1"

SINGLE, DOUBLE = "float32", "float64"
PRECISIONS = (SINGLE, DOUBLE)
RULE_CASES = ("via80", "via20", "box-cpml-256")
PROFILED = "via20"  # the case of the stage ncu-changes

# The rules of D-036 and D-047, fixed before the session.
HELPED = 1.03  # verdict "helped": median at least this, and all five ratios above the noise band
LOSS = 0.97  # verdict "hurt" at most this, below the band; no ratio of a change below it either
TABLE_GAIN = 1.10  # 4.5: via20 gains at least this in one precision
TABLE_BYTES_FALL = 0.15  # 4.5: and the bytes from memory fall by at least this
LARGEST = 4  # D-047: the largest set of changes that the solvers accept has four in each precision
GAIN, LONG_GAIN, LONG = 1.10, 1.15, 30  # D-036: the gain needed, and that of more than LONG lines
# Lines of solver code that each change added (D-047), counted by phase5_change_lines.py.
LINES = {
    "join_probes": 95,
    "material_table": 117,
    "mixed_precision": 69,
    "shared_memory": 74,
    "pad_rows": 68,
    "one_kernel": 205,
}
# D-047: pairs in changes, profiles in ncu-changes, short and long GPU tests, variants of T31.
PLANNED_WORK = {"changes": 41, "ncu-changes": 15, "tests": 107, "T30b-full": 44, "T31": 200}

# Each change alone: its label in verdicts.csv and what it was compared with. Shared memory runs on
# blocks of 32 x 8 points and is compared with plain on the same blocks (D-044).
ALONE = {
    "material_table": ("material_table=True", "plain"),
    "mixed_precision": ("mixed_precision=True", "plain"),
    "shared_memory": ("block_z=32 block_y=8 shared_memory=True", "block_z=32 block_y=8"),
    "pad_rows": ("pad_rows=True", "plain"),
    "one_kernel": ("one_kernel=True", "plain"),
}
FROM_SESSION_1 = ("join_probes",)  # helped in V-015 and was not measured alone again
NAMES = (*FROM_SESSION_1, *ALONE)
DOUBLE_ONLY = ("mixed_precision",)  # an option of solvers in double only (D-043)
# The pairs of changes that the solvers refuse (D-047).
EXCLUDED = (
    {"material_table", "mixed_precision"},
    {"one_kernel", "mixed_precision"},
    {"one_kernel", "shared_memory"},
)


# ---- reading the files ---------------------------------------------------------------------------


def passed_tests(directory, stage):
    """How many tests a stage ran, from the summary line of pytest in its log."""
    text = (directory / "logs" / f"{stage}.txt").read_text()
    return int(re.findall(r"(\d+) passed", text)[-1])


def sanitizer_errors(directory, stage):
    text = (directory / "logs" / f"{stage}.txt").read_text()
    return int(re.findall(r"ERROR SUMMARY: (\d+) error", text)[-1])


def distinct_pairs(directory, stage):
    """The number of pairs that a stage timed: one per case, precision and variant."""
    rows = read_rows(directory, "pairs.csv")
    return len({(r["case"], r["precision"], r["change"]) for r in rows if r["stage"] == stage})


def verdict_of(verdicts, stage, case, precision, change, against):
    """The row of verdicts.csv of one pair, None if it was not timed."""
    for row in verdicts:
        key = (row["stage"], row["case"], row["precision"], row["change"], row["against"])
        if key == (stage, case, precision, change, against):
            return row
    return None


def ratios_of(row):
    """Median, smallest and largest of the five ratios of a pair, and its noise band."""
    names = ("median", "smallest", "largest", "noise_smallest", "noise_largest")
    return tuple(float(row[name]) for name in names)


def label(words):
    """The label of a variant in the files, from its options as words such as pad_rows=True."""
    return " ".join(words) or "plain"


def combined_words(combination, precision):
    """The options of all changes together, as words in the order of their label."""
    return [f"{name}={value}" for name, value in combination[precision]["options"].items()]


# ---- verdicts.csv from the timed runs ------------------------------------------------------------


def pair_ratios(pairs):
    """The ratios t(plain) / t(variant) of each pair in pairs.csv, in the order of the rounds.

    A pair has two runs in each round: one of the variant, whose name is in the column change, and
    one of what it is compared with.
    """
    rounds = {}
    for row in pairs:
        key = (row["stage"], row["started"], row["case"], row["precision"], row["change"])
        side = "variant" if row["variant"] == row["change"] else "plain"
        rounds.setdefault(key, {}).setdefault(int(row["round"]), {})[side] = float(row["seconds"])
    return {
        key: [runs[n]["plain"] / runs[n]["variant"] for n in sorted(runs)]
        for key, runs in rounds.items()
    }


def verdict(ratios, band):
    """The verdict of D-036 on the five ratios of a pair, against the five of its noise band."""
    if median(ratios) >= HELPED and min(ratios) > max(band):
        return "helped"
    if median(ratios) <= LOSS and max(ratios) < min(band):
        return "hurt"
    return "no measurable effect"


def rows_that_differ(verdicts, pairs):
    """The rows of verdicts.csv whose median, range, noise band or verdict do not follow from the
    timed runs of pairs.csv. The band of a pair is the pair of its reference against itself."""
    ratios = pair_ratios(pairs)
    wrong = []
    for row in verdicts:
        where = (row["stage"], row["started"], row["case"], row["precision"])
        mine = ratios.get((*where, row["change"]), [])
        band = ratios.get((*where, row["against"] + " again"), [])
        if not mine or not band:
            wrong.append(row)
            continue
        word = "noise band" if row["change"] == row["against"] + " again" else verdict(mine, band)
        found = (median(mine), min(mine), max(mine), min(band), max(band))
        if word != row["verdict"] or any(
            abs(value - written) > 1e-12
            for value, written in zip(found, ratios_of(row), strict=True)
        ):
            wrong.append(row)
    return wrong


# ---- the time plan of D-047 ----------------------------------------------------------------------


def planned_seconds(directory, session_1):
    """The plan of D-047: each stage takes as long per unit of work as it did in session 1.

    A unit is a pair, a profile, a test or a variant of T31. The combination was planned for the
    largest set of changes that the solvers accept: plain against a second plain solver and against
    all together, then all together against a second such solver and against all but one, on the
    three cases in both precisions. Stages that do the same work in both sessions take as long as
    in session 1. The other units are counted in the files of session 2; findings() checks that
    they are those that D-047 planned. Also returns the seconds per pair.
    """
    status_1 = json.loads((session_1 / "status.json").read_text())["stages"]
    seconds_1 = {name: stage["seconds"] for name, stage in status_1.items()}
    per_pair = seconds_1["changes"] / distinct_pairs(session_1, "changes")
    per_profile = seconds_1["ncu-changes"] / len(list((session_1 / "ncu").glob("changes_*.json")))
    variants = len(read_rows(directory, "identical.csv")) / len(
        read_rows(session_1, "identical.csv")
    )

    def per_test(stage):
        return seconds_1[stage] * passed_tests(directory, stage) / passed_tests(session_1, stage)

    pairs_planned = len(RULE_CASES) * len(PRECISIONS) * (3 + LARGEST)
    planned = seconds_1 | {
        "tests": per_test("tests"),
        "sanitizer": per_test("sanitizer"),
        "T30b-full": per_test("T30b-full"),
        "T31": seconds_1["T31"] * variants,
        "changes": distinct_pairs(directory, "changes") * per_pair,
        "combination": pairs_planned * per_pair,
        "ncu-changes": len(list((directory / "ncu").glob("changes_*.json"))) * per_profile,
    }
    return planned, per_pair, pairs_planned


# ---- the rule of D-047 ---------------------------------------------------------------------------


def alone(verdicts, name):
    """The rows of a change alone on the cases of the rule, by (case, precision)."""
    change, against = ALONE[name]
    found = {}
    for case in RULE_CASES:
        for precision in PRECISIONS:
            if row := verdict_of(verdicts, "changes", case, precision, change, against):
                found[case, precision] = row
    return found


def not_measured_alone(verdicts, name):
    """The cases of the rule, in the precisions of a change, on which it was not measured alone.

    D-047 says that a change has to be measured alone on all cases of the rule. bench_fdtd.py asks
    this only for the cases that the change is measured on, and padded rows are not measured on
    box-cpml-256 (D-045). So this list is reported, and does not keep a change out here either.
    """
    if name in FROM_SESSION_1:
        return []
    precisions = (DOUBLE,) if name in DOUBLE_ONLY else PRECISIONS
    found = alone(verdicts, name)
    return [(case, p) for case in RULE_CASES for p in precisions if (case, p) not in found]


def why_not_entered(verdicts, name):
    """Why a change may not enter the combination, None if it may (D-047, step 1).

    Alone it has to help measurably on one case of the rule, and no ratio on these cases may be
    below 0.97. The material table may also enter without a gain.
    """
    if name in FROM_SESSION_1:
        return None
    rows = alone(verdicts, name)
    if not rows:
        return "not measured alone"
    worst = min(rows, key=lambda where: float(rows[where]["median"]))
    if float(rows[worst]["median"]) < LOSS:
        return f"loses more than 3 % alone: {float(rows[worst]['median']):.3f} on {' '.join(worst)}"
    if name != "material_table" and not any(row["verdict"] == "helped" for row in rows.values()):
        return "did not help alone on any case of the rule"
    return None


def best_alone(verdicts, name, precision):
    """The largest ratio of a change alone in one precision; joined probes come first."""
    if name in FROM_SESSION_1:
        return float("inf")
    found = [
        float(row["median"]) for (_, p), row in alone(verdicts, name).items() if p == precision
    ]
    return max(found, default=0.0)


def entered(verdicts, precision):
    """The changes that go together in one precision (D-047, step 2): the best alone is taken
    first, and a change that the solvers cannot combine with one taken before is left out."""
    names = [name for name in NAMES if why_not_entered(verdicts, name) is None]
    if precision == SINGLE:
        names = [name for name in names if name not in DOUBLE_ONLY]
    chosen = []
    for name in sorted(names, key=lambda n: best_alone(verdicts, n, precision), reverse=True):
        if not any({name, other} in EXCLUDED for other in chosen):
            chosen.append(name)
    return chosen


def gains_together(verdicts, combination, name):
    """The gain of a change in the combination, by (case, precision).

    Each value is (gain, smallest, largest, verdict) of the pair all changes but this one against
    all changes. The ratios of the pair are inverted, so the smallest gain comes from the largest
    ratio.
    """
    gains = {}
    for precision in PRECISIONS:
        if name not in combination[precision]["changes"]:
            continue
        words = combined_words(combination, precision)
        without = [word for word in words if not word.startswith(f"{name}=")]
        for case in RULE_CASES:
            row = verdict_of(verdicts, "combination", case, precision, label(without), label(words))
            if row:
                middle, low, high, _, _ = ratios_of(row)
                gains[case, precision] = (1 / middle, 1 / high, 1 / low, row["verdict"])
    return gains


def stays(name, gains, needed, precisions):
    """Whether a combined change stays (D-047, step 4).

    It needs its pair on every case of the rule in every precision in which it was combined, no gain
    below 0.97, and one gain of at least what it needs among those with the verdict "hurt". The
    material table also stays without a gain, because it saves memory (D-036).
    """
    if not precisions or len(gains) < len(RULE_CASES) * len(precisions):
        return False
    if min(gain for gain, _, _, _ in gains.values()) < LOSS:
        return False
    counted = [gain for gain, _, _, word in gains.values() if word == "hurt"]
    return name == "material_table" or max(counted, default=0.0) >= needed


# ---- bytes ---------------------------------------------------------------------------------------


def profile_order(variant):
    """Plain first, then each change alone in the order of ALONE, then the combination."""
    labels = ["plain", *(change for change, _ in ALONE.values())]
    labels.insert(labels.index(ALONE["shared_memory"][0]), ALONE["shared_memory"][1])
    return labels.index(variant) if variant in labels else len(labels)


def memory_row(memory, case, precision, variant):
    for row in memory:
        if (row["case"], row["precision"], row["variant"]) == (case, precision, variant):
            return row
    raise KeyError((case, precision, variant))


def counted_read_and_written(memory, case, precision, variant):
    """Bytes of one step per point of a variant that are read, and that are written.

    The plain kernels read the fields twice, the coefficients and psi once, and write the fields
    and psi once. One kernel reads the fields only once. See the docstring at the top.
    """
    plain = memory_row(memory, case, precision, "plain")
    fields, coefficients, psi = (int(plain[name]) for name in ("fields", "coefficients", "psi"))
    words = variant.split()
    for own in ("material_table=True", "mixed_precision=True"):
        if own in words:
            coefficients = int(memory_row(memory, case, precision, own)["coefficients"])
    reads_of_fields = 1 if "one_kernel=True" in words else 2
    points = int(plain["points"])
    return (reads_of_fields * fields + coefficients + psi) / points, (fields + psi) / points


def counted_bytes(memory, case, precision, variant):
    """Bytes of one step per point of a variant, read and written."""
    return sum(counted_read_and_written(memory, case, precision, variant))


def read_and_written(profile, case, precision, variant):
    """Bytes that ncu saw the update kernels read, and write, in one step, per point.

    The kernels that record probes are left out: they move a few kilobytes.
    """
    found = {"dram__bytes_read.sum": 0.0, "dram__bytes_write.sum": 0.0}
    for row in profile:
        if (row["case"], row["precision"], row["variant"]) != (case, precision, variant):
            continue
        if row["kernel"].startswith("update_"):
            found[row["metric"]] += float(row["value"]) / int(row["points"])
    return found["dram__bytes_read.sum"], found["dram__bytes_write.sum"]


def measured_bytes(profile, case, precision, variant):
    """Bytes that ncu saw the update kernels move in one step, per point, and their names."""
    kernels = {
        row["kernel"]
        for row in profile
        if (row["case"], row["precision"], row["variant"]) == (case, precision, variant)
        and row["kernel"].startswith("update_")
    }
    return sum(read_and_written(profile, case, precision, variant)), sorted(kernels)


def update_launches(directory, case, precision, variant):
    """The grid and block of each launch of an update kernel, from the solver's account in ncu/."""
    name = f"changes_{case}_{precision}_{variant}.json".replace(" ", "_")
    account = json.loads((directory / "ncu" / name).read_text())
    return ", ".join(
        f"{tuple(grid)} x {tuple(block)}" for grid, block in account["update_launches"]
    )


# ---- predictions -------------------------------------------------------------------------------


def table_gains(gains):
    """4.5 is refuted if via20 gains less than 10 % in both precisions."""
    return max(gains.values()) >= TABLE_GAIN


def table_saves_bytes(falls):
    """4.5 is also refuted if the bytes from memory fall by less than 15 %, in either precision."""
    return min(falls.values()) >= TABLE_BYTES_FALL


def helped_somewhere(words):
    """D-046 said one kernel may gain in single: refuted only if it helped on no case."""
    return any(word == "helped" for word in words)


def hurt_everywhere(words):
    """D-046 expected a loss in double: it holds only if the verdict is "hurt" on every case."""
    return all(word == "hurt" for word in words)


def fewer_bytes_in(measured, variant):
    """The precisions in which a variant moved fewer bytes than plain on the profiled case."""
    return [p for p in PRECISIONS if measured[p, variant] < 1]


def no_more_bytes(measured, variant):
    """D-045: padded rows hold, in each precision, if they move no more bytes than plain."""
    return all(measured[p, variant] <= 1 for p in PRECISIONS)


# ---- findings ------------------------------------------------------------------------------------


def findings(directory, session_1=SESSION_1):
    """The lines of findings.txt."""
    status = json.loads((directory / "status.json").read_text())
    machine = json.loads((directory / "machine.json").read_text())
    combination = json.loads((directory / "combination.json").read_text())
    verdicts = read_rows(directory, "verdicts.csv")
    choices = {row["change"]: row for row in read_rows(directory, "choice.csv")}
    correctness = read_rows(directory, "correctness.csv")
    identical = read_rows(directory, "identical.csv")
    memory = read_rows(directory, "memory.csv")
    profile = read_rows(directory, "profile.csv")
    throughput = read_rows(directory, "throughput.csv")
    pairs = read_rows(directory, "pairs.csv")
    timed = pairs + throughput
    stages = status["stages"]
    lines = []
    say = lines.append

    started = datetime.fromtimestamp(status["started"], UTC).strftime("%Y-%m-%d %H:%M UTC")
    say(f"Session {status['session']}, commit {status['commit'][:7]}, {machine['gpu']['name']}")
    say(f"  started {started}, driver {machine['nvidia_driver']}, {machine['nvcc']}")
    states = [stage["state"] for stage in stages.values()]
    say(f"Stages: {states.count('passed')} of {len(states)} passed")

    say("")
    say("Durations against the time plan of D-047 (rates of session 1)")
    planned, per_pair, pairs_planned = planned_seconds(directory, session_1)
    for name, stage in stages.items():
        say(
            f"  {name}: {stage['state']}, {stage['seconds']:.1f} s, planned {planned[name]:.1f} s,"
            f" limit {stage['limit_minutes'] * 60:.0f} s"
        )
    total = sum(stage["seconds"] for stage in stages.values())
    planned_total = sum(planned[name] for name in stages)
    say(f"  all stages: {total / 60:.1f} min, planned {planned_total / 60:.1f} min")
    work = {
        "changes": distinct_pairs(directory, "changes"),
        "ncu-changes": len(list((directory / "ncu").glob("changes_*.json"))),
        "tests": passed_tests(directory, "tests"),
        "T30b-full": passed_tests(directory, "T30b-full"),
        "T31": len(identical),
    }
    say(
        "  work done: "
        + ", ".join(f"{name} {count}" for name, count in work.items())
        + f"; the same as planned in D-047: {work == PLANNED_WORK}"
    )
    ran = distinct_pairs(directory, "combination")
    say(
        f"  combination: planned for at most {pairs_planned} pairs; {ran} ran, which at"
        f" {per_pair:.1f} s per pair would take {ran * per_pair:.1f} s"
    )
    last = stages[list(stages)[-1]]
    say(f"  the last stage ended in minute {last['started_minute'] + last['seconds'] / 60:.1f}")

    say("")
    say("The checks")
    say(f"  GPU tests: {passed_tests(directory, 'tests')} passed")
    say(
        f"  compute-sanitizer: {passed_tests(directory, 'sanitizer')} passed,"
        f" {sanitizer_errors(directory, 'sanitizer')} errors; the planted write past the end:"
        f" {sanitizer_errors(directory, 'sanitizer-finds-mistake')} error, exit status"
        f" {stages['sanitizer-finds-mistake']['exit_status']}"
    )
    say(f"  T30b long: {passed_tests(directory, 'T30b-full')} passed")
    same = sum(row["identical"] == "True" for row in identical)
    say(f"  T31: identical to NumPy in {same} of {len(identical)} cases")
    counts = {}
    for row in correctness:
        key = (row["stage"], row["test"], row["result"])
        counts[key] = counts.get(key, 0) + 1
    for (stage, test, result), count in sorted(counts.items()):
        say(f"  {stage} {test}: {count} x {result}")
    passes = sum(row["result"] == "pass" for row in correctness)
    say(f"  correctness.csv: {passes} of {len(correctness)} rows pass")
    wrong = rows_that_differ(verdicts, pairs)
    say(
        f"  verdicts.csv against the {len(pairs)} timed runs of pairs.csv: median, range, band and"
        f" verdict follow from them in {len(verdicts) - len(wrong)} of {len(verdicts)} rows"
    )
    for row in wrong:
        say(f"    DIFFERS: {row['stage']} {row['case']} {row['precision']} {row['change']}")
    steady_starts = sorted({row["started"] for row in correctness if row["stage"] == "steady"})
    for when, started_at in zip(("start", "end"), steady_starts, strict=True):
        parts = []
        for precision in PRECISIONS:
            runs = [
                r for r in throughput if (r["started"], r["precision"]) == (started_at, precision)
            ]
            fewest = min(int(r["steps"]) for r in runs)
            speeds = [speed(r) for r in runs if int(r["steps"]) == fewest]
            twice = [
                float(r["value"])
                for r in correctness
                if (r["started"], r["precision"], r["test"])
                == (started_at, precision, "T34 2N over N")
            ]
            parts.append(f"{precision} {median(speeds):.0f} Mpt/s, 2N over N {twice[0]:.3f}")
        say(f"  plain on box-cpml-256 at the {when}: " + "; ".join(parts))
    drift = [
        f"{row['precision']} {float(row['value']):.3f}"
        for row in correctness
        if row["test"] == "T34 end over start"
    ]
    say(f"  T34 end over start: {', '.join(drift)}")
    t35 = max(
        (abs(float(r["value"])), r["precision"], r["case"])
        for r in correctness
        if r["test"] == "T35"
    )
    say(f"  T35: largest |measured / counted - 1| {t35[0]:.4f} ({t35[1]} {t35[2]}), limit 0.02")
    say("  T33, the largest difference of each variant after 200 steps, and its limit:")
    largest = {}
    for row in correctness:
        if row["test"] == "T33":
            key = (row["stage"], row["precision"], row["variant"], row["limit"])
            largest[key] = max(largest.get(key, 0.0), float(row["value"]))
    for (stage, precision, variant, limit), value in sorted(largest.items()):
        say(f"    {stage} {precision} {variant}: {value:.3g}, limit {limit}")
    clocks = [int(row["sm_mhz_before"]) for row in timed]
    reasons = sorted({row["throttle_reasons_before"] for row in timed})
    ecc = sorted({row["ecc_before"] for row in timed})
    say(
        f"  SM clock before the {len(timed)} timed runs: {min(clocks)} to {max(clocks)} MHz, median"
        f" {median(clocks):.0f}; throttle reasons {', '.join(reasons)}; ECC {', '.join(ecc)}"
    )

    say("")
    say("Each change alone (median of five ratios, their range, the noise band, verdict)")
    for name, (change, against) in ALONE.items():
        say(f"  {name}, against {against}:")
        for row in verdicts:
            if (row["stage"], row["change"], row["against"]) != ("changes", change, against):
                continue
            middle, low, high, noise_low, noise_high = ratios_of(row)
            line = (
                f"    {row['case']} {row['precision']}: {middle:.3f} ({low:.3f} to {high:.3f}),"
                f" band {noise_low:.3f} to {noise_high:.3f}, {row['verdict']}"
            )
            if row["verdict"] == "no measurable effect" and low > noise_high:
                line += ", all five above the band"
            say(line)

    say("")
    say("Which changes enter the combination (D-047, applied again here)")
    for name in NAMES:
        reason = why_not_entered(verdicts, name) or "enters"
        if name in FROM_SESSION_1:
            reason += " (V-015)"
        if missing := not_measured_alone(verdicts, name):
            reason += "; not measured alone on " + ", ".join(" ".join(m) for m in missing)
        say(f"  {name}: {reason}")
    for precision in PRECISIONS:
        chosen = entered(verdicts, precision)
        agrees = chosen == combination[precision]["changes"]
        say(f"  {precision}: {', '.join(chosen)}; the same in combination.json: {agrees}")
    table, mixed = alone(verdicts, "material_table"), alone(verdicts, "mixed_precision")
    say(
        "  double, the table against mixed precision alone: "
        + ", ".join(
            f"{case} {float(table[case, DOUBLE]['median']):.3f} against"
            f" {float(mixed[case, DOUBLE]['median']):.3f}"
            for case in RULE_CASES
        )
    )

    say("")
    say("The combination")
    for precision in PRECISIONS:
        words = combined_words(combination, precision)
        for case in RULE_CASES:
            row = verdict_of(verdicts, "combination", case, precision, label(words), "plain")
            middle, low, high, noise_low, noise_high = ratios_of(row)
            band = verdict_of(
                verdicts, "combination", case, precision, label(words) + " again", label(words)
            )
            say(
                f"  {case} {precision}: all together {middle:.3f} ({low:.3f} to {high:.3f}),"
                f" band {noise_low:.3f} to {noise_high:.3f}, {row['verdict']};"
                f" band of all together {float(band['smallest']):.3f} to"
                f" {float(band['largest']):.3f}"
            )
    say("  Gain of each change together (time without it over time with all, range, verdict):")
    gains = {}
    for name in dict.fromkeys(n for p in PRECISIONS for n in combination[p]["changes"]):
        gains[name] = gains_together(verdicts, combination, name)
        for (case, precision), (gain, low, high, verdict) in gains[name].items():
            counts_here = "counts" if verdict == "hurt" else "does not count"
            say(
                f"    {name} {case} {precision}: {gain:.3f} ({low:.3f} to {high:.3f}), {verdict},"
                f" {counts_here}"
            )

    say("")
    say("What stays (D-036, D-047: a counted gain of at least what it needs, no loss of 3 %)")
    kept = {}
    for name in NAMES:
        if name not in choices:
            say(f"  {name}: MISSING from choice.csv")
            kept[name] = False
            continue
        choice = choices[name]
        needed = LONG_GAIN if LINES[name] > LONG else GAIN
        precisions = [p for p in PRECISIONS if name in combination[p]["changes"]]
        kept[name] = stays(name, gains.get(name, {}), needed, precisions)
        line = f"  {name}: {LINES[name]} lines, needs {needed:.2f}"
        agrees = (choice["kept"] == "yes") == kept[name]
        agrees &= (int(choice["lines"]), float(choice["gain_needed"])) == (LINES[name], needed)
        agrees &= choice["combined_in"].split() == precisions
        if values := [gain for gain, _, _, _ in gains.get(name, {}).values()]:
            line += f", together {min(values):.3f} to {max(values):.3f}"
            agrees &= abs(min(values) - float(choice["smallest_gain"])) < 1e-12
            agrees &= abs(max(values) - float(choice["largest_gain"])) < 1e-12
        say(f"{line}; stays: {'yes' if kept[name] else 'no'}")
        say(f"    choice.csv: {choice['kept']}, {choice['reason']}; agrees: {agrees}")
    for precision in PRECISIONS:
        names = [name for name in combination[precision]["changes"] if kept[name]]
        say(f"  kept in {precision}: {', '.join(names)}")

    say("")
    say(f"Bytes of one step on {PROFILED}, by ncu with the caches emptied before each kernel")
    say("  (per point: measured, against the reference; counted, and the bound plain / counted)")
    measured, counted = {}, {}
    variants = sorted({row["variant"] for row in profile}, key=profile_order)
    for precision in PRECISIONS:
        plain_counted = counted_bytes(memory, PROFILED, precision, "plain")
        for variant in variants:
            here, kernels = measured_bytes(profile, PROFILED, precision, variant)
            if not kernels:
                continue
            reference = "block_z=32 block_y=8" if "shared_memory=True" in variant else "plain"
            base, _ = measured_bytes(profile, PROFILED, precision, reference)
            measured[precision, variant] = here / base
            counted[precision, variant] = counted_bytes(memory, PROFILED, precision, variant)
            say(
                f"  {precision} {variant}: {here:.1f} B, {here / base - 1:+.1%}"
                f" against {reference};"
                f" counted {counted[precision, variant]:.1f} B,"
                f" bound {plain_counted / counted[precision, variant]:.3f};"
                f" measured over counted {here / counted[precision, variant]:.2f}"
            )
            say(f"    kernels: {', '.join(kernels)}")

    say("")
    say(f"Time against bytes on {PROFILED}: the ratio of times, and the ratio of times divided by")
    say("  the ratio of measured bytes (1 if the time followed the bytes that ncu measured)")
    for precision in PRECISIONS:
        for variant in variants:
            if (precision, variant) not in measured or variant == "plain":
                continue
            reference = "block_z=32 block_y=8" if "shared_memory=True" in variant else "plain"
            row = verdict_of(verdicts, "changes", PROFILED, precision, variant, reference)
            row = row or verdict_of(verdicts, "combination", PROFILED, precision, variant, "plain")
            if row is None:  # the plain solver on blocks of 32 x 8, only a reference
                continue
            time = float(row["median"])
            say(
                f"  {precision} {variant}: time {time:.3f},"
                f" bytes {1 / measured[precision, variant]:.3f},"
                f" time over bytes {time * measured[precision, variant]:.3f}"
            )

    say("")
    say("Predictions (D-036, plan 4.5 to 4.8, D-042 to D-046)")
    via20 = {p: float(alone(verdicts, "material_table")[PROFILED, p]["median"]) for p in PRECISIONS}
    falls = {p: 1 - measured[p, "material_table=True"] for p in PRECISIONS}
    say(
        f"  4.5 table: via20 gains {via20[SINGLE]:.3f} and {via20[DOUBLE]:.3f}, at least"
        f" {TABLE_GAIN:.2f} in one: {holds(table_gains(via20))}; bytes fall"
        f" {falls[SINGLE]:.1%} and {falls[DOUBLE]:.1%}, at least {TABLE_BYTES_FALL:.0%}:"
        f" {holds(table_saves_bytes(falls))}"
    )
    for precision in PRECISIONS:
        fields_and_coefficients = {
            variant: sum(
                int(memory_row(memory, PROFILED, precision, variant)[name])
                for name in ("fields", "coefficients")
            )
            for variant in ("plain", "material_table=True")
        }
        saved = (
            1 - fields_and_coefficients["material_table=True"] / fields_and_coefficients["plain"]
        )
        say(f"    memory of fields and coefficients on via20, {precision}: {saved:.1%} less")
    helped = [
        w for w, row in alone(verdicts, "shared_memory").items() if row["verdict"] == "helped"
    ]
    say(
        f"  4.6 shared memory: helped on {len(helped)} of 6; no gain: {holds(not helped)}; bytes"
        f" {measured[SINGLE, ALONE['shared_memory'][0]] - 1:+.1%} (single),"
        f" {measured[DOUBLE, ALONE['shared_memory'][0]] - 1:+.1%} (double) against the same blocks"
    )
    mixed_via20 = float(mixed[PROFILED, DOUBLE]["median"])
    say(
        f"  4.7 mixed precision: via20 {mixed_via20:.3f} against the table {via20[DOUBLE]:.3f};"
        f" does not beat the table: {holds(mixed_via20 <= via20[DOUBLE])}; bytes"
        f" {measured[DOUBLE, 'mixed_precision=True'] - 1:+.1%},"
        f" bound {counted[DOUBLE, 'plain'] / counted[DOUBLE, 'mixed_precision=True']:.3f}"
    )
    one = alone(verdicts, "one_kernel")
    for precision in PRECISIONS:
        values = ", ".join(f"{float(one[c, precision]['median']):.3f}" for c in RULE_CASES)
        say(
            f"  4.8 one kernel, {precision}: {values} on {', '.join(RULE_CASES)}; bytes on via20"
            f" {measured[precision, 'one_kernel=True'] - 1:+.1%} where"
            f" {counted[precision, 'one_kernel=True'] / counted[precision, 'plain'] - 1:+.1%}"
            " were counted"
        )
    words = {p: [one[c, p]["verdict"] for c in RULE_CASES] for p in PRECISIONS}
    say(
        f"    in single it may gain (D-046): helped on"
        f" {words[SINGLE].count('helped')} of 3: {holds(helped_somewhere(words[SINGLE]))}"
    )
    say(
        f"    in double a loss is expected (D-046): hurt on"
        f" {words[DOUBLE].count('hurt')} of 3: {holds(hurt_everywhere(words[DOUBLE]))}"
    )
    fewer = fewer_bytes_in(measured, "one_kernel=True")
    say(
        "    the count assumes the plane before is still in the L2 cache (D-046), so it is a bound;"
        f" fewer bytes than plain on {PROFILED} in: {', '.join(fewer) or 'neither precision'}"
    )
    rows = alone(verdicts, "pad_rows") | {
        (case, SINGLE): verdict_of(verdicts, "changes", case, SINGLE, "pad_rows=True", "plain")
        for case in ("rows-255", "rows-257")
    }
    say(
        "  padded rows: "
        + ", ".join(f"{c} {p} {float(r['median']):.3f}" for (c, p), r in rows.items())
        + f"; bytes on via20 {measured[SINGLE, 'pad_rows=True'] - 1:+.1%} (single),"
        f" {measured[DOUBLE, 'pad_rows=True'] - 1:+.1%} (double)"
    )
    no_more = no_more_bytes(measured, "pad_rows=True")
    say(f"    no more bytes from memory than plain (D-045): {holds(no_more)}")
    for precision in PRECISIONS:
        extra = int(memory_row(memory, PROFILED, precision, "pad_rows=True")["counted"]) / int(
            memory_row(memory, PROFILED, precision, "plain")["counted"]
        )
        say(f"    device memory of the solver on via20, {precision}: {extra - 1:+.1%} (counted)")

    say("")
    say("One kernel on box-cpml-256 in double, the largest loss")
    row = one["box-cpml-256", DOUBLE]
    middle, low, high, noise_low, noise_high = ratios_of(row)
    say(f"  {middle:.3f} ({low:.3f} to {high:.3f}), band {noise_low:.3f} to {noise_high:.3f}")
    t33 = [
        float(r["value"])
        for r in correctness
        if (r["test"], r["variant"]) == ("T33", "one_kernel=True")
    ]
    say(f"  T33 of one kernel against plain, all cases: largest {max(t33):.3g}")
    say(f"  On {PROFILED}, bytes read and written per point (measured by ncu; counted):")
    for precision in PRECISIONS:
        for variant in ("plain", "one_kernel=True"):
            here = read_and_written(profile, PROFILED, precision, variant)
            there = counted_read_and_written(memory, PROFILED, precision, variant)
            launches = update_launches(directory, PROFILED, precision, variant)
            say(
                f"    {precision} {variant}: read {here[0]:.1f} B, counted {there[0]:.1f};"
                f" written {here[1]:.1f} B, counted {there[1]:.1f};"
                f" launches (grid, block) {launches}"
            )
    metrics = sorted({row["metric"] for row in profile})
    say(f"  profiled only on {PROFILED}; ncu collected only {', '.join(metrics)}")
    return lines


def main(arguments):
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=SESSION)
    options = parser.parse_args(arguments)
    lines = findings(options.directory)
    print("\n".join(lines))
    (options.directory / "findings.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {options.directory / 'findings.txt'}")


if __name__ == "__main__":
    main(None)
