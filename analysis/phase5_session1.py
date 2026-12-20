"""V-015: what the first session on Colab says about the predictions of D-036. findings.txt

Usage: phase5_session1.py [SESSION_DIRECTORY], by default results/phase5/colab_s1.

The script reads the files that scripts/phase5_session.sh wrote in the session and runs nothing.
It prints the speeds, ratios, bytes, profiles and verdicts of V-015, and writes the same lines to
findings.txt in the session directory. Of the checks in correctness.csv it prints only how many
had each result. V-015 takes the values of the checks, the tests in the logs, the machine and the
time of each stage from the session's other files and names them.

Bytes per point are counted as in D-036. The plain kernel for h reads h and E and writes h, with one
coefficient for all points. The kernel for E reads E, h, ca and cb and writes E. A psi value is read
and written where there is one. With the columns of memory.csv, the bytes of one step are

    3 x fields + coefficients + 2 x psi

which is 96 B per point in single and 192 in double without psi.
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent
SESSION = ROOT / "results" / "phase5" / "colab_s1"

TRIAD_BYTES = 12  # a[i] = b[i] + s c[i] in single: two values read, one written
# How busy the 64-bit units are: DOUBLE_UNITS of scripts/profile_fdtd.py, the measure of D-036.
DOUBLE_UNITS = "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active"

# The rules of D-036, fixed before the session.
SHARE_OF_BANDWIDTH = 0.5  # the plain kernels in single reach at least this much of triad / bytes
PROBES_GAIN = 1.10  # one launch for all probes, via80 in single
WRONG_BLOCK_SLOWER = 1.5  # the block of 1 x 128 takes at least this many times as long
OTHER_BLOCKS = 0.05  # other blocks along z change the speed by less than this
ROWS_FASTER = 1.05  # rows of 256 faster per point than both 255 and 257: then padding is written
SLAB_BYTES_FALL = 0.10  # the single kernel for h and E needs slabs that save this much
INTERIOR_SLOWER = 1.15  # box-cpml 128 against box-pec 128, beyond the extra bytes
NORMAL_RUNS_AGREE = 0.03  # the two normal builds of the fmad runs


def read_rows(directory, name):
    with (directory / name).open() as stream:
        return list(csv.DictReader(stream))


def speed(row):
    """Million points updated per second in one timed run."""
    return int(row["points"]) * int(row["steps"]) / float(row["seconds"]) / 1e6


def median_speeds(rows):
    """Median speed of the five runs, per stage, device, case, precision and thread count.

    On a CPU the first case runs again at the end, to check that the machine was steady. Those
    runs are marked "again" and left out here.
    """
    runs = {}
    for row in rows:
        if row["attempt"].endswith("again"):
            continue
        key = (row["stage"], row["device"], row["case"], row["precision"], row["threads"])
        runs.setdefault(key, []).append(speed(row))
    return {key: median(values) for key, values in runs.items()}


def curve(speeds, case, precision):
    return speeds[("curves", "cuda", case, precision, "")]


def counted_bytes(memory, case, precision):
    """Bytes of one step of the plain kernels per point, counted as in the docstring above."""
    for row in memory:
        if row["case"] == case and row["precision"] == precision and row["fields"]:
            per_step = 3 * int(row["fields"]) + int(row["coefficients"]) + 2 * int(row["psi"])
            return per_step / int(row["points"])
    raise KeyError((case, precision))


def profiled(profile, stage, case, precision, variant, metric):
    """The value of a metric per kernel, from profile.csv."""
    return {
        row["kernel"]: float(row["value"])
        for row in profile
        if (row["stage"], row["case"], row["precision"], row["variant"], row["metric"])
        == (stage, case, precision, variant, metric)
    }


def bytes_from_memory(profile, stage, case, precision, variant):
    """Bytes read and written by the two update kernels of one step, summed over their launches."""
    total = 0.0
    for metric in ("dram__bytes_read.sum", "dram__bytes_write.sum"):
        values = profiled(profile, stage, case, precision, variant, metric)
        total += values["update_h_kernel"] + values["update_e_kernel"]
    return total


def verdict_of(verdicts, case, precision, change):
    for row in verdicts:
        if (row["case"], row["precision"], row["change"]) == (case, precision, change):
            return float(row["median"]), row["verdict"]
    raise KeyError((case, precision, change))


def holds(passed):
    return "holds" if passed else "REFUTED"


def findings(directory):
    """The lines of findings.txt."""
    status = json.loads((directory / "status.json").read_text())
    machine = json.loads((directory / "machine.json").read_text())
    throughput = read_rows(directory, "throughput.csv")
    memory = read_rows(directory, "memory.csv")
    profile = read_rows(directory, "profile.csv")
    verdicts = read_rows(directory, "verdicts.csv")
    correctness = read_rows(directory, "correctness.csv")
    speeds = median_speeds(throughput)
    lines = []
    say = lines.append

    say(f"Session {status['session']}, commit {status['commit'][:7]}, {machine['gpu']['name']}")
    states = [stage["state"] for stage in status["stages"].values()]
    say(f"Stages: {states.count('passed')} of {len(states)} passed")
    results = {}
    for row in correctness:
        results.setdefault((row["test"], row["result"]), 0)
        results[(row["test"], row["result"])] += 1
    for (test, result), count in sorted(results.items()):
        say(f"  {test}: {count} x {result}")

    say("")
    say("Bandwidth and what limits the plain kernels (D-036)")
    triad_rows = [row for row in throughput if row["stage"] == "triad"]
    bandwidth = median(speed(row) * 1e6 * TRIAD_BYTES for row in triad_rows)
    say(f"  triad: {bandwidth / 1e9:.1f} GB/s")
    for case in ("box-cpml-256", "via20"):
        counted = counted_bytes(memory, case, "float32")
        reached = curve(speeds, case, "float32") * 1e6 * counted / bandwidth
        say(
            f"  {case} single: {curve(speeds, case, 'float32'):.0f} Mpt/s x {counted:.1f} B counted"
            f" = {reached:.2f} of the triad; at least {SHARE_OF_BANDWIDTH}: "
            f"{holds(reached >= SHARE_OF_BANDWIDTH)}"
        )
    points = 256**3
    measured = bytes_from_memory(profile, "bytes", "box-cpml-256", "float32", "plain") / points
    reached = curve(speeds, "box-cpml-256", "float32") * 1e6 * measured / bandwidth
    say(
        f"  box-cpml-256 single, bytes measured by ncu with the caches emptied: {measured:.1f} B,"
        f" {reached:.2f} of the triad"
    )
    for case in ("box-cpml-256", "via20"):
        for precision in ("float32", "float64"):
            dram = profiled(
                profile,
                "limits",
                case,
                precision,
                "plain",
                "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
            )
            fp64 = profiled(profile, "limits", case, precision, "plain", DOUBLE_UNITS)
            say(
                f"  {case} {precision}: memory busy {dram['update_h_kernel']:.0f} % (h),"
                f" {dram['update_e_kernel']:.0f} % (E);"
                f" 64-bit units {fp64['update_h_kernel']:.0f} % (h),"
                f" {fp64['update_e_kernel']:.0f} % (E)"
            )

    say("")
    say("Single against double, plain kernels")
    for size in (64, 128, 192, 256, 320):
        case = f"box-cpml-{size}"
        ratio = curve(speeds, case, "float32") / curve(speeds, case, "float64")
        bytes_ratio = counted_bytes(memory, case, "float64") / counted_bytes(
            memory, case, "float32"
        )
        say(f"  {case}: speed {ratio:.2f}, counted bytes {bytes_ratio:.2f}")
    say("  Bytes per point measured by ncu, caches emptied (the neighbors along x):")
    for precision in ("float32", "float64"):
        values = [
            bytes_from_memory(profile, "bytes", f"box-cpml-{size}", precision, "plain") / size**3
            for size in (192, 256, 320)
        ]
        say(f"    {precision}: 192 {values[0]:.1f} B, 256 {values[1]:.1f} B, 320 {values[2]:.1f} B")

    say("")
    say("4.1 One launch for all probes")
    for case in ("via80", "via20", "box-cpml-256"):
        for precision in ("float32", "float64"):
            gain, verdict = verdict_of(verdicts, case, precision, "join_probes=True")
            say(f"  {case} {precision}: {gain:.3f}, {verdict}")
    gain, _ = verdict_of(verdicts, "via80", "float32", "join_probes=True")
    say(f"  prediction (via80 single gains at least 10 %): {holds(gain >= PROBES_GAIN)}")

    say("")
    say("4.2 Memory coalescing, single")
    for case in ("via20", "box-cpml-256"):
        for change in ("block_z=64 block_y=4", "block_z=128 block_y=1", "block_z=1 block_y=128"):
            gain, verdict = verdict_of(verdicts, case, "float32", change)
            say(f"  {case} {change}: {gain:.3f}, {verdict}, time x {1 / gain:.2f}")
    wrong = min(
        1 / verdict_of(verdicts, case, "float32", "block_z=1 block_y=128")[0]
        for case in ("via20", "box-cpml-256")
    )
    others = max(
        abs(verdict_of(verdicts, case, "float32", change)[0] - 1)
        for case in ("via20", "box-cpml-256")
        for change in ("block_z=64 block_y=4", "block_z=128 block_y=1")
    )
    rows = {n: speeds[("curves", "cuda", f"rows-{n}", "float32", "")] for n in (255, 256, 257)}
    say(f"  rows of 255, 256, 257 points: {rows[255]:.0f}, {rows[256]:.0f}, {rows[257]:.0f} Mpt/s")
    over_255, over_257 = rows[256] / rows[255], rows[256] / rows[257]
    say(f"  256 per point over 255: {over_255:.3f}, over 257: {over_257:.3f}")
    rows_faster = over_255 > ROWS_FASTER and over_257 > ROWS_FASTER
    say(
        f"  prediction, 1 x 128 at least {WRONG_BLOCK_SLOWER} times as long:"
        f" {holds(wrong >= WRONG_BLOCK_SLOWER)}"
    )
    say(f"  prediction, other blocks within 5 %: {holds(others < OTHER_BLOCKS)}")
    say(
        f"  prediction, rows of 256 not more than 5 % faster than both others:"
        f" {holds(not rows_faster)}"
    )

    say("")
    say("4.3 Slabs")
    for case in ("box-cpml-192", "via20", "box-cpml-256"):
        for precision in ("float32", "float64"):
            for slab in (1, 2, 4, 16):
                try:
                    gain, verdict = verdict_of(verdicts, case, precision, f"slab={slab}")
                except KeyError:
                    continue
                say(f"  {case} {precision} slab={slab}: {gain:.3f}, {verdict}")
    largest_fall = 0.0
    say("  Bytes of one step from memory, caches kept between launches, box-cpml-192:")
    for precision in ("float32", "float64"):
        plain = bytes_from_memory(profile, "reuse", "box-cpml-192", precision, "plain")
        parts = [f"plain {plain / 192**3:.1f} B"]
        for slab in (1, 2, 4, 16):
            slabs = bytes_from_memory(profile, "reuse", "box-cpml-192", precision, f"slab={slab}")
            fall = 1 - slabs / plain
            largest_fall = max(largest_fall, fall) if precision == "float32" else largest_fall
            parts.append(f"slab={slab} {slabs / 192**3:.1f} B ({-fall:+.0%})")
        say(f"    {precision}: " + ", ".join(parts))
    say(f"  prediction (the bytes fall for some slab): {holds(largest_fall > 0)}")

    say("")
    say("4.4 Without fused multiply-adds")
    fmad = {}
    for row in throughput:
        if row["stage"] == "fmad":
            key = (row["case"], row["precision"])
            fmad.setdefault(key, {}).setdefault(row["started"], []).append(speed(row))
    any_loss = False
    for (case, precision), runs in sorted(fmad.items()):
        first, second, third, fourth = (median(runs[started]) for started in sorted(runs))
        normal_agree = abs(fourth / first - 1) <= NORMAL_RUNS_AGREE
        gain, verdict = verdict_of(verdicts, case, precision, "PCBFIELD_FMAD=OFF")
        any_loss = any_loss or verdict == "loses 3 % or more"
        say(
            f"  {case} {precision}: on {first:.0f}, off {second:.0f}, off {third:.0f},"
            f" on {fourth:.0f} Mpt/s; normal runs agree: {normal_agree};"
            f" without {gain:.3f}, {verdict}"
        )
    say(f"  prediction (loses less than 3 % everywhere): {holds(not any_loss)}")

    say("")
    say("Rows of 4.8: which are written")
    say(f"  rows padded to a multiple of 32: {'written' if rows_faster else 'not written'}")
    gate = (
        curve(speeds, "box-cpml-256", "float32")
        * 1e6
        * counted_bytes(memory, "box-cpml-256", "float32")
        / bandwidth
        >= SHARE_OF_BANDWIDTH
    )
    fused = gate and largest_fall >= SLAB_BYTES_FALL
    say(
        f"  h and E in one kernel: plain reaches half the bandwidth: {gate}; slabs save"
        f" {largest_fall:.0%} of the bytes in single, {SLAB_BYTES_FALL:.0%} asked:"
        f" {'written' if fused else 'not written'}"
    )
    time_ratio = speeds[("curves", "cuda", "box-pec-128", "float32", "")] / curve(
        speeds, "box-cpml-128", "float32"
    )
    bytes_ratio = counted_bytes(memory, "box-cpml-128", "float32") / counted_bytes(
        memory, "box-pec-128", "float32"
    )
    beyond = time_ratio / bytes_ratio
    say(
        f"  a kernel for the interior: box-cpml-128 takes {time_ratio:.3f} times as long"
        f" as box-pec-128,"
        f" its bytes {bytes_ratio:.3f}, beyond them {beyond:.3f}:"
        f" {'written' if beyond > INTERIOR_SLOWER else 'not written'}"
    )

    say("")
    say("The CPU of the same Colab machine (same session)")
    say(f"  {machine['cpu']}, {machine['processors']} processors")
    for case in ("box-cpml-64", "box-cpml-128", "via80"):
        for precision in ("float32", "float64"):
            gpu = curve(speeds, case, precision)
            cpp = max(
                value
                for (stage, device, name, kind, _), value in speeds.items()
                if (stage, device, name, kind) == ("curves", "cpu", case, precision)
            )
            line = (
                f"  {case} {precision}: T4 {gpu:.0f}, C++ {cpp:.1f} (best thread count) Mpt/s,"
                f" T4 x {gpu / cpp:.0f}"
            )
            numpy = speeds.get(("curves", "numpy", case, precision, "1"))
            if numpy:
                line += f"; NumPy {numpy:.1f} Mpt/s, T4 x {gpu / numpy:.0f}"
            say(line)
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
