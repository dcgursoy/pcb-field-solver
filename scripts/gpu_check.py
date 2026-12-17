"""Run the tests and a profiler probe on a GPU machine and record what happened.

Run it through scripts/gpu_check.sh. It writes to gpu_check_output/:

pytest.txt, pytest.xml   the test run
cuda_vs_numpy.txt, .csv  how far the CUDA solver is from the NumPy reference
sanitizer.txt            the GPU tests again, under NVIDIA's memory checker
profiler.txt             the raw output of Nsight Compute
summary.json             commit, hardware, versions, and the verdicts

Exit status 0 means that the tests, the comparison and the memory check passed. A profiler that
cannot read the counters does not change the exit status: it decides where Phase 5 is done, not
whether the code is correct.
"""

import csv
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "gpu_check_output"

# All three metrics exist on the T4 (`ncu --query-metrics --chips tu104`). The verdict uses the two
# hardware counters; the time is only recorded.
TIME_METRIC = "gpu__time_duration.sum"
COUNTER_METRICS = ["smsp__inst_executed.sum", "dram__bytes_write.sum"]

DELIBERATE_MISTAKE = """
from pcbfield import _cuda
try:
    _cuda.write_past_the_end()
except RuntimeError as error:
    print(error)
"""


def run(command, log=None):
    """Run a command in the repository; return (exit status, stdout and stderr together)."""
    if shutil.which(command[0]) is None:
        result = 127, f"{command[0]}: not found\n"
    else:
        done = subprocess.run(
            command, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        result = done.returncode, done.stdout
    if log is not None:
        (OUTPUT / log).write_text(result[1])
    return result


def first_line_with(text, word):
    return next((line.strip() for line in text.splitlines() if word in line), None)


def describe_machine():
    from pcbfield import _cuda

    count, message = _cuda.device_status()
    return {
        "commit": run(["git", "rev-parse", "HEAD"])[1].strip(),
        "uncommitted_changes": run(["git", "status", "--porcelain"])[1].splitlines(),
        "utc_time": datetime.now(UTC).isoformat(timespec="seconds"),
        "gpu": _cuda.device_info() if count > 0 else None,
        "cuda_runtime_message": message,
        "nvidia_driver": run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])[
            1
        ].strip(),
        "nvcc": first_line_with(run(["nvcc", "--version"])[1], "release"),
        "ncu": first_line_with(run(["ncu", "--version"])[1], "Version"),
        "python": platform.python_version(),
        "os": platform.platform(),
    }


def run_tests():
    xml = OUTPUT / "pytest.xml"
    status, text = run(
        [sys.executable, "-m", "pytest", "-v", f"--junitxml={xml}"], log="pytest.txt"
    )
    print(text)
    result = {"passed": status == 0, "exit_status": status}
    if xml.exists():
        suite = ElementTree.parse(xml).getroot().find("testsuite")
        for key in ("tests", "failures", "errors", "skipped"):
            result[key] = int(suite.get(key))
    return result


def compare_with_numpy():
    command = [sys.executable, "analysis/phase2_cuda_vs_numpy.py", "cuda", str(OUTPUT)]
    status, text = run(command, log="cuda_vs_numpy.txt")
    print(text)
    return {"passed": status == 0, "exit_status": status}


def check_memory():
    """Run the GPU tests under compute-sanitizer, which reports accesses outside of allocations.

    First make sure that it finds a deliberate one. Otherwise its silence would mean nothing.
    The sanitizer slows every launch down, so the tests marked many_launches are left out. Each has
    a short version that launches the same kernels in the same way.
    """
    sanitizer = ["compute-sanitizer", "--error-exitcode", "86"]
    tests = [sys.executable, "-m", "pytest", "-q", "-m", "cuda and not many_launches"]
    # The sanitizer returns 86 only if the program itself succeeds. But by default it ends the CUDA
    # context after a mistake, and the next call fails. So end only the kernel, and catch errors.
    end_kernel_only = ["--destroy-on-device-error", "kernel"]
    mistake = [sys.executable, "-c", DELIBERATE_MISTAKE]
    mistake_status, mistake_text = run([*sanitizer, *end_kernel_only, *mistake])
    status, text = run([*sanitizer, *tests])
    separator = "\n==== deliberate mistake above, GPU tests below ====\n"
    (OUTPUT / "sanitizer.txt").write_text(mistake_text + separator + text)
    print(text)
    found = mistake_status == 86 and "Invalid __global__ write" in mistake_text
    return {
        "finds_deliberate_mistake": found,
        "deliberate_mistake_exit_status": mistake_status,
        "passed": found and status == 0,
        "exit_status": status,
    }


@dataclass
class ProfiledLaunch:
    """What ncu says about one kernel launch."""

    kernel: str  # without namespace, template arguments and parameters
    grid: tuple  # blocks along x, y and z of the threads
    block: tuple  # threads of a block along x, y and z
    metrics: dict  # name: (value, unit)


# The units without a prefix, as `ncu --query-metrics --chips tu104` names them. Rates are fractions
# of two. --print-units base has to be asked for. The help of ncu says that --csv implies it, but a
# saved report comes out in Ghz and us without it. A scaled unit would give a wrong number.
UNITS = {"", "%", "byte", "cycle", "ns", "s", "hz", "inst", "ops", "branches", "warp", "thread"}
UNITS |= {"sector", "tag", "request", "register", "block"}


def read_launches(text):
    """The profiled launches in the output of `ncu --csv`, in which every metric has a line.

    The table is mixed with messages of ncu and of the program. Its lines start with a quotation
    mark. Values that are not numbers (ncu writes "n/a" if it has none) are left out. Whatever else
    is not as expected is a ValueError, because a wrong number would look like a measurement.
    """
    rows = list(csv.reader(line for line in text.splitlines() if line.startswith('"')))
    if not rows:
        raise ValueError("ncu printed no table")
    needed = ["ID", "Kernel Name", "Block Size", "Grid Size"]
    needed += ["Metric Name", "Metric Unit", "Metric Value"]
    if missing := [column for column in needed if column not in rows[0]]:
        raise ValueError(f"the table of ncu has no column {', '.join(missing)}")
    launches = {}
    for row in rows[1:]:
        if len(row) != len(rows[0]):
            raise ValueError(f"{len(row)} columns in place of {len(rows[0])}: {row}")
        number, name, block, grid, metric, unit, value = (row[rows[0].index(c)] for c in needed)
        launch = (kernel_name(name), three_numbers(grid), three_numbers(block))
        metrics = launches.setdefault((number, launch), {})
        try:
            value = float(value.replace(",", ""))
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        if not UNITS.issuperset(unit.split("/")):
            raise ValueError(f"{metric} has the unknown unit {unit!r}")
        metrics[metric] = value, unit
    return [ProfiledLaunch(*launch, metrics) for (_, launch), metrics in launches.items()]


def kernel_name(signature):
    """update_h_kernel for "void update_h_kernel<float>(View<float>, int)"."""
    match = re.search(r"(\w+)(<.*>)?\(", signature + "(")
    if match is None:
        raise ValueError(f"no kernel name in {signature!r}")
    return match[1]


def three_numbers(text):
    """(256, 1, 1) for "(256, 1, 1)"."""
    numbers = tuple(int(number) for number in text.strip("()").split(","))
    if len(numbers) != 3:
        raise ValueError(f"not three numbers: {text!r}")
    return numbers


def read_metrics(text):
    """{metric: value} of the only launch in the output, or {} if there is nothing to read."""
    try:
        (launch,) = read_launches(text)
    except ValueError as error:
        print(f"No metrics: {error}")
        return {}
    return {name: value for name, (value, _) in launch.metrics.items()}


def probe_profiler():
    """Profile one kernel and see whether values of the hardware counters come back."""
    command = ["ncu", "--csv", "--print-units", "base"]
    command += ["--metrics", ",".join([TIME_METRIC, *COUNTER_METRICS])]
    command += [sys.executable, "scripts/profile_target.py", "fill_index"]
    status, text = run(command, log="profiler.txt")
    print(text)
    metrics = read_metrics(text)
    return {
        "counters_readable": all(metrics.get(name, 0) > 0 for name in COUNTER_METRICS),
        "exit_status": status,
        "metrics": metrics,
    }


def main():
    shutil.rmtree(OUTPUT, ignore_errors=True)
    OUTPUT.mkdir()
    summary = {
        "machine": describe_machine(),
        "tests": run_tests(),
        "cuda_vs_numpy": compare_with_numpy(),
        "memory_check": check_memory(),
        "profiler": probe_profiler(),
    }
    text = json.dumps(summary, indent=2)
    (OUTPUT / "summary.json").write_text(text + os.linesep)
    print(text)
    passed = {name: summary[name]["passed"] for name in ("tests", "cuda_vs_numpy", "memory_check")}
    for name, ok in passed.items():
        print(f"{name.upper() + ':':19}{'PASSED' if ok else 'FAILED'}")
    readable = summary["profiler"]["counters_readable"]
    print("PROFILER COUNTERS:", "READABLE" if readable else "NOT READABLE, see profiler.txt")
    return 0 if all(passed.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
