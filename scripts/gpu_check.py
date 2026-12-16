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
import os
import platform
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ElementTree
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


def read_metrics(text):
    """Pick {metric: value} out of `ncu --csv` output, which mixes messages with CSV lines.

    Values that are not numbers (ncu writes "n/a" or an error for those) are left out.
    """
    rows = [row for row in csv.reader(text.splitlines()) if len(row) > 1]
    header = next((row for row in rows if "Metric Name" in row and "Metric Value" in row), None)
    if header is None:
        return {}
    name, value = header.index("Metric Name"), header.index("Metric Value")
    metrics = {}
    for row in rows[rows.index(header) + 1 :]:
        if len(row) == len(header):
            try:
                metrics[row[name]] = float(row[value].replace(",", ""))
            except ValueError:
                pass
    return metrics


def probe_profiler():
    """Profile one kernel and see whether values of the hardware counters come back."""
    command = ["ncu", "--csv", "--metrics", ",".join([TIME_METRIC, *COUNTER_METRICS])]
    command += [sys.executable, "scripts/profile_target.py"]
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
