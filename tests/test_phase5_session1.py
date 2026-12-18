"""Tests of analysis/phase5_session1.py (V-015) on the files of the first Colab session."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SESSION = ROOT / "results" / "phase5" / "colab_s1"


@pytest.fixture(scope="module")
def session1():
    spec = importlib.util.spec_from_file_location(
        "phase5_session1", ROOT / "analysis" / "phase5_session1.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_published_findings_come_from_the_script(session1):
    lines = session1.findings(SESSION)
    assert (SESSION / "findings.txt").read_text() == "\n".join(lines) + "\n"


def test_the_decisions_of_v015(session1):
    text = "\n".join(session1.findings(SESSION))
    assert "Stages: 27 of 27 passed" in text
    assert "rows padded to a multiple of 32: written" in text
    assert "10% asked: written" in text  # one kernel for h and E
    assert "beyond them 1.020: not written" in text  # a kernel for the interior
    assert "prediction (loses less than 3 % everywhere): REFUTED" in text


def row(attempt, seconds, threads="1"):
    return {
        "stage": "curves",
        "device": "cpu",
        "case": "box",
        "precision": "float32",
        "threads": threads,
        "attempt": attempt,
        "points": "1000000",
        "steps": "10",
        "seconds": str(seconds),
    }


def test_the_repeated_first_case_is_left_out_of_the_medians(session1):
    rows = [row("1", 1.0), row("1", 2.0), row("1", 4.0), row("1 again", 0.1), row("1 again", 0.1)]
    assert session1.median_speeds(rows) == {("curves", "cpu", "box", "float32", "1"): 5.0}


def test_counted_bytes_are_96_per_point_in_single_without_psi(session1):
    memory = [
        {
            "case": "box",
            "precision": "float32",
            "points": "10",
            "fields": "240",
            "coefficients": "240",
            "psi": "0",
        }
    ]
    assert session1.counted_bytes(memory, "box", "float32") == 96
