"""Tests of analysis/phase6_crosstalk_vs_spacing.py.

The first test solves the pairs again at the three gaps of Phase 4. It compares them with Phase 4's
published values and with the curves the script wrote to results/phase6. The tests of those curves
read only the saved file.
"""

import csv
import importlib
from pathlib import Path

import numpy as np
import pytest

from pcbfield import stackup

ROOT = Path(__file__).resolve().parent.parent
GAPS = (1, 2, 3)  # the gaps of Phase 4, in widths of the trace
# The largest difference between the static and the published FEXT(t) of the microstrip, at any time
# and any of the three gaps, is 0.0152 % of the step at 10 mm and 0.190 % at 100 mm (V-011). Two
# peaks cannot differ by more than the curves do. Rounded up, and used for NEXT too.
MICROSTRIP_LIMIT = {10: 0.016, 100: 0.2}  # % of the step
# The published modes of the stripline are the static ones, written with 9 digits (D-031).
STRIPLINE_LIMIT = 1e-5  # % of the step


@pytest.fixture
def phase6(monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "analysis")  # the script imports its neighbors
    return importlib.import_module("phase6_crosstalk_vs_spacing")


def table(name):
    with (ROOT / "results" / "phase6" / name).open() as stream:
        return list(csv.DictReader(stream))


def curve(pair, length_mm, gap="gap_over_width"):
    """The gap (or "gap_mm"), NEXT and FEXT of one pair and length, from the script's CSV."""
    rows = [r for r in table("crosstalk_vs_spacing.csv") if r["pair"] == pair]
    names = (gap, "next_percent", "fext_percent")
    return np.array(
        [[float(r[n]) for n in names] for r in rows if int(r["length_mm"]) == length_mm]
    ).T


def test_static_crosstalk_agrees_with_phase_4_and_with_the_saved_curves(phase6):
    published = phase6.published_peaks()
    modes = phase6.phase1_modes(GAPS)
    for line, gap, length in published:
        static = phase6.static_peaks(modes[line, gap], length)
        limit = MICROSTRIP_LIMIT[length] if line == "l1" else STRIPLINE_LIMIT
        assert static == pytest.approx(published[line, gap, length], rel=0, abs=limit)

        gaps, next_, fext = curve(line.upper(), length)
        saved = next_[gaps == gap][0], fext[gaps == gap][0]
        assert saved == pytest.approx(static, rel=1e-5, abs=1e-8)  # written with 6 digits


@pytest.mark.parametrize("length", (10, 100))
def test_crosstalk_falls_with_the_gap(phase6, length):
    for pair in ("L1", "L3"):
        gaps, next_, fext = curve(pair, length)
        drawn = phase6.is_resolved(next_, fext) | (pair == "L1")  # on L1 all of it is drawn
        assert gaps[drawn].max() == (6 if pair == "L1" else 2.25)  # as the README says
        assert np.all(next_ > 0)
        assert np.all(np.diff(next_) < 0)
        assert np.all(np.diff(abs(fext[drawn])) < 0)
        assert np.all(fext[drawn] < 0 if pair == "L1" else fext[drawn] > 0)


def test_next_of_the_stripline_falls_as_the_field_between_two_planes():
    """Far from a trace between two planes b apart, the field falls as exp(-pi x / b)."""
    board = stackup.load_stackup(ROOT / "examples" / "stackups" / "six_layer.yaml")
    box = stackup.line_section(board, "diff100_L3").box  # any line on L3: only its planes count
    gaps, next_, _ = curve("L3", 100, gap="gap_mm")
    far = gaps >= 0.9  # about 3 w
    slope = np.polyfit(gaps[far] * 1e-3, np.log(next_[far]), 1)[0]
    assert slope == pytest.approx(-np.pi / (box.y1 - box.y0), rel=2e-3)


def test_fext_within_ten_times_the_solvers_error_is_not_drawn(phase6):
    # Z0 wrong by 0.0028 % moves the FEXT of a NEXT of 1 % by 0.000028 %.
    assert phase6.fext_resolution(1.0) == pytest.approx(2.8e-5)
    assert phase6.is_resolved(1.0, 2.9e-4)
    assert phase6.is_resolved(1.0, -2.9e-4)
    assert not phase6.is_resolved(1.0, 2.7e-4)


def test_the_stripline_has_less_next_from_a_gap_of_0_9_mm():
    """The table of equal gaps in mm. Where the curves have the same gap, it has the same values."""
    found = {
        pair: {
            float(r["gap_mm"]): r for r in table("crosstalk_equal_gaps.csv") if r["pair"] == pair
        }
        for pair in ("L1", "L3")
    }
    less = {
        gap: float(found["L3"][gap]["next_percent"]) < float(row["next_percent"])
        for gap, row in found["L1"].items()
    }
    assert {gap for gap, is_less in less.items() if is_less} == {0.9, 1.0, 1.8}
    assert {gap for gap, is_less in less.items() if not is_less} == {0.302, 0.6, 0.864, 0.88}
    for pair, gap in (("L1", 0.864), ("L3", 0.302)):  # 6 w and 1 w
        gaps, next_, fext = curve(pair, 100, "gap_mm")
        n = int(np.argmin(abs(gaps - gap)))
        row = found[pair][gap]
        saved = float(row["next_percent"]), float(row["fext_percent"])
        assert saved == pytest.approx((next_[n], fext[n]), rel=1e-5)


def test_finer_grids_change_little(phase6):
    """Z0 moves by less than the error of the solver that the figure allows for."""
    rows = table("crosstalk_finer_grid.csv")
    assert len(rows) == 2 * len(phase6.FINER_GAPS)
    for row in rows:
        changes = [abs(float(row[f"z_{mode}_change_percent"])) for mode in ("even", "odd")]
        assert max(changes) < 100 * phase6.SOLVER_ERROR
        assert abs(float(row["next_change_percent_of_step"])) < 1e-4
        assert abs(float(row["fext_change_percent_of_step"])) < 1e-3
