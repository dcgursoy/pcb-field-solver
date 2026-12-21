"""Tests of analysis/phase5_session2.py (V-016) on the files of the second Colab session."""

import importlib.util
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SESSION = ROOT / "results" / "phase5" / "colab_s2"


@pytest.fixture(scope="module")
def session2():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.syspath_prepend(ROOT / "analysis")  # the script imports phase5_session1
        spec = importlib.util.spec_from_file_location(
            "phase5_session2", ROOT / "analysis" / "phase5_session2.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def text(session2):
    return "\n".join(session2.findings(SESSION))


def test_the_published_findings_come_from_the_script(session2):
    lines = session2.findings(SESSION)
    assert (SESSION / "findings.txt").read_text() == "\n".join(lines) + "\n"


def test_the_published_files_have_no_reports_of_nsight_compute():
    assert not list(SESSION.glob("ncu/*.ncu-rep"))
    assert len(list(SESSION.glob("ncu/*.txt"))) == len(list(SESSION.glob("ncu/*.json"))) == 15


def test_the_checks_of_v016(text):
    assert "Stages: 15 of 15 passed" in text
    assert "all stages: 31.9 min, planned 33.2 min" in text  # 33.2 is the plan of D-047
    assert "combination: planned for at most 42 pairs; 36 ran" in text
    assert "the same as planned in D-047: True" in text
    assert "follow from them in 77 of 77 rows" in text and "DIFFERS" not in text
    assert (
        "compute-sanitizer: 107 passed, 0 errors; the planted write past the end: 1 error" in text
    )
    assert "T31: identical to NumPy in 200 of 200 cases" in text
    assert "correctness.csv: 110 of 110 rows pass" in text
    assert "T34 end over start: float32 1.029, float64 1.023" in text


def test_the_decisions_of_v016(text):
    assert (
        "float32: join_probes, material_table, pad_rows; the same in combination.json: True" in text
    )
    assert (
        "float64: join_probes, material_table, pad_rows; the same in combination.json: True" in text
    )
    assert text.count("agrees: True") == 6 and "agrees: False" not in text
    assert "kept in float32: join_probes, material_table" in text
    assert "kept in float64: join_probes, material_table" in text
    assert "pad_rows: 68 lines, needs 1.15, together 1.001 to 1.145; stays: no" in text
    assert "one_kernel: loses more than 3 % alone: 0.630 on box-cpml-256 float64" in text
    assert "shared_memory: did not help alone on any case of the rule" in text
    # D-047 asks all cases of the rule alone; bench_fdtd.py did not, and V-016 reports it.
    assert "pad_rows: enters; not measured alone on box-cpml-256 float32, box-cpml-256 float64" in (
        text
    )


def test_the_predictions_of_v016(text):
    assert "at least 1.10 in one: holds; bytes fall 20.7% and 23.3%, at least 15%: holds" in text
    assert "4.6 shared memory: helped on 0 of 6; no gain: holds" in text
    assert "does not beat the table: holds" in text
    assert "in single it may gain (D-046): helped on 0 of 3: REFUTED" in text
    assert "in double a loss is expected (D-046): hurt on 3 of 3: holds" in text
    # D-046 counted 22.8 % fewer bytes only with the plane before in the cache: not a prediction.
    assert "so it is a bound; fewer bytes than plain on via20 in: neither precision" in text
    assert "no more bytes from memory than plain (D-045): holds" in text


def test_one_kernel_reads_more_than_counted_with_the_launches_of_plain(text):
    assert (
        "float64 one_kernel=True: read 264.0 B, counted 105.3; written 70.3 B, counted 57.3;"
        " launches (grid, block) (14, 22, 82) x (32, 4, 1)" in text
    )
    assert "float64 plain: read 209.7 B, counted 153.3; written 66.2 B, counted 57.3" in text


# ---- the functions, on made-up rows ----------------------------------------------------------


def memory_row(variant, fields, coefficients, psi, points=10, case="box", precision="float32"):
    return {
        "case": case,
        "precision": precision,
        "variant": variant,
        "points": str(points),
        "fields": str(fields),
        "coefficients": str(coefficients),
        "psi": str(psi),
    }


MEMORY = [
    memory_row("plain", 240, 240, 0),
    memory_row("material_table=True", 240, 30, 0),
    memory_row("pad_rows=True", 256, 256, 0),  # padded: more memory, no more reads
]


@pytest.mark.parametrize(
    ("variant", "expected"),
    [
        ("plain", 96),  # 3 x 24 B of fields + 24 B of ca and cb
        ("material_table=True", 75),  # one byte per E component in place of ca and cb (D-036)
        ("one_kernel=True", 72),  # h and E are read once (D-046)
        ("pad_rows=True", 96),
        ("block_z=32 block_y=8 shared_memory=True", 96),
        ("join_probes=True material_table=True pad_rows=True", 75),
    ],
)
def test_counted_bytes_of_each_change(session2, variant, expected):
    assert session2.counted_bytes(MEMORY, "box", "float32", variant) == expected


def test_psi_is_read_and_written(session2):
    memory = [memory_row("plain", 240, 240, 20)]
    assert session2.counted_bytes(memory, "box", "float32", "plain") == 100


def test_the_bytes_of_the_kernels_that_record_are_left_out(session2):
    def row(kernel, metric, value):
        return {
            "case": "box",
            "precision": "float32",
            "variant": "plain",
            "points": "10",
            "kernel": kernel,
            "metric": metric,
            "value": str(value),
        }

    profile = [
        row("update_h_kernel", "dram__bytes_read.sum", 300),
        row("update_h_kernel", "dram__bytes_write.sum", 100),
        row("update_e_table_kernel", "dram__bytes_read.sum", 500),
        row("record_kernel", "dram__bytes_read.sum", 70),
    ]
    assert session2.measured_bytes(profile, "box", "float32", "plain") == (
        90,
        ["update_e_table_kernel", "update_h_kernel"],
    )


def verdict(stage, case, precision, change, against, middle, verdict, low=None, high=None):
    return {
        "stage": stage,
        "case": case,
        "precision": precision,
        "change": change,
        "against": against,
        "median": str(middle),
        "smallest": str(low or middle),
        "largest": str(high or middle),
        "noise_smallest": "0.99",
        "noise_largest": "1.01",
        "verdict": verdict,
    }


def alone(name, values, precisions=("float32", "float64")):
    """Rows of one change alone on the three cases of the rule: (median, verdict) per case."""
    change, against = {
        "material_table": ("material_table=True", "plain"),
        "mixed_precision": ("mixed_precision=True", "plain"),
        "shared_memory": ("block_z=32 block_y=8 shared_memory=True", "block_z=32 block_y=8"),
        "pad_rows": ("pad_rows=True", "plain"),
        "one_kernel": ("one_kernel=True", "plain"),
    }[name]
    return [
        verdict("changes", case, precision, change, against, middle, word)
        for precision in precisions
        for case, (middle, word) in zip(("via80", "via20", "box-cpml-256"), values, strict=True)
    ]


NONE = [(1.0, "no measurable effect")] * 3
HELPED = [(1.2, "helped"), (1.0, "no measurable effect"), (1.0, "no measurable effect")]


def test_what_may_enter(session2):
    rows = alone("material_table", NONE) + alone("shared_memory", NONE)
    rows += alone("pad_rows", HELPED) + alone("one_kernel", [*HELPED[:2], (0.969, "hurt")])
    rows += alone("mixed_precision", HELPED[:1] + [(0.970, "no measurable effect")] * 2)
    assert session2.why_not_entered(rows, "material_table") is None  # it may enter without a gain
    assert session2.why_not_entered(rows, "join_probes") is None  # from session 1
    assert session2.why_not_entered(rows, "shared_memory").startswith("did not help")
    assert session2.why_not_entered(rows, "pad_rows") is None
    assert session2.why_not_entered(rows, "mixed_precision") is None  # 0.970 is no loss of 3 %
    assert session2.why_not_entered(rows, "one_kernel").startswith("loses more than 3 %")


def test_the_better_change_alone_wins_a_clash_in_its_precision(session2):
    table = alone("material_table", [(1.1, "helped")] * 3)
    mixed = alone("mixed_precision", [(1.2, "helped")] * 3, ("float64",))
    rows = table + mixed + alone("pad_rows", [(1.05, "helped")] * 3)
    rows += alone("shared_memory", NONE) + alone("one_kernel", [(0.5, "hurt")] * 3)
    assert session2.entered(rows, "float32") == ["join_probes", "material_table", "pad_rows"]
    assert session2.entered(rows, "float64") == ["join_probes", "mixed_precision", "pad_rows"]


def test_a_gain_together_is_the_inverse_of_the_ratio(session2):
    combination = {
        "float32": {"changes": ["a", "b"], "options": {"a": True, "b": True}},
        "float64": {"changes": [], "options": {}},
    }
    rows = [
        verdict("combination", "via20", "float32", "b=True", "a=True b=True", 0.8, "hurt", 0.5, 1.0)
    ]
    gains = session2.gains_together(rows, combination, "a")
    assert gains == {("via20", "float32"): (1.25, 1.0, 2.0, "hurt")}
    assert session2.gains_together(rows, combination, "b") == {}  # its pair was not timed


@pytest.mark.parametrize(
    ("gains", "expected"),
    [
        ({"via80": (1.15, "hurt"), "via20": (1.0, "x"), "box-cpml-256": (0.97, "x")}, True),
        ({"via80": (1.149, "hurt"), "via20": (1.0, "x"), "box-cpml-256": (1.0, "x")}, False),
        (
            {"via80": (1.3, "no measurable effect"), "via20": (1.0, "x"), "box-cpml-256": (1, "x")},
            False,
        ),
        ({"via80": (1.3, "hurt"), "via20": (1.0, "x"), "box-cpml-256": (0.969, "x")}, False),
        ({"via80": (1.3, "hurt"), "via20": (1.0, "x")}, False),  # a pair is missing
    ],
)
def test_what_stays(session2, gains, expected):
    gains = {(case, "float32"): (gain, gain, gain, word) for case, (gain, word) in gains.items()}
    assert session2.stays("pad_rows", gains, 1.15, ["float32"]) is expected


def test_the_table_stays_without_a_gain_but_not_with_a_loss(session2):
    def gains(value):
        return {(case, "float32"): (value, value, value, "x") for case in session2.RULE_CASES}

    assert session2.stays("material_table", gains(1.0), 1.15, ["float32"])
    assert not session2.stays("pad_rows", gains(1.0), 1.15, ["float32"])
    assert not session2.stays("material_table", gains(0.969), 1.15, ["float32"])
    assert not session2.stays("material_table", {}, 1.15, [])  # not combined


def test_cases_of_the_rule_on_which_a_change_was_not_measured_alone(session2):
    rows = alone("pad_rows", NONE)[:2] + alone("pad_rows", NONE)[3:5]  # via80 and via20 only
    rows += alone("mixed_precision", NONE, ("float64",))
    assert session2.not_measured_alone(rows, "pad_rows") == [
        ("box-cpml-256", "float32"),
        ("box-cpml-256", "float64"),
    ]
    assert session2.not_measured_alone(rows, "mixed_precision") == []  # double only
    assert session2.not_measured_alone(rows, "join_probes") == []
    assert session2.why_not_entered(rows, "one_kernel") == "not measured alone"


def timed_pair(change, plain, variant, against="plain", stage="changes"):
    """The rows of pairs.csv of one pair: seconds of plain and of the variant in each round."""
    rows = []
    for n, (p, v) in enumerate(zip(plain, variant, strict=True), 1):
        for name, seconds in ((against, p), (change, v)):
            rows.append(
                {
                    "stage": stage,
                    "started": "t",
                    "case": "box",
                    "precision": "float32",
                    "change": change,
                    "variant": name,
                    "round": str(n),
                    "seconds": str(seconds),
                }
            )
    return rows


def written_verdict(change, ratios, band, word, against="plain"):
    row = verdict("changes", "box", "float32", change, against, sorted(ratios)[2], word)
    row |= {"started": "t", "smallest": str(min(ratios)), "largest": str(max(ratios))}
    return row | {"noise_smallest": str(min(band)), "noise_largest": str(max(band))}


def test_verdicts_are_checked_against_the_timed_runs(session2):
    band = [1.0, 0.99, 1.01, 1.0, 1.0]
    pairs = timed_pair("plain again", [1.0] * 5, [1 / r for r in band])
    pairs += timed_pair("x=True", [1.0] * 5, [1 / 1.05] * 4 + [1 / 1.04])
    ratios = [1.05] * 4 + [1.04]
    right = [written_verdict("plain again", band, band, "noise band")]
    right += [written_verdict("x=True", ratios, band, "helped")]
    assert session2.rows_that_differ(right, pairs) == []
    wrong_word = right[:1] + [written_verdict("x=True", ratios, band, "no measurable effect")]
    assert session2.rows_that_differ(wrong_word, pairs) == wrong_word[1:]
    late = [dict(row) for row in pairs]
    late[-1]["seconds"] = str(1 / 0.9)  # the last run of the variant was slower than written
    assert session2.rows_that_differ(right, late) == right[1:]
    assert session2.rows_that_differ(right, pairs[10:]) == right  # no band: nothing follows


def test_the_verdicts_of_d036(session2):
    band = [0.99, 1.0, 1.01, 1.0, 1.0]
    assert session2.verdict([1.03, 1.03, 1.03, 1.02, 1.04], band) == "helped"
    assert session2.verdict([1.03, 1.03, 1.03, 1.01, 1.04], band) == "no measurable effect"
    assert session2.verdict([1.029, 1.03, 1.02, 1.02, 1.04], band) == "no measurable effect"
    assert session2.verdict([0.97, 0.97, 0.97, 0.98, 0.96], band) == "hurt"
    assert session2.verdict([0.97, 0.97, 0.97, 0.99, 0.96], band) == "no measurable effect"


def test_counted_reads_and_writes(session2):
    memory = [memory_row("plain", 240, 240, 20)]
    assert session2.counted_read_and_written(memory, "box", "float32", "plain") == (74, 26)
    assert session2.counted_read_and_written(memory, "box", "float32", "one_kernel=True") == (
        50,
        26,
    )


def test_a_change_combined_in_both_precisions_needs_its_pairs_in_both(session2):
    gains = {(case, "float32"): (1.2, 1.2, 1.2, "hurt") for case in session2.RULE_CASES}
    assert session2.stays("pad_rows", gains, 1.15, ["float32"])
    assert not session2.stays("pad_rows", gains, 1.15, ["float32", "float64"])


def test_mixed_precision_is_never_combined_in_single(session2):
    rows = alone("material_table", [(0.9, "hurt")] * 3)  # the table loses and stays out
    rows += alone("mixed_precision", [(1.2, "helped")] * 3, ("float64",))
    rows += alone("pad_rows", NONE) + alone("shared_memory", NONE) + alone("one_kernel", NONE)
    assert session2.entered(rows, "float32") == ["join_probes"]
    assert session2.entered(rows, "float64") == ["join_probes", "mixed_precision"]


@pytest.mark.parametrize(
    ("gains", "falls", "expected"),
    [
        ((1.10, 1.0), (0.15, 0.15), (True, True)),
        ((1.0, 1.10), (0.20, 0.149), (True, False)),
        ((1.099, 1.099), (0.149, 0.20), (False, False)),
    ],
)
def test_the_prediction_of_the_table(session2, gains, falls, expected):
    def both(values):
        return dict(zip(session2.PRECISIONS, values, strict=True))

    assert (session2.table_gains(both(gains)), session2.table_saves_bytes(both(falls))) == expected


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (",no,gains less", ",yes,gains less"),  # the decision
        (",pad_rows,68,1.15,", ",pad_rows,30,1.15,"),  # the lines of D-047
        (",pad_rows,68,1.15,", ",pad_rows,68,1.1,"),  # the gain needed
        (",float32 float64,1.0008", ",float32,1.0008"),  # where it was combined
        (",1.1453214523739614,", ",1.15,"),  # the largest gain together
    ],
)
def test_a_wrong_row_of_choice_csv_is_reported(session2, tmp_path, old, new):
    reports = shutil.ignore_patterns("changes_*.txt")  # not read, and slow to copy
    shutil.copytree(SESSION, tmp_path / "s2", ignore=reports)
    choice = tmp_path / "s2" / "choice.csv"
    rows = choice.read_text().splitlines()
    (row,) = [i for i, line in enumerate(rows) if ",pad_rows," in line]
    assert old in rows[row]
    rows[row] = rows[row].replace(old, new)
    choice.write_text("\n".join(rows) + "\n")
    text = "\n".join(session2.findings(tmp_path / "s2"))
    assert text.count("agrees: False") == 1
    assert "\n  pad_rows: 68 lines" in text
    assert "gains less than 15 % together; agrees: False" in text


@pytest.mark.parametrize(
    ("words", "helped", "hurt"),
    [
        (["helped", "hurt", "hurt"], True, False),
        (["hurt", "hurt", "no measurable effect"], False, False),
        (["hurt", "hurt", "hurt"], False, True),
    ],
)
def test_the_predictions_of_one_kernel(session2, words, helped, hurt):
    assert session2.helped_somewhere(words) == helped
    assert session2.hurt_everywhere(words) == hurt


@pytest.mark.parametrize(
    ("single", "double", "fewer", "no_more"),
    [
        (0.9, 1.1, ["float32"], False),
        (1.0, 0.98, ["float64"], True),
        (1.01, 1.0, [], False),
    ],
)
def test_the_bytes_against_plain(session2, single, double, fewer, no_more):
    measured = {("float32", "v"): single, ("float64", "v"): double}
    assert session2.fewer_bytes_in(measured, "v") == fewer
    assert session2.no_more_bytes(measured, "v") == no_more
