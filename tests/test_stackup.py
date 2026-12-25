"""The YAML stackup: what the loader rejects, and the cross-sections it maps lines to."""

import copy
from dataclasses import astuple
from itertools import chain
from pathlib import Path

import numpy as np
import pytest
import yaml

from pcbfield.cross_section import CrossSection, Layer, Rect, microstrip
from pcbfield.impedance import C0, solve_line, solve_pair
from pcbfield.laplace import EPS0
from pcbfield.stackup import (
    Copper,
    design_width,
    dielectric_loss,
    line_impedance,
    line_section,
    load_stackup,
    parse_stackup,
    round_width,
    set_widths,
)

MM = 1e-3
EXAMPLE = Path(__file__).parent.parent / "examples" / "stackups" / "six_layer.yaml"


@pytest.fixture
def data():
    """The example file as dictionaries and lists, for a test to break."""
    return yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))


def layer(data, name):
    return next(entry for entry in data["layers"] if entry["name"] == name)


def remove_layer(data, name):
    data["layers"].remove(layer(data, name))


def assert_same_section(actual, expected):
    """The same kinds of walls, and the same numbers in the box, the traces and the layers."""
    assert (actual.bottom, actual.top, actual.sides) == (
        expected.bottom,
        expected.top,
        expected.sides,
    )
    assert len(actual.signals) == len(expected.signals)
    assert len(actual.layers) == len(expected.layers)

    def numbers(section):
        return list(chain(*map(astuple, (section.box, *section.signals, *section.layers))))

    np.testing.assert_allclose(numbers(actual), numbers(expected), rtol=1e-12, atol=1e-15)


def test_the_example_loads_in_metres():
    stackup = load_stackup(EXAMPLE)
    assert stackup.total_thickness == pytest.approx(1.56 * MM, rel=1e-12)
    assert [layer.name for layer in stackup.layers][:3] == ["L1", "PP1", "L2"]
    assert stackup.layers[0] == Copper("L1", 0.070 * MM, "signal", stackup.layers[0].fill)
    assert stackup.layers[0].fill.eps_r == 1.0
    assert stackup.layers[4].fill.name == "fr4"
    assert stackup.layers[1].material.eps_r == 4.2
    assert len(stackup.assumptions) == 6
    pair = stackup.line("diff100_L3")
    assert (pair.spacing, pair.target_z_differential) == (0.200 * MM, 100)
    assert stackup.line("se50_L1").target_z0 == 50


def test_a_copper_weight_is_the_same_as_its_thickness(data):
    """1 oz is 0.035 mm. The example gives L1 in oz: every number must stay that of 0.070 mm."""
    by_weight = parse_stackup(data)
    assert layer(data, "L1").pop("copper_oz") == 2
    layer(data, "L1")["copper"] = 0.070
    assert parse_stackup(data) == by_weight
    layer(data, "L2").pop("copper")
    layer(data, "L2")["copper_oz"] = 1
    assert parse_stackup(data) == by_weight
    layer(data, "L2")["copper"] = 0.035
    with pytest.raises(ValueError, match="layer L2 has both copper and copper_oz"):
        parse_stackup(data)


def test_dielectric_loss_from_df(data):
    """The low-loss formula pi f sqrt(eps_r) df / c, and the loss that a conductivity gives.

    The solver takes losses as a conductivity. At one frequency, sigma = omega eps0 eps_r df is the
    same material, with gamma^2 = j omega mu0 (sigma + j omega eps0 eps_r).
    """
    assert dielectric_loss(parse_stackup(data), "diff100_L3", 10e9) == 0  # the example has no df
    f, eps_r, df = 10e9, 4.2, 0.02
    data["materials"]["fr4"]["df"] = df
    stackup = parse_stackup(data)
    loss = dielectric_loss(stackup, "diff100_L3", f)
    decibels = 20 * np.log10(np.e)
    assert loss == pytest.approx(decibels * np.pi * f * eps_r**0.5 * df / C0, rel=1e-4)
    omega, eps0, mu0 = 2 * np.pi * f, EPS0, 1 / (EPS0 * C0**2)
    sigma = omega * eps0 * eps_r * df
    gamma = np.sqrt(1j * omega * mu0 * (sigma + 1j * omega * eps0 * eps_r))
    assert loss == pytest.approx(decibels * gamma.real, rel=1e-9)
    layer(data, "L1")["fill"] = "fr4"  # air is still above the trace
    data["materials"]["core"] = {"eps_r": eps_r}
    layer(data, "C2")["material"] = "core"  # not next to L3
    dielectric_loss(parse_stackup(data), "diff100_L3", f)
    with pytest.raises(ValueError, match="line se50_L1 is not a stripline in one material"):
        dielectric_loss(parse_stackup(data), "se50_L1", f)
    layer(data, "C1")["material"] = "core"
    with pytest.raises(ValueError, match="line diff100_L3 is not a stripline in one material"):
        dielectric_loss(parse_stackup(data), "diff100_L3", f)


def test_df_does_not_change_the_cross_sections(data):
    lossless = parse_stackup(data)
    data["materials"]["fr4"]["df"] = 0.02
    lossy = parse_stackup(data)
    for name in ("se50_L1", "diff100_L3"):
        assert line_section(lossy, name) == line_section(lossless, name)


@pytest.mark.parametrize("df", [-0.02, 2, "low", True, float("nan")])
def test_a_df_that_is_no_ratio_is_rejected(data, df):
    data["materials"]["fr4"]["df"] = df
    with pytest.raises(ValueError, match="df of fr4 must be"):
        parse_stackup(data)


def test_only_plain_data_is_read_from_yaml(tmp_path):
    """The loader refuses the tags that let a YAML file build Python objects."""
    path = tmp_path / "bad.yaml"
    path.write_text("name: !!python/name:os.system\n", encoding="utf-8")
    with pytest.raises(yaml.constructor.ConstructorError):
        load_stackup(path)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("  fr4: {eps_r: 4.2}\n", "  fr4: {eps_r: 4.2}\n  fr4: {eps_r: 3.0}\n", "the key 'fr4'"),
        ("width: 0.144", "width: 0.144, width: 0.2", "the key 'width'"),
        ("units: mm", "units: mm\nunits: mm", "line 6 of the file repeats the key 'units'"),
    ],
)
def test_a_key_written_twice_is_rejected(tmp_path, old, new, message):
    """PyYAML alone would keep the last value and drop the first."""
    text = EXAMPLE.read_text(encoding="utf-8")
    assert text.count(old) == 1
    path = tmp_path / "twice.yaml"
    path.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_stackup(path)


def test_the_layers_must_add_up_to_the_total(data):
    data["total_thickness"] = 1.5605  # 0.5 um off: a rounding of the last digit
    parse_stackup(data)
    data["total_thickness"] = 1.558  # the layers add up to more than the total
    with pytest.raises(ValueError, match=r"add up to 1.5600 mm, not total_thickness 1.5580"):
        parse_stackup(data)
    data["total_thickness"] = 1.562
    with pytest.raises(ValueError, match=r"add up to 1.5600 mm, not total_thickness 1.5620"):
        parse_stackup(data)
    layer(data, "PP2")["dielectric"] = 0.378  # the layers change instead
    parse_stackup(data)


@pytest.mark.parametrize(
    "entry",
    [
        lambda d: d,
        lambda d: d["materials"]["fr4"],
        lambda d: layer(d, "L1"),
        lambda d: layer(d, "L2"),
        lambda d: layer(d, "PP1"),
        lambda d: d["lines"][0],
    ],
)
def test_unknown_keys_are_rejected(data, entry):
    """A misspelt key, which would otherwise be ignored."""
    entry(data)["thicknes"] = 0.1
    with pytest.raises(ValueError, match=r"unknown keys \['thicknes'\]"):
        parse_stackup(data)


@pytest.mark.parametrize(
    ("where", "key", "value"),
    [
        ("PP1", "dielectric", 0.0),
        ("L2", "copper", -0.035),
        ("material", "eps_r", 0),
        ("line", "target_z0", 0),
        ("line", "width", "TBD"),
        ("line", "width", True),
        ("pair", "spacing", -0.2),
        ("pair", "target_z_differential", float("nan")),
        ("file", "total_thickness", 0),
    ],
)
def test_values_that_are_not_positive_numbers_are_rejected(data, where, key, value):
    entries = {
        "material": data["materials"]["fr4"],
        "line": data["lines"][0],
        "pair": data["lines"][1],
        "file": data,
    }
    entry = entries[where] if where in entries else layer(data, where)
    entry[key] = value
    with pytest.raises(ValueError, match="positive number"):
        parse_stackup(data)


def test_copper_and_dielectric_must_alternate(data):
    two_dielectrics = copy.deepcopy(data)
    remove_layer(two_dielectrics, "L2")
    with pytest.raises(ValueError, match="PP1 and C1 are next to each other"):
        parse_stackup(two_dielectrics)
    remove_layer(data, "PP1")
    with pytest.raises(ValueError, match="L1 and L2 are next to each other"):
        parse_stackup(data)


def test_unknown_materials_are_rejected(data):
    fill = copy.deepcopy(data)
    layer(fill, "L3")["fill"] = "fr5"
    with pytest.raises(ValueError, match="layer L3 uses the unknown material 'fr5'"):
        parse_stackup(fill)
    layer(data, "C2")["material"] = "fr5"
    with pytest.raises(ValueError, match="layer C2 uses the unknown material 'fr5'"):
        parse_stackup(data)


@pytest.mark.parametrize("on", ["L2", "PP1", "L9"])
def test_a_line_must_be_on_a_signal_layer(data, on):
    data["lines"][0]["layer"] = on
    with pytest.raises(ValueError, match=f"is on '{on}', which is not a signal layer"):
        parse_stackup(data)


def test_a_signal_layer_needs_a_plane_across_each_dielectric(data):
    """L4 made a signal layer leaves L3 with a signal layer, not a plane, across PP2."""
    layer(data, "L4").update(role="signal", fill="fr4")
    with pytest.raises(ValueError, match="signal layer L3 has no plane on the other side of PP2"):
        parse_stackup(data)


def test_a_signal_layer_at_the_edge_of_the_board_needs_a_plane_across_its_dielectric(data):
    """A dielectric on top of L1 (a solder mask, say) has no plane on its other side."""
    data["layers"].insert(0, {"name": "mask", "dielectric": 0.02, "material": "fr4"})
    data["total_thickness"] = 1.58
    with pytest.raises(ValueError, match="signal layer L1 has no plane on the other side of mask"):
        parse_stackup(data)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(units="in"), "units must be 'mm'"),
        (lambda d: layer(d, "L2").update(role="ground"), "must be 'signal' or 'plane'"),
        (lambda d: layer(d, "L2").update(fill="fr4"), "layer L2 has unknown keys"),
        (lambda d: layer(d, "L1").update(copper_oz=0), "layer L1 must be a positive number"),
        (lambda d: layer(d, "L3").pop("fill"), "layer L3 lacks the keys"),
        (lambda d: d["materials"]["fr4"].update(eps_r=0.42), "eps_r of fr4 must be at least 1"),
        (lambda d: d["materials"].update(air={"eps_r": 1.0}), "air is built in"),
        (lambda d: layer(d, "L4").update(name="L2"), "'L2' is not"),
        (lambda d: d["lines"][1].pop("spacing"), "a pair has a spacing"),
        (lambda d: d["lines"][0].update(spacing=0.2), "a pair has a spacing"),
        (lambda d: d["lines"][0].update(target_z_differential=100), "needs one of"),
        (lambda d: d["lines"][0].pop("target_z0"), "needs one of"),
    ],
)
def test_other_mistakes_are_rejected(data, change, message):
    change(data)
    with pytest.raises(ValueError, match=message):
        parse_stackup(data)


def test_the_pair_on_l3_maps_to_a_hand_built_stripline():
    """b = PP2 + L3 + C1 = 0.771 mm from L4 up to L2; the traces are 8 um above the centre."""
    w, s, b = 0.15 * MM, 0.2 * MM, 0.771 * MM
    far = 5 * b  # the margin of Phase 1
    expected = CrossSection(
        Rect(-s / 2 - w - far, s / 2 + w + far, 0.0, b),
        (
            Rect(-s / 2 - w, -s / 2, 0.376 * MM, 0.411 * MM),
            Rect(s / 2, s / 2 + w, 0.376 * MM, 0.411 * MM),
        ),
        (
            Layer(0.0, 0.376 * MM, 4.2),  # PP2
            Layer(0.376 * MM, 0.411 * MM, 4.2),  # the fill of L3
            Layer(0.411 * MM, b, 4.2),  # C1
        ),
    )
    assert_same_section(line_section(load_stackup(EXAMPLE), "diff100_L3", width=w), expected)


def test_the_line_on_l1_maps_to_the_microstrip_of_phase_1():
    section = line_section(load_stackup(EXAMPLE), "se50_L1", width=0.15 * MM, margin=10)
    expected = microstrip(0.15 * MM, 0.092 * MM, 0.070 * MM, 4.2, margin=10, walls="ground")
    assert_same_section(section, expected)
    section = line_section(load_stackup(EXAMPLE), "se50_L1", width=0.15 * MM, walls="open")
    expected = microstrip(0.15 * MM, 0.092 * MM, 0.070 * MM, 4.2, walls="open")  # margin 300
    assert_same_section(section, expected)


def test_a_spacing_makes_a_single_line_a_pair(data):
    """Phase 4's pairs come from the board's single traces, at spacings the file does not list.

    The trace on L1 at s = 2 w is Phase 1's microstrip pair; a 50 ohm trace on L3, as the analysis
    scripts add it, is the hand-built stripline pair of its width. The pair on L3 takes a new
    spacing in place of its own, and a line without one stays a single trace.
    """
    stackup = load_stackup(EXAMPLE)
    w, s = 0.144 * MM, 0.288 * MM
    section = line_section(stackup, "se50_L1", spacing=s, margin=15)
    expected = microstrip(w, 0.092 * MM, 0.070 * MM, 4.2, spacing=s, margin=15, walls="ground")
    assert_same_section(section, expected)
    assert len(line_section(stackup, "se50_L1", margin=15).signals) == 1

    data["lines"].append({"name": "se50_L3", "layer": "L3", "width": 0.302, "target_z0": 50})
    for name, w, s in (("se50_L3", 0.302 * MM, 0.604 * MM), ("diff100_L3", 0.149 * MM, 0.3 * MM)):
        b = 0.771 * MM
        expected = CrossSection(
            Rect(-s / 2 - w - 5 * b, s / 2 + w + 5 * b, 0.0, b),
            (
                Rect(-s / 2 - w, -s / 2, 0.376 * MM, 0.411 * MM),
                Rect(s / 2, s / 2 + w, 0.376 * MM, 0.411 * MM),
            ),
            (
                Layer(0.0, 0.376 * MM, 4.2),  # PP2
                Layer(0.376 * MM, 0.411 * MM, 4.2),  # the fill of L3
                Layer(0.411 * MM, b, 4.2),  # C1
            ),
        )
        assert_same_section(line_section(parse_stackup(data), name, spacing=s), expected)


def test_the_50_ohm_trace_on_l3_is_0_302_mm_wide(data):
    """The width Phase 3's cross-check with openEMS used (D-026) and Phase 4's stripline pairs use.

    analysis/example_board.py adds the trace to the board and designs it as the lines of the file
    are (D-022). The tests do not import the analysis scripts, so this test repeats that recipe:
    it checks the width, not the script.
    """
    data["lines"].append({"name": "se50_L3", "layer": "L3", "width": None, "target_z0": 50})
    width = round_width(design_width(parse_stackup(data), "se50_L3"))
    assert width == pytest.approx(0.302 * MM, rel=1e-12)


def test_a_line_under_its_plane_is_turned_upside_down(data):
    """L6 mirrors L1 in the example, so a line on L6 has the section of the same line on L1."""
    data["lines"].append({"name": "se50_L6", "layer": "L6", "width": 0.15, "target_z0": 50})
    stackup = parse_stackup(data)
    on_l6 = line_section(stackup, "se50_L6", margin=10)
    assert_same_section(on_l6, line_section(stackup, "se50_L1", width=0.15 * MM, margin=10))


def test_a_line_needs_a_width(data):
    data["lines"][0]["width"] = None  # not designed yet
    stackup = parse_stackup(data)
    with pytest.raises(ValueError, match="se50_L1 has no width yet"):
        line_section(stackup, "se50_L1")
    data["lines"][0]["width"] = 0.15
    assert parse_stackup(data).line("se50_L1").width == pytest.approx(0.15 * MM, rel=1e-12)


def test_each_slab_gets_its_own_material(data):
    """Three different eps_r: one material on every slab, or the wrong one, would change Z0."""
    data["materials"].update(pp={"eps_r": 3.9}, resin={"eps_r": 3.6}, core={"eps_r": 4.4})
    layer(data, "PP2")["material"] = "pp"
    layer(data, "L3")["fill"] = "resin"
    layer(data, "C1")["material"] = "core"
    layer(data, "L1")["fill"] = "resin"
    layer(data, "PP1")["material"] = "core"
    stackup = parse_stackup(data)
    w, s, b = 0.15 * MM, 0.2 * MM, 0.771 * MM
    pair = line_section(stackup, "diff100_L3", width=w)
    assert [layer.eps_r for layer in pair.layers] == [3.9, 3.6, 4.4]  # PP2, fill of L3, C1
    assert_same_section(
        pair,
        CrossSection(
            Rect(-s / 2 - w - 5 * b, s / 2 + w + 5 * b, 0.0, b),
            (
                Rect(-s / 2 - w, -s / 2, 0.376 * MM, 0.411 * MM),
                Rect(s / 2, s / 2 + w, 0.376 * MM, 0.411 * MM),
            ),
            (
                Layer(0.0, 0.376 * MM, 3.9),
                Layer(0.376 * MM, 0.411 * MM, 3.6),
                Layer(0.411 * MM, b, 4.4),
            ),
        ),
    )
    h, t, far = 0.092 * MM, 0.070 * MM, 10 * 0.092 * MM
    expected = CrossSection(
        Rect(-w / 2 - far, w / 2 + far, 0.0, h + t + far),
        (Rect(-w / 2, w / 2, h, h + t),),
        (Layer(0.0, h, 4.4), Layer(h, h + t, 3.6)),  # PP1, then the fill of L1
    )
    assert_same_section(line_section(stackup, "se50_L1", width=w, margin=10), expected)


def test_a_stripline_box_is_ground_on_all_sides():
    with pytest.raises(ValueError, match="diff100_L3 is a stripline"):
        line_section(load_stackup(EXAMPLE), "diff100_L3", width=0.15 * MM, walls="open")


# ---- the widths of the example (analysis/phase3_stackup.py, design log D-022) --------------------


def test_the_widths_in_the_example_give_their_targets_within_half_an_ohm():
    """Solved again here with Phase 1's solver, not through stackup.line_impedance."""
    stackup = load_stackup(EXAMPLE)
    z0 = solve_line(line_section(stackup, "se50_L1")).z0
    z_differential = solve_pair(line_section(stackup, "diff100_L3")).z_differential
    assert abs(z0 - 50) <= 0.5
    assert abs(z_differential - 100) <= 0.5
    for line in stackup.lines:  # whole micrometres, as a board maker draws them
        assert line.width / (1e-3 * MM) == pytest.approx(round(line.width / (1e-3 * MM)), abs=1e-9)


def test_design_width_gives_the_widths_in_the_example():
    """The file was written by the same design; a stale file or a changed design shows here."""
    stackup = load_stackup(EXAMPLE)
    for line in stackup.lines:
        target = line.target_z0 or line.target_z_differential
        exact = design_width(stackup, line.name)
        assert line_impedance(stackup, line.name, exact) == pytest.approx(target, abs=1e-3)
        assert round_width(exact) == pytest.approx(line.width, rel=1e-12)
        assert abs(exact - line.width) <= 0.5e-3 * MM  # rounded to the nearest micrometre


def test_round_width_goes_to_the_nearest_micrometre():
    assert round_width(0.14361 * MM) == pytest.approx(0.144 * MM, rel=1e-12)
    assert round_width(0.14349 * MM) == pytest.approx(0.143 * MM, rel=1e-12)


def test_design_width_raises_when_the_target_is_out_of_reach():
    """From 0.2 mm on, the L1 microstrip is below 43 ohm, so its 50 ohm is not in the bracket."""
    stackup = load_stackup(EXAMPLE)
    with pytest.raises(ValueError, match="different signs"):
        design_width(stackup, "se50_L1", low=0.2 * MM, high=0.4 * MM)


def test_set_widths_changes_only_the_widths():
    text = EXAMPLE.read_text(encoding="utf-8")
    new = set_widths(text, {"se50_L1": 0.1234 * MM, "diff100_L3": 0.2 * MM})
    changed = [
        line for old, line in zip(text.splitlines(), new.splitlines(), strict=True) if old != line
    ]
    assert changed == [
        "  - {name: se50_L1,    layer: L1, width: 0.123, target_z0: 50}",
        "  - {name: diff100_L3, layer: L3, width: 0.200, spacing: 0.200, "
        "target_z_differential: 100}",
    ]
    stackup = parse_stackup(yaml.safe_load(new))
    assert stackup.line("se50_L1").width == pytest.approx(0.123 * MM, rel=1e-12)
    assert stackup.line("diff100_L3").width == pytest.approx(0.2 * MM, rel=1e-12)
    assert stackup.line("diff100_L3").spacing == pytest.approx(0.2 * MM, rel=1e-12)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            "lines:\n  - {name: se50_L10, layer: L1, width: 0.1, target_z0: 50}\n",
            "not written once",
        ),
        ("lines:\n  - name: se50_L1\n    width: 0.1\n", "not written once"),
        ("lines:\n  - {name: se50_L1, layer: L1, target_z0: 50}\n", "no width key"),
    ],
)
def test_set_widths_rejects_a_line_it_cannot_find(text, message):
    with pytest.raises(ValueError, match=message):
        set_widths(text, {"se50_L1": 0.1 * MM})
