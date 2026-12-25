"""Stackups of a board, read from a YAML file, and the cross-sections of its lines (Phase 3).

The file lists the layers from the top of the board to the bottom, in mm
(examples/stackups/six_layer.yaml). Copper and dielectric layers alternate. A copper layer is a
signal layer, which holds traces, or a plane, which is the ground of the lines next to it. Every
thickness is measured between copper surfaces, so the thicknesses add up to the board's. The
thickness of copper can also be given as its weight, copper_oz.

A material has a permittivity eps_r (Dk) and, if it is given, a loss tangent df (Df). Only
dielectric_loss uses df. Impedances, crosstalk and the 3D models of the board take every dielectric
as lossless, whatever its df (design log, D-055).

The loader converts mm to m once, here, and rejects a file that is wrong in any way it can tell
(design log, D-021). A misspelt key, for example, would otherwise be ignored and its default used.

A line lies on a signal layer between its references, the planes across the dielectrics next to the
layer: a stripline with a plane on both sides, a microstrip with one (line_section).

The width of a line comes from its target impedance and Phase 1's solver (design_width), and is
written into the file (set_widths, used by analysis/phase3_stackup.py; design log, D-022).
"""

import cmath
import math
import re
from dataclasses import dataclass
from itertools import pairwise

import yaml
from scipy.optimize import brentq

from pcbfield.cross_section import CrossSection, Layer, Rect, _traces
from pcbfield.impedance import C0, solve_line, solve_pair

MM = 1e-3
OUNCE = 0.035  # mm of copper for 1 oz per square foot, the usual rounded value
AIR = "air"  # a material every file has, with eps_r 1
# The sum of the layers may differ from total_thickness by this much, a rounding of the last digit.
THICKNESS_TOLERANCE = 1e-3 * MM
# Default distance from the traces to the sides of the box, as in Phase 1: times the distance b
# between the planes of a stripline, times the height h of the dielectric of a microstrip.
STRIPLINE_MARGIN = 5
MICROSTRIP_MARGIN = 300
# A designed width is rounded to this, a step a board maker can draw (design_width).
WIDTH_STEP = 1e-3 * MM


@dataclass(frozen=True)
class Material:
    name: str
    eps_r: float
    df: float = 0.0  # loss tangent; only dielectric_loss uses it


@dataclass(frozen=True)
class Copper:
    name: str
    thickness: float  # m
    role: str  # "signal" or "plane"
    fill: Material | None  # between the traces of a signal layer; None for a plane


@dataclass(frozen=True)
class Dielectric:
    name: str
    thickness: float  # m
    material: Material


@dataclass(frozen=True)
class BoardLine:
    """A line to design: one trace with a target Z0, or a pair with a target differential Z."""

    name: str
    layer: str
    width: float | None  # m; None until it has been designed
    spacing: float | None  # m, edge to edge; only for a pair
    target_z0: float | None  # ohm
    target_z_differential: float | None  # ohm


@dataclass(frozen=True)
class Stackup:
    name: str
    total_thickness: float  # m
    assumptions: tuple[str, ...]  # copied into every result file made from the stackup
    layers: tuple[Copper | Dielectric, ...]  # top to bottom
    lines: tuple[BoardLine, ...]

    def layer_index(self, name):
        for index, layer in enumerate(self.layers):
            if layer.name == name:
                return index
        raise ValueError(f"no layer {name!r}")

    def line(self, name):
        for line in self.lines:
            if line.name == name:
                return line
        raise ValueError(f"no line {name!r}")


class _Loader(yaml.SafeLoader):
    """SafeLoader, but a key that is written twice in one mapping is an error.

    YAML forbids it, but PyYAML keeps the last value without a word.
    """

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key, _ in node.value:
            if isinstance(key, yaml.ScalarNode):
                if key.value in seen:
                    line = key.start_mark.line + 1
                    raise ValueError(f"line {line} of the file repeats the key {key.value!r}")
                seen.add(key.value)
        return super().construct_mapping(node, deep)


def load_stackup(path):
    """The stackup in a YAML file. The loader builds plain data only, never Python objects."""
    with open(path, encoding="utf-8") as file:
        return parse_stackup(yaml.load(file, Loader=_Loader))


def parse_stackup(data):
    """The stackup described by `data`, the YAML file as dictionaries and lists, in m."""
    _check_keys(
        data,
        "the file",
        ("name", "units", "total_thickness", "materials", "layers"),
        ("assumptions", "lines"),
    )
    if data["units"] != "mm":
        raise ValueError(f"units must be 'mm', not {data['units']!r}")
    materials = _materials(data["materials"])
    layers = tuple(_layer(entry, materials) for entry in _list(data["layers"], "layers"))
    _check_names(layers, "layer")
    _check_alternating(layers)
    total = _positive(data["total_thickness"], "total_thickness") * MM
    layer_sum = sum(layer.thickness for layer in layers)
    if abs(layer_sum - total) > THICKNESS_TOLERANCE:
        raise ValueError(
            f"the layers add up to {layer_sum / MM:.4f} mm, not total_thickness {total / MM:.4f} mm"
        )
    _check_references(layers)
    lines = tuple(_line(entry) for entry in _list(data.get("lines", []), "lines"))
    _check_names(lines, "line")
    signal_layers = {layer.name for layer in layers if _is_signal(layer)}
    for line in lines:
        if line.layer not in signal_layers:
            raise ValueError(f"line {line.name} is on {line.layer!r}, which is not a signal layer")
    assumptions = tuple(str(text) for text in _list(data.get("assumptions", []), "assumptions"))
    return Stackup(str(data["name"]), total, assumptions, layers, lines)


def line_section(stackup, line_name, *, width=None, spacing=None, margin=None, walls="ground"):
    """The cross-section of a line of the stackup, in m, for the Laplace and FDTD solvers.

    y = 0 is the surface of the lower reference plane that faces the signal layer, and the traces
    are centred on x = 0. A microstrip whose plane is above it is turned upside down, so that its
    plane is at the bottom; the line is the same. The copper of the signal layer becomes a layer of
    its fill, with nothing where the fill is air.

    `width` replaces the width of the line in the file, which a line that has not been designed yet
    does not have. `spacing`, edge to edge, replaces the spacing of a pair; given for a single
    trace, it makes the line a pair of such traces. That is how Phase 4 measures the crosstalk
    between two of the board's traces at several spacings without a line in the file for each.

    The box ends `margin` times b (stripline) or h (microstrip) to the left and right of the
    traces, and for a microstrip also above them. All sides of a stripline's box are ground,
    so `walls` must be "ground" for one; a microstrip's box has its plane at the bottom and `walls`
    ("ground" or "open") on the other sides.
    """
    line = stackup.line(line_name)
    width = line.width if width is None else width
    if width is None:
        raise ValueError(f"line {line.name} has no width yet; give one")
    spacing = line.spacing if spacing is None else spacing
    slabs = _slabs(stackup, line)
    signal = slabs[1]
    layers, y = [], 0.0
    for slab in slabs:
        eps_r = _slab_material(slab).eps_r
        if eps_r != 1.0:
            layers.append(Layer(y, y + slab.thickness, eps_r))
        y += slab.thickness

    traces = _traces(width, spacing, slabs[0].thickness, signal.thickness)
    if len(slabs) == 3:
        if walls != "ground":
            raise ValueError(f"line {line.name} is a stripline; its box is ground on all sides")
        far = (STRIPLINE_MARGIN if margin is None else margin) * y
        box = Rect(traces[0].x0 - far, traces[-1].x1 + far, 0.0, y)
        return CrossSection(box, traces, tuple(layers))
    far = (MICROSTRIP_MARGIN if margin is None else margin) * slabs[0].thickness
    box = Rect(traces[0].x0 - far, traces[-1].x1 + far, 0.0, y + far)
    return CrossSection(box, traces, tuple(layers), bottom="ground", top=walls, sides=walls)


def line_impedance(stackup, line_name, width=None):
    """The impedance the target of the line refers to, from Phase 1's extrapolated solve.

    Z0 for a single trace, the differential impedance 2 Z_odd for a pair. The box is the default
    of line_section, as in Phase 1.
    """
    section = line_section(stackup, line_name, width=width)
    if stackup.line(line_name).spacing is None:
        return solve_line(section).z0
    return solve_pair(section).z_differential


def dielectric_loss(stackup, line_name, frequency):
    """The attenuation of a line by its dielectric at `frequency` in Hz, in dB per m, from its df.

    Only for a line whose whole field lies in one material, such as a stripline with one dielectric
    around it. There the permittivity eps_r (1 - j df) gives gamma = j omega sqrt(eps_r (1 - j df))
    / c, and the attenuation is its real part, whatever the shape of the traces. The field of a
    microstrip is partly in air, so its loss would need the share in each material. The loss of the
    copper is not included.
    """
    slabs = _slabs(stackup, stackup.line(line_name))
    material = _slab_material(slabs[0])
    if len(slabs) != 3 or any(_slab_material(slab) != material for slab in slabs):
        raise ValueError(f"line {line_name} is not a stripline in one material")
    root = cmath.sqrt(material.eps_r * (1 - 1j * material.df))
    gamma = 2j * math.pi * frequency / C0 * root
    return 20 * math.log10(math.e) * gamma.real


def target_impedance(line):
    """The target Z0 of a trace, or the target differential impedance of a pair, in ohm."""
    return line.target_z0 if line.target_z0 is not None else line.target_z_differential


def design_width(stackup, line_name, low=0.02 * MM, high=2 * MM):
    """The width, unrounded, at which the line has its target impedance (line_impedance).

    The impedance falls as the width grows, so there is one width between `low` and `high` with
    the target; brentq finds it to 1 nm, far below the WIDTH_STEP the caller rounds to. brentq
    raises if the target is not between the impedances at `low` and `high`.
    """
    target = target_impedance(stackup.line(line_name))

    def mismatch(width):
        return line_impedance(stackup, line_name, width) - target

    return brentq(mismatch, low, high, xtol=1e-9)


def round_width(width):
    """A width rounded to the nearest WIDTH_STEP (1 um)."""
    return round(width / WIDTH_STEP) * WIDTH_STEP


def set_widths(text, widths):
    """The text of a stackup file with the widths of some lines replaced; the rest is unchanged.

    `widths` maps line names to widths in m, written in mm to 1 um. Rewriting the text instead of
    dumping the parsed data keeps the comments and the layout of the file. Each line must be
    written on one line of text, as {name: ..., ..., width: ..., ...}, as in the example.
    """
    lines = text.splitlines(keepends=True)
    for name, width in widths.items():
        start = re.compile(r"^\s*- \{name: *" + re.escape(name) + r" *,")
        matches = [index for index, line in enumerate(lines) if start.match(line)]
        if len(matches) != 1:
            raise ValueError(f"line {name!r} is not written once as {{name: {name}, ...}}")
        index = matches[0]
        new, count = re.subn(r"width: *[^,}]+", f"width: {width / MM:.3f}", lines[index])
        if count != 1:
            raise ValueError(f"line {name!r} has no width key on its line of text")
        lines[index] = new
    return "".join(lines)


def _slabs(stackup, line):
    """The layers that hold the field of a line, from its reference plane up.

    The dielectric on the plane, the signal layer, and for a stripline the dielectric under the
    upper plane. For a microstrip whose plane is above it, the order is turned around.
    """
    index = stackup.layer_index(line.layer)
    signal = stackup.layers[index]
    below = _neighbour(stackup.layers, index + 1)
    above = _neighbour(stackup.layers, index - 1)
    if below is not None and above is not None:
        return (below, signal, above)
    return (below if below is not None else above, signal)


def _slab_material(slab):
    return slab.fill if isinstance(slab, Copper) else slab.material


def _neighbour(layers, index):
    """The dielectric at `index` next to a signal layer, or None past the top or the bottom."""
    return layers[index] if 0 <= index < len(layers) else None


def _is_signal(layer):
    return isinstance(layer, Copper) and layer.role == "signal"


# ---- checks of the file --------------------------------------------------------------------------


def _check_keys(entry, where, required, optional=()):
    if not isinstance(entry, dict):
        raise ValueError(f"{where} must be a mapping of keys to values")
    unknown = sorted(set(entry) - set(required) - set(optional))
    if unknown:
        raise ValueError(f"{where} has unknown keys {unknown}")
    missing = sorted(set(required) - set(entry))
    if missing:
        raise ValueError(f"{where} lacks the keys {missing}")


def _list(value, where):
    if not isinstance(value, list):
        raise ValueError(f"{where} must be a list")
    return value


def _positive(value, where):
    # bool is a kind of int in Python, and "yes" in YAML is a bool.
    number = isinstance(value, int | float) and not isinstance(value, bool)
    if not (number and math.isfinite(value) and value > 0):
        raise ValueError(f"{where} must be a positive number, not {value!r}")
    return float(value)


def _loss_tangent(value, where):
    """df, a ratio of 0 or more. From 1 on it is most likely a percentage, so it is rejected."""
    if value == 0 and not isinstance(value, bool):
        return 0.0
    if _positive(value, where) >= 1:
        raise ValueError(f"{where} must be a ratio below 1, such as 0.02, not {value!r}")
    return float(value)


def _materials(data):
    if not isinstance(data, dict):
        raise ValueError("materials must be a mapping of names to materials")
    materials = {AIR: Material(AIR, 1.0)}
    for name, entry in data.items():
        if name == AIR:
            raise ValueError("air is built in and cannot be redefined")
        _check_keys(entry, f"material {name}", ("eps_r",), ("df",))
        eps_r = _positive(entry["eps_r"], f"eps_r of {name}")
        if eps_r < 1:  # less than vacuum: most likely a misplaced decimal point
            raise ValueError(f"eps_r of {name} must be at least 1, not {eps_r}")
        materials[name] = Material(name, eps_r, _loss_tangent(entry.get("df", 0), f"df of {name}"))
    return materials


def _material(materials, name, where):
    if name not in materials:
        raise ValueError(f"{where} uses the unknown material {name!r}")
    return materials[name]


def _copper_thickness(entry, where):
    """The thickness in mm, from `copper` in mm or from `copper_oz`, the weight."""
    if "copper" in entry and "copper_oz" in entry:
        raise ValueError(f"{where} has both copper and copper_oz; give one")
    if "copper_oz" in entry:
        return _positive(entry["copper_oz"], where) * OUNCE
    return _positive(entry["copper"], where)


def _layer(entry, materials):
    name = entry.get("name") if isinstance(entry, dict) else None
    where = f"layer {name}"
    if isinstance(entry, dict) and ("copper" in entry or "copper_oz" in entry):
        role = entry.get("role")
        copper = ("copper", "copper_oz")  # one of the two, see _copper_thickness
        if role == "signal":
            _check_keys(entry, where, ("name", "role", "fill"), copper)
            fill = _material(materials, entry["fill"], where)
        elif role == "plane":
            _check_keys(entry, where, ("name", "role"), copper)
            fill = None
        else:
            raise ValueError(f"{where} has role {role!r}; it must be 'signal' or 'plane'")
        return Copper(name, _copper_thickness(entry, where) * MM, role, fill)
    _check_keys(entry, where, ("name", "dielectric", "material"))
    material = _material(materials, entry["material"], where)
    return Dielectric(name, _positive(entry["dielectric"], where) * MM, material)


def _line(entry):
    name = entry.get("name") if isinstance(entry, dict) else None
    where = f"line {name}"
    _check_keys(
        entry, where, ("name", "layer", "width"), ("spacing", "target_z0", "target_z_differential")
    )
    if ("target_z0" in entry) == ("target_z_differential" in entry):
        raise ValueError(f"{where} needs one of target_z0 and target_z_differential")
    pair = "target_z_differential" in entry
    if pair != ("spacing" in entry):
        raise ValueError(
            f"{where}: a pair has a spacing and target_z_differential, a trace neither"
        )

    def optional(key):
        return _positive(entry[key], f"{key} of {where}") if key in entry else None

    width = None if entry["width"] is None else _positive(entry["width"], f"width of {where}") * MM
    spacing = optional("spacing")
    return BoardLine(
        name,
        entry["layer"],
        width,
        None if spacing is None else spacing * MM,
        optional("target_z0"),
        optional("target_z_differential"),
    )


def _check_names(items, kind):
    names = [item.name for item in items]
    for name in names:
        if not isinstance(name, str) or names.count(name) > 1:
            raise ValueError(f"every {kind} needs a name of its own; {name!r} is not")


def _check_alternating(layers):
    if not layers:
        raise ValueError("the stackup has no layers")
    for upper, lower in pairwise(layers):
        if isinstance(upper, Copper) == isinstance(lower, Copper):
            raise ValueError(
                f"{upper.name} and {lower.name} are next to each other; copper and dielectric "
                "layers must alternate"
            )


def _check_references(layers):
    """Every signal layer needs a plane across each dielectric next to it, and at least one."""
    for index, layer in enumerate(layers):
        if not _is_signal(layer):
            continue
        neighbours = [i for i in (index - 1, index + 1) if 0 <= i < len(layers)]
        if not neighbours:
            raise ValueError(f"signal layer {layer.name} has no dielectric next to it")
        for i in neighbours:
            beyond = 2 * i - index  # the copper on the other side of the dielectric
            plane = 0 <= beyond < len(layers) and layers[beyond].role == "plane"
            if not plane:
                raise ValueError(
                    f"signal layer {layer.name} has no plane on the other side of {layers[i].name}"
                )
