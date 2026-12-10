"""Cross-sections of PCB transmission lines: conductors and dielectric layers in a rectangular box.

x runs across the board, y runs up through the stackup. Lengths may be in any unit, as long as it is
the same everywhere: impedance and capacitance per length depend only on ratios of lengths.
"""

from dataclasses import dataclass
from itertools import pairwise


@dataclass(frozen=True)
class Rect:
    x0: float
    x1: float
    y0: float
    y1: float  # y1 == y0 is allowed: an infinitely thin conductor


@dataclass(frozen=True)
class Layer:
    """A dielectric that fills the box from y0 to y1. Where there is no layer, there is air."""

    y0: float
    y1: float
    eps_r: float


@dataclass(frozen=True)
class CrossSection:
    """What the Laplace solver needs to know about the geometry.

    Each side of the box is either "ground", a conductor at 0 V, or "open", a wall that no field
    line crosses. A real ground plane is a "ground" side. A side that only cuts off empty space can
    be either; if the box is large enough, the choice does not matter.
    """

    box: Rect
    signals: tuple[Rect, ...]
    layers: tuple[Layer, ...]
    bottom: str = "ground"
    top: str = "ground"
    sides: str = "ground"  # left and right

    def eps_r_at(self, y):
        """Relative permittivity at the height y, which must not be on the surface of a layer."""
        for layer in self.layers:
            if layer.y0 < y < layer.y1:
                return layer.eps_r
        return 1.0

    def __post_init__(self):
        for name in ("bottom", "top", "sides"):
            if getattr(self, name) not in ("ground", "open"):
                raise ValueError(f"{name} must be 'ground' or 'open'")
        for signal in self.signals:
            if not (
                self.box.x0 <= signal.x0 < signal.x1 <= self.box.x1
                and self.box.y0 <= signal.y0 <= signal.y1 <= self.box.y1
            ):
                raise ValueError(f"{signal} has no width or is not inside the box")
        for layer in self.layers:
            if not layer.y0 < layer.y1:
                raise ValueError(f"{layer} must have y0 < y1")
        for lower, upper in pairwise(sorted(self.layers, key=lambda layer: layer.y0)):
            if upper.y0 < lower.y1 - 1e-6 * (lower.y1 - lower.y0):  # more than a rounding error
                raise ValueError(f"{lower} and {upper} overlap")


def _traces(width, spacing, y, thickness):
    """One trace centered at x = 0, or a pair with the given edge-to-edge spacing around x = 0."""
    if spacing is None:
        return (Rect(-width / 2, width / 2, y, y + thickness),)
    return (
        Rect(-spacing / 2 - width, -spacing / 2, y, y + thickness),
        Rect(spacing / 2, spacing / 2 + width, y, y + thickness),
    )


def microstrip(width, height, thickness, eps_r, spacing=None, margin=300, walls="ground"):
    """Trace on a dielectric of the given height above a ground plane, with air above.

    With `spacing`, an edge-coupled pair. The box ends `margin` times the height away from the
    traces, to the left, to the right and above. `walls` is the kind of these three sides.
    """
    traces = _traces(width, spacing, height, thickness)
    far = margin * height
    box = Rect(traces[0].x0 - far, traces[-1].x1 + far, 0.0, height + thickness + far)
    layers = (Layer(0.0, height, eps_r),)
    return CrossSection(box, traces, layers, bottom="ground", top=walls, sides=walls)


def stripline(width, plane_distance, thickness, eps_r, spacing=None, margin=5):
    """Trace centered between two ground planes, in one dielectric.

    With `spacing`, an edge-coupled pair. The box ends `margin` times the plane distance to the left
    and right of the traces.
    """
    traces = _traces(width, spacing, (plane_distance - thickness) / 2, thickness)
    far = margin * plane_distance
    box = Rect(traces[0].x0 - far, traces[-1].x1 + far, 0.0, plane_distance)
    layers = (Layer(0.0, plane_distance, eps_r),)
    return CrossSection(box, traces, layers, bottom="ground", top="ground", sides="ground")
