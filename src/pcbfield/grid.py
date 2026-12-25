"""Non-uniform rectangular grids with a grid line on every edge of the geometry."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    x: np.ndarray  # positions of the vertical grid lines, increasing
    y: np.ndarray  # positions of the horizontal grid lines, increasing

    def refined(self):
        """The grid with every cell halved in both directions."""
        return Grid(_halve_cells(self.x), _halve_cells(self.y))


def _halve_cells(lines):
    middles = (lines[:-1] + lines[1:]) / 2
    return np.sort(np.concatenate([lines, middles]))


def _offsets(length, finest, growth, largest=np.inf):
    """Distances 0 ... length, in steps from `finest` that grow by `growth` up to `largest`."""
    sizes = [finest]
    while sum(sizes) < length:
        sizes.append(min(sizes[-1] * growth, largest))
    offsets = np.concatenate([[0.0], np.cumsum(sizes)])
    return offsets * (length / offsets[-1])  # shrunk a little, to end exactly at length


def graded_lines(edges, start, end, finest, growth, largest=np.inf):
    """Grid lines from start to end, through all edges, with the finest cells next to the edges.

    Away from the edges the cells grow by the factor `growth` up to `largest`. A model whose
    absorbing layer needs equal cells can then append cells of `largest` (via3d).
    """
    if not (finest > 0 and growth >= 1):  # the cells might never reach the end of the box
        raise ValueError("the finest cell must be above 0 and the growth factor at least 1")
    if largest < finest:
        raise ValueError("the largest cell must not be smaller than the finest")
    edges = sorted(edge for edge in edges if start < edge < end)
    if not edges:
        raise ValueError("there is no edge inside the box to refine the grid around")

    def offsets(length):
        return _offsets(length, finest, growth, largest)

    pieces = [edges[0] - offsets(edges[0] - start)[::-1]]
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        half = (right - left) / 2  # fine at both ends, coarsest in the middle
        pieces += [left + offsets(half), right - offsets(half)[::-1]]
    pieces.append(edges[-1] + offsets(end - edges[-1]))

    lines = np.concatenate(pieces)
    distinct = np.diff(lines, prepend=-np.inf) > 1e-6 * finest  # neighboring pieces share a line
    return lines[distinct]


def make_grid(section, finest=None, growth=1.2):
    """Grid for a cross-section.

    The field changes fastest at the edges of the conductors, so the cells are smallest there, at
    most `finest` wide, and grow by the factor `growth` from one cell to the next away from them.
    By default, `finest` is a tenth of the smallest dimension of the geometry.
    """
    box = section.box
    x_edges = {x for signal in section.signals for x in (signal.x0, signal.x1)}
    y_edges = {y for signal in section.signals for y in (signal.y0, signal.y1)}
    y_edges |= {y for layer in section.layers for y in (layer.y0, layer.y1)}
    if finest is None:
        finest = min(*_gaps(x_edges | {box.x0, box.x1}), *_gaps(y_edges | {box.y0, box.y1})) / 10
    return Grid(
        graded_lines(x_edges, box.x0, box.x1, finest, growth),
        graded_lines(y_edges, box.y0, box.y1, finest, growth),
    )


def _gaps(positions):
    """Distances between neighboring positions, without those that are only rounding errors."""
    gaps = np.diff(sorted(positions))
    return gaps[gaps > 1e-9 * gaps.max()]
