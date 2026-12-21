"""An animation of a pulse at the through via, without and with return vias (Phase 6).

The model is the via of Phase 4 (via3d.via_case_model, design log D-032 and D-033): a pulse comes in
on the L1 trace, passes the via and leaves on L6. It runs on the C++ CPU solver, once without and
once with the two return vias, and both runs are read at the same times. Three things differ from
the runs of Phase 4. The absorbing layer at the end of x starts at X_CORE = 6 mm instead of 2.5 mm,
so that the wave between the planes can be seen spreading. The planes of the ports are closer
together, which only shortens the lines. The run is in single precision. The cells are the coarsest
of Phase 4, 80 um: this is a picture, no result of Phase 4 comes from it.

What is shown is Ey, the field from plane to plane. The current of the via launches a wave between
the planes whose E points straight across from one plane to the other. Two cuts show it:

- the side view, x = 0: along both traces and through the axis of the via, heights drawn larger;
- the top view, halfway between L2 and L4: the wave leaves the via as a ring.

Ey is linear in the source, so it is given for a pulse whose largest voltage on L1 is 1 V. The
color scale is linear, the same in all panels and frames, and ends at LIMIT. Stronger fields are
clipped: between L1 and L2 the pulse itself has about 1 V / 0.092 mm = 11 V/mm, and close to the via
the wave between the planes is also beyond the end of the scale. The side view shows the cells of
the grid, the top view values interpolated between the grid points. L3 has no copper in this model.

The script writes figures/phase6_via_field.gif, one of its frames, figures/phase6_via_field.png, and
results/phase6/via_field_80um.csv. The table holds how strong the wave is close to the via, and two
measures of how much weaker it is with return vias: the largest |Ey| at RING from the via in the top
view, on both sides along the traces and across them (strengths), and the part of the pulse's energy
that S of Phase 4 says is lost between the planes (energy_lost).

Usage: uv run --no-sync python analysis/phase6_animation.py [--cells UM]

--cells runs another grid, for example 56.6. It writes only the table of that grid, no figure.
"""

import argparse
import time
from dataclasses import dataclass

import numpy as np
from output import FIGURES, RESULTS, plt, write_csv
from phase4_via import (
    BAND,
    BOARD,
    LINE,
    MM,
    VIA_FINEST,
    measured_gap,
    read_columns,
    read_s,
    short_name,
)
from PIL import Image

from pcbfield import line3d, stackup, via3d
from pcbfield.fdtd_compiled import CompiledFdtd
from pcbfield.signals import gaussian_pulse, spectrum

X_CORE = 6 * MM
PORT_SPACING = 0.5 * MM
PS = 1e-12
START = 88 * PS  # the first frame, after the source starts: the front of the pulse is at the via
INTERVAL = 2.5 * PS  # between two frames
FRAMES = 50
STILL = 25  # the frame of the PNG
LIMIT = 0.3  # V/mm, the ends of the color scale
RING = 4 * MM

VIEW_Z = 5.0  # mm, both views show z from minus this to this
VIEW_X = 3.8  # mm, the same for x in the top view
VIEW_Y = 1.25  # mm, the side view shows heights from minus this to this
STRETCH = 2.5  # of the heights in the side view
SIZE = (9.0, 7.6)  # inches at 100 dpi, so 900 pixels wide
FRAME_TIME, LAST_FRAME_TIME = 90, 1800  # ms
COPPER = "#3c3c3c"
COLORS = 64  # of the color map; with 128 the GIF is 4.9 MB
COLOR_MAP = plt.get_cmap("RdBu_r", COLORS)
TITLES = {
    False: "Without return vias:\na wave spreads between the planes",
    True: "With two return vias:\nthe wave is about half as strong",
}


@dataclass(frozen=True)
class Movie:
    """Ey of one run in the two cuts, one entry per frame, in V/mm for a pulse of 1 V."""

    via: via3d.ViaModel
    side: np.ndarray  # [frame, j, k]: x = 0, at y_(j + 1/2) and z_k
    top: np.ndarray  # [frame, i, k]: at x_i and z_k
    times: np.ndarray  # [frame]: in s, from the first frame


def run(board, return_vias, start=START, interval=INTERVAL, frames=FRAMES, finest=VIA_FINEST):
    """The solver run of one case, stopped at every frame to read Ey."""
    via, _, _ = via3d.via_case_model(
        board,
        LINE,
        BAND,
        finest=finest,
        return_vias=return_vias,
        gap=measured_gap(),
        excite=0,
        spacing=PORT_SPACING,
        x_core=X_CORE,
    )
    dt = via.model.dt
    row = cut_row(via)
    solver = CompiledFdtd(via.model, "cpu", np.float32)
    clock = time.perf_counter()
    side, top = [], []
    done = 0
    for frame in range(frames):
        until = round((start + frame * interval) / dt)
        solver.run(until - done)
        done = until
        ey = solver.field("Ey")
        side.append(ey[0, :-1, :].copy())  # the last entry along y lies outside the grid
        top.append(ey[:, row, :].copy())
    # The outermost plane of the ports on L1. Both peaks of the pulse pass it before a reflection
    # from the via returns.
    volts = np.max(np.abs(solver.probe("F.top.V0")))
    print(
        f"return vias {return_vias}: {np.prod(via.model.shape)} points, dt {dt:.4g} s, "
        f"{done} steps in {time.perf_counter() - clock:.0f} s, pulse {volts:.4g} V"
    )
    scale = MM / volts  # V/m to V/mm, and the pulse to 1 V
    return Movie(via, np.array(side) * scale, np.array(top) * scale, np.arange(frames) * interval)


# ---- the cuts ------------------------------------------------------------------------------------


def layer_middle(via, name):
    (layer,) = [entry for entry in via.layers if entry.layer.name == name]
    return (layer.y0 + layer.y1) / 2


def cut_height(via):
    """Halfway between L2 and L4."""
    return (layer_middle(via, "L2") + layer_middle(via, "L4")) / 2


def cut_row(via):
    """The row j of Ey, at y_(j + 1/2), in the cell that holds cut_height."""
    return int(np.searchsorted(via.model.lines[1], cut_height(via))) - 1


def copper_in_cut(via, trace_width, axis, value):
    """The copper of the model where it meets the plane x = value (axis 0) or y = value (axis 1).

    Rectangles ((across0, across1), (z0, z1)) in m, where across is y or x. They come from the
    boxes that the model itself is built from.
    """
    across = 1 - axis
    return [
        (box[across], box[2])
        for box in via3d.copper_boxes(via.layers, trace_width, via.return_vias)
        if box[axis][0] <= value <= box[axis][1]
    ]


# ---- the pictures --------------------------------------------------------------------------------


def draw_copper(axis, rectangles, **style):
    """Rectangles of copper_in_cut; copper without an end goes on to beyond the picture."""
    for across, along in rectangles:
        (y0, y1), (z0, z1) = (np.clip(pair, -0.1, 0.1) / MM for pair in (across, along))
        axis.add_patch(plt.Rectangle((z0, y0), z1 - z0, y1 - y0, **style))


def mirrored(field):
    """A field of the half model at x >= 0 on both sides of its magnetic wall: Ey is even in x."""
    return np.concatenate([field[:0:-1], field])


def edges_between(points):
    """Edges of the cells around the grid points, for pcolormesh."""
    middles = (points[:-1] + points[1:]) / 2
    return np.concatenate([points[:1], middles, points[-1:]])


def draw_side(axis, movie, trace_width):
    """The side view of the first frame; returns the picture of the field."""
    via = movie.via
    _, y, z = (line / MM for line in via.model.lines)
    colors = {"cmap": COLOR_MAP, "vmin": -LIMIT, "vmax": LIMIT}
    field = axis.pcolormesh(edges_between(z), y, movie.side[0], **colors)
    draw_copper(axis, copper_in_cut(via, trace_width, 0, 0.0), color=COPPER, linewidth=0)
    axis.set(xlim=(-VIEW_Z, VIEW_Z), ylim=(-VIEW_Y, VIEW_Y), aspect=STRETCH)
    axis.set_title(f"Side view through the traces (heights x {STRETCH:g})", fontsize=9)
    layers = axis.secondary_yaxis("right")
    names = ("L1", "L2", "L4", "L5", "L6")
    layers.set_yticks([layer_middle(via, name) / MM for name in names], names, fontsize=8)
    layers.tick_params(length=2, pad=2)
    return field


def draw_top(axis, movie, trace_width):
    """The top view of the first frame; returns the picture of the field."""
    via = movie.via
    x, _, z = (line / MM for line in via.model.lines)
    colors = {"cmap": COLOR_MAP, "vmin": -LIMIT, "vmax": LIMIT}
    both = np.concatenate([-x[:0:-1], x])
    field = axis.pcolormesh(z, both, mirrored(movie.top[0]), shading="gouraud", **colors)
    traces = [
        rectangle
        for name in ("L1", "L6")
        for rectangle in copper_in_cut(via, trace_width, 1, layer_middle(via, name))
        if np.isinf(rectangle[1]).any()  # the traces run out of the model, the pads do not
    ]
    draw_copper(axis, traces, fill=False, edgecolor=COPPER, linewidth=0.6, linestyle=":")
    vias = copper_in_cut(via, trace_width, 1, cut_height(via))
    vias += [((-high, -low), along) for (low, high), along in vias if low > 0]  # at x < 0
    draw_copper(axis, vias, color=COPPER, linewidth=0)
    box = {"facecolor": "white", "alpha": 0.7, "linewidth": 0, "pad": 1}
    label = {"fontsize": 8, "color": "black", "va": "center", "bbox": box}
    axis.text(-VIEW_Z + 0.15, 0.45, "L1 trace above", **label)
    axis.text(VIEW_Z - 0.15, 0.45, "L6 trace below", ha="right", **label)
    if via.return_vias:
        axis.text(0.3, via3d.RETURN_X / MM + 0.15, "return via", **label)
        axis.text(0.3, -via3d.RETURN_X / MM - 0.15, "return via", **label)
    axis.set(xlim=(-VIEW_Z, VIEW_Z), ylim=(-VIEW_X, VIEW_X), aspect="equal")
    axis.set_title("Top view, halfway between planes L2 and L4", fontsize=9)
    axis.set_xlabel("z in mm, along the traces")
    return field


def freeze_layout(figure):
    """Let matplotlib arrange the figure, then keep everything where it is.

    The constrained layout moves the axes a little at every drawing until it settles, about 12
    drawings here. In an animation the whole figure would creep.
    """
    for _ in range(20):
        figure.canvas.draw()
    figure.set_layout_engine("none")


def pictures(movies, trace_width):
    """Every frame as an image: the cases side by side, the side view above the top view."""
    figure, axes = plt.subplots(
        2, 2, figsize=SIZE, dpi=100, sharex=True, height_ratios=(VIEW_Y * STRETCH, VIEW_X)
    )
    fields = []
    for column, movie in enumerate(movies):
        for axis, draw in zip(axes[:, column], (draw_side, draw_top), strict=True):
            axis.grid(False)
            fields.append(draw(axis, movie, trace_width))
        axes[0, column].annotate(
            TITLES[movie.via.return_vias],
            (0.5, 1.13),
            xycoords="axes fraction",
            ha="center",
            fontsize=11,
            fontweight="bold",
        )
    axes[0, 0].set_ylabel("height in mm")
    axes[1, 0].set_ylabel("x in mm")
    bar = figure.colorbar(fields[0], ax=axes, location="bottom", aspect=50, extend="both")
    bar.set_label(
        f"vertical field Ey in V/mm for a pulse of 1 V on L1 (red: up, blue: down; "
        f"colors end at ±{LIMIT} V/mm)"
    )
    # All letters of a monospace font are equally wide, so only the digits change.
    clock = figure.suptitle("time", fontsize=12, fontfamily="monospace")
    freeze_layout(figure)

    images = []
    for frame, now in enumerate(movies[0].times):
        data = [
            part for movie in movies for part in (movie.side[frame], mirrored(movie.top[frame]))
        ]
        for field, values in zip(fields, data, strict=True):
            field.set_array(values)
        clock.set_text(f"time {now / PS:5.1f} ps")
        figure.canvas.draw()
        images.append(Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[:, :, :3].copy()))
    plt.close(figure)
    return images


def palette():
    """The colors of the GIF: the color map, and as many grays for the copper and the text."""
    colors = 255 * COLOR_MAP(np.arange(COLORS))[:, :3]
    grays = np.linspace(0, 255, COLORS)[:, None].repeat(3, axis=1)
    return np.concatenate([colors, grays]).round().astype(np.uint8)


def to_gif_colors(image):
    """The image with each pixel in the nearest color of the palette.

    Pillow can do this too, but it only takes an approximately nearest color, which turned the
    white background gray, and its dithering would put dots into the field.
    """
    pixels = np.asarray(image).astype(np.int32)
    codes = pixels @ [256 * 256, 256, 1]  # each color as one number, so that np.unique is fast
    different, places = np.unique(codes, return_inverse=True)
    rgb = np.stack([different // 65536, different // 256 % 256, different % 256], axis=1)
    distances = np.sum((rgb[:, None, :] - palette().astype(np.int32)) ** 2, axis=2)
    nearest = np.argmin(distances, axis=1).astype(np.uint8)
    result = Image.fromarray(nearest[places].reshape(codes.shape))
    result.putpalette(palette().tobytes())
    return result


def write(images, folder=FIGURES, still=STILL):
    images[still].save(folder / "phase6_via_field.png", optimize=True)
    frames = [to_gif_colors(image) for image in images]
    path = folder / "phase6_via_field.gif"
    durations = [FRAME_TIME] * (len(frames) - 1) + [LAST_FRAME_TIME]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB, {len(frames)} frames) and its PNG")


def rays(movie):
    """Ey in the top view along three lines that start at the axis of the via.

    Returns {place: (distances in mm, Ey by frame and distance)}, up to VIEW_Z from the via. The
    third line runs across the traces and through the return via.
    """
    x, _, z = (line / MM for line in movie.via.model.lines)
    lines = {
        "along the traces, side of L1": (-z, movie.top[:, 0, :]),
        "along the traces, side of L6": (z, movie.top[:, 0, :]),
        "across the traces": (x, movie.top[:, :, movie.via.axis]),
    }
    found = {}
    for place, (distance, ey) in lines.items():
        near = (distance > 0) & (distance < VIEW_Z)
        found[place] = distance[near], ey[:, near]
    return found


def strengths(movie):
    """How strong the wave between the planes is: rows (quantity, place, value, unit).

    For each line of rays: the largest |Ey| over all frames at the grid point nearest to RING, the
    largest |Ey| anywhere, and the distance up to which |Ey| is beyond the end of the color scale (0
    if it is nowhere). The last two are given for the frame of the still image too.
    """
    rows = []
    for place, (distance, ey) in rays(movie).items():
        size = np.abs(ey)
        nearest = np.argmin(np.abs(distance - RING / MM))
        rows.append(
            (f"peak at {distance[nearest]:.2f} mm", place, np.max(size[:, nearest]), "V/mm")
        )
        for name, frames in (("animation", size), ("still image", size[STILL : STILL + 1])):
            clipped = np.max(np.where(frames > LIMIT, distance, 0))
            rows.append((f"largest |Ey|, {name}", place, np.max(frames), "V/mm"))
            rows.append((f"clipped up to, {name}", place, clipped, "mm"))
    return rows


def pulse_energy():
    """The energy spectrum of the pulse of the source over BAND, and the part of it inside BAND."""
    dt = 0.1 * PS
    pulse = gaussian_pulse(dt, line3d.pulse_steps(dt), line3d.SOURCE_BANDWIDTH)
    weights = np.abs(spectrum(pulse, dt, BAND)) ** 2
    # The sum over negative frequencies is the same, hence the 2 (Parseval).
    in_band = 2 * np.sum(weights) * (BAND[1] - BAND[0]) / (np.sum(pulse**2) * dt)
    return weights, in_band


def energy_lost(return_vias):
    """The part of the pulse's energy, 0.25 to 20 GHz, that goes between the planes.

    The lost power of the published S of Phase 4 (cells of 20 um), averaged over the band with the
    energy spectrum of the pulse as the weight. Also returned: the part of the pulse's energy that
    lies in this band.
    """
    name = short_name(return_vias)
    s = read_s(read_columns(f"via_converge_{name}_frequencies.csv"), name)
    weights, in_band = pulse_energy()
    return np.sum(weights * via3d.plane_pair_power(s)) / np.sum(weights), in_band


def write_strengths(movies, cells):
    """results/phase6/via_field_<cells>um.csv, for both cases."""
    rows = []
    strongest = BAND[np.argmax(pulse_energy()[0])] / 1e9
    for movie in movies:
        vias = "with" if movie.via.return_vias else "without"
        lost, in_band = energy_lost(movie.via.return_vias)
        found = [
            *strengths(movie),
            ("energy lost between the planes, from S of Phase 4", "", 100 * lost, "%"),
            ("part of the pulse's energy in the band of S", "", 100 * in_band, "%"),
            ("frequency at which the spectrum of the pulse is largest", "", strongest, "GHz"),
        ]
        rows += [[vias, *row[:2], f"{row[2]:.3f}", row[3]] for row in found]
    header = ["return_vias", "quantity", "place", "value", "unit"]
    write_csv(RESULTS / "phase6" / f"via_field_{cells:g}um.csv", header, rows)


def main():
    parser = argparse.ArgumentParser()
    usual = round(VIA_FINEST / MM * 1000, 1)
    parser.add_argument(
        "--cells", type=float, default=usual, help="smallest cells in um; others draw no figure"
    )
    cells = parser.parse_args().cells
    board = stackup.load_stackup(BOARD)
    movies = [run(board, vias, finest=cells * 1e-6) for vias in (False, True)]
    write_strengths(movies, cells)
    if cells == usual:
        write(pictures(movies, board.line(LINE).width))


if __name__ == "__main__":
    main()
