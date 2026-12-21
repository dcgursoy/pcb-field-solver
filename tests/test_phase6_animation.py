"""Tests of analysis/phase6_animation.py: the copper it draws, and the whole script on few steps."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MM = 1e-3
TITLES, PANELS, COLOR_BAR = 24, 80, 700  # rows of pixels where these parts of the picture begin


@pytest.fixture
def animation(cuda_module, monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "analysis")  # the script imports its neighbors
    path = ROOT / "analysis" / "phase6_animation.py"
    spec = importlib.util.spec_from_file_location("phase6_animation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def movies(animation):
    """Both cases, two frames each, after 15 and 30 steps: the pulse has only started."""
    board = animation.stackup.load_stackup(animation.BOARD)
    ps = animation.PS
    return [animation.run(board, vias, 1 * ps, 1 * ps, frames=2) for vias in (False, True)]


def test_the_script_on_a_few_steps(animation, movies, tmp_path):
    """The copper of both cuts, the shapes of the fields, and the two files."""
    none, both = movies
    x, y, z = none.via.model.lines
    for movie in movies:
        assert movie.side.shape == (2, len(y) - 1, len(z))
        assert movie.top.shape == (2, len(x), len(z))
        assert np.max(np.abs(movie.side)) > 0
        # The top view lies in the open space between L2 (0.583 mm) and L4 (-0.188 mm).
        j = animation.cut_row(movie.via)
        assert y[j] < (0.583 - 0.188) / 2 * MM < y[j + 1]
        # The side view cuts both traces, the barrel, two pads and the two halves of three planes.
        side = animation.copper_in_cut(movie.via, 0.144 * MM, axis=0, value=0.0)
        assert len(side) == 2 + 1 + 2 + 6
        ends = [along for _, along in side]
        assert ends.count((-np.inf, pytest.approx(-0.4 * MM))) == 3  # to the edge of the antipad
        assert ends.count((pytest.approx(0.4 * MM), np.inf)) == 3

    # The top view cuts the signal via and, at x = 1 mm, the return via.
    def in_top_view(movie):
        height = animation.cut_height(movie.via)
        return animation.copper_in_cut(movie.via, 0.144 * MM, axis=1, value=height)

    barrel = pytest.approx((-0.125 * MM, 0.125 * MM))
    return_barrel = pytest.approx((0.875 * MM, 1.125 * MM))
    assert in_top_view(none) == [(barrel, barrel)]
    assert in_top_view(both) == [(barrel, barrel), (return_barrel, barrel)]

    images = animation.pictures(movies, 0.144 * MM)
    first, second = (np.asarray(image) for image in images)
    assert not np.array_equal(first[:TITLES], second[:TITLES])  # the time
    np.testing.assert_array_equal(first[TITLES:PANELS], second[TITLES:PANELS])  # the bold titles
    np.testing.assert_array_equal(first[COLOR_BAR:], second[COLOR_BAR:])

    animation.write(images, tmp_path, still=1)
    with Image.open(tmp_path / "phase6_via_field.gif") as gif:
        assert (gif.n_frames, gif.size[0], gif.info["loop"]) == (2, 900, 0)
        assert gif.info["duration"] == animation.FRAME_TIME
        gif.seek(1)
        assert gif.info["duration"] == animation.LAST_FRAME_TIME
    with Image.open(tmp_path / "phase6_via_field.png") as still:
        assert still.size[0] == 900


def test_the_colors_of_the_field_are_in_the_gif(animation):
    """Colors of the color map and white stay what they are; another one goes to its neighbor."""
    colors = (255 * animation.COLOR_MAP(np.arange(animation.COLORS))[:, :3]).round()
    pixels = np.concatenate([colors, [[255, 255, 255]], [[61, 60, 60]]]).astype(np.uint8)[None]
    image = np.asarray(animation.to_gif_colors(Image.fromarray(pixels)).convert("RGB"))
    np.testing.assert_array_equal(image[0, :-1], pixels[0, :-1])
    assert np.max(np.abs(image[0, -1].astype(int) - 60)) <= 2  # the grays are 4 apart


def test_the_wave_loses_less_with_return_vias(animation):
    """energy_lost lies within the lost power of S over the band: 0 to 46 % and 0 to 18 %."""
    (without, in_band), (with_vias, _) = (animation.energy_lost(vias) for vias in (False, True))
    assert 0 < 3 * with_vias < without < 0.46
    assert with_vias < 0.183
    assert 0.8 < in_band < 1  # the pulse goes a little beyond 20 GHz


def test_the_strength_near_the_via(animation, movies):
    """strengths on a made-up field that falls linearly to 0 in 5 mm, with other sizes on each side.

    The first frame is at most 0.2 V/mm, and 0 across the traces. The second reaches 0.5 V/mm on
    the side of L6, 0.6 on the side of L1 and 0.4 across the traces.
    """
    movie = movies[0]
    x, _, z = (line / MM for line in movie.via.model.lines)
    movie.top[0] = 0.2 * (1 - np.abs(z) / 5)
    movie.top[1] = -np.where(z > 0, 0.5, 0.6) * (1 - np.abs(z) / 5)
    movie.top[0, :, movie.via.axis] = 0
    movie.top[1, :, movie.via.axis] = 0.4 * (1 - x / 5)
    animation.STILL = 0
    found = {(quantity, place): value for quantity, place, value, _ in animation.strengths(movie)}
    places = ("along the traces, side of L1", "along the traces, side of L6", "across the traces")
    assert {place for _, place in found} == set(places)

    def values(start):
        return [
            v
            for place in places
            for (q, p), v in found.items()
            if q.startswith(start) and p == place
        ]

    assert values("peak at") == pytest.approx([0.12, 0.1, 0.08], abs=0.01)  # at 4 mm
    assert values("largest |Ey|, animation") == pytest.approx([0.6, 0.5, 0.4], abs=0.015)
    assert values("clipped up to, animation") == pytest.approx([2.5, 2, 1.25], abs=0.15)
    assert values("largest |Ey|, still") == pytest.approx([0.2, 0.2, 0], abs=0.01)
    assert values("clipped up to, still") == [0, 0, 0]
