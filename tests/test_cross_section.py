import pytest

from pcbfield.cross_section import CrossSection, Layer, Rect, microstrip, stripline

BOX = Rect(0, 10, 0, 10)


def test_traces_are_where_they_should_be():
    assert microstrip(1, 2, 0.5, 4.2).signals == (Rect(-0.5, 0.5, 2, 2.5),)
    pair = (Rect(-2.5, -1.5, 2, 2.5), Rect(1.5, 2.5, 2, 2.5))
    assert microstrip(1, 2, 0.5, 4.2, spacing=3).signals == pair
    centered_pair = (Rect(-2.5, -1.5, 0.75, 1.25), Rect(1.5, 2.5, 0.75, 1.25))
    assert stripline(1, 2, 0.5, 4.2, spacing=3).signals == centered_pair


def test_layer_with_swapped_heights_is_rejected():
    with pytest.raises(ValueError, match="y0 < y1"):
        CrossSection(BOX, (Rect(4, 6, 3, 4),), (Layer(3, 0, 4.2),))


def test_overlapping_layers_are_rejected_but_rounding_errors_are_not():
    with pytest.raises(ValueError, match="overlap"):
        CrossSection(BOX, (), (Layer(2.9, 5, 3.0), Layer(0, 3, 4.2)))
    CrossSection(BOX, (), (Layer(0, 0.1 + 0.2, 4.2), Layer(0.3, 5, 3.0)))


def test_trace_outside_the_box_is_rejected():
    with pytest.raises(ValueError, match="inside the box"):
        CrossSection(BOX, (Rect(8, 11, 3, 4),), ())
