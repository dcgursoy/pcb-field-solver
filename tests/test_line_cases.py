"""Runs of line models with a known answer (Phase 3), small enough for every check.

They run on the C++ CPU solver in double precision, which needs the compiled module (conftest).
"""

from types import SimpleNamespace

import numpy as np
import pytest

from pcbfield import line3d, line_cases
from pcbfield.cross_section import microstrip, stripline
from pcbfield.fdtd_compiled import CompiledFdtd
from pcbfield.impedance import line_from_capacitance, mode_capacitances

MM = 1e-3
FREQUENCIES = np.arange(1, 20.001, 0.25) * 1e9  # the band of Phase 3
STRIPLINE = stripline(0.2 * MM, 0.6 * MM, 0.035 * MM, 4.2, margin=3)  # case SL of the design
# Case MS of the design, with the width of analysis/phase3_source_weights.py
MICROSTRIP = microstrip(0.15 * MM, 0.092 * MM, 0.070 * MM, 4.2, margin=10, walls="ground")
FAR = 8 * MM  # gap from the source to planes that the near field of the source no longer reaches
FINEST = 0.04 * MM  # half the cells of the validation, which uses 0.02 mm
CAP = 30000  # steps, well above the stop of the run below


def cpu_float64(model):
    return CompiledFdtd(model, "cpu", np.float64)


def short_model(section):
    """A model of the section 21 cells long, enough for source_gap and box_mode_decay."""
    return line3d.extrude(section, 21, finest=FINEST, f_max=FREQUENCIES[-1], symmetry="even")


def measured_microstrip(margin):
    """The microstrip of D-017 in a box `margin` heights away."""
    return microstrip(0.15 * MM, 0.092 * MM, 0.070 * MM, 4.2, margin=margin, walls="ground")


def test_uniform_stripline_matches_laplace_on_the_same_grid(cuda_module):
    """Small T1: a stripline is one dielectric, so its line mode is exactly that of Laplace.

    The grid across the line is the same in both, and so are their equations across it (design
    log, D-015). The fit of the port removes the steps along z (D-013), so Zc must equal Z of
    Laplace on that grid and the corrected eps_eff must equal eps_r, up to the rounding of the run
    and the end of its record. Residuals this small are consistent with one wave pair; on this line
    the static pattern is an exact mode (D-015). |B/A| is what comes back from the far absorbing
    layer, at the reference plane, the first one.

    The limits are 1000 times tighter than those of T1, and they must also hold when the record is
    twice as long: the result must not depend on where the run stops (design log, B-014).
    """
    run = line_cases.uniform_line(cpu_float64, STRIPLINE, FREQUENCIES, finest=FINEST, cap=CAP)
    assert run.line_model.symmetry == "even"  # a half model, the trace on the magnetic wall
    (c, c_air), *_ = mode_capacitances(STRIPLINE, run.line_model.full_grid)
    same_grid = line_from_capacitance(c, c_air)

    def check(fit):
        assert np.max(abs(fit.zc / same_grid.z0 - 1)) <= 1e-7
        assert np.max(abs(fit.zc.imag / fit.zc.real)) <= 1e-7
        assert np.max(abs(fit.eps_eff_corrected / 4.2 - 1)) <= 1e-7
        assert np.max(fit.residual_v) <= 1e-7
        assert np.max(fit.residual_i) <= 1e-7
        assert 20 * np.log10(np.max(abs(fit.reflection))) <= -60

    (fit,) = run.fits
    check(fit)
    voltage, _ = line3d.port_spectra(run.solver, run.line_model, run.ports[0], FREQUENCIES)
    # A + B is V at the reference plane, so A is V of the first plane within |B/A|.
    np.testing.assert_allclose(fit.forward, voltage[0], rtol=1e-3)

    run.solver.run(run.steps)
    check(line_cases.fit_line(run.solver, run.line_model, run.ports[0], FREQUENCIES))


def fit_again(run):
    """The fits of all ports of a run, on the records so far."""
    return [line_cases.fit_line(run.solver, run.line_model, p, FREQUENCIES) for p in run.ports]


def test_uniform_microstrip_static_limit_and_plane_position(cuda_module):
    """Small T7 and T8 on a microstrip, with the default source and gap (design log, D-017).

    T7: at low frequencies the line tends to the static one, so a + b f^2 fitted from 1 to 4 GHz
    must give at f = 0 the Zc and eps_eff of Laplace on the same grid. T8: planes that start the
    default gap after the source must give the Zc and corrected eps_eff of planes 8 mm after it, at
    every frequency of the band, 1 GHz included. A small residual alone would not show this (D-013).

    Measured: T7 2.0e-6 (Zc) and 3.8e-6 (eps_eff); the limit 1e-5 is 20 times tighter than T7's.
    T8 1.4e-4 at 19.75 GHz, against T8's limit 3e-4. Both must hold on a record twice as long.
    """
    gaps = (line_cases.source_gap(short_model(MICROSTRIP)), FAR)
    assert gaps[0] == 1 * MM
    run = line_cases.uniform_line(
        cpu_float64, MICROSTRIP, FREQUENCIES, finest=FINEST, cap=CAP, gaps=gaps
    )
    (c, c_air), *_ = mode_capacitances(MICROSTRIP, run.line_model.full_grid)
    same_grid = line_from_capacitance(c, c_air)

    def check(near, far):
        zc = line_cases.static_limit(FREQUENCIES, near.zc)
        eps_eff = line_cases.static_limit(FREQUENCIES, near.eps_eff_corrected)
        assert abs(zc / same_grid.z0 - 1) <= 1e-5
        assert abs(eps_eff / same_grid.eps_eff - 1) <= 1e-5
        assert np.max(line_cases.plane_position_error(near, far)) <= 3e-4
        assert near.valid.all() and far.valid.all()
        assert 20 * np.log10(np.max(abs(near.reflection))) <= -60

    check(*run.fits)
    run.solver.run(run.steps)
    check(*fit_again(run))


def test_field_weights_leave_a_near_field_on_a_microstrip(cuda_module):
    """With w = E of the static field with the dielectric, 1 mm from the source is too close.

    The reason the default is weights="current" (design log, D-017). The difference to planes 8 mm
    away is largest at the bottom of the band, 6.4e-3 at 1 GHz, 20 times T8's limit. This also
    shows that the T8 measure sees a near field that the residuals of the fit (below 1e-3) do not.
    """
    gaps = (1 * MM, FAR)
    run = line_cases.uniform_line(
        cpu_float64, MICROSTRIP, FREQUENCIES, finest=FINEST, cap=CAP, gaps=gaps, weights="field"
    )
    difference = line_cases.plane_position_error(*run.fits)
    assert np.max(difference) > 3e-3
    assert np.argmax(difference) == 0
    assert all(fit.valid.all() for fit in run.fits)


def test_plane_position_error_is_the_larger_of_zc_and_eps_eff():
    reference = SimpleNamespace(zc=np.array([50.0, 50.0]), eps_eff_corrected=np.array([3.0, 3.0]))
    fit = SimpleNamespace(
        zc=np.array([50.0 * (1 + 2e-4), 50.0 * (1 - 1e-4)]),
        eps_eff_corrected=np.array([3.0 * (1 - 1e-4), 3.0 * (1 - 5e-4)]),
    )
    error = line_cases.plane_position_error(fit, reference)
    np.testing.assert_allclose(error, [2e-4, 5e-4], rtol=1e-9)


def test_static_limit_fits_a_plus_b_f_squared_below_4_ghz():
    """Exact for a + b f^2 up to 4 GHz; values above 4 GHz do not count."""
    f = FREQUENCIES
    values = (50 + 1j) + 0.3 * (f / 1e9) ** 2 + np.where(f > 4e9, 7.0, 0.0)
    assert abs(line_cases.static_limit(f, values) - (50 + 1j)) <= 1e-12


@pytest.mark.parametrize("gaps", [(2 * MM, 0.5 * MM), (0.5 * MM, 2 * MM)])
def test_uniform_line_layout(gaps):
    """The source 10 cells after the absorbing layer, each port its gap after it, the weights given.

    Without a run. The gaps and the weights are what the comparison of the sources on a microstrip
    varies, so each must reach the model. The far absorbing layer follows the last plane of all,
    which belongs to the first port in one case and to the second in the other.
    """
    line_model, ports = line_cases.uniform_line_model(
        STRIPLINE, FREQUENCIES, finest=FINEST, gaps=gaps, weights="field"
    )
    model = line_model.model
    source = line_cases.PML_CELLS + line_cases.GAP_CELLS
    assert all(np.all(s.points.k == source) for s in model.sources)
    assert len(ports) == 2
    for n, (gap, port) in enumerate(zip(gaps, ports, strict=True)):
        assert port.name == f"port{n}"
        first = source + round(gap / line3d.DZ)
        spacing = port.planes[1] - port.planes[0]
        assert port.planes == tuple(first + spacing * p for p in range(line_cases.PLANES))
        assert all(np.all(model.probes[f"port{n}.V{p}"].k == k) for p, k in enumerate(port.planes))
    farthest = max(port.planes[-1] for port in ports)
    assert model.cells[2] == farthest + line_cases.GAP_CELLS + line_cases.PML_CELLS

    reference = line3d.extrude(
        STRIPLINE, model.cells[2], finest=FINEST, f_max=FREQUENCIES[-1], symmetry="even"
    )
    line3d.add_mode_source(reference, source, weights="field")
    for ours, theirs in zip(model.sources, reference.model.sources, strict=True):
        assert ours.points.field == theirs.points.field
        np.testing.assert_array_equal(ours.points.weights, theirs.points.weights)


def test_measured_source_gaps_belong_to_the_boxes_of_d017():
    """The decay rates of MEASURED_SOURCE_GAPS are those of the boxes they were measured in.

    The microstrip of analysis/phase3_source_weights.py at 10 and 15 heights, rounded down to
    0.1 /m, so that each box gets its own gap. The gaps are the smallest that met T8 there
    (results/phase3/source_weights.csv): 1 mm and 2 mm.
    """
    for (rate, gap), margin, expected in zip(
        line_cases.MEASURED_SOURCE_GAPS, (10, 15), (1 * MM, 2 * MM), strict=True
    ):
        decay = line_cases.box_mode_decay(short_model(measured_microstrip(margin)))
        assert rate <= decay < rate + 0.1
        assert gap == expected


def test_source_gap_uses_only_measured_gaps():
    """1 mm on a homogeneous line and in the box of D-017, 2 mm at 15 heights, none at 20.

    A model in the 15 h box (test T10) must not get the 1 mm of the 10 h box: there 1 mm leaves
    3.02e-4, above T8's limit. Without gaps, uniform_line_model uses source_gap.
    """
    assert line_cases.source_gap(short_model(STRIPLINE)) == line_cases.SOURCE_TO_PLANES
    assert line_cases.source_gap(short_model(measured_microstrip(10))) == 1 * MM
    assert line_cases.source_gap(short_model(measured_microstrip(15))) == 2 * MM
    with pytest.raises(ValueError, match="no measured source gap"):
        line_cases.source_gap(short_model(measured_microstrip(20)))

    _, (port,) = line_cases.uniform_line_model(measured_microstrip(15), FREQUENCIES, finest=FINEST)
    source = line_cases.PML_CELLS + line_cases.GAP_CELLS
    assert port.planes[0] == source + round(2 * MM / line3d.DZ)


def test_a_run_that_is_not_quiet_at_the_cap_raises(cuda_module):
    """After 2000 steps the pulse is still on the line: the run must not end without notice."""
    with pytest.raises(RuntimeError, match="not quiet after 2000 steps"):
        line_cases.uniform_line(cpu_float64, STRIPLINE, FREQUENCIES, finest=FINEST, cap=2000)


def test_uniform_line_needs_a_single_trace():
    pair = stripline(0.15 * MM, 0.771 * MM, 0.035 * MM, 4.2, spacing=0.2 * MM, margin=2)
    with pytest.raises(ValueError, match="single trace"):
        line_cases.uniform_line(cpu_float64, pair, FREQUENCIES, finest=FINEST, cap=CAP)
