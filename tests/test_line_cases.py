"""Runs of line models with a known answer (Phase 3), small enough for every check.

They run on the C++ CPU solver in double precision, which needs the compiled module (conftest).
"""

from types import SimpleNamespace

import numpy as np
import pytest

from pcbfield import line3d, line_cases
from pcbfield.cross_section import microstrip, stripline
from pcbfield.fdtd_compiled import CompiledFdtd
from pcbfield.fdtd_theory import lossy_permittivity, yee_line_wavenumber
from pcbfield.formulas import microstrip_dispersion_kirschning_jansen
from pcbfield.impedance import Pair, line_from_capacitance, mode_capacitances
from pcbfield.transmission import MIN_BETA_SPACING, abcd_to_s, line_abcd, renormalize

MM = 1e-3
FREQUENCIES = np.arange(1, 20.001, 0.25) * 1e9  # the band of Phase 3
STRIPLINE = stripline(0.2 * MM, 0.6 * MM, 0.035 * MM, 4.2, margin=3)  # case SL of the design
# Case MS of the design, with the width of analysis/phase3_source_weights.py
MICROSTRIP = microstrip(0.15 * MM, 0.092 * MM, 0.070 * MM, 4.2, margin=10, walls="ground")
FAR = line_cases.REFERENCE_GAP  # 12 mm: planes the near field of the source no longer reaches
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

    The limits are 1000 times tighter than those of T1 for Zc, Im Zc / Re Zc and eps_eff, 100 times
    for the residuals, and T1's own -60 dB for |B/A|. They must also hold when the record is twice
    as long: the result must not depend on where the run stops (design log, B-014).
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


# The band of the via runs (design log, D-029), at the steps of FREQUENCIES.
LOW_BAND = np.arange(1, 81) * 0.25e9  # 0.25 to 20 GHz
LOW_BETA_SPACING = 0.02


def test_uniform_stripline_from_a_quarter_gigahertz(cuda_module):
    """Small T17: small T1 with the band from 0.25 GHz, planes spaced for the whole band.

    One set of planes for 0.25 to 20 GHz is 2.9 mm apart, as for 1 to 20 GHz, so beta times the
    spacing is only 0.031 at 0.25 GHz, below the default lower bound 0.1 (design log, D-029). The
    fit amplifies noise in V about 1 / (beta spacing)^2 times, ten times more than at 0.1. Zc and
    the corrected eps_eff from 0.25 to 1 GHz must still equal Laplace on the same grid and eps_r,
    also on a record twice as long (the slow leak of a layer with alpha would show there, B-014).
    Measured: 3.7e-8 (eps_eff) and 1.9e-8 (Zc), both at 0.25 GHz, and 7.7e-8 and 3.8e-8 on the
    record twice as long. T17's limit is 1e-4; this one is 100 times tighter.
    """
    run = line_cases.uniform_line(
        cpu_float64,
        STRIPLINE,
        LOW_BAND,
        finest=FINEST,
        cap=CAP,
        min_beta_spacing=LOW_BETA_SPACING,
    )
    port = run.ports[0]
    spacing = port.voltage_z[1] - port.voltage_z[0]
    assert spacing == pytest.approx(2.9 * MM, rel=1e-9)
    (c, c_air), *_ = mode_capacitances(STRIPLINE, run.line_model.full_grid)
    same_grid = line_from_capacitance(c, c_air)
    low = LOW_BAND <= 1e9

    def check(fit):
        beta_spacing = fit.gamma.imag * spacing
        assert LOW_BETA_SPACING < beta_spacing[0] < MIN_BETA_SPACING
        assert np.max(abs(fit.zc[low] / same_grid.z0 - 1)) <= 1e-6
        assert np.max(abs(fit.eps_eff_corrected[low] / 4.2 - 1)) <= 1e-6
        assert fit.valid.all()

    (fit,) = run.fits
    check(fit)
    run.solver.run(run.steps)
    check(
        line_cases.fit_line(
            run.solver, run.line_model, port, LOW_BAND, min_beta_spacing=LOW_BETA_SPACING
        )
    )
    with pytest.raises(ValueError, match="beta times the plane spacing"):
        line_cases.fit_line(run.solver, run.line_model, port, LOW_BAND)  # the default bound


def fit_again(run):
    """The fits of all ports of a run, on the records so far."""
    return [line_cases.fit_line(run.solver, run.line_model, p, FREQUENCIES) for p in run.ports]


def test_uniform_microstrip_static_limit_and_plane_position(cuda_module):
    """Small T7 and T8 on a microstrip, with the default source and gap (design log, D-017).

    T7: at low frequencies the line tends to the static one, so a + b f^2 fitted from 1 to 4 GHz
    must give at f = 0 the Zc and eps_eff of Laplace on the same grid. T8: planes that start the
    default gap after the source must give the Zc and corrected eps_eff of planes 12 mm after it, at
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

    The reason the default is weights="current" (design log, D-017). The difference to planes 12 mm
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


def test_rule_gap_takes_the_smallest_gap_that_meets_the_limit():
    """The rule of D-025: the first gap, in increasing order, at or below T8's limit."""
    gaps = line_cases.CANDIDATE_GAPS
    assert gaps == (1 * MM, 2 * MM, 3 * MM, 4 * MM, 6 * MM, 8 * MM)
    assert line_cases.REFERENCE_GAP == 12 * MM > max(gaps)
    limit = line_cases.T8_LIMIT
    assert line_cases.rule_gap(gaps, [9e-4, 5e-4, 3e-4, 1e-4, 5e-5, 1e-5]) == 3 * MM
    assert line_cases.rule_gap(gaps, [9e-4, 5e-4, 4e-4, 3.1e-4, 2e-4, 1e-4]) == 6 * MM
    # a later gap that dips below the limit does not stop the search at an earlier one
    assert line_cases.rule_gap(gaps, [9e-4, 2e-4, 4e-4, 1e-4, 1e-4, 1e-4]) == 2 * MM
    assert line_cases.rule_gap(gaps, [limit * 1.01] * 6) is None
    with pytest.raises(ValueError, match="increasing"):
        line_cases.rule_gap(gaps[::-1], [1e-5] * 6)
    with pytest.raises(ValueError, match="one largest difference per gap"):
        line_cases.rule_gap(gaps, [1e-5] * 5)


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


def test_static_fit_extends_a_plus_b_f_squared_below_the_run():
    """The fit of static_limit at other frequencies: Phase 4's modes below 1 GHz (V-011).

    Exact for a + b f^2 up to 4 GHz, at 0.05 to 0.95 GHz and at f = 0; values above 4 GHz do not
    count. Evaluated in f instead of f^2, the fit misses by 0.87 at 0.95 GHz.
    """
    f = FREQUENCIES
    values = (50 + 1j) + 0.3 * (f / 1e9) ** 2 + np.where(f > 4e9, 7.0, 0.0)
    below = np.arange(1, 20) * 0.05e9
    expected = (50 + 1j) + 0.3 * (below / 1e9) ** 2
    np.testing.assert_allclose(
        line_cases.static_fit(f, values, below), expected, rtol=0, atol=1e-12
    )
    assert line_cases.static_fit(f, values, 0.0) == line_cases.static_limit(f, values)


def test_static_correction_difference_compares_ratios_to_the_same_grid():
    """T9 and T10 compare Zc / Z_G and eps_eff / eps_eff_G, each run against its own Laplace.

    The two runs here have different Z_G (51 and 50 ohm): taken without them, Zc would differ by
    2 %. Only the 1e-4 of the first run and the 3e-4 of eps_eff of the second must remain.
    """
    f = np.array([1e9, 2e9])
    line = SimpleNamespace(z0=50.0, eps_eff=3.0)
    other_line = SimpleNamespace(z0=51.0, eps_eff=3.1)
    fit = SimpleNamespace(zc=50.0 * np.array([1 + 1e-4, 1.0]), eps_eff_corrected=np.full(2, 3.0))
    other = SimpleNamespace(zc=np.full(2, 51.0), eps_eff_corrected=3.1 * np.array([1.0, 1 - 3e-4]))
    zc, eps_eff = line_cases.static_correction_difference(fit, line, other, other_line)
    assert zc.shape == eps_eff.shape == f.shape
    np.testing.assert_allclose(zc, [1e-4, 0.0], atol=1e-15)
    np.testing.assert_allclose(eps_eff, [0.0, 3e-4 / (1 - 3e-4)], rtol=1e-9)


@pytest.mark.parametrize("width", [0.254 * MM, 0.508 * MM])
def test_kirschning_jansen_error_takes_the_static_limit_of_the_run(width):
    """T11: the formula gets the run's own eps_eff at f = 0, w / h, eps_r and f h in Hz m.

    The corrected eps_eff of the run is 6.8 + 1e-3 (f / GHz)^2 up to 4 GHz, so its static limit
    is 6.8 exactly; the raw eps_eff, which T11 must not use, is far off.
    """
    height = 0.254 * MM
    f = FREQUENCIES
    corrected = 6.8 + 1e-3 * (f / 1e9) ** 2 + np.where(f > 4e9, 0.05, 0.0)
    fit = SimpleNamespace(eps_eff_corrected=corrected + 0j, eps_eff_raw=corrected + 1.0)
    eps_eff_0, formula, error = line_cases.kirschning_jansen_error(
        fit, f, width=width, height=height, eps_r=10.2
    )
    assert abs(eps_eff_0 - 6.8) <= 1e-12
    expected = microstrip_dispersion_kirschning_jansen(width / height, 10.2, 6.8, f * height)
    np.testing.assert_allclose(formula, expected, rtol=1e-12)
    np.testing.assert_allclose(error, abs(corrected / expected - 1), rtol=1e-9)


def test_growth_of_the_grid_reaches_the_long_model():
    """The grid across a long model is make_grid's with the growth given, as in its short model.

    The microstrip on eps_r 10.2 in a box 10 heights away needs a growth below 1.2: with 1.2 a cell
    is longer than a twentieth of a wavelength at 20 GHz, which extrude refuses (validation, T11).
    On the stripline a growth of 1.1 gives another grid than 1.2, and the plane spacing and the
    time step of the short model must belong to it.
    """
    md = microstrip(0.254 * MM, 0.254 * MM, 0.0, 10.2, margin=10, walls="ground")
    with pytest.raises(ValueError, match="wavelengths long"):
        line_cases.uniform_line_model(md, FREQUENCIES, finest=0.0254 * MM)
    line_model, _ = line_cases.uniform_line_model(
        md, FREQUENCIES, finest=0.0254 * MM, growth=1.08, spacing=1.9 * MM, gaps=(6 * MM,)
    )
    assert line_model.growth == 1.08

    line_model, _ = line_cases.uniform_line_model(STRIPLINE, FREQUENCIES, finest=FINEST, growth=1.1)
    grid = line3d.mirrored_grid(STRIPLINE, FINEST, 1.1)
    np.testing.assert_array_equal(line_model.full_grid.x, grid.x)
    np.testing.assert_array_equal(line_model.full_grid.y, grid.y)
    assert len(grid.x) != len(line3d.mirrored_grid(STRIPLINE, FINEST, 1.2).x)
    short = line3d.extrude(
        STRIPLINE, 21, finest=FINEST, f_max=FREQUENCIES[-1], symmetry="even", growth=1.1
    )
    assert line_model.model.dt == short.model.dt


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


def test_a_given_plane_spacing_replaces_the_chosen_one():
    """With a given spacing the planes are that far apart; it must be whole cells of dz.

    The microstrip on eps_r 10.2 of T11 gets no spacing from the rule of _short_model over 1 to
    20 GHz, which takes beta at 20 GHz from eps_r 10.2 (validation, D-024).
    """
    md = microstrip(0.254 * MM, 0.254 * MM, 0.0, 10.2, margin=5, walls="ground")
    kwargs = {"finest": 0.0254 * MM, "growth": 1.08, "gaps": (1 * MM,)}
    with pytest.raises(ValueError, match="no plane spacing fits"):
        line_cases.uniform_line_model(md, FREQUENCIES, **kwargs)
    _, (port,) = line_cases.uniform_line_model(md, FREQUENCIES, spacing=1.9 * MM, **kwargs)
    assert np.all(np.diff(port.planes) == 19)
    with pytest.raises(ValueError, match="whole number of cells"):
        line_cases.uniform_line_model(md, FREQUENCIES, spacing=1.95 * MM, **kwargs)


def test_measured_source_gaps_belong_to_the_boxes_of_d017():
    """The decay rates of MEASURED_SOURCE_GAPS are those of the boxes they were measured in.

    The microstrip of analysis/phase3_source_weights.py at 10, 15 and 20 heights, rounded down to
    0.1 /m, so that each box gets its own gap. The gaps are those of the rule there, against planes
    at 12 mm (results/phase3/source_weights.csv, D-025): 1, 2 and 2 mm.
    """
    for (rate, gap), margin, expected in zip(
        line_cases.MEASURED_SOURCE_GAPS, (10, 15, 20), (1 * MM, 2 * MM, 2 * MM), strict=True
    ):
        decay = line_cases.box_mode_decay(short_model(measured_microstrip(margin)))
        assert rate <= decay < rate + 0.1
        assert gap == expected


def test_source_gap_uses_only_measured_gaps():
    """1 mm on a homogeneous line and in the box of D-017, 2 mm at 15 and 20 heights, none at 25.

    A model in the 15 h box (test T10) must not get the 1 mm of the 10 h box: there 1 mm leaves
    3.02e-4, above T8's limit. Without gaps, uniform_line_model uses source_gap.
    """
    assert line_cases.source_gap(short_model(STRIPLINE)) == line_cases.SOURCE_TO_PLANES
    assert line_cases.source_gap(short_model(measured_microstrip(10))) == 1 * MM
    assert line_cases.source_gap(short_model(measured_microstrip(15))) == 2 * MM
    assert line_cases.source_gap(short_model(measured_microstrip(20))) == 2 * MM
    # 25 heights needs a slower growth of the cells than make_grid's 1.2 to be accepted
    box_25 = line3d.extrude(
        measured_microstrip(25),
        21,
        finest=FINEST,
        f_max=FREQUENCIES[-1],
        symmetry="even",
        growth=1.08,
    )
    with pytest.raises(ValueError, match="no measured source gap"):
        line_cases.source_gap(box_25)

    _, (port,) = line_cases.uniform_line_model(measured_microstrip(15), FREQUENCIES, finest=FINEST)
    source = line_cases.PML_CELLS + line_cases.GAP_CELLS
    assert port.planes[0] == source + round(2 * MM / line3d.DZ)


def test_a_run_that_is_not_quiet_at_the_cap_raises(cuda_module):
    """After 2000 steps the pulse is still on the line: the run must not end without notice."""
    with pytest.raises(RuntimeError, match="not quiet after 2000 steps"):
        line_cases.uniform_line(cpu_float64, STRIPLINE, FREQUENCIES, finest=FINEST, cap=2000)


def test_uniform_line_passes_quiet_to_the_run(monkeypatch):
    """A test with a tight limit cuts its record at a smaller `quiet` (design log, B-015)."""
    seen = {}

    def stop_at_once(solver, line_model, *, cap, quiet):
        seen["quiet"] = quiet
        return 0

    monkeypatch.setattr(line3d, "run_until_quiet", stop_at_once)
    monkeypatch.setattr(line_cases, "fit_line", lambda *args, **kwargs: None)
    line_cases.uniform_line(lambda model: None, STRIPLINE, FREQUENCIES, finest=FINEST, cap=CAP)
    assert seen["quiet"] == 1e-6
    line_cases.uniform_line(
        lambda model: None, STRIPLINE, FREQUENCIES, finest=FINEST, cap=CAP, quiet=1e-9
    )
    assert seen["quiet"] == 1e-9


def test_uniform_line_needs_a_single_trace():
    pair = stripline(0.15 * MM, 0.771 * MM, 0.035 * MM, 4.2, spacing=0.2 * MM, margin=2)
    with pytest.raises(ValueError, match="single trace"):
        line_cases.uniform_line(cpu_float64, pair, FREQUENCIES, finest=FINEST, cap=CAP)


# ---- devices under test: a short, a section of another dielectric, a lossy line ------------------


def test_short_reflects_with_minus_one(cuda_module):
    """Small T4: a conducting sheet across a stripline, the port referred to the sheet.

    V is zero at the sheet, and between the planes and the sheet there are only the two waves of the
    line, so B / A at the sheet is -1 exactly on the grid. A port referred to its first plane would
    see the phase of twice the distance to the sheet instead.
    Measured: ||Gamma| - 1| 2.3e-10 and 1.9e-8 degrees from 180 over 1 to 20 GHz; T4's limits are
    1e-3 and 0.1 degrees.
    """
    run = line_cases.shorted_line(cpu_float64, STRIPLINE, FREQUENCIES, finest=FINEST, cap=CAP)
    (fit,) = run.fits
    reflection = fit.reflection
    assert np.max(abs(abs(reflection) - 1)) <= 1e-8
    assert np.max(abs(np.degrees(np.angle(-reflection)))) <= 1e-6
    assert fit.valid.all()


def test_short_model_has_a_sheet_across_the_whole_line():
    """Without a run: every E across the line is fixed to zero at the sheet, and only there."""
    line_model, port, sheet = line_cases.shorted_line_model(STRIPLINE, FREQUENCIES, finest=FINEST)
    coefficients = line_model.model.e_coefficients()
    for name in ("Ex", "Ey"):
        cb = coefficients[name][1]
        assert np.all(cb[:, :, sheet] == 0)
        assert np.any(cb[:, :, sheet - 1] > 0) and np.any(cb[:, :, sheet + 1] > 0)
    assert sheet == port.planes[-1] + line_cases.DEVICE_GAP_CELLS


SECTION_EPS = 2.2  # of the section of test T5
SECTION_LENGTH = 10 * MM


def test_dielectric_section_matches_the_exact_chain(cuda_module):
    """Small T5, T5b and T5c: 10 mm of eps_r 2.2 across the whole stripline, between two ports.

    T5: the line is one dielectric at every plane, so the run must give the S of the chain of the
    grid (discrete_line) fed through the same fit, to rounding. T5b: two ideal junctions with the
    grid's beta in the section are close, but not exact, because at a face the grid has the mean
    of the two permittivities. T5c: the section is reciprocal and lossless.
    Measured: 4.4e-8 against the chain (T5's limit 1e-4), 2.5e-4 against the junctions (T5b's limit
    2e-3), |S12 - S21| 6.5e-10 and ||S11|^2 + |S21|^2 - 1| 3.5e-8 (T5c's limits 1e-4).
    """
    two = line_cases.dielectric_section(
        cpu_float64,
        STRIPLINE,
        FREQUENCIES,
        eps_r=SECTION_EPS,
        length=SECTION_LENGTH,
        finest=FINEST,
        cap=CAP,
    )
    line_model, ports = two.runs[0].line_model, two.runs[0].ports
    chain = line_cases.chain_s_parameters(line_model, ports, two.faces, FREQUENCIES)
    junctions = line_cases.junction_s_parameters(line_model, two.faces, SECTION_EPS, FREQUENCIES)
    s = two.s
    assert np.max(abs(s - chain)) <= 1e-6
    assert 1e-5 < np.max(abs(s - junctions)) <= 2e-3
    assert np.max(abs(s[:, 0, 1] - s[:, 1, 0])) <= 1e-7
    assert np.max(abs(abs(s[:, 0, 0]) ** 2 + abs(s[:, 1, 0]) ** 2 - 1)) <= 1e-6
    assert np.max(abs(s[:, 0, 0])) > 0.1  # the section does reflect
    assert all(fit.valid.all() for run in two.runs for fit in run.fits)


def section_model(excite, eps_r=SECTION_EPS):
    return line_cases.dielectric_section_model(
        STRIPLINE,
        FREQUENCIES,
        eps_r=eps_r,
        length=SECTION_LENGTH,
        finest=FINEST,
        excite=excite,
    )


@pytest.mark.parametrize("excite", [0, 1])
def test_dielectric_section_layout(excite):
    """Without a run: the section between the faces, the ports and the source of the run.

    The edges at a face have the mean of the two permittivities, the solver's own average, which
    the chain of T5 takes from the solver.
    """
    line_model, ports, (start, end) = section_model(excite)
    assert end - start == round(SECTION_LENGTH / line3d.DZ)
    assert start == ports[0].planes[-1] + line_cases.DEVICE_GAP_CELLS
    assert ports[1].planes[0] == end + line_cases.DEVICE_GAP_CELLS
    eps = line_cases.edge_permittivity(line_model)
    np.testing.assert_allclose(eps[[start, end]], (4.2 + SECTION_EPS) / 2, rtol=1e-12)
    np.testing.assert_allclose(eps[start + 1 : end], SECTION_EPS, rtol=1e-12)
    np.testing.assert_allclose(eps[ports[0].planes[0] : start], 4.2, rtol=1e-12)
    np.testing.assert_allclose(eps[end + 1 : ports[1].planes[-1] + 2], 4.2, rtol=1e-12)

    gap = round(line_cases.SOURCE_TO_PLANES / line3d.DZ)
    expected = ports[0].planes[0] - gap if excite == 0 else ports[1].planes[-1] + gap
    (source,) = {int(k) for s in line_model.model.sources for k in s.points.k}
    assert source == expected


def test_chain_of_a_section_of_the_same_dielectric_is_a_plain_line():
    """Without a run: with eps_r 4.2 in the "section", the chain is a uniform line.

    Then S11 = S22 = 0 and S21 = S12 = exp(-j beta l) with the grid's beta over the length between
    the faces, and the ideal junctions are exact. This checks the chain sent from the second port,
    whose rows are reversed and whose current lies half a step the other way.
    """
    line_model, ports, faces = section_model(0, eps_r=4.2)
    chain = line_cases.chain_s_parameters(line_model, ports, faces, FREQUENCIES)
    beta = yee_line_wavenumber(FREQUENCIES, 4.2, line3d.DZ, line_model.model.dt)
    through = np.exp(-1j * beta * SECTION_LENGTH)
    assert np.max(abs(chain[:, 0, 0])) <= 1e-10 and np.max(abs(chain[:, 1, 1])) <= 1e-10
    np.testing.assert_allclose(chain[:, 1, 0], through, atol=1e-10)
    np.testing.assert_allclose(chain[:, 0, 1], through, atol=1e-10)
    junctions = line_cases.junction_s_parameters(line_model, faces, 4.2, FREQUENCIES)
    np.testing.assert_allclose(junctions, chain, atol=1e-10)


def test_chain_of_a_section_is_close_to_ideal_junctions():
    """Without a run: the chain of the section of T5 against two ideal junctions (T5b's limit).

    On a uniform line an error in the chain sent from the second port, such as its current taken
    half a step off, changes Zc of both ports alike and cancels in S. Behind a section that
    reflects it does not. Measured: 2.5e-4, the same as the run of T5 against the junctions.
    """
    line_model, ports, faces = section_model(1)
    chain = line_cases.chain_s_parameters(line_model, ports, faces, FREQUENCIES)
    junctions = line_cases.junction_s_parameters(line_model, faces, SECTION_EPS, FREQUENCIES)
    assert np.max(abs(chain - junctions)) <= 2e-3


SIGMA = 0.0467  # S/m: tan delta 0.02 at 10 GHz with eps_r 4.2, the lossy stripline of T6


def test_lossy_stripline_matches_the_lossy_permittivity(cuda_module):
    """Small T6: a stripline whose dielectric conducts, against the solver's lossy permittivity.

    With eps of fdtd_theory.lossy_permittivity the lossless relations hold on the grid, so gamma and
    Zc must be those of line_cases.lossy_line_reference. Measured: 4.0e-9 (gamma) and 5.0e-9 (Zc)
    after 12000 steps. The limit is tight on purpose: without the cos(omega dt / 2) of
    lossy_permittivity the error is 2.3e-8. With the absorbing layers conducting too, the run was
    not quiet before 220000 steps (D-018).
    """
    run = line_cases.uniform_line(
        cpu_float64, STRIPLINE, FREQUENCIES, finest=FINEST, cap=40000, conductivity=SIGMA
    )
    gamma, zc = line_cases.lossy_line_reference(run.line_model, FREQUENCIES)
    (fit,) = run.fits
    assert np.max(abs(fit.gamma / gamma - 1)) <= 1e-8
    assert np.max(abs(fit.zc / zc - 1)) <= 1e-8
    assert fit.valid.all()


def test_lossy_line_model_conducts_only_between_the_absorbing_layers():
    """Without a run: the whole cross-section conducts between the layers; the layers do not.

    lossy_line_reference reads eps_r and the conductivity back from the cells between the layers.
    """
    line_model, _ = line_cases.uniform_line_model(
        STRIPLINE, FREQUENCIES, finest=FINEST, conductivity=SIGMA
    )
    model = line_model.model
    layer = model.pml_cells[2]
    assert layer == line_cases.PML_CELLS
    assert np.all(model.eps_r == 4.2)
    assert np.all(model.conductivity[:, :, layer:-layer] == SIGMA)
    assert not np.any(model.conductivity[:, :, :layer])
    assert not np.any(model.conductivity[:, :, -layer:])
    gamma, zc = line_cases.lossy_line_reference(line_model, FREQUENCIES)
    eps = lossy_permittivity(4.2, SIGMA, FREQUENCIES, line_model.model.dt)
    beta = yee_line_wavenumber(FREQUENCIES, eps, line3d.DZ, line_model.model.dt)
    np.testing.assert_allclose(gamma, 1j * beta, rtol=1e-12)
    assert np.all(gamma.real > 0) and np.all(zc.imag > 0)


def test_devices_need_a_line_of_one_dielectric():
    """The chain is exact only for a line filled with one dielectric; a microstrip is refused."""
    with pytest.raises(ValueError, match="one dielectric"):
        line_cases.dielectric_section_model(
            MICROSTRIP,
            FREQUENCIES,
            eps_r=SECTION_EPS,
            length=SECTION_LENGTH,
            finest=FINEST,
            excite=0,
        )
    with pytest.raises(ValueError, match="one dielectric"):
        line_cases.uniform_line_model(MICROSTRIP, FREQUENCIES, finest=FINEST, conductivity=SIGMA)


# ---- a pair of traces: even, odd and differential ------------------------------------------------

# A stripline pair like the board's pair on L3, in a narrower box.
PAIR = stripline(0.15 * MM, 0.771 * MM, 0.035 * MM, 4.2, spacing=0.2 * MM, margin=2)


def test_pair_modes_match_laplace_and_the_differential_is_twice_odd(cuda_module):
    """Small T12: even and odd half models against Laplace, the full model against the odd one.

    The pair lies in one dielectric, so each mode is exactly that of Laplace on the same grid, as in
    T1: Zc must equal Z_even or Z_odd and the corrected eps_eff must equal eps_r. The full model,
    excited in the odd mode, gives V1 - V2 and (I1 - I2) / 2, whose Zc is the differential
    impedance. Its grid is exactly the mirror of the odd half model's, so Zdiff must be twice Zc of
    the odd half model to rounding.
    Measured: 3.8e-10 (Zc) and 6.0e-10 (eps_eff) against Laplace in both modes, and Zdiff 8.5e-15
    from twice the odd mode; T12's limits are 1e-4 and 1e-6. The three runs take about 20 s, so
    unlike small T1 the record is not run twice as long: T1 already checks that on the same kind of
    line (design log, B-014).
    """
    runs = {
        mode: line_cases.pair_mode(
            cpu_float64, PAIR, FREQUENCIES, finest=FINEST, cap=CAP, mode=mode
        )
        for mode in line_cases.PAIR_MODES
    }
    even, odd = mode_capacitances(PAIR, runs["odd"].line_model.full_grid)
    same_grid = Pair(even=line_from_capacitance(*even), odd=line_from_capacitance(*odd))
    assert same_grid.even.z0 > 1.5 * same_grid.odd.z0  # the traces are coupled

    fits = {mode: run.fits[0] for mode, run in runs.items()}
    for mode, line in (("even", same_grid.even), ("odd", same_grid.odd)):
        fit = fits[mode]
        assert np.max(abs(fit.zc / line.z0 - 1)) <= 1e-8
        assert np.max(abs(fit.eps_eff_corrected / 4.2 - 1)) <= 1e-8
    differential = fits["differential"]
    assert np.max(abs(differential.zc / (2 * fits["odd"].zc) - 1)) <= 1e-12
    assert np.max(abs(differential.zc / same_grid.z_differential - 1)) <= 1e-8
    np.testing.assert_allclose(
        differential.eps_eff_corrected, fits["odd"].eps_eff_corrected, rtol=1e-12
    )
    assert all(fit.valid.all() for fit in fits.values())


@pytest.mark.parametrize("mode", list(line_cases.PAIR_MODES))
def test_pair_mode_layout(mode):
    """Without a run: the model of each mode, its ports and its source.

    The half models hold the second trace, at x > 0, with the wall of their mode at x = 0. The full
    model has a port on each trace at the same planes, and its source is the odd pattern: Ey is
    odd about x = 0 and Ex even. All three have the same planes, 1 mm after the source.
    """
    line_model, ports = line_cases.pair_mode_model(PAIR, FREQUENCIES, finest=FINEST, mode=mode)
    model = line_model.model
    assert line_model.symmetry == line_cases.PAIR_MODES[mode]
    traces = [0, 1] if mode == "differential" else [1]
    assert [port.name for port in ports] == [f"trace{t}" for t in traces]
    for port, trace in zip(ports, traces, strict=True):
        nodes = line3d.trace_nodes(line_model, trace)
        probe = model.probes[f"{port.name}.V0"]
        assert np.all(probe.i == nodes.center)

    source = line_cases.PML_CELLS + line_cases.GAP_CELLS
    assert all(np.all(s.points.k == source) for s in model.sources)
    gap = round(line_cases.SOURCE_TO_PLANES / line3d.DZ)
    assert ports[0].planes[0] == source + gap
    assert all(port.planes == ports[0].planes for port in ports)
    assert model.cells[2] == ports[0].planes[-1] + line_cases.GAP_CELLS + line_cases.PML_CELLS

    if mode == "differential":
        weights = {}
        for s in model.sources:
            w = np.zeros(model.shape[:2])
            w[s.points.i, s.points.j] = s.points.weights
            weights[s.points.field] = w
        # With N cells across, Ey[i] on the line x_i mirrors to Ey[N - i], and Ex[i] between x_i and
        # x_(i + 1) to Ex[N - 1 - i]; Ex has N entries, the last row of the array is unused.
        rounding = 1e-12 * np.max(abs(weights["Ey"]))
        np.testing.assert_allclose(weights["Ey"], -weights["Ey"][::-1], rtol=0, atol=rounding)
        ex = weights["Ex"][:-1]
        np.testing.assert_allclose(ex, ex[::-1], rtol=0, atol=rounding)
        assert np.max(abs(ex)) > 0


def test_pair_mode_model_takes_the_growth_of_the_grid():
    """The board's pair, sides 5 b away, needs a growth below 1.2 (validation, T12)."""
    pair = stripline(0.149 * MM, 0.771 * MM, 0.035 * MM, 4.2, spacing=0.2 * MM, margin=5)
    with pytest.raises(ValueError, match="wavelengths long"):
        line_cases.pair_mode_model(pair, FREQUENCIES, finest=FINEST, mode="odd")
    line_model, _ = line_cases.pair_mode_model(
        pair, FREQUENCIES, finest=FINEST, mode="odd", growth=1.08
    )
    grid = line3d.mirrored_grid(pair, FINEST, 1.08)
    np.testing.assert_array_equal(line_model.full_grid.x, grid.x)


def test_pair_modes_need_a_pair_in_one_dielectric():
    """A single trace, an unknown mode and a microstrip pair, whose source gap is unmeasured."""
    with pytest.raises(ValueError, match="pair of traces"):
        line_cases.pair_mode_model(STRIPLINE, FREQUENCIES, finest=FINEST, mode="odd")
    with pytest.raises(ValueError, match="mode must be"):
        line_cases.pair_mode_model(PAIR, FREQUENCIES, finest=FINEST, mode="common")
    pair = microstrip(0.15 * MM, 0.092 * MM, 0.070 * MM, 4.2, spacing=0.2 * MM, margin=10)
    with pytest.raises(ValueError, match="one dielectric"):
        line_cases.pair_mode_model(pair, FREQUENCIES, finest=FINEST, mode="odd")


# The board's L1 microstrip pair at the closest spacing of Phase 4, s = w, in a box at 10 h.
MS_PAIR = microstrip(0.144 * MM, 0.092 * MM, 0.070 * MM, 4.2, spacing=0.144 * MM, margin=10)
MS_PAIR_GAPS = (2 * MM, FAR)


def test_microstrip_pair_modes_match_laplace_at_low_frequencies(cuda_module):
    """Small T18: the even and the odd mode of a microstrip pair tend to Laplace's at f -> 0.

    As small T7 for one trace: a + b f^2 fitted from 1 to 4 GHz must give at f = 0 the Zc and
    eps_eff of the mode from Laplace on the same grid, at the planes 2 mm and at those 12 mm from
    the source. The planes at 2 mm must also give those at 12 mm within T8's 3e-4 at every
    frequency. The plane spacing is the rule of D-031 for the pairs of Phase 4.
    Measured: at most 2.3e-6 (eps_eff of the even mode at 2 mm), T8 9.9e-5 (even mode). The
    limit 1e-4 is half that of T18. With the walls of the two modes swapped Zc misses by 0.26, and
    with weights="field" (D-017) Zc at 2 mm misses by 9.0e-4.
    """
    spacing = line_cases.smallest_plane_spacing(MS_PAIR, FREQUENCIES, finest=FINEST)
    runs = {
        mode: line_cases.pair_mode(
            cpu_float64,
            MS_PAIR,
            FREQUENCIES,
            finest=FINEST,
            cap=CAP,
            mode=mode,
            gaps=MS_PAIR_GAPS,
            spacing=spacing,
        )
        for mode in ("even", "odd")
    }
    even, odd = mode_capacitances(MS_PAIR, runs["odd"].line_model.full_grid)
    same_grid = Pair(even=line_from_capacitance(*even), odd=line_from_capacitance(*odd))
    assert same_grid.even.z0 > 1.2 * same_grid.odd.z0  # the traces are coupled
    assert same_grid.even.eps_eff > 1.05 * same_grid.odd.eps_eff  # an inhomogeneous pair

    for mode, line in (("even", same_grid.even), ("odd", same_grid.odd)):
        near, far = runs[mode].fits
        for fit in (near, far):
            zc = line_cases.static_limit(FREQUENCIES, fit.zc)
            eps_eff = line_cases.static_limit(FREQUENCIES, fit.eps_eff_corrected)
            assert abs(zc / line.z0 - 1) <= 1e-4
            assert abs(eps_eff / line.eps_eff - 1) <= 1e-4
            assert fit.valid.all()
        assert np.max(line_cases.plane_position_error(near, far)) <= 3e-4


def test_a_pair_in_more_than_one_dielectric_needs_gaps_and_a_spacing():
    """Its source gap is unmeasured, and _short_model finds no plane spacing for it (D-031).

    Given both, the model is built with them; a stripline pair still needs neither.
    """
    kwargs = {"finest": FINEST, "mode": "odd"}
    for given in ({}, {"gaps": MS_PAIR_GAPS}, {"spacing": 3.1 * MM}):
        with pytest.raises(ValueError, match="needs gaps and a plane spacing"):
            line_cases.pair_mode_model(MS_PAIR, FREQUENCIES, **kwargs, **given)
    line_model, ports = line_cases.pair_mode_model(
        MS_PAIR, FREQUENCIES, gaps=MS_PAIR_GAPS, spacing=3.1 * MM, **kwargs
    )
    assert len(ports) == 2 and np.all(np.diff(ports[0].planes) == 31)
    line_cases.pair_mode_model(PAIR, FREQUENCIES, gaps=MS_PAIR_GAPS, **kwargs)
    line_cases.pair_mode_model(PAIR, FREQUENCIES, spacing=2 * MM, **kwargs)


@pytest.mark.parametrize("mode", list(line_cases.PAIR_MODES))
def test_pair_mode_layout_with_gaps(mode):
    """Without a run: a set of planes each gap after the source, the ports in the order of the gaps.

    Each set has a port on each trace of the model, named after its gap and its trace, at the
    given spacing. The far absorbing layer follows the last plane of all, which belongs to the
    first gap here, so a model sized by the last gap would be too short.
    """
    gaps = (5 * MM, 1 * MM)
    line_model, ports = line_cases.pair_mode_model(
        PAIR, FREQUENCIES, finest=FINEST, mode=mode, gaps=gaps, spacing=2 * MM
    )
    traces = [0, 1] if mode == "differential" else [1]
    source = line_cases.PML_CELLS + line_cases.GAP_CELLS
    expected = [(n, t) for n in range(len(gaps)) for t in traces]
    assert [port.name for port in ports] == [f"port{n}.trace{t}" for n, t in expected]
    for port, (n, t) in zip(ports, expected, strict=True):
        first = source + round(gaps[n] / line3d.DZ)
        assert port.planes == tuple(first + 20 * p for p in range(line_cases.PLANES))
        probe = line_model.model.probes[f"{port.name}.V0"]
        assert np.all(probe.i == line3d.trace_nodes(line_model, t).center)
    farthest = max(port.planes[-1] for port in ports)
    assert farthest == ports[0].planes[-1]
    cells_z = farthest + line_cases.GAP_CELLS + line_cases.PML_CELLS
    assert line_model.model.cells[2] == cells_z


@pytest.mark.parametrize("mode", list(line_cases.PAIR_MODES))
def test_pair_mode_fits_each_set_of_planes(monkeypatch, mode):
    """One fit per gap, of the ports of that gap: one trace, or both for V1 - V2."""
    seen = []

    def fit_pair(solver, line_model, ports, frequencies):
        seen.append(ports)
        return ports

    monkeypatch.setattr(line3d, "run_until_quiet", lambda *args, **kwargs: 0)
    monkeypatch.setattr(line_cases, "fit_pair", fit_pair)
    gaps = (1 * MM, 3 * MM, 2 * MM)
    run = line_cases.pair_mode(
        lambda model: None, PAIR, FREQUENCIES, finest=FINEST, cap=CAP, mode=mode, gaps=gaps
    )
    names = [[port.name for port in group] for group in seen]
    traces = [0, 1] if mode == "differential" else [1]
    assert names == [[f"port{n}.trace{t}" for t in traces] for n in range(len(gaps))]
    assert list(run.fits) == seen


def test_smallest_plane_spacing_reaches_the_lower_bound_at_the_lowest_frequency():
    """beta of the slower static mode on the grid: the odd mode of a microstrip pair.

    The spacing is the first whole number of cells at which beta times the spacing reaches 0.1
    at 1 GHz, and fit_port then finds every frequency of the band in range.
    """
    spacing = line_cases.smallest_plane_spacing(MS_PAIR, FREQUENCIES, finest=FINEST)
    grid = line3d.mirrored_grid(MS_PAIR, FINEST)
    (c_even, c_air_even), (c_odd, c_air_odd) = mode_capacitances(MS_PAIR, grid)
    assert c_odd / c_air_odd < c_even / c_air_even
    beta = 2 * np.pi * FREQUENCIES[0] * np.sqrt(c_odd / c_air_odd) / 299792458.0
    cells = round(spacing / line3d.DZ)
    assert spacing == pytest.approx(cells * line3d.DZ, rel=1e-12)
    assert beta * cells * line3d.DZ >= MIN_BETA_SPACING > beta * (cells - 1) * line3d.DZ


def wide_model(excite, half_width=None, gap=2 * MM, device_gap=3 * MM):
    short = short_model(MICROSTRIP)
    if half_width is None:
        half_width = line_cases.wide_trace_half_width(short, 2 * MICROSTRIP.signals[0].x1)
    model = line_cases.wide_trace_model(
        MICROSTRIP,
        FREQUENCIES,
        half_width=half_width,
        length=2 * MM,
        finest=FINEST,
        excite=excite,
        gap=gap,
        device_gap=device_gap,
    )
    return model, half_width


@pytest.mark.parametrize("excite", [0, 1])
def test_wide_trace_layout(excite):
    """Without a run: the wider trace between the faces, the gaps and the source of the run.

    The device of the openEMS cross-check (D-026). Between the faces the bottom of the trace
    conducts out to half_width, and outside them only as wide as the trace.
    """
    (line_model, ports, (start, end)), half_width = wide_model(excite)
    assert end - start == 20
    assert start == ports[0].planes[-1] + 30 and ports[1].planes[0] == end + 30
    source = ports[0].planes[0] - 20 if excite == 0 else ports[1].planes[-1] + 20
    (planes,) = {int(k) for s in line_model.model.sources for k in s.points.k}
    assert planes == source

    model = line_model.model
    x, y = model.lines[:2]
    (trace,) = MICROSTRIP.signals
    j = int(np.argmin(abs(y - trace.y0)))
    outside = (x > trace.x1 + 1e-9) & (x < half_width - 1e-9)  # Ex from these nodes stays inside
    wide = model.is_pec["Ex"][:, j, :]
    assert half_width > trace.x1
    assert wide[outside, start : end + 1].all()
    assert not wide[outside, :start].any() and not wide[outside, end + 1 :].any()


def test_wide_trace_needs_edges_on_grid_lines_and_a_wider_trace():
    _, half_width = wide_model(0)
    with pytest.raises(ValueError, match="grid lines"):
        wide_model(0, half_width=half_width + 1e-6)
    with pytest.raises(ValueError, match="wider than the trace"):
        wide_model(0, half_width=MICROSTRIP.signals[0].x1)


# ---- plain pieces of line: the board's results (analysis/phase3_board.py) ------------------------

PLAIN_LENGTH = 5 * MM


@pytest.mark.parametrize("excite", [0, 1])
def test_plain_line_layout_of_a_pair(excite):
    """Without a run: the odd half model of a pair, its ports on the trace at x > 0, no device.

    Between the faces the model is the same line as outside them: the same materials and
    conductors at every plane from the first plane of port 0 to the last of port 1.
    """
    line_model, ports, (start, end) = line_cases.line_two_port_model(
        PAIR, FREQUENCIES, length=PLAIN_LENGTH, finest=FINEST, excite=excite, symmetry="odd"
    )
    model = line_model.model
    assert line_model.symmetry == "odd"
    assert end - start == round(PLAIN_LENGTH / line3d.DZ)
    assert start == ports[0].planes[-1] + line_cases.DEVICE_GAP_CELLS
    assert ports[1].planes[0] == end + line_cases.DEVICE_GAP_CELLS
    center = line3d.trace_nodes(line_model, 1).center
    for port in ports:
        assert np.all(model.probes[f"{port.name}.V0"].i == center)

    gap = round(line_cases.SOURCE_TO_PLANES / line3d.DZ)
    expected = ports[0].planes[0] - gap if excite == 0 else ports[1].planes[-1] + gap
    (source,) = {int(k) for s in line_model.model.sources for k in s.points.k}
    assert source == expected
    inside = slice(ports[0].planes[0], ports[1].planes[-1] + 1)
    assert np.all(model.eps_r[:, :, inside] == model.eps_r[:, :, :1])
    for name in ("Ex", "Ey", "Ez"):
        pec = model.is_pec[name][:, :, inside]
        assert np.all(pec == pec[:, :, :1])


def test_plain_line_of_a_single_trace_takes_the_given_gap():
    line_model, ports, _ = line_cases.line_two_port_model(
        MICROSTRIP, FREQUENCIES, length=PLAIN_LENGTH, finest=FINEST, excite=1, gap=3 * MM
    )
    (source,) = {int(k) for s in line_model.model.sources for k in s.points.k}
    assert source == ports[1].planes[-1] + 30
    assert np.all(line_model.model.probes["port0.V0"].i == line3d.trace_nodes(line_model).center)


def test_plain_line_of_a_pair_takes_the_growth_of_the_grid():
    """The board's pair, sides 5 b away, needs a growth below 1.2, also in its first check."""
    pair = stripline(0.149 * MM, 0.771 * MM, 0.035 * MM, 4.2, spacing=0.2 * MM, margin=5)
    options = dict(length=PLAIN_LENGTH, finest=FINEST, excite=0, symmetry="odd")
    with pytest.raises(ValueError, match="wavelengths long"):
        line_cases.line_two_port_model(pair, FREQUENCIES, **options)
    line_model, _, _ = line_cases.line_two_port_model(pair, FREQUENCIES, growth=1.08, **options)
    grid = line3d.mirrored_grid(pair, FINEST, 1.08)
    np.testing.assert_array_equal(line_model.full_grid.x, grid.x)


def test_plain_line_of_a_pair_needs_a_half_model_and_one_dielectric():
    with pytest.raises(ValueError, match="half model"):
        line_cases.line_two_port_model(
            PAIR, FREQUENCIES, length=PLAIN_LENGTH, finest=FINEST, excite=0, symmetry="none"
        )
    pair = microstrip(0.15 * MM, 0.092 * MM, 0.070 * MM, 4.2, spacing=0.2 * MM, margin=10)
    with pytest.raises(ValueError, match="one dielectric"):
        line_cases.line_two_port_model(
            pair, FREQUENCIES, length=PLAIN_LENGTH, finest=FINEST, excite=0, symmetry="odd"
        )


def test_plain_line_is_a_matched_line(cuda_module):
    """5 mm of the stripline SL between two ports, from one run per port.

    The stripline is one dielectric, so its mode is exact on the grid: referred to the Zc of the
    ports, S11 = S22 = 0 and S21 = S12 = exp(-j beta l), with the grid's beta in eps_r 4.2 over
    the 5 mm between the faces. Referred to 50 ohm, S must equal that of line_abcd with the mean
    gamma and Zc of the four fits, the check of the board's results (limit 1e-4 there).
    Measured: |S11| 1.7e-8, 1.5e-8 against exp(-j beta l), 1.9e-8 against line_abcd, a spread
    of the four fits of 4e-8, and |S11| up to 0.0079 in 50 ohm. The two runs take about 40 s.
    """
    two = line_cases.line_two_port(
        cpu_float64, STRIPLINE, FREQUENCIES, length=PLAIN_LENGTH, finest=FINEST, cap=CAP
    )
    dt = two.runs[0].line_model.model.dt
    s = two.s
    through = np.exp(-1j * yee_line_wavenumber(FREQUENCIES, 4.2, line3d.DZ, dt) * PLAIN_LENGTH)
    assert np.max(abs(s[:, 0, 0])) <= 1e-6 and np.max(abs(s[:, 1, 1])) <= 1e-6
    np.testing.assert_allclose(s[:, 1, 0], through, rtol=0, atol=1e-6)
    np.testing.assert_allclose(s[:, 0, 1], through, rtol=0, atol=1e-6)

    fits = [fit for run in two.runs for fit in run.fits]
    gamma, zc, _, spread = line_cases.mean_of_fits(fits)
    assert np.max(spread) <= 1e-6
    measured = renormalize(s, zc, 50.0)
    expected = abcd_to_s(line_abcd(gamma, zc, PLAIN_LENGTH), 50.0)
    np.testing.assert_allclose(measured, expected, rtol=0, atol=1e-6)
    assert np.max(abs(measured[:, 0, 0])) > 1e-3  # Zc is not 50 ohm: the check sees Zc


@pytest.mark.parametrize("section", [STRIPLINE, MICROSTRIP], ids=["stripline", "microstrip"])
def test_two_port_runs_wait_for_the_echo_of_the_far_layer(monkeypatch, section):
    """Each run of a two-port model lasts at least echo_steps (design log, B-018).

    The port near the source is quiet between the pulse and what the far absorbing layer sends
    back. echo_steps must cover the way from the source to the far layer and back to the source,
    which is longer than the way back to any plane, at the slowest speed of the line, plus the
    pulse. The microstrip is half air, so a speed from the smallest eps_r would fail there.
    """
    seen = []

    def stop_at_once(solver, line_model, *, cap, quiet, min_steps):
        seen.append((line_model, min_steps))
        return 0

    monkeypatch.setattr(line3d, "run_until_quiet", stop_at_once)
    monkeypatch.setattr(line_cases, "fit_line", lambda *args, **kwargs: None)
    monkeypatch.setattr(line_cases, "s_from_runs", lambda runs: None)
    line_cases.line_two_port(
        lambda model: None, section, FREQUENCIES, length=PLAIN_LENGTH, finest=FINEST, cap=CAP
    )
    assert len(seen) == 2
    for excite, (line_model, min_steps) in enumerate(seen):
        model = line_model.model
        assert min_steps == line_cases.echo_steps(line_model)
        (source,) = {int(k) for s in model.sources for k in s.points.k}
        far = model.pml_cells[2] if excite else model.cells[2] - model.pml_cells[2]
        way = 2 * abs(far - source) * line3d.DZ  # the planes lie between source and far layer
        pulse = len(model.sources[0].waveform)
        slowest = 299792458.0 / np.sqrt(4.2)
        assert (min_steps - pulse) * model.dt * slowest >= way
        assert (min_steps - pulse) * model.dt * slowest >= 2 * (
            model.lines[2][-1] - model.lines[2][0]
        )


def test_two_port_s_takes_each_pair_of_ports_on_its_own():
    """With several pairs of ports, groups[n] is S of ports 2n and 2n + 1, and s is groups[0].

    Synthetic fits: in run j, port i of a pair has the incident wave 1 if i = j and 0 otherwise,
    and the scattered wave S[i, j] of its pair's own S, which s_from_runs must then return.
    """
    frequencies = np.array([1e9, 2e9])
    pairs = [np.array([[0.1, 0.9], [0.8, 0.2]]), np.array([[0.3j, 0.7], [0.6, -0.4j]])]

    def fit(s, i, j):
        incident = np.full(2, 1.0 if i == j else 0.0)
        return SimpleNamespace(
            frequencies=frequencies, incident=incident, scattered=s[i, j] + 0 * incident
        )

    runs = [
        SimpleNamespace(fits=tuple(fit(s, i, j) for s in pairs for i in (0, 1))) for j in (0, 1)
    ]
    two = line_cases.two_port_s(runs, faces=(5, 9))
    assert len(two.groups) == 2 and two.s is two.groups[0] and two.faces == (5, 9)
    for s, expected in zip(two.groups, pairs, strict=True):
        np.testing.assert_allclose(s, np.broadcast_to(expected, (2, 2, 2)), rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match="pairs"):
        line_cases.two_port_fits(None, None, (None,) * 3, (5, 9), frequencies)


def test_mean_of_fits_and_its_spread():
    """Each quantity is the mean of the fits; the spread is the larger of Zc's and eps_eff's."""
    fits = [
        SimpleNamespace(gamma=g, zc=z, eps_eff_corrected=e)
        for g, z, e in (
            (np.array([1j, 2j]), np.array([50.0, 40.0]), np.array([3.0, 4.0])),
            (np.array([3j, 2j]), np.array([50.0, 44.0]), np.array([3.3, 4.0])),
        )
    ]
    gamma, zc, eps_eff, spread = line_cases.mean_of_fits(fits)
    np.testing.assert_allclose(gamma, [2j, 2j])
    np.testing.assert_allclose(zc, [50.0, 42.0])
    np.testing.assert_allclose(eps_eff, [3.15, 4.0])
    np.testing.assert_allclose(spread, [0.15 / 3.15, 2.0 / 42.0])


def test_static_correction_scales_by_phase_1_over_the_same_grid():
    """D-023: Phase 1's static value times the run's ratio to Laplace on its grid."""
    same_grid = line_from_capacitance(1.0, 0.5)
    phase1 = SimpleNamespace(z0=same_grid.z0 * 1.01, eps_eff=same_grid.eps_eff * 0.98)
    zc = same_grid.z0 * np.array([1.0, 1.002])
    eps_eff = same_grid.eps_eff * np.array([1.0, 1.03])
    z0, eps = line_cases.static_correction(zc, eps_eff, same_grid, phase1)
    np.testing.assert_allclose(z0, phase1.z0 * np.array([1.0, 1.002]), rtol=1e-14)
    np.testing.assert_allclose(eps, phase1.eps_eff * np.array([1.0, 1.03]), rtol=1e-14)


def test_line_s_parameters_of_a_matched_and_of_a_quarter_wave_line():
    """Matched: S11 = 0 and S21 = exp(-j omega sqrt(eps) l / c). A quarter wave long line of Z0
    turns the reference R into Z0^2 / R, so S11 = (Z0^2 / R - R) / (Z0^2 / R + R)."""
    eps, length = 2.9, 25 * MM
    frequencies = np.array([1e9, 10e9])
    s = line_cases.line_s_parameters(frequencies, 50.0, eps, length, 50.0)
    phase = 2 * np.pi * frequencies * np.sqrt(eps) * length / 299792458.0
    np.testing.assert_allclose(s[:, 0, 0], 0, atol=1e-14)
    np.testing.assert_allclose(s[:, 1, 0], np.exp(-1j * phase), rtol=1e-12)

    quarter = 299792458.0 / (4 * np.sqrt(eps) * length)
    s = line_cases.line_s_parameters([quarter], 60.0, eps, length, 50.0)
    z_in = 60.0**2 / 50.0
    np.testing.assert_allclose(s[0, 0, 0], (z_in - 50) / (z_in + 50), rtol=1e-12)
