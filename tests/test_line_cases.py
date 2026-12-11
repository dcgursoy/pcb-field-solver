"""Runs of line models with a known answer (Phase 3), small enough for every check.

They run on the C++ CPU solver in double precision, which needs the compiled module (conftest).
"""

import numpy as np
import pytest

from pcbfield import line3d, line_cases
from pcbfield.cross_section import stripline
from pcbfield.fdtd_compiled import CompiledFdtd
from pcbfield.impedance import line_from_capacitance, mode_capacitances

MM = 1e-3
FREQUENCIES = np.arange(1, 20.001, 0.25) * 1e9  # the band of Phase 3
STRIPLINE = stripline(0.2 * MM, 0.6 * MM, 0.035 * MM, 4.2, margin=3)  # case SL of the design
FINEST = 0.04 * MM  # half the cells of the validation, which uses 0.02 mm
CAP = 30000  # steps, well above the stop of the run below


def cpu_float64(model):
    return CompiledFdtd(model, "cpu", np.float64)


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

    check(run.fit)
    voltage, _ = line3d.port_spectra(run.solver, run.line_model, run.port, FREQUENCIES)
    # A + B is V at the reference plane, so A is V of the first plane within |B/A|.
    np.testing.assert_allclose(run.fit.forward, voltage[0], rtol=1e-3)

    run.solver.run(run.steps)
    check(line_cases.fit_line(run.solver, run.line_model, run.port, FREQUENCIES))


def test_uniform_line_layout():
    """The source 10 cells after the absorbing layer, the planes `gap` after it, the weights given.

    Without a run. The gap and the weights are what the comparison of the sources on a microstrip
    varies, so each must reach the model.
    """
    line_model, port = line_cases.uniform_line_model(
        STRIPLINE, FREQUENCIES, finest=FINEST, gap=2 * MM, weights="field"
    )
    model = line_model.model
    source = line_cases.PML_CELLS + line_cases.GAP_CELLS
    assert all(np.all(s.points.k == source) for s in model.sources)
    first = source + round(2 * MM / line3d.DZ)
    spacing = port.planes[1] - port.planes[0]
    assert port.planes == tuple(first + spacing * p for p in range(line_cases.PLANES))
    assert all(np.all(model.probes[f"port.V{p}"].k == k) for p, k in enumerate(port.planes))
    assert model.cells[2] == port.planes[-1] + line_cases.GAP_CELLS + line_cases.PML_CELLS

    reference = line3d.extrude(
        STRIPLINE, model.cells[2], finest=FINEST, f_max=FREQUENCIES[-1], symmetry="even"
    )
    line3d.add_mode_source(reference, source, weights="field")
    for ours, theirs in zip(model.sources, reference.model.sources, strict=True):
        assert ours.points.field == theirs.points.field
        np.testing.assert_array_equal(ours.points.weights, theirs.points.weights)


def test_a_run_that_is_not_quiet_at_the_cap_raises(cuda_module):
    """After 2000 steps the pulse is still on the line: the run must not end without notice."""
    with pytest.raises(RuntimeError, match="not quiet after 2000 steps"):
        line_cases.uniform_line(cpu_float64, STRIPLINE, FREQUENCIES, finest=FINEST, cap=2000)


def test_uniform_line_needs_a_single_trace():
    pair = stripline(0.15 * MM, 0.771 * MM, 0.035 * MM, 4.2, spacing=0.2 * MM, margin=2)
    with pytest.raises(ValueError, match="single trace"):
        line_cases.uniform_line(cpu_float64, pair, FREQUENCIES, finest=FINEST, cap=CAP)
