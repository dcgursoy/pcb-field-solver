"""Problems with a known solution, shared by the tests and by the validation scripts.

Each function builds a model, runs it and returns what was measured. `make_solver` turns a model
into a solver, for example NumpyFdtd.
"""

import numpy as np

from pcbfield.fdtd_model import C0, FdtdModel
from pcbfield.fdtd_theory import cavity_frequency, yee_frequency
from pcbfield.signals import bell_window, fade_out, gaussian_pulse, spectrum, strongest_frequency

MM = 1e-3

# The boundaries on which the solvers are compared with each other.
BOUNDARIES = {
    "cpml": "cpml",
    "pec": "pec",
    "pmc": "pmc",
    "mixed": (("cpml", "pmc"), ("pec", "cpml"), ("pmc", "pec")),
}

# Options of the CUDA solver that do not change the results (T30b, T31): they only move launches or
# data. The grid of busy_model has 22 planes along x, so the last slab of 3, 4 or 16 is cut short,
# and slabs end inside layers. Its rows of 20 points along z become rows of 32 with pad_rows.
LAUNCH_OPTIONS = [
    {"block_z": 64, "block_y": 4},
    {"block_z": 128, "block_y": 1},
    {"block_z": 1, "block_y": 128},
    {"block_z": 32, "block_y": 8},
    {"slab": 1},
    {"slab": 2},
    {"slab": 4},
    {"slab": 16},
    {"slab": 3, "block_z": 1, "block_y": 128},
    {"join_probes": True},
    {"join_probes": True, "slab": 4},
    {"pad_rows": True},
    {"pad_rows": True, "join_probes": True, "slab": 4},
]

# The material table, alone and with options that move launches or data. On the GPU it needs another
# kernel for E, which rounds differently from the plain one if operations are fused. So it is held
# to the limits of T30a, and has to be identical only without fused operations (T31).
TABLE_OPTIONS = [
    {"material_table": True},
    {"material_table": True, "join_probes": True, "slab": 4},
    {"material_table": True, "pad_rows": True},
]

# Mixed precision, for solvers in double only. It rounds ca and cb to single, so it is compared with
# NumPy within a limit of its own (T30c) and is no part of T31.
MIXED_OPTIONS = [
    {"mixed_precision": True},
    {"mixed_precision": True, "join_probes": True, "slab": 4},
    {"mixed_precision": True, "pad_rows": True},
]

# The kernel for h that uses shared memory, alone and with options that move launches or data. It
# has the same limits as the material table. It is written for blocks of this shape only. busy_model
# has 20 points along z and so a single block there, which the grid cuts off. For blocks with a
# neighbor along z there is a test of its own in test_fdtd_compiled.py.
SHARED_BLOCK = {"block_z": 32, "block_y": 8}
SHARED_OPTIONS = [
    {**SHARED_BLOCK, "shared_memory": True},
    {**SHARED_BLOCK, "shared_memory": True, "join_probes": True, "slab": 4},
    {**SHARED_BLOCK, "shared_memory": True, "pad_rows": True},
]

# h and E of a point in one kernel, out of place, alone and with options that it combines with. It
# is another kernel and has the limits of the material table. It refuses slabs, so only joined
# probes move its launches.
ONE_KERNEL_OPTIONS = [
    {"one_kernel": True},
    {"one_kernel": True, "join_probes": True, "pad_rows": True},
    {"one_kernel": True, "material_table": True},
]

# The largest sets of changes that the stage combination of scripts/bench_fdtd.py can put together
# (D-047): the solver refuses mixed precision with the table or with one kernel, and one kernel with
# shared memory. The first two have the limits of the material table. The last one is for double
# only and has those of mixed precision.
COMBINED_OPTIONS = [
    {"join_probes": True, "material_table": True, "pad_rows": True, **SHARED_OPTIONS[0]},
    {"join_probes": True, "material_table": True, "pad_rows": True, "one_kernel": True},
]
COMBINED_MIXED_OPTIONS = {
    "join_probes": True,
    "mixed_precision": True,
    "pad_rows": True,
    **SHARED_OPTIONS[0],
}


def plane_wave_speed(make_solver, frequencies, cell=MM, eps_r=1.0):
    """Phase velocity of a plane wave that travels along x, in m/s.

    E has only a z component. Electric walls at the ends of z and magnetic walls at the ends of y do
    not disturb such a wave, so a grid of 2 by 2 cells across is enough for an unlimited wavefront.
    """
    n = 160
    boundaries = (("cpml", "cpml"), ("pmc", "pmc"), ("pec", "pec"))
    model = FdtdModel(*(np.arange(m + 1) * cell for m in (n, 2, 2)), boundaries=boundaries)
    model.add_dielectric((-np.inf, np.inf), (-np.inf, np.inf), (-np.inf, np.inf), eps_r)
    steps = int(6 * n * cell * np.sqrt(eps_r) / C0 / model.dt)
    pulse = gaussian_pulse(model.dt, steps, bandwidth=1.5 * max(frequencies))
    model.add_source("Ez", (30, slice(None), slice(0, -1)), pulse)
    near, far = 50, 110
    model.add_probe("near", "Ez", (near, 1, 0))
    model.add_probe("far", "Ez", (far, 1, 0))
    solver = make_solver(model)
    solver.run(steps)

    spectra = [spectrum(solver.probe(name), model.dt, frequencies) for name in ("near", "far")]
    delay_angle = -np.unwrap(np.angle(spectra[1] / spectra[0]))
    distance = (far - near) * cell
    # The angle is only known up to full turns. Choose them so that the speed comes closest to
    # theory.
    expected = 2 * np.pi * frequencies * distance * np.sqrt(eps_r) / C0
    delay_angle += 2 * np.pi * np.round((expected - delay_angle) / (2 * np.pi))
    return 2 * np.pi * frequencies * distance / delay_angle, model.dt


def plane_wave_reflection(make_solver, frequencies, pml_cells=10, cell=MM, steps=14000):
    """Amplitude of the wave that comes back from an absorbing layer, relative to the incident one.

    A plane wave runs along x into the layer. The same wave on a line so long that nothing returns
    in time is subtracted, which leaves the reflected wave. Slow waves keep coming back for a long
    time. Fading the record out keeps its sudden end from showing up at other frequencies.
    """
    source = int(0.3 * steps)  # the wave moves less than 0.6 cells per step
    signals = []
    for length, kind in ((2 * source + 200, "pec"), (source + 40 + pml_cells, "cpml")):
        lines = [np.arange(n + 1) * cell for n in (length, 2, 2)]
        boundaries = (("pec", kind), ("pmc", "pmc"), ("pec", "pec"))
        model = FdtdModel(*lines, boundaries=boundaries, pml_cells=pml_cells)
        pulse = np.exp(-(((np.arange(steps) - 40) / 8) ** 2))  # contains low frequencies, too
        model.add_source("Ez", (source, slice(None), slice(0, -1)), pulse)
        model.add_probe("probe", "Ez", (source + 20, 1, 0))
        solver = make_solver(model)
        solver.run(steps)
        signals.append(solver.probe("probe"))
    incident, total = signals
    reflected = spectrum((total - incident) * fade_out(steps), model.dt, frequencies)
    return np.abs(reflected / spectrum(incident, model.dt, frequencies))


def cavity_mode_frequency(make_solver, cells, cell_size, mode, courant=0.99, steps=40):
    """Start a box with conducting walls in one of its modes and measure how fast it oscillates.

    On a uniform grid, the mode pattern sampled at the grid points is an exact solution of the
    discrete equations: every point oscillates like cos(omega t) with one and the same omega.
    Returns the measured frequency and that from the numerical dispersion relation.
    """
    lines = [np.arange(n + 1) * d for n, d in zip(cells, cell_size, strict=True)]
    model = FdtdModel(*lines, boundaries="pec", courant=courant)
    k = np.array([np.pi * m / line[-1] for m, line in zip(mode, lines, strict=True)])

    # Ex = Ax cos(kx x) sin(ky y) sin(kz z) and alike. Without charges, the vector A has to be
    # perpendicular to the wave vector, with sin(k d / 2) / d in place of k / 2 on the grid.
    discrete_k = np.sin(k * cell_size / 2) / cell_size
    amplitude = np.cross(discrete_k, [0.3, -0.5, 0.8])
    amplitude /= np.abs(amplitude).max()
    solver = make_solver(model)
    for a, name in enumerate(("Ex", "Ey", "Ez")):
        factors = [np.sin(k[b] * lines[b]) for b in range(3)]
        middles = lines[a] + cell_size[a] / 2
        factors[a] = np.where(middles < lines[a][-1], np.cos(k[a] * middles), 0.0)
        solver.set_field(name, amplitude[a] * np.einsum("i,j,k->ijk", *factors))

    # E[n+1] + E[n-1] = 2 cos(omega dt) E[n] holds at every point. Fit it to all points and steps.
    history = [solver.field("Ez")]
    for _ in range(steps):
        solver.run(1)
        history.append(solver.field("Ez"))
    e = np.array(history)
    cosine = np.sum((e[2:] + e[:-2]) * e[1:-1]) / (2 * np.sum(e[1:-1] ** 2))
    measured = np.arccos(cosine) / (2 * np.pi * model.dt)
    return measured, yee_frequency(k, cell_size, model.dt)


def cavity_resonances(make_solver, size, cells, modes, steps):
    """Excite a box with conducting walls by a pulse and find the frequencies of some of its modes.

    Returns the measured, the analytical and the numerical dispersion relation's frequencies.
    """
    size, cells = np.array(size), np.array(cells)
    expected = np.array([cavity_frequency(mode, size) for mode in modes])
    lines = [np.linspace(0, length, n + 1) for length, n in zip(size, cells, strict=True)]
    model = FdtdModel(*lines, boundaries="pec")
    pulse = gaussian_pulse(model.dt, steps, bandwidth=2 * max(expected))
    # Positions without symmetry, where no mode of interest has a zero.
    source = tuple(int(round(n * f)) for n, f in zip(cells, (0.21, 0.27, 0.16), strict=True))
    probe = tuple(int(round(n * f)) for n, f in zip(cells, (0.77, 0.17, 0.83), strict=True))
    names = ("Ex", "Ey", "Ez")
    for name in names:
        model.add_source(name, source, pulse)
        model.add_probe(name, name, probe)
    solver = make_solver(model)
    solver.run(steps)
    start = int(9 * 0.58 / (2 * max(expected)) / model.dt)  # when the pulse is over

    signals = [solver.probe(name)[start:] for name in names]
    window = bell_window(steps - start)

    def find(mode, frequency):
        # Ex = cos(m x) sin(n y) sin(p z) only exists if n and p are not zero, and so on. In the
        # other components there is nothing to find but traces of neighboring modes.
        existing = [signals[a] for a in range(3) if mode[a - 1] > 0 and mode[a - 2] > 0]
        strongest = max(existing, key=lambda s: abs(spectrum(s * window, model.dt, [frequency])[0]))
        return strongest_frequency(strongest, model.dt, 0.98 * frequency, 1.02 * frequency)

    measured = np.array([find(mode, f) for mode, f in zip(modes, expected, strict=True)])
    on_grid = [
        yee_frequency(np.pi * np.array(mode) / size, size / cells, model.dt) for mode in modes
    ]
    return measured, expected, np.array(on_grid)


def filled_cavity_resonance(make_solver, refinement, expected, parallel):
    """Resonance of the 20 mm by 12 mm cavity of `filled_cavity_frequency`, filled up to 4 mm with
    eps_r = 4.2. The cells are 1 mm / refinement wide.
    """
    cell = MM / refinement
    x, y, z = (np.arange(n + 1) * cell for n in (20 * refinement, 2, 12 * refinement))
    # The field does not vary along y if E is perpendicular to conducting walls there, or if H is
    # perpendicular to magnetic walls.
    across = "pec" if parallel else "pmc"
    model = FdtdModel(x, y, z, boundaries=(("pec", "pec"), (across, across), ("pec", "pec")))
    model.add_dielectric((0, np.inf), (0, np.inf), (0, 4 * MM), 4.2)
    steps = 4000 * refinement
    pulse = gaussian_pulse(model.dt, steps, bandwidth=2 * expected)
    field = "Ey" if parallel else "Ez"
    along_y = slice(0, 2) if parallel else slice(None)
    model.add_source(field, (6 * refinement, along_y, 2 * refinement), pulse)
    model.add_probe("probe", field, (6 * refinement, 1, 3 * refinement))
    solver = make_solver(model)
    solver.run(steps)
    signal = solver.probe("probe")[steps // 8 :]
    return strongest_frequency(signal, model.dt, 0.8 * expected, 1.15 * expected)


def radiated_signal(make_solver, half_width, boundaries, pml_cells, steps, bandwidth, cell=MM):
    """A short current along z in the middle of a cube of empty space.

    Returns Ez 8 cells away from it along x and 8 cells away along each of the three axes.
    """
    model = _cube_with_a_source(half_width, boundaries, pml_cells, steps, bandwidth, cell)
    solver = make_solver(model)
    solver.run(steps)
    return np.array([solver.probe("beside"), solver.probe("diagonal")])


def _cube_with_a_source(half_width, boundaries, pml_cells, steps, bandwidth, cell):
    line = np.arange(2 * half_width + 1) * cell
    model = FdtdModel(line, line, line, boundaries=boundaries, pml_cells=pml_cells)
    center, there = half_width, half_width + 8
    model.add_source("Ez", (center,) * 3, gaussian_pulse(model.dt, steps, bandwidth))
    model.add_probe("beside", "Ez", (there, center, center))
    model.add_probe("diagonal", "Ez", (there, there, there))
    model.add_probe("diagonal_x", "Ex", (there, there, there))
    model.add_probe("diagonal_y", "Ey", (there, there, there))
    return model


def left_after_pulse_db(make_solver, pml_cells, bandwidth, steps, cell=MM):
    """What an absorbing layer sends back after the pulse of `radiated_signal` has passed.

    Without reflections the field would then be zero, so this needs no reference. Returns the
    largest Ez on the diagonal relative to the largest Ez there before, and the same for the whole
    vector E. The near field of the source has almost no Ez on the diagonal, so the first measure is
    the stricter one.
    """
    model = _cube_with_a_source(10 + pml_cells, "cpml", pml_cells, steps, bandwidth, cell)
    solver = make_solver(model)
    solver.run(steps)
    ez = np.abs(solver.probe("diagonal"))
    e = np.sqrt(ez**2 + solver.probe("diagonal_x") ** 2 + solver.probe("diagonal_y") ** 2)
    length_of_pulse = 9 * 0.58 / bandwidth
    travel_time = 8 * np.sqrt(3) * cell / C0
    passed = int(1.1 * (length_of_pulse + travel_time) / model.dt)
    if passed > steps // 2:
        raise ValueError("the run is too short for this pulse")
    return tuple(20 * np.log10(signal[passed:].max() / signal.max()) for signal in (ez, e))


def reflection_db(signal, reference):
    """Largest deviation from a reference without reflections, relative to its largest value.

    The signal may be longer than the reference, if the reference has died out. This matters: part
    of the reflection comes back long after the pulse has passed.
    """
    peak = np.abs(reference).max(axis=-1)
    missing = signal.shape[-1] - reference.shape[-1]
    if missing > 0 and np.any(np.abs(reference[:, -1]) > 1e-6 * peak):
        raise ValueError("the reference ends before the pulse has passed")
    error = np.abs(signal - np.pad(reference, [(0, 0), (0, missing)])).max(axis=-1) / peak
    return 20 * np.log10(error)


def busy_model(boundaries="cpml", seed=1):
    """A small problem that uses every feature of the solvers, to compare them with each other."""
    random = np.random.default_rng(seed)
    x, y, z = (
        np.concatenate([[0.0], np.cumsum(random.uniform(0.7, 1.3, n))]) * MM for n in (21, 17, 19)
    )
    model = FdtdModel(x, y, z, boundaries=boundaries, pml_cells=5)
    model.add_dielectric((0, x[-1]), (0, y[-1]), (0, z[7]), 4.2, conductivity=0.5)
    model.add_dielectric((x[7], x[10]), (y[4], y[8]), (z[7], z[-1]), 9.0)
    model.add_conductor((x[8], x[12]), (y[6], y[9]), (z[7], z[7]))
    model.add_conductor((x[14], x[15]), (y[6], y[7]), (z[0], z[7]))
    pulse = gaussian_pulse(model.dt, 60, bandwidth=60e9)
    model.add_source("Ez", (9, slice(4, 9), 8), pulse, weights=np.arange(1, 6))
    model.add_source("Ex", (11, 8, 10), pulse[::-1])
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        model.add_probe(name, name, (slice(7, 12), 8, 9), weights=np.arange(5) - 1.5)
    # On points of a source, where it matters that sources act before the probes are recorded.
    model.add_probe("at_source", "Ez", (9, slice(4, 9), 8))
    return model


def busy_model_with_more_probes(boundaries="cpml"):
    """busy_model with two probes added, to compare ways of recording them.

    The probes of busy_model cover all six fields with 5 points each. The two added here have other
    numbers of points, so that mixed up columns show. One shares points with the probe "Ez", the
    other one needs two blocks of 128 threads.
    """
    model = busy_model(boundaries)
    model.add_probe("shared points", "Ez", (slice(9, 12), 8, 9), weights=[1, 2, 4])
    plane = np.arange(22 * 10).reshape(22, 10)
    model.add_probe("plane", "Hy", (slice(None), slice(4, 14), 9), weights=plane)
    return model


def start_from_noise(solver, model, seed=2):
    """Random E at every edge that is not a conductor, so that no term of the equations is idle."""
    random = np.random.default_rng(seed)
    for name, (_, cb) in model.e_coefficients().items():
        solver.set_field(name, np.where(cb > 0, random.normal(size=model.shape), 0.0))
