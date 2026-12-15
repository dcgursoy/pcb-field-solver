"""Run one case of pcbfield.openems_export, a line or a via, in openEMS (design log, D-026, D-034).

Usage, with the Python of openEMS's own environment (design log, D-012):

    ~/opt/openEMS/venv/bin/python crosscheck/openems_line.py CASE.json OUT_DIR [THREADS]

It imports only json, numpy and openEMS's own packages, not the project, so that the two solvers
share nothing but the case. In OUT_DIR it writes:

- sim/: openEMS's files, among them one record per probe of the case, under the probe's name;
- mesh.json: the mesh openEMS was set up with, read from its structure after the run. openEMS.Run
  sets up the engine from this structure in memory, not from a file;
- mesh_xml.json: the mesh as openEMS reads it back from an XML file of the case. CSXCAD writes the
  lines with 15 significant digits, so these differ from the case in the last digits;
- native.json: openEMS's own results for its ports (MSLPort.CalcPort);
- run.json: versions, time step, steps and wall time.

The mesh is set as it is, without smoothing. openEMS's MSLPort excites the line and is evaluated by
openEMS. It measures the current with a loop one cell high around the plane of its metal sheet, made
for a trace without thickness; around a thick trace that loop cuts through the copper and misses the
current on its sides. So the loop of each MSLPort current probe is replaced by the loop around the
whole trace given in the case, at the same z. The rest of the port, its voltage probes and its
evaluation, are openEMS's own.

A case with magnetic walls gives the time step (pcbfield design log, B-021): openEMS then warns that
the step is larger than its own estimate. Other cases leave the choice to openEMS.

openEMS stops at max_steps without an error. A record cut off early is wrong at low frequencies
without any sign of it (pcbfield design log, B-011), so the run raises if it has reached max_steps.
"""

import json
import sys
import time
from pathlib import Path

import CSXCAD
import numpy as np
import openEMS as openems_package
from CSXCAD import ContinuousStructure
from openEMS import openEMS

# A time-domain probe records every Nyquist / over_sampling steps, at least every step. This is far
# above any Nyquist number of these cases, so the probes record every step.
EVERY_STEP = 10**9


def build(case):
    """The openEMS simulation and its ports for a case."""
    fdtd = openEMS(NrTS=case["max_steps"], EndCriteria=case["end_criteria"])
    if case["time_step"] is not None:
        fdtd.SetTimeStep(case["time_step"])
    excitation = case["excitation"]
    frequency = excitation["nyquist_frequency"]
    fdtd.SetCustomExcite(excitation["function"], frequency, frequency)
    fdtd.SetBoundaryCond(case["boundaries"])

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1)  # lengths in m
    for axis in "xyz":
        grid.SetLines(axis, np.array(case["mesh"][axis]))

    priorities = case["priorities"]
    for n, dielectric in enumerate(case["dielectrics"]):
        material = csx.AddMaterial(
            f"dielectric{n}", epsilon=dielectric["eps_r"], mue=dielectric.get("mu_r", 1.0)
        )
        material.AddBox(*dielectric["box"], priority=priorities["dielectric"])
    metal = csx.AddMetal("pec")
    for box in case["conductors"]:
        metal.AddBox(*box, priority=priorities["conductor"])

    for probe in case["probes"]:
        if probe["kind"] == "voltage":
            prop = csx.AddProbe(probe["name"], p_type=0, over_sampling=EVERY_STEP)
        else:
            prop = csx.AddProbe(probe["name"], p_type=1, norm_dir=2, over_sampling=EVERY_STEP)
        prop.AddBox(probe["start"], probe["stop"])

    ports = []
    for spec in case["native_ports"]:
        port = fdtd.AddMSLPort(
            spec["number"],
            metal,
            spec["start"],
            spec["stop"],
            "z",
            "y",
            excite=1 if spec["excite"] else 0,
            MeasPlaneShift=spec["meas_plane_shift"],
            priority=priorities["conductor"],
        )
        (low_x, low_y), (high_x, high_y) = spec["current_loop"]
        for name in port.I_filenames:
            (prop,) = csx.GetPropertiesByName(name)
            (box,) = prop.GetAllPrimitives()
            z = box.GetStart()[2]
            box.SetStart([low_x, low_y, z])
            box.SetStop([high_x, high_y, z])
        ports.append(port)
    return fdtd, csx, ports


def mesh_lines(csx):
    return {axis: csx.GetGrid().GetLines(axis).tolist() for axis in "xyz"}


def read_back_mesh(csx, path):
    """The mesh lines of the case as openEMS reads them from an XML file of the case."""
    csx.Write2XML(str(path))
    other = ContinuousStructure()
    other.ReadFromXML(str(path))
    return mesh_lines(other)


def steps_run(sim):
    """Time step and number of steps from the record of a voltage probe."""
    data = np.loadtxt(sim, comments="%", ndmin=2)
    dt = (data[-1, 0] - data[0, 0]) / (len(data) - 1)
    return dt, int(round(data[-1, 0] / dt))


def main(case_path, out_dir, threads=0):
    case = json.loads(Path(case_path).read_text())
    out = Path(out_dir)
    sim = out / "sim"
    out.mkdir(parents=True, exist_ok=True)

    fdtd, csx, ports = build(case)
    mesh = read_back_mesh(csx, out / "mesh.xml")
    (out / "mesh_xml.json").write_text(json.dumps(mesh))

    start = time.perf_counter()
    fdtd.Run(str(sim), cleanup=True, numThreads=threads)
    seconds = time.perf_counter() - start
    (out / "mesh.json").write_text(json.dumps(mesh_lines(csx)))

    voltage = next(p["name"] for p in case["probes"] if p["kind"] == "voltage")
    dt, steps = steps_run(sim / voltage)
    if steps >= case["max_steps"] - 1:
        raise RuntimeError(
            f"openEMS stopped at max_steps {case['max_steps']}, not at its end criterion"
        )

    frequencies = np.array(case["frequencies"])
    native = []
    for spec, port in zip(case["native_ports"], ports, strict=True):
        port.CalcPort(str(sim), frequencies, ref_plane_shift=spec["reference_plane_shift"])
        results = {
            "zc": port.Z_ref,
            "beta": port.beta,
            "incident": port.uf_inc,
            "reflected": port.uf_ref,
        }
        native.append(
            {key: [np.real(v).tolist(), np.imag(v).tolist()] for key, v in results.items()}
        )
    (out / "native.json").write_text(
        json.dumps({"frequencies": frequencies.tolist(), "ports": native})
    )

    info = {
        "openems_version": getattr(openems_package, "__version__", "unknown"),
        "csxcad_version": getattr(CSXCAD, "__version__", "unknown"),
        "dt": dt,
        "steps": steps,
        "seconds": seconds,
        "threads": threads,
        "cells": [len(case["mesh"][axis]) - 1 for axis in "xyz"],
    }
    (out / "run.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
