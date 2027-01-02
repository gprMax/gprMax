"""Run gprMax DGTD and write the results beside a CST project."""

import json
from contextlib import ExitStack

import gprMax as g

from .arrays import write_array_pattern
from .destination import destination
from .diagnostics import write_summary
from .project import excitation_plan, read_project
from .publish import _publish, publish
from .scene import (
    DEFAULT_DFT_TOLERANCE,
    DEFAULT_ENERGY_DB,
    DEFAULT_MESH,
    DEFAULT_PML_DB,
    build_scene,
    combination_drives,
)
from .terminals import feed_report, terminal_column


def run_project(
    project,
    target=None,
    *,
    overwrite=None,
    modes_only=False,
    step=None,
    step_materials=None,
    gpu=None,
    refinements=0,
    mesh=DEFAULT_MESH,
    pml_db=DEFAULT_PML_DB,
    duration=None,
    energy_db=DEFAULT_ENERGY_DB,
    dft_tolerance=DEFAULT_DFT_TOLERANCE,
):
    """Run the saved CST excitations and return the project to open in CST.

    If results exist, ask before meshing. Return None if the user exits.
    For unattended runs, overwrite=True replaces DGTD and Result after
    success and overwrite=False keeps existing results in place and numbers the copy.
    A separate target names a copy. Duration is in seconds. Set energy_db=None
    to disable early stopping. Mesh presets and the PML target in dB apply
    to every selected channel.
    """
    geometry = dict(step=step, step_materials=step_materials)
    model = read_project(project, **geometry)
    if modes_only and (not model.ports or refinements):
        raise ValueError("Modes preview requires waveguide ports and no refinement")
    cases = excitation_plan(model)
    settings = dict(
        mesh=mesh,
        pml_db=pml_db,
        refinements=refinements,
        duration=duration,
        energy_db=energy_db,
        dft_tolerance=dft_tolerance,
    )
    with ExitStack() as stack:
        output, folder = stack.enter_context(
            destination(project, target, run=True, overwrite=overwrite)
        )
        if output is None:
            print("Run cancelled. No files changed.")
            return None
        for i, case in enumerate(cases[:1] if modes_only else cases, 1):
            case_folder = folder
            if i > 1:
                copy = folder / "DGTD" / f"combination_{i}.cst"
                _, case_folder = stack.enter_context(destination(project, copy, run=True))
            if case["kind"] == "combination":
                print(f"Solving saved excitation combination {case['label']!r} in {case_folder.name}")
            _run_case(project, model, case_folder, case, modes_only, gpu, settings, geometry)
    return output


def _run_case(project, model, folder, case, modes_only, gpu, settings, geometry):
    root = folder / "DGTD"
    plane = case["kind"] == "plane_wave"
    drives = combination_drives(case) if "drives" in case else None
    active = drives is not None and len(drives) > 1
    sources = case.get("channels", [None])
    if modes_only:
        sources = sources[:1]
    feeds = feed_report(model)
    directories = []
    reports = []
    for channel in sources:
        directory = root
        if len(sources) > 1:
            directory = root / f"port{channel[0]}_mode{channel[1]}"
            print(f"Solving port {channel[0]}, mode {channel[1]}")
        scene = build_scene(model, source=channel, drives=drives, **settings)
        directory.mkdir(parents=True)
        for name, data in (("materials", model.materials), ("feeds", feeds)):
            if data:
                (directory / f"{name}.json").write_text(
                    json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
        g.run(
            scenes=[scene],
            outputfile=directory / "simulation",
            geometry_only=modes_only,
            gpu=None if gpu is None else [gpu],
        )
        directories.append(directory)
        if not modes_only:
            reports.append(write_summary(directory))
            if model.discrete and not model.voltage_port:
                ports = [channel[0]] if channel else [p for p, m in drives]
                terminal_column(directory, model, ports, model.sweep_points)
            write_array_pattern(model, directory)
    if read_project(project, **geometry) != model:
        raise ValueError("The CST input changed during the simulation")
    suffix = "simulation_active_sparameters.csv" if active else "simulation_sparameters.csv"
    scattering = (
        [] if modes_only or plane or model.voltage_port else [d / suffix for d in directories]
    )
    solutions = [] if modes_only else [d / "simulation.h5" for d in directories]
    if model.frequencies("efield", "hfield") and len({r["mesh_sha256"] for r in reports}) > 1:
        # A native tetrahedral view can reference only one mesh at a time.
        for directory, solution, csv in zip(directories, solutions, scattering):
            publish(
                project,
                directory / "fields.cst",
                modes=directory / "cst.modes.h5",
                solution=solution,
                scattering=[csv],
                **geometry,
            )
        solutions = []
        print("Independent meshes. Open fields.cst under each channel for volume fields.")
    _publish(
        project,
        folder,
        modes=directories[0] / "cst.modes.h5",
        solution=solutions,
        scattering=scattering,
        active=active,
        **geometry,
    )
