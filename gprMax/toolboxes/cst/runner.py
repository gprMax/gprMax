"""Run gprMax DGTD and write the results beside a CST project."""

import json

import gprMax as g

from .arrays import write_array_pattern
from .diagnostics import compare_scattering, write_summary
from .project import read_project, source_channels
from .publish import _publish, check_target, publish
from .scene import build_scene
from .terminals import feed_report, terminal_column


def _compare_levels(directory, report, solve):
    """Run only the predecessors of the actual, accepted final mesh."""
    accepted = [step["mesh_sha256"] for step in report["refinement"] if step["accepted"]]
    if not accepted:
        print("No refinement accepted. No mesh comparison is available.")
        return
    previous = last_reason = None
    comparisons = []
    for level, mesh in enumerate([report["base_mesh_sha256"], *accepted]):
        if level == len(accepted):
            current, summary = directory, report
        else:
            current = directory / f"level_{level}"
            solve(current, level)
            summary = write_summary(current)
        if summary["mesh_sha256"] != mesh:
            raise ValueError(f"DGTD did not reproduce mesh level {level} for comparison")
        path = current / "simulation_sparameters.csv"
        if previous is not None:
            changes = compare_scattering(previous, path)
            comparisons.append(
                dict(
                    level=level,
                    both_transients_converged=last_reason == summary["reason"] == "converged",
                    channels=changes,
                )
            )
            for channel in changes:
                print(
                    f"Mesh {level - 1} -> {level}, {channel['source']} to {channel['destination']}, "
                    f"max |delta S| = {channel['max_abs_delta_s']} on {channel['common_points']} frequencies"
                )
        previous, last_reason = path, summary["reason"]
    (directory / "mesh_comparison.json").write_text(
        json.dumps(comparisons, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def run_project(
    project,
    target=None,
    *,
    source=None,
    drives=None,
    modes_only=False,
    gpu=None,
    refinements=0,
    compare_refinements=False,
    **options,
):
    """Solve the saved excitation list as independent columns, or one coherent array.

    With no target, model.cst receives viewer data in model/Result and raw
    files in model/DGTD. The input archive stays unchanged. Supply an unused
    target .cst path to create a copy with its own results. Return the path
    to the project to open in CST.

    The DGTD mesh and stopping criteria are independent of CST settings.
    Use refinements for up to two mesh passes. Set round_trips to adjust
    the automatic time limit or duration (s) to override it. Pass energy_db,
    dft_tolerance and consecutive to control early stopping in build_scene.
    Feed dimensions follow build_scene. Face ports default to fitted sheets.
    Supply face_thicknesses to extrude selected faces into volumes in metres.
    """
    model = read_project(project)
    target = check_target(project, target, run=True)
    if options.get("points") is None:
        options["points"] = model.sweep_points
    root = target.with_suffix("") / "DGTD"
    plane = model.plane_wave is not None
    if modes_only and (not model.ports or refinements):
        raise ValueError("Modes preview requires waveguide ports and no refinement")
    if compare_refinements and (not refinements or plane or model.voltage_port or drives):
        raise ValueError("Mesh comparison requires refined, isolated port excitations")
    if source is not None and (drives is not None or plane):
        raise ValueError("Select either an isolated source, plane wave or array drives")
    if plane or drives is not None:
        sources = [None]
    else:
        sources = [tuple(source)] if source is not None else source_channels(model)
        if not sources:
            raise ValueError("No CST source channels selected")
    if modes_only:
        sources = sources[:1]
    feeds = feed_report(
        model,
        feed_widths=options.get("feed_widths"),
        feed_radii=options.get("feed_radii"),
        feed_cylinder_radii=options.get("feed_cylinder_radii"),
        load_cylinder_radii=options.get("load_cylinder_radii"),
        face_thicknesses=options.get("face_thicknesses"),
        load_radii=options.get("load_radii"),
        load_widths=options.get("load_widths"),
        curvature_points=options.get("curvature_points"),
    )
    directories = []
    reports = []
    active = drives is not None and len(drives) > 1
    for channel in sources:
        directory = root if len(sources) == 1 else root / f"port{channel[0]}_mode{channel[1]}"

        def solve(folder, level, channel=channel):
            # Pilot refinement starts on the original mesh. Reproduce that
            # mesh at level zero without introducing a new feed sizing trial.
            settings = (
                dict(options, feed_refinement=False) if refinements and not level else options
            )
            scene = build_scene(model, refinements=level, source=channel, drives=drives, **settings)
            folder.mkdir(parents=True)
            if model.materials:
                (folder / "materials.json").write_text(
                    json.dumps(model.materials, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
            if feeds:
                (folder / "volume_feeds.json").write_text(
                    json.dumps(feeds, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
            g.run(
                scenes=[scene],
                outputfile=folder / "simulation",
                geometry_only=modes_only,
                gpu=None if gpu is None else [gpu],
            )
            if model.discrete and not model.voltage_port:
                terminal_column(
                    folder,
                    model,
                    [channel[0]] if channel else [p for p, m in drives],
                    options["points"],
                )

        solve(directory, refinements)
        directories.append(directory)
        if not modes_only:
            write_array_pattern(model, directory)
            report = write_summary(directory)
            reports.append(report)
            if compare_refinements:
                _compare_levels(directory, report, solve)
    if read_project(project) != model:
        raise ValueError("The CST input changed during the simulation")
    suffix = "simulation_active_sparameters.csv" if active else "simulation_sparameters.csv"
    scattering = (
        [] if modes_only or plane or model.voltage_port else [d / suffix for d in directories]
    )
    solutions = [] if modes_only else [d / "simulation.h5" for d in directories]
    if model.frequencies("efield", "hfield") and len({r["mesh_sha256"] for r in reports}) > 1:
        # A native tetrahedral view can reference only one mesh at a time.
        for folder, solution, csv in zip(directories, solutions, scattering):
            publish(
                project,
                folder / "fields.cst",
                modes=folder / "cst.modes.h5",
                solution=solution,
                scattering=[csv],
            )
        solutions = []
        print("Independent meshes. Open fields.cst under each channel for volume fields.")
    if not modes_only and source is None and drives is None:
        for i, (name, rows) in enumerate(model.combinations, 1):
            weights = {(port, mode): (amp, phase, 0) for port, mode, amp, phase in rows}
            print(f"Solving saved excitation combination {name!r}")
            run_project(
                project,
                root / f"combination_{i}.cst",
                drives=weights,
                gpu=gpu,
                refinements=refinements,
                **options,
            )
    return _publish(
        project,
        target,
        modes=directories[0] / "cst.modes.h5",
        solution=solutions,
        scattering=scattering,
        active=active,
    )
