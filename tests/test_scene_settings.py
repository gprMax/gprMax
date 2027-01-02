"""Numerical commands are selected by the scene's domain, regardless of order."""

import os
import sys
from importlib.util import find_spec
from math import inf

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.scene_settings import SceneSettingsWarning, resolve_scene

needs_gmsh = pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")


@pytest.fixture
def strict_preflight(monkeypatch):
    """Reach strict run validation even on a host without a mesher."""
    monkeypatch.setattr("gprMax.dgtd.require_gmsh", lambda: None)


def scene_for(domain, *commands, spacing=True):
    scene = g.Scene()
    for obj in commands:
        scene.add(obj)
    if spacing:
        scene.add(g.Discretisation((0.001, 0.001, 0.002)))
    scene.add(domain(p1=(0.012, 0.012, inf)))
    scene.add(g.PMLThickness(0))
    scene.add(g.TimeWindow(time=2e-11))
    scene.add(g.OMPThreads(1))
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=2e9, id="w"))
    return scene


def test_coupled_run_checks_gmsh_before_setup(monkeypatch, tmp_path):
    scene = g.Scene()
    scene.add(g.Domain(p1=(0.012,) * 3))
    scene.add(g.Discretisation((0.001,) * 3))
    scene.add(g.PMLThickness(0))
    scene.add(g.TimeWindow(iterations=2))
    scene.add(g.SubGridDGTD((0.004,) * 3, (0.008,) * 3))
    monkeypatch.setitem(sys.modules, "gmsh", None)
    with pytest.raises(ImportError, match="DGTD requires the Gmsh Python module"):
        g.run(scenes=[scene], outputfile=tmp_path / "coupled", log_level=40)


def test_unloadable_gmsh_only_affects_dgtd(monkeypatch, tmp_path):
    # The isolated meshing worker inherits PYTHONPATH, not the caller's
    # already loaded Python modules.
    (tmp_path / "gmsh.py").write_text('raise OSError("libGLU.so.1: cannot open shared object file")')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)

    def model(domain):
        return scene_for(
            domain,
            g.HertzianDipole((0.004, 0.006, inf), "z", "w"),
            g.Rx((0.008, 0.006, inf), outputs=["Ez"]),
        )

    g.run(scenes=[model(g.Domain)], outputfile=tmp_path / "yee", log_level=40)
    assert (tmp_path / "yee.h5").is_file()
    with pytest.raises(ImportError, match="libGLU.*libglu1-mesa"):
        g.run(scenes=[model(g.DGTDDomain)], outputfile=tmp_path / "dg", log_level=40)


def test_domain_selects_controls_without_mutating_the_input():
    controls = (
        g.DGTDMesh(max_frequency=10e9, max_size=0.003),
        g.DGTDSolver(field_order=3, time_integrator="rk4"),
        g.MagneticAveraging("arithmetic"),
        g.DispersiveAveraging(),
        g.Box(p1=(0, 0, 0), p2=(0.006, 0.004, inf), material_id="free_space", averaging="n"),
    )
    scene = scene_for(g.DGTDDomain, *controls)
    before = scene.dgtd_domain
    for _ in range(2):
        report = scene.validate()
        assert "P3" in report.settings["DGTDSolver"]
        assert report.defaults["DGTDSolver.courant"] == 0.75
        assert "0.003" in report.settings["DGTDMesh"]
        for name in ("MagneticAveraging", "DispersiveAveraging", "Box.averaging", "mesh sizing only"):
            assert any(name in item for item in report.ignored)
        assert scene.dgtd_domain is before and before.solver.field_order == 2
        assert before._declarations == set() and before.mesh.max_size is None
        assert scene.domain_settings == list(controls[:2])
    report = scene_for(g.Domain, *controls).validate()
    assert len(report.ignored) == 2
    assert report.settings["MagneticAveraging"] == "arithmetic"
    assert report.settings["DispersiveAveraging"]
    assert report.settings["Grid cells"] == (12, 12, 1)


@pytest.mark.parametrize("policies_first", [False, True])
def test_refinement_and_convergence_shortcuts(policies_first):
    hp = g.DGTDHPRefinement()
    policies = [g.DGTDMeshRefinement(hp_refinement=hp),
                g.Convergence(frequencies=(1e9,))]
    controls = [g.DGTDSolver(field_order=3), *policies, g.Rx((0.004, 0.004, inf), outputs=["Ez"])]
    if policies_first:
        controls.reverse()
    scene = scene_for(g.DGTDDomain, *controls)
    resolved, _ = resolve_scene(scene)
    solver = resolved.dgtd_domain.solver
    assert solver.mesh_refinement is policies[0]
    assert solver.mesh_refinement.hp_refinement is hp
    assert solver.convergence is policies[1]
    assert scene.dgtd_domain.solver.convergence is None
    report = scene_for(g.Domain, *controls).validate()
    assert len(report.ignored) == 2
    assert report.settings["Convergence"] is policies[1]


@pytest.mark.parametrize("duplicate", [
    (g.DGTDMesh(), g.DGTDMesh()),
    (g.DGTDSolver(), g.DGTDSolver()),
    (g.DGTDSolver(mesh_refinement=True), g.DGTDMeshRefinement(hp_refinement=True)),
    (g.DGTDMeshRefinement(), g.DGTDMeshRefinement()),
    (g.Convergence(), g.DGTDSolver(convergence=g.Convergence())),
])
def test_duplicate_active_commands_fail(duplicate):
    with pytest.raises(ValueError, match="Duplicate"):
        scene_for(g.DGTDDomain, *duplicate, g.Rx((0.004, 0.004, inf), outputs=["Ez"])).validate()


def test_domain_and_scene_mesh_conflict():
    scene = scene_for(g.DGTDDomain, g.DGTDMesh())
    scene.dgtd_domain.add(g.DGTDMesh())
    with pytest.raises(ValueError, match="Duplicate DGTD mesh"):
        scene.validate()


@needs_gmsh
@pytest.mark.parametrize("location", ["domain", "scene"])
def test_nested_convergence_infers_frequencies_without_mutating_solver(location, tmp_path):
    solver = g.DGTDSolver(convergence=g.Convergence())
    scene = scene_for(g.DGTDDomain, spacing=False)
    owner = scene.dgtd_domain if location == "domain" else scene
    owner.add(solver)
    owner.add(g.HertzianDipole((0.004, 0.006, inf), "z", "w"))
    owner.add(g.Rx((0.008, 0.006, inf), outputs=["Ez"]))
    preview = scene.validate(strict=True)
    assert preview.defaults["Convergence.frequencies"] == "(2000000000.0,) Hz"
    assert preview.settings["Convergence"].frequencies == (2e9,)
    assert not solver.convergence.frequencies
    with pytest.warns(SceneSettingsWarning, match="Convergence.frequencies"):
        g.run(scenes=[scene], strict=True, outputfile=tmp_path / "nested", log_level=40)
    with h5py.File(tmp_path / "nested.h5") as result:
        np.testing.assert_array_equal(result["dgtd/convergence/frequencies_Hz"][:], [2e9])
    assert not solver.convergence.frequencies


@pytest.mark.parametrize("frequencies", [(), (1e9,)])
@pytest.mark.parametrize("dft_tolerance", [None, 1e-3])
def test_2d_yee_voltage_drive_needs_an_observation_for_dft(frequencies, dft_tolerance):
    scene = scene_for(
        g.Domain, g.VoltageSource((0.004, 0.006, inf), "z", 50, "w"),
        g.Convergence(frequencies=frequencies, dft_tolerance=dft_tolerance),
    )
    if dft_tolerance is not None:
        with pytest.raises(ValueError, match="2D FDTD VoltageSource.*Add an Rx"):
            scene.validate()
        scene.add(g.Rx((0.008, 0.006, inf), outputs=["Ez"]))
    assert scene.validate().settings["Convergence"].frequencies == (frequencies or (2e9,))


def _yee_domain(size, *commands):
    scene = g.Scene()
    for obj in (g.Domain(size), g.Discretisation((0.001,) * 3), g.TimeWindow(iterations=5), *commands):
        scene.add(obj)
    return scene


def test_explicit_3d_override_by_a_single_cell_is_reported(tmp_path):
    scene = _yee_domain((0.04, 0.04, 0.001), g.DomainMode("3D"))
    report = scene.validate()
    assert report.defaults["DomainMode"] == "2D TMz"
    assert "DomainMode('3D')" in report.ignored[0]
    with pytest.raises(ValueError, match="strict=True rejects ignored settings"):
        scene.validate(strict=True)
    with pytest.warns(SceneSettingsWarning, match="Ignored DomainMode"):
        g.run(scenes=[scene], geometry_only=True, outputfile=tmp_path / "planar", log_level=40)


@pytest.mark.parametrize("mode", [None, "TM", "TE"])
def test_preview_rejects_more_than_one_invariant_axis(mode):
    scene = _yee_domain((0.04, 0.001, 0.001 if mode is None else inf), g.PMLThickness(0))
    if mode:
        scene.add(g.DomainMode(mode))
    with pytest.raises(ValueError, match="more than one invariant axis"):
        scene.validate()


@pytest.mark.parametrize("explicit", [True, False])
def test_preview_checks_opposing_pml_after_symmetry_and_planar_reduction(explicit):
    scene = _yee_domain((0.012, 0.03, inf))
    if explicit:
        scene.add(g.PMLThickness(10))
    with pytest.raises(ValueError, match="PML has too many cells"):
        scene.validate()
    scene.add(g.SymmetryBoundary(face="x0", type="pec"))
    assert scene.validate().settings["PMLThickness"] == "(0, 10, 0, 10, 10, 0) cells"


def test_inactive_waveform_does_not_refine_the_dg_mesh():
    scene = scene_for(g.DGTDDomain, spacing=False)
    expected = scene.validate().defaults["DGTDMesh"]
    scene.add(g.Waveform(wave_type="sine", amp=0, freq=1e12, id="off"))
    assert scene.validate().defaults["DGTDMesh"] == expected


def test_preview_preserves_iterator_inputs_and_reports_grid_rounding(tmp_path):
    scene = g.Scene()
    scene.add(g.Domain(iter((0.024, 0.032, inf))))
    scene.add(g.Discretisation(iter((0.001, 0.002, 0.003))))
    scene.add(g.PMLThickness(iter((2, 2, 0, 2, 2, 0))))
    scene.add(g.SrcSteps(iter((0.0012, 0, 0))))
    scene.add(g.TimeWindow(iterations=5))
    scene.add(g.Rx((0.01, 0.01, inf), outputs=["Ez"]))
    scene.add(g.OMPThreads(1))
    report = scene.validate()
    assert "rounded from" in report.defaults["SrcSteps"]
    assert report.settings["PML depths"] == "(0.002, 0.004, 0, 0.002, 0.004, 0) m"
    assert report.settings == scene.validate().settings
    with pytest.warns(SceneSettingsWarning, match="SrcSteps"):
        g.run(scenes=[scene], outputfile=tmp_path / "iterator", log_level=40)
    with h5py.File(tmp_path / "iterator.h5") as result:
        assert result.attrs["dt"] == report.settings["Time step (s)"]
        np.testing.assert_array_equal(result.attrs["srcsteps"], [1, 0, 0])


@pytest.mark.usefixtures("strict_preflight")
@pytest.mark.parametrize("cls, option", [(g.Domain, "gpu_precision"), (g.DGTDDomain, "cpu_precision")])
def test_explicit_inactive_precision_triggers_strict_mode(tmp_path, cls, option):
    with pytest.raises(ValueError, match=option):
        g.run(scenes=[scene_for(cls)], outputfile=tmp_path / "inactive", strict=True,
              geometry_only=True, log_level=40, **{option: "single"})


def test_tracking_controls_match_default_and_manual_group_policies():
    def port(**kwargs):
        return g.EigenmodePort(
            port=1, direction="+", modes=(1, 2), p1=(0, 0, 0), p2=(0, 0.01, inf),
            anchors=(2e9,), **kwargs
        )

    report = scene_for(g.Domain, port(matched=True)).validate()
    assert report.defaults["EigenmodePort[1].tracking"] == "auto"
    assert report.defaults["EigenmodePort[1].midpoint_refinement"]
    assert "length_cells=30" in report.defaults["EigenmodePort[1].matched"]
    report = scene_for(g.Domain, port(degenerate=(1, 2))).validate()
    assert report.defaults["EigenmodePort[1].tracking"] == "legacy"
    with pytest.raises(ValueError, match="degenerate"):
        scene_for(g.Domain, port(degenerate=(1, 2), tracking="auto")).validate(strict=True)
    report = scene_for(g.DGTDDomain, port(tracking_config={"midpoint_refinement": False})).validate()
    assert report.settings["EigenmodePort[1].midpoint_refinement"] is False
    assert report.defaults["EigenmodePort[1].midpoint_tolerance"] == 3e-4
    assert "EigenmodePort[1].tracking_config.midpoint_refinement" not in report.ignored


def test_no_spacing_uses_native_dg_defaults_and_names_units():
    scene = scene_for(g.DGTDDomain, spacing=False)
    scene.add(g.HertzianDipole((0.004, 0.006, inf), "z", "w"))
    report = scene.validate()
    assert "max_frequency=8e+09" in report.defaults["DGTDMesh"]
    assert "P2" in report.defaults["DGTDSolver"]
    assert "lts-ab3" in report.defaults["DGTDSolver"]
    assert "Discretisation" not in report.settings
    assert "native" in report.settings["Dipole units"]


@needs_gmsh
def test_automatic_controls_allowed_in_strict_mode(tmp_path):
    scene = scene_for(g.DGTDDomain)
    report = scene.validate(strict=True)
    assert "max_size=0.002" in report.defaults["DGTDMesh"]
    with pytest.warns(SceneSettingsWarning, match="Automatically applied"):
        g.run(scenes=[scene], outputfile=tmp_path / "preview", strict=True, geometry_only=True,
              hide_progress_bars=True, log_level=40)


@pytest.mark.usefixtures("strict_preflight")
@pytest.mark.parametrize("cls,control", [(g.Domain, g.DGTDMesh()), (g.DGTDDomain, g.MagneticAveraging())])
def test_strict_fails_before_any_scene_is_run(tmp_path, cls, control):
    scene = scene_for(cls, control)
    with pytest.raises(ValueError, match=type(control).__name__):
        scene.validate(strict=True)
    with pytest.raises(ValueError, match=type(control).__name__):
        g.run(scenes=[scene_for(g.Domain), scene], n=2, outputfile=tmp_path / "strict",
              strict=True, hide_progress_bars=True, log_level=40)
    assert not list(tmp_path.glob("*.h5"))


def test_physical_geometry_is_never_skipped():
    scene = scene_for(g.DGTDDomain)
    scene.add(g.Edge(p1=(0, 0, 0), p2=(0.01, 0, 0), material_id="pec"))
    with pytest.raises(TypeError, match="Edge"):
        scene.validate()
    with pytest.raises(TypeError, match="directly to DGTDDomain"):
        g.Scene().add(g.GmshGeometry("geometry.geo"))


def test_compatible_and_incompatible_pml_settings():
    for cls, other, own in ((g.Domain, "UPML", "HORIPML"), (g.DGTDDomain, "HORIPML", "UPML")):
        scene = scene_for(cls, g.PMLFormulation(other))
        scene.add(g.EigenmodeExcitation(port=1, mode=1, waveform="w", frequency=1e9))
        prepared, report = resolve_scene(scene, preview=False)
        assert any(other in s for s in report.ignored)
        assert any("EigenmodeExcitation.frequency" in s for s in report.ignored)
        assert any(isinstance(o, g.PMLFormulation) for o in scene.grid_objects)
        assert not any(isinstance(o, g.PMLFormulation) for o in prepared.grid_objects)
        with pytest.raises(ValueError, match="PMLFormulation"):
            scene.validate(strict=True)
        custom = scene_for(cls, g.PMLFormulation(other), g.PMLCFS(sigmascalingprofile="cubic"))
        with pytest.raises(ValueError, match="custom PML"):
            custom.validate()
        assert scene_for(cls, g.PMLFormulation(own)).validate().settings["PMLFormulation"] == own


def test_patch_settings_are_owned_by_patch():
    mesh = g.DGTDMesh(max_frequency=3e9)
    solver = g.DGTDSolver(field_order=1)
    patch = g.SubGridDGTD((0.002, 0.002, 0), (0.008, 0.008, inf),
                          id="local", mesh=mesh, solver=solver)
    scene = scene_for(g.Domain, g.DGTDMesh(max_frequency=5e9), g.DGTDSolver(field_order=5))
    scene.add(patch)
    report = scene.validate()
    assert patch.mesh is mesh and patch.solver is solver
    assert "P1" in report.settings["local.DGTDSolver"]
    assert "3e+09" in report.settings["local.DGTDMesh"]
    assert "match_yee=False" in report.settings["local.DGTDMesh"]
    assert "auto" in report.defaults["local.interface_matching"]
    assert len(report.ignored) == 2


@pytest.mark.parametrize("domain", [g.Domain, g.DGTDDomain])
@pytest.mark.parametrize("window", [
    g.TimeWindow(time=0), g.TimeWindow(time=np.nan), g.TimeWindow(iterations=False),
    g.TimeWindow(iterations=1.5), g.TimeWindow(),
])
def test_invalid_window_fails_during_preview(domain, window):
    scene = g.Scene()
    for command in (domain((0.04,) * 3), g.Discretisation((0.001,) * 3), window):
        scene.add(command)
    with pytest.raises(ValueError, match="time_window"):
        scene.validate()


def test_rounded_grid_and_requested_window_match_yee_output(tmp_path, capsys):
    scene = _yee_domain(
        (0.0404, 0.0397, inf), g.PMLThickness(0), g.OMPThreads(1),
        g.Rx((0.005, 0.005, inf), outputs=["Ez"]),
    )
    report = scene.validate(strict=True)
    assert "(0.04, 0.04, 0.001) m rounded from" in report.defaults["Yee grid size"]
    assert report.settings["TimeWindow"] == "5 samples"
    with pytest.warns(SceneSettingsWarning, match="Yee grid size"):
        g.run(scenes=[scene], outputfile=tmp_path / "rounded", log_level=20, hide_progress_bars=True)
    assert "Domain size: 0.04 x 0.04 x 0.001m" in capsys.readouterr().out
    with h5py.File(tmp_path / "rounded.h5") as result:
        assert report.settings["Yee samples"] == result.attrs["Iterations"]
        assert report.settings["Last Yee sample (s)"] == 4 * result.attrs["dt"]


@pytest.mark.parametrize("method", ["rk4", "ab3"])
def test_uniform_integrator_ignores_custom_lts_levels_and_reports_factor(method):
    scene = scene_for(g.DGTDDomain, g.TimeStepStabilityFactor(0.5),
                      g.DGTDSolver(time_integrator=method, lts_levels=2))
    report = scene.validate()
    assert report.settings["TimeStepStabilityFactor"] == 0.5
    expected = 0.375 if method == "rk4" else 0.125
    assert f"courant={expected}" in report.settings["DGTDSolver"]
    assert report.settings["TimeWindow"] == "2e-11 s"
    assert "Yee samples" not in report.settings
    assert any("DGTDSolver.lts_levels=2" in item for item in report.ignored)
    with pytest.raises(ValueError, match="lts_levels"):
        scene.validate(strict=True)


def test_coupled_solver_reports_requested_profile_and_uniform_step():
    scene = scene_for(g.Domain)
    scene.add(g.SubGridDGTD(
        (0.002, 0.002, 0), (0.008, 0.008, inf), id="patch", interface_matching="none",
        solver=g.DGTDSolver(time_integrator="verlet", lts_levels=1),
    ))
    report = scene.validate()
    assert report.settings["patch.interface_matching"] == "none"
    assert "patch.interface_matching" not in report.defaults
    assert any("patch.DGTDSolver.lts_levels=1" in item for item in report.ignored)


@pytest.mark.parametrize("domain,requested,active", [
    (g.Domain, "UPML", "HORIPML"), (g.DGTDDomain, "HORIPML", "UPML"),
])
def test_combined_pml_fallback_retains_depth_and_input(domain, requested, active):
    props = g.PMLProps(formulation=requested, thickness=3)
    scene = g.Scene()
    for obj in (domain((0.04,) * 3), g.Discretisation((0.001,) * 3),
                props, g.TimeWindow(iterations=3)):
        scene.add(obj)
    report = scene.validate()
    assert report.settings["PMLFormulation"] == active
    assert any(requested in item for item in report.ignored)
    key = "PMLThickness" if domain is g.DGTDDomain else "PML depths"
    assert report.settings[key] == "(0.003, 0.003, 0.003, 0.003, 0.003, 0.003) m"
    assert props in scene.single_use_objects and props.pml_formulation.formulation == requested
    with pytest.raises(ValueError, match="PMLFormulation"):
        scene.validate(strict=True)


def test_dgtd_preview_does_not_emit_setup_logs(caplog):
    scene = g.Scene()
    for obj in (g.DGTDDomain((0.04,) * 3), g.Discretisation((0.001,) * 3), g.TimeWindow(iterations=1)):
        scene.add(obj)
    with caplog.at_level("INFO", logger="gprMax.dgtd"):
        report = scene.validate()
    assert "nominal free-space frequency" in report.defaults["DGTDMesh"]
    assert report.settings["TimeWindow"] == "1 sample"
    assert not any(record.name.startswith("gprMax.dgtd.portable") for record in caplog.records)


@pytest.mark.integration
@pytest.mark.parametrize("cls", [g.Domain, pytest.param(g.DGTDDomain, marks=needs_gmsh)])
def test_one_warning_per_reused_scene_and_effective_output(tmp_path, cls):
    scene = scene_for(cls, g.DGTDSolver(field_order=1, time_integrator="rk4"),
                      g.MagneticAveraging("arithmetic"), g.DGTDMesh(max_size=0.002))
    scene.add(g.HertzianDipole((0.004, 0.006, inf), "z", "w"))
    scene.add(g.Rx((0.007, 0.006, inf), outputs=["Ez"]))
    stem = tmp_path / cls.__name__
    with pytest.warns(SceneSettingsWarning) as caught:
        g.run(scenes=[scene], outputfile=stem, n=2, geometry_fixed=True, i=3,
              log_level=40, hide_progress_bars=True)
    reports = [str(x.message) for x in caught if x.category is SceneSettingsWarning]
    assert len(reports) == 1
    warning = reports[0]
    assert "Ignored" in warning and "Automatically applied" in warning
    assert "MagneticAveraging" in warning and "DGTDSolver" in warning
    if cls is g.DGTDDomain:
        assert "P1" in warning and "rk4" in warning and "0.002 m" in warning
    with h5py.File(f"{stem}3.h5") as first, h5py.File(f"{stem}4.h5") as second:
        if cls is g.DGTDDomain:
            assert first["dgtd"].attrs["order"] == 1
            assert first["dgtd"].attrs["time_integrator"] == "rk4"
            np.testing.assert_array_equal(first["dgtd"].attrs["reference_spacing_m"],
                                          (0.001, 0.001, 0.002))
        else:
            np.testing.assert_array_equal(first.attrs["dx_dy_dz"], (0.001, 0.001, 0.002))
        np.testing.assert_array_equal(first["rxs/rx1/Ez"], second["rxs/rx1/Ez"])
        assert np.any(first["rxs/rx1/Ez"][:])
