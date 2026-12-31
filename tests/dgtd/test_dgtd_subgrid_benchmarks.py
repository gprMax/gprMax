"""Check benchmark configurations and the DGTD subgrid's discrete energy diagnostic."""

import json
from importlib.util import find_spec
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.constants import epsilon_0

pd = pytest.importorskip("pandas", reason="validation plot scripts require pandas")

from testing.dgtd import compare_integrators
from testing.dgtd.subgrid_interface_matching import compare as matching
from testing.dgtd.subgrid_pec_sphere import plot as sphere
from examples.dgtd_subgrid.pec_sphere.run_dgtd import build_scene
from testing.dgtd.subgrid_stability import plot as cavity
from testing.dgtd.subgrid_stability.run_dgtd import run
from examples.rcs.mie_dielectric import dielectric_sphere_bistatic_rcs


@pytest.mark.unit
@pytest.mark.parametrize("levels", [1, 2, 3, 4])
def test_clock_metadata_requires_complete_dyadic_blocks(tmp_path, levels):
    strides = [1, 2, 4, 8][:levels]
    with h5py.File(tmp_path / "clock.h5", "w") as h:
        h.attrs.update(Iterations=11, dt=16e-13)
        dg = h.create_group("dgtd")
        dg.attrs.update(
            time_integrator="lts-verlet",
            lts_levels=levels,
            backend="CUDA",
            mesh_sha256="test",
            tetrahedra=levels,
            slow_tetrahedra=levels - 1,
            order=2,
            coupling="dgtd_subgrid",
            dt=1e-13,
            substeps_per_half_step=8,
        )
        dg["element_time_stride"] = strides
        _, _, result = compare_integrators._metadata(h)
        assert result["lts_levels"] == levels
        assert result["stride_counts"] == {str(s): 1 for s in strides}
        if levels > 1:
            # The host interval still matches, but the exterior impulse
            # would land in the middle of a local step.
            dg.attrs["substeps_per_half_step"] = strides[-1] // 2
            h.attrs["dt"] = strides[-1] * dg.attrs["dt"]
            with pytest.raises(ValueError, match="time-step metadata"):
                compare_integrators._metadata(h)
        dg.attrs["lts_levels"] = 5
        with pytest.raises(ValueError, match="time-step metadata"):
            compare_integrators._metadata(h)


@pytest.mark.unit
def test_clock_comparison_rejects_mismatched_runs(tmp_path, monkeypatch):
    paths = [tmp_path / f"{name}.h5" for name in ("verlet", "lts-verlet")]
    for i, path in enumerate(paths):
        with h5py.File(path, "w") as h:
            h.attrs.update(Iterations=11, dt=1e-12)
            dg = h.create_group("dgtd")
            dg.attrs.update(
                time_integrator=path.stem,
                backend="CUDA",
                mesh_sha256="shared",
                tetrahedra=2,
                order=2,
                coupling="dgtd_subgrid",
                dt=1.25e-13,
                substeps_per_half_step=4,
            )
            if i:
                dg.attrs["lts_levels"] = 2
                dg.attrs["slow_tetrahedra"] = 1
                dg["element_time_stride"] = [1, 2]

    def sample(path):
        s = np.array([[0.01j * paths.index(path)], [0.9]])
        return s, None, None, None

    monkeypatch.setattr(compare_integrators, "load", sample)
    data = compare_integrators.compare("line", paths)
    assert data["runs"][1]["max_complex_s11_difference"] == pytest.approx(0.01)
    with pytest.raises(ValueError, match="one file per integrator"):
        compare_integrators.compare("line", paths[:1] * 2)
    for key in ("interface_matching", "interface_matching_version", "phase_correction"):
        with h5py.File(paths[1], "r+") as h:
            h["dgtd"].attrs[key] = "other"
        with pytest.raises(ValueError, match="interface"):
            compare_integrators.compare("line", paths)
        with h5py.File(paths[1], "r+") as h:
            del h["dgtd"].attrs[key]
    with h5py.File(paths[1], "r+") as h:
        h["dgtd"].attrs["constitutive_axes_xyz"] = "[1, 2, 3]"
    with pytest.raises(ValueError, match="constitutive"):
        compare_integrators.compare("line", paths)
    with h5py.File(paths[1], "r+") as h:
        del h["dgtd"].attrs["constitutive_axes_xyz"]
        h["dgtd"].attrs["impedance_sha256"] = '{"sheet": "different"}'
    with pytest.raises(ValueError, match="boundary"):
        compare_integrators.compare("line", paths)
    with h5py.File(paths[1], "r+") as h:
        del h["dgtd"].attrs["impedance_sha256"]
        h["dgtd"].attrs["integration_dt"] = 1e-13
    with pytest.raises(ValueError, match="integration step"):
        compare_integrators.compare("line", paths)
    with h5py.File(paths[1], "r+") as h:
        del h["dgtd"].attrs["integration_dt"]
        h["dgtd"].attrs["mesh_sha256"] = "other"
    with pytest.raises(ValueError, match="different mesh"):
        compare_integrators.compare("line", paths)
    with h5py.File(paths[1], "r+") as h:
        h["dgtd"].attrs["mesh_sha256"] = "shared"
        h["dgtd/element_time_stride"][:] = [1, 1]
    with pytest.raises(ValueError, match="time-step metadata"):
        compare_integrators.compare("line", paths)


@pytest.mark.unit
@pytest.mark.parametrize("method", ["rk4", "ab3", "lts-ab3", "verlet", "lts-verlet"])
def test_copper_wall_retains_method_and_exterior(method, tmp_path):
    import gprMax as g

    hybrid = method.endswith("verlet")
    bounds = dict(p1=(0.01,) * 3, p2=(0.05,) * 3)
    region = g.SubGridDGTD(**bounds) if hybrid else g.DGTDDomain(**bounds)
    region.add(g.SurfaceImpedance(id="copper", preset="copper", fit_frequency_range=(8e9, 12e9), fit_order=4))
    geometry = tmp_path / "wall.geo"
    geometry.write_text(
        """SetFactory("OpenCASCADE");
Box(1) = {0.01, 0.01, 0.01, 0.04, 0.04, 0.04};
Sphere(2) = {0.03, 0.03, 0.03, 0.005};
air() = BooleanDifference{ Volume{1}; Delete; }{ Volume{2}; Delete; };
wall() = Surface In BoundingBox{0.02, 0.02, 0.02, 0.04, 0.04, 0.04};
outer() = Boundary{ Volume{air()}; };
outer() = Abs(outer());
outer() -= wall();
Physical Volume("free_space") = {air()};
Physical Surface("outer") = {outer()};
Physical Surface("pec") = {wall()};
""",
        encoding="utf-8",
    )
    region.add(g.GmshGeometry(geometry, boundaries={"outer": "yee" if hybrid else "pec", "pec": "copper"}))
    region.add(g.DGTDMesh(max_frequency=12e9))
    region.add(g.DGTDSolver(time_integrator=method, lts_levels=3))
    spec = region.make_spec()
    assert spec.time_integrator == method
    assert spec.lts_levels == 3
    assert spec.boundaries["outer"] == ("yee" if hybrid else "pec")
    assert spec.boundaries["pec"] == "copper"
    assert any(obj.ID == "copper" for obj in region.host_children)


@pytest.mark.unit
def test_horn_comparison_checks_observation_grid(monkeypatch):
    from examples.dgtd.horn import spectra

    data = dict(
        port_f=np.linspace(8e9, 12e9, 41),
        s=np.full(41, 0.1j),
        power_fraction=np.ones(5),
        theta=np.repeat(np.arange(0, 181, 5), 72),
        phi=np.tile(np.arange(0, 360, 5), 37),
        direction=np.ones((5, 37 * 72)),
    )
    monkeypatch.setattr(spectra, "gprmax_results", lambda path: data)
    result = {}
    compare_integrators._horn("test.h5", result)
    assert result["peak_s11_db"] == pytest.approx(-20)
    data["phi"][0] = 90
    with pytest.raises(AssertionError):
        compare_integrators._horn("test.h5", {})


@pytest.mark.unit
def test_passive_patch_rejects_growing_mode_with_valid_port_flags():
    from examples.dgtd.microstrip_patch.plot import S_HZ, port_samples

    mask = np.ones((1, len(S_HZ)), bool)
    data = dict(
        coefficient_valid_S=mask,
        power_wave_valid_S=mask,
        frequency=S_HZ,
        S=np.full_like(mask, 10, dtype=complex),
    )
    with pytest.raises(ValueError, match="passive patch"):
        port_samples(data, "DGTD", 50.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    "options, expected",
    [({}, 1.0), ({"dielectric": 4}, 0.5), ({"host_courant": 0.5}, 0.5)],
)
def test_sphere_host_courant(options, expected):
    scene = build_scene(**options)
    factors = [
        o.stability_factor for o in scene.single_use_objects if hasattr(o, "stability_factor")
    ]
    assert factors == [expected]


@pytest.mark.unit
def test_archived_pec_comparison_uses_same_full_host_step():
    folder = Path(sphere.__file__).parent / "results"
    summary = pd.read_csv(folder / "run_summary.csv").set_index("method")
    profiles = {"none": 1, "compact": 3, "broadband": 4, "broadband-phase": 4, "auto": 4}
    assert set(summary.index) == {"fdtd_hsg", *profiles}
    dg = summary.loc[list(profiles)]
    assert (dg.integrator == "lts-verlet").all() and (dg.lts_levels == 4).all()
    assert (dg.geometry_order == 2).all() and (dg.curved_tetrahedra > 0).all()
    assert dg.slow_tetrahedra.nunique() == 1 and (dg.slow_tetrahedra > 0).all()
    assert dg.mesh_hash.nunique() == dg.local_dt_s.nunique() == 1
    assert (dg.matching_version == 1).all()
    assert (summary.weakest_incident_db >= -40).all()
    for name, rows in profiles.items():
        row = dg.loc[name]
        assert row.requested == name
        assert row.resolved == ("broadband" if name == "auto" else name)
        assert row.matching_rows == rows
        assert row.yee_trace == ("transverse-whitney" if rows == 4 else "whitney")
        assert row.phase_correction == ("aperture" if name == "broadband-phase" else "none")
    assert (summary.host_courant == 1).all()
    assert summary.host_dt_s.nunique() == summary.host_steps.nunique() == 1
    cuts = pd.read_csv(folder / "comparison.csv")
    np.testing.assert_allclose(cuts.auto_m2, cuts.broadband_m2, rtol=1e-9, atol=1e-16)
    theory = sphere.mie_cuts(None)
    np.testing.assert_allclose(cuts.Mie_m2, theory.ravel(), atol=1e-15)
    for method, row in summary.iterrows():
        values = cuts[method + "_m2"].to_numpy().reshape(theory.shape)
        assert np.isfinite(values).all() and (values >= 0).all()
        error = sphere.rms(sphere.relative_error(values, theory))
        assert error == pytest.approx(row.band_rms_relative_rcs_error, rel=1e-9)


@pytest.mark.unit
def test_archived_matching_gains_use_whitney_at_each_frequency():
    data = pd.read_csv(Path(matching.__file__).parent / "results" / "comparison.csv")
    assert set(data.azimuth_deg) == {0, 45}
    assert len(data) == 2 * 5 * len(matching.N)
    for _, group in data.groupby(["azimuth_deg", "cells_per_wavelength"]):
        rows = group.set_index("requested")
        assert set(rows.index) == {"none", "auto", "compact", "broadband", "broadband-phase"}
        assert rows.loc["auto", "resolved"] == "broadband"
        assert rows.loc["auto"].equals(rows.loc["broadband"])
        expected = 20 * np.log10(rows.loc["none", "upstream_residual"] / rows.upstream_residual)
        np.testing.assert_allclose(rows.gain_vs_whitney_dB, expected, atol=1e-12)


@pytest.mark.unit
def test_archived_whitney_probe_controls():
    folder = Path(matching.__file__).parent / "results"
    data = pd.read_csv(folder / "reflection.csv", float_precision="round_trip")
    assert len(data) == 42 and data.mesh_hash.nunique() == 1
    assert (data.host_courant == 0.5).all() and (data.probe_offset_cells == 3).all()
    assert (data.yee_trace == "whitney").all() and (data.interface_matching == "none").all()
    assert (data.order == 2).all() and (data.geometry_order == 1).all()
    assert (data.tetrahedra == 1477).all()
    assert np.isfinite(data[["relative_amplitude", "phase_deg"]]).all().all()
    assert (data.relative_amplitude >= 0).all() and (abs(data.phase_deg) <= 180).all()
    for levels, peak_percent in ((1, [0.306, 0.191]), (2, [0.325, 0.212]), (4, [0.285, 0.187])):
        group = data[data.lts_levels == levels]
        assert set(group.time_integrator) == {"verlet" if levels == 1 else "lts-verlet"}
        for angle, peak in zip((0, 45), peak_percent):
            cut = group[group.azimuth_deg == angle]
            np.testing.assert_array_equal(cut.frequency_GHz, np.arange(2, 5.1, 0.5))
            assert 100 * cut.relative_amplitude.max() == pytest.approx(peak, abs=0.0005)


@pytest.mark.unit
def test_matching_rejects_weak_reference_plane():
    reference = np.ones((2, 4, 2), complex)
    reference[0, 1] *= 0.001
    with pytest.raises(ValueError, match="weak all-Yee reference"):
        matching.metrics(reference, np.ones_like(reference))


@pytest.mark.unit
def test_sphere_rejects_invalid_spectral_mask(tmp_path):
    with h5py.File(tmp_path / "scattering.h5", "w") as h:
        band = h.create_group("ntff/box/frequency/band")
        band.create_group("far_field/cuts")
        band["incident_power_valid"] = [True, False]
        with pytest.raises(ValueError, match="incident_power_valid"):
            sphere.normalized_rcs(h)


@pytest.mark.unit
def test_sphere_rejects_half_step_in_full_courant_comparison(tmp_path):
    with h5py.File(tmp_path / "dgtd_subgrid_p2.h5", "w") as h:
        dg = h.create_group("dgtd")
        dg.attrs.update(cavity.SUBGRID, coupling="dgtd_subgrid")
        dg["tet_names"] = ["free_space"]
        dg["tri_names"] = ["pec"]
        h.attrs.update(dx_dy_dz=[0.0025] * 3, dt=2.40729150193e-12)
    with pytest.raises(ValueError, match="host Courant factor 0.5, expected 1"):
        sphere.extract(tmp_path, 2, integrator="verlet")


@pytest.mark.unit
def test_sphere_rejects_mismatched_integrator(tmp_path):
    with h5py.File(tmp_path / "dgtd_subgrid_p2.h5", "w") as h:
        attrs = h.create_group("dgtd").attrs
        attrs.update(cavity.SUBGRID, coupling="dgtd_subgrid", exchange_filter_s2=0.0)
        attrs["time_integrator"] = "lts-verlet"
    with pytest.raises(ValueError, match="benchmark configuration"):
        sphere.extract(tmp_path, 2, integrator="verlet")


@pytest.mark.unit
@pytest.mark.parametrize("debye", [False, True])
def test_sphere_uses_dielectric_response_at_each_frequency(tmp_path, debye):
    dielectric = dict(er=4, se=0.1, mr=1, sm=0)
    if debye:
        dielectric.update(law="debye", deltaer=[2], tau=[4e-11])
    with h5py.File(tmp_path / "sphere.h5", "w") as group:
        group["tet_names"] = ["free_space", "dielectric"]
        group.attrs["constitutive_axes_xyz"] = json.dumps(
            [[dict(er=1, se=0, mr=1, sm=0)] * 3, [dielectric] * 3]
        )
        target = sphere.sphere_target(group)
    cuts = sphere.mie_cuts(target)
    for index in (0, -1):
        frequency = sphere.FREQ[index]
        relative = 4 - 0.1j / (2 * np.pi * frequency * epsilon_0)
        if debye:
            relative += 2 / (1 + 2j * np.pi * frequency * 4e-11)
        expected = dielectric_sphere_bistatic_rcs(
            frequency, sphere.RADIUS, relative, np.deg2rad(sphere.ANGLE)
        )
        np.testing.assert_allclose(cuts[index, 0], expected, rtol=1e-13, atol=0)


@pytest.mark.unit
@pytest.mark.parametrize("er, sigma", [(None, 0.1), (4, -0.1), (4, np.nan)])
def test_sphere_rejects_invalid_conductivity(er, sigma):
    with pytest.raises(ValueError, match="conductivity"):
        build_scene(dielectric=er, conductivity=sigma)


@pytest.mark.unit
def test_sphere_rejects_nonphysical_debye_pole():
    with pytest.raises(ValueError, match="Debye"):
        build_scene(dielectric=2, debye=(2, 0))


@pytest.mark.unit
@pytest.mark.parametrize(
    "study,courant,levels,steps",
    [
        ("half_verlet", 0.5, 1, 500000),
        ("half_lts", 0.5, 2, 500000),
        ("full_lts", 1.0, 2, 500000),
        ("graded", 1.0, 4, 50000),
    ],
)
def test_archived_cavity_interface(study, courant, levels, steps):
    summary = cavity.whitney_summary(study)
    assert (summary.host_courant == courant).all()
    assert (summary.host_steps_requested == steps).all()
    assert (summary.last_sample_step == steps).all()
    assert (summary.outcome == "completed").all()
    subgrids = summary[summary.case != "yee"]
    assert set(subgrids.case) == {"vacuum", "loaded"}
    assert (subgrids.lts_levels == levels).all()
    assert set(subgrids.time_integrator) == {"verlet" if levels == 1 else "lts-verlet"}
    assert (subgrids.yee_trace == cavity.SUBGRID["yee_trace"]).all()
    if courant == 1:
        assert (subgrids.exchange_filter_s2 > 0).all()
    else:
        assert (subgrids.exchange_filter_s2 == 0).all()
    if study == "full_lts":
        # Only the summary and figure of this 500,000-step control are archived.
        return
    if study == "graded":
        data = pd.read_csv(cavity.RESULTS / "stability_graded.csv.gz", float_precision="round_trip")
    else:
        data, _ = cavity.archived("verlet" if levels == 1 else "lts-verlet")
    for row in summary.itertuples():
        trace = data[data.case == row.case]
        np.testing.assert_array_equal(trace.step, np.r_[1, np.arange(50, steps + 1, 50)])
        energy = trace.modified_energy_J
        initial = energy[trace.time_s.between(2e-9, 6e-9)].median()
        peak = abs(energy[trace.time_s >= 2e-9] / initial - 1).max()
        assert peak == pytest.approx(row.max_invariant_deviation, rel=1e-12, abs=0)


@pytest.mark.unit
def test_archived_matching_cavity_uses_the_full_delay_and_same_clock():
    folder = Path(cavity.__file__).parent / "results"
    summary = pd.read_csv(folder / "stability_matching_summary.csv", float_precision="round_trip")
    traces = pd.read_csv(folder / "stability_matching.csv.gz", float_precision="round_trip")
    assert set(summary.case) == {"none", "compact", "broadband", "broadband-phase", "auto"}
    assert (summary.box_cells == 8).all() and (summary.host_courant == 1).all()
    assert (summary.host_steps_requested == 50000).all()
    assert summary.mesh_hash.nunique() == summary.dg_steps_per_host.nunique() == 1
    assert summary.host_dt_s.nunique() == 1
    assert np.isfinite(traces.drop(columns="case")).all().all()
    for row in summary.itertuples():
        assert row.case == row.interface_matching_requested
        assert row.interface_matching == ("broadband" if row.case == "auto" else row.case)
        assert row.phase_correction == ("aperture" if row.case == "broadband-phase" else "none")
        data = traces[traces.case == row.case]
        np.testing.assert_array_equal(data.step, np.r_[1, np.arange(50, 50001, 50)])
        energy = data.modified_energy_J
        initial = energy[data.time_s.between(2e-9, 6e-9)].median()
        observed = abs(energy[data.time_s >= 2e-9] / initial - 1).max()
        assert observed == pytest.approx(row.max_invariant_deviation, rel=1e-12, abs=0)
        assert observed < 1e-12
    values = traces.drop(columns="case")
    np.testing.assert_allclose(values[traces.case == "auto"], values[traces.case == "broadband"], rtol=1e-11, atol=0)


@pytest.mark.integration
def test_wide_cavity_conserves_energy_with_nonzero_projected_delay(tmp_path, monkeypatch):
    lattice = matching.mesh(size=np.full(3, 4), spacing=0.006, midpoint=5)
    monkeypatch.setattr("gprMax.dgtd.require_gmsh", lambda: None)
    monkeypatch.setattr("gprMax.dgtd.runtime.read_mesh", lambda *args, **kwargs: lattice)
    report = run(
        tmp_path, 2, 160, 5, wide=True, host_courant=1.0, interface_matching="broadband-phase"
    )
    path = tmp_path / "dgtd_subgrid_p2.json"
    cavity.check_case("vacuum", report, path)
    with h5py.File(path.with_suffix(".h5")) as h:
        for field in ("E", "H"):
            blocks = h[f"dgtd/yee_storage/{field}_additions"][:]
            assert np.all(np.linalg.norm(blocks, axis=(1, 2)) > 0)
    samples = pd.read_csv(path.with_suffix(".csv"), float_precision="round_trip")
    energy = samples.modified_energy_J[samples.time_s > 1.1 * report["source_stop_s"]]
    assert len(energy) > 10 and energy.iat[0] > 0
    np.testing.assert_allclose(energy / energy.iat[0], 1, rtol=0, atol=1e-12)


@pytest.mark.unit
def test_archived_cavity_uses_the_selected_trace():
    uniform, _ = cavity.archived("verlet")
    local, summary = cavity.archived("lts-verlet")
    assert len(local) == len(uniform) == 30003
    assert local[local.case != "loaded"].equals(uniform[uniform.case != "loaded"])
    assert not local[local.case == "loaded"].equals(uniform[uniform.case == "loaded"])
    loaded = summary[summary.case == "loaded"].iloc[0]
    assert loaded.time_integrator == "lts-verlet" and loaded.slow_tetrahedra == 24


@pytest.mark.unit
@pytest.mark.parametrize(
    "change", [{"yee_trace": "unknown"}, {"exchange_filter_s2": 1e-24}, {"host_courant": 1.0}]
)
def test_cavity_rejects_mismatched_subgrid_settings(tmp_path, monkeypatch, change):
    monkeypatch.setattr(cavity, "CASES", {"vacuum": ("case.json",)})
    report = dict(
        cavity.SUBGRID,
        method="dgtd_subgrid",
        host_courant=0.5,
        dielectric_inclusion=False,
        pec_inclusion=False,
        host_spacing_m=0.003,
        host_cells=[20] * 3,
        source_frequency_hz=8e9,
        source_stop_s=4e-10,
        precision="double",
        exchange_filter_s2=0.0,
    )
    report.update(change)
    (tmp_path / "case.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="benchmark configuration"):
        cavity.collect(tmp_path, "verlet")


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("loaded", [False, True], ids=["vacuum", "dielectric"])
@pytest.mark.parametrize("courant", [0.5, 1.0])
@pytest.mark.parametrize("integrator", ["verlet", "lts-verlet"])
def test_dgtd_subgrid_preserves_source_free_modified_energy(tmp_path, loaded, courant, integrator):
    run(
        tmp_path,
        order=2,
        steps=500,
        interval=10,
        loaded=loaded,
        host_courant=courant,
        integrator=integrator,
    )
    path = tmp_path / "dgtd_subgrid_p2.json"
    report = json.loads(path.read_text())
    case = "loaded" if loaded else "vacuum"
    cavity.check_case(case, report, path, integrator)
    assert (report["exchange_filter_s2"] > 0) == (courant == 1.0)
    if integrator == "lts-verlet":
        with h5py.File(path.with_suffix(".h5")) as h:
            slow = np.count_nonzero(h["dgtd/element_time_stride"][:] > 1)
            assert slow == report["slow_tetrahedra"]
            if loaded:
                assert 0 < slow < report["tetrahedra"]
                assert report["dg_steps_per_host"] % 4 == 0
    data = np.genfromtxt(path.with_suffix(".csv"), delimiter=",", names=True)
    assert data["dg_field_energy_J"].max() > 0
    invariant = data["modified_energy_J"][
        data["time_s"] > report["source_stop_s"] + 2 * report["host_dt_s"]
    ]
    assert len(invariant) > 10 and invariant[0] > 0
    np.testing.assert_allclose(invariant / invariant[0], 1, atol=5e-12, rtol=0)


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("levels", [1, 2, 3, 4])
def test_graded_subgrid_respects_level_limit(tmp_path, levels):
    report = run(
        tmp_path,
        order=2,
        steps=4,
        interval=2,
        host_courant=1.0,
        integrator="lts-verlet",
        lts_levels=levels,
        graded=True,
    )
    path = tmp_path / "dgtd_subgrid_p2.json"
    cavity.check_case("vacuum", report, path, "lts-verlet")
    assert report["lts_levels"] == levels
    # Mesher versions can leave some levels empty. Verify every element
    # against the vacuum CFL bound, proportional to its insphere radius.
    with h5py.File(path.with_suffix(".h5")) as h:
        dg = h["dgtd"]
        xyz = dg["vertices"][:][dg["tet"][:]]
        volume6 = abs(np.linalg.det(xyz[:, 1:] - xyz[:, :1]))
        area2 = np.zeros(len(xyz))
        for face in range(4):
            a, b, c = np.delete(xyz, face, axis=1).transpose(1, 0, 2)
            area2 += np.linalg.norm(np.cross(b - a, c - a), axis=1)
        radius = volume6 / area2
        limits = dg.attrs["element_dt_limit"] * radius / radius.min()
        strides = dg["element_time_stride"][:]
        assert np.all(strides * dg.attrs["dt"] <= limits * (1 + 1e-12))
        # The initial split uses an even number of fine steps per half
        # step. Further rounding can only shorten that provisional step.
        host_dt = h.attrs["dt"]
        fine_dt = host_dt / (4 * np.ceil(host_dt / (4 * limits.min())))
        exponents = np.clip(np.floor(np.log2(limits / fine_dt)), 0, levels - 1)
        np.testing.assert_array_equal(strides, 2**exponents)
        assert report["dg_steps_per_host"] % (2 * int(max(strides))) == 0


@pytest.mark.integration
def test_yee_reference_has_no_dg_energy(tmp_path):
    report = run(tmp_path, order=None, steps=300, interval=10)
    cavity.check_case("yee", report, tmp_path / "yee.json")
    data = np.genfromtxt(tmp_path / "yee.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(data["dg_field_energy_J"], 0)
    energy = data["exclusive_leapfrog_energy_J"][
        data["time_s"] > report["source_stop_s"] + 2 * report["host_dt_s"]
    ]
    np.testing.assert_allclose(energy / energy[0], 1, atol=5e-12, rtol=0)
