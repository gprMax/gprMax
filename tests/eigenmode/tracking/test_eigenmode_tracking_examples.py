"""Physical reflection and transmission regressions for tracking examples."""

import importlib.util
from pathlib import Path

import h5py
import numpy as np
import pytest

import gprMax
from gprMax.grid.fdtd_grid import FDTDGrid
from gprMax.sources import EigenmodeSource


def _check_refined_anchors(port, *, explicit=None):
    tracking = port["mode_tracking"]
    assert tracking.attrs["Tracking"] == "auto" and tracking.attrs["MidpointRefinementEnabled"]
    requested = tracking["requested_frequencies"][:]
    added = tracking["adaptive_frequencies"][:]
    if explicit is None:
        assert port.attrs["RequestedAnchorPolicy"] == "auto"
        assert tracking["unresolved_interval_modes"].size == 0
    else:
        np.testing.assert_array_equal(requested, explicit)
    np.testing.assert_array_equal(port.attrs["CandidateAnchorFrequencies"], np.union1d(requested, added))


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(
    "options,limit_db",
    [
        pytest.param({"tracking": "legacy"}, -30, id="legacy"),
        pytest.param({"tracking_config": {"midpoint_refinement": False}}, -30, id="warn"),
        pytest.param({}, -60, id="default"),
    ],
)
def test_wr90_broadband_reference(tmp_path, options, limit_db, record_property):
    """A uniform WR-90 through line has no physical interface reflection."""
    d = 0.635e-3
    scene = gprMax.Scene()
    scene.add(gprMax.Domain(p1=(88 * d, 36 * d, 16 * d)))
    scene.add(gprMax.Discretisation(p1=(d,) * 3))
    scene.add(gprMax.TimeWindow(time=24e-9))
    scene.add(gprMax.OMPThreads(n=2))
    scene.add(gprMax.PMLThickness(thickness=0))
    scene.add(gprMax.EigenmodeBand(id="wr90", fmin=8.2e9, fmax=12.4e9, points=85))
    for port, plane, direction in ((1, 4, "+"), (2, 84, "-")):
        scene.add(gprMax.EigenmodePort(
            port=port, p1=(plane * d, 0, 0), p2=(plane * d, 36 * d, 16 * d),
            direction=direction, modes=(1,), matched=True, plot_fields=False, **options,
        ))
    scene.add(gprMax.EigenmodeExcitation(port=1, mode=1, waveform="auto", plot_waveform=False))
    stem = tmp_path / "wr90"
    gprMax.run(scenes=[scene], outputfile=stem, cpu_precision="double",
               hide_progress_bars=True, log_level=30)
    with h5py.File(stem.with_suffix(".h5")) as output:
        source, receiver = (output[f"eigenmode_ports/port{i}"] for i in (1, 2))
        for port in (source, receiver):
            np.testing.assert_array_equal(port["frequency"], np.linspace(8.2e9, 12.4e9, 85))
            for name in ("power_wave_valid_S", "coefficient_valid_S", "power_wave_valid"):
                assert np.all(port[name][:])
            for name in ("incident", "outgoing", "S"):
                assert np.all(np.isfinite(port[name][:]))
            if not options:
                diagnostics = port["mode_tracking"]
                _check_refined_anchors(port)
                assert diagnostics["unresolved_interval_modes"].size == 0
                assert np.all(diagnostics["numerical_valid"][:])
                residuals = diagnostics["midpoint_residuals"][:]
                # Only intervals with two tracked references can be tested.
                tested = ~np.isnan(residuals)
                assert tested.any()
                assert np.all(residuals[tested] <= diagnostics["midpoint_tolerances"][:][tested])
        reflection = 20 * np.log10(np.max(np.abs(source["S"][0])))
        record_property("maximum_s11_db", float(reflection))
        record_property("anchors", len(source.attrs["CandidateAnchorFrequencies"]))
        assert reflection < limit_db
        assert np.max(np.abs(20 * np.log10(np.abs(receiver["S"][0])))) < 0.005


@pytest.mark.integration
@pytest.mark.parametrize("mode", (1, 2))
@pytest.mark.parametrize(
    "guide",
    ("circular", "circular-direct-assignment", "crossing"),
)
def test_tracking_example_straight_guide(tmp_path, monkeypatch, guide, mode, record_property):
    root = Path(__file__).resolve().parents[3]
    if guide == "crossing":
        path = root / "testing/eigenmode/ports/auto_mode_crossing.py"
    else:
        path = root / "examples/features/eigenmode_ports/example_7_auto_degenerate_te11/auto_degenerate_te11.py"
    spec = importlib.util.spec_from_file_location("tracking_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    build = FDTDGrid.build

    def check_walls(grid):
        build(grid)
        for port in grid.eigenmodeports:
            owner = port.owner
            masks = owner._yee_pec_electric_component_masks(grid)
            properties = (
                owner.complex_eps_r_uu,
                owner.complex_eps_r_vv,
                owner.complex_eps_r_ww,
            )
            # Carving a bore without averaging used to overwrite these live
            # Yee samples while the modal solver still imposed zero E on them.
            for mask, values in zip(masks, properties):
                np.testing.assert_array_equal(mask, ~np.isfinite(values))

    monkeypatch.setattr(FDTDGrid, "build", check_walls)
    monkeypatch.setattr(EigenmodeSource, "_should_plot_eigenmode_fields", lambda self: False)
    stem = tmp_path / "guide"
    scene = module.build_scene(mode=mode)
    if guide == "circular-direct-assignment":
        for obj in scene.geometry_objects:
            if isinstance(obj, gprMax.Cylinder):
                obj.kwargs["averaging"] = "n"
        for obj in scene.grid_objects:
            if isinstance(obj, gprMax.EigenmodePort):
                obj.kwargs["mode_polarizations"] = "y"
    gprMax.run(
        scenes=[scene],
        outputfile=stem,
        cpu_precision="double",
        hide_progress_bars=True,
        log_level=40,
    )
    with h5py.File(stem.with_suffix(".h5")) as output:
        source = output["eigenmode_ports/port1"]
        destination = output["eigenmode_ports/port2"]
        for port in (source, destination):
            assert np.all(port["power_wave_valid_S"])
            diagnostics = port["mode_tracking"]
            assert np.all(diagnostics["numerical_valid"])
            assert diagnostics["unresolved_interval_modes"].size == 0
            # The independent crossing regression retains an explicit anchor grid.
            _check_refined_anchors(port, explicit=module.ANCHORS if guide == "crossing" else None)
            residuals = diagnostics["midpoint_residuals"][:]
            assert np.all(residuals <= diagnostics["midpoint_tolerances"][:])
        reflection_db = 20 * np.log10(np.abs(source["S"][mode - 1]))
        transmission_db = 20 * np.log10(np.abs(destination["S"][mode - 1]))
        record_property("maximum_s11_db", float(np.max(reflection_db)))
        record_property("maximum_s21_error_db", float(np.max(np.abs(transmission_db))))
        assert np.max(reflection_db) < -60
        assert np.max(np.abs(transmission_db)) < 0.005
        assert np.max(np.abs(source["S"][2 - mode])) < 1e-5
        assert np.max(np.abs(destination["S"][2 - mode])) < 1e-5

        neff = source["anchor_complex_neff"][...].real
        if guide != "crossing":
            assert source["mode_tracking"].attrs["AutomaticDegenerateGroups"] == "1,2"
            probe = output["rxs/rx1"]
            # The default pair is x/y. The explicit y direction gives y/−x.
            axes = ("Ex", "Ey") if guide == "circular" else ("Ey", "Ex")
            assert np.max(np.abs(probe[axes[2 - mode]][:])) < 1e-6 * np.max(
                np.abs(probe[axes[mode - 1]][:])
            )
            np.testing.assert_allclose(neff[:, 0], neff[:, 1], atol=1e-10)
        else:
            difference = neff[:, 0] - neff[:, 1]
            assert difference[0] * difference[-1] < 0
            candidates = source["mode_tracking/candidate_indices"][...]
            assert candidates[0, 0] != candidates[-1, 0]


@pytest.mark.integration
@pytest.mark.parametrize('mode', (3, 4))
def test_square_anisotropic_crossing_simulation(tmp_path, monkeypatch, mode, record_property):
    root = Path(__file__).resolve().parents[3]
    path = root/'examples/features/eigenmode_ports/example_8_C2v_square_anisotropic_crossing/auto_mode_crossing.py'
    spec = importlib.util.spec_from_file_location('square_crossing_example', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(EigenmodeSource, '_should_plot_eigenmode_fields', lambda self: False)
    gprMax.run(scenes=[module.build_scene(mode)], outputfile=tmp_path/'guide',
               cpu_precision='double', hide_progress_bars=True, log_level=40)
    with h5py.File(tmp_path/'guide.h5') as output:
        source, receiver = [output[f'eigenmode_ports/port{p}'] for p in (1, 2)]
        for port in (source, receiver):
            _check_refined_anchors(port)
            assert np.all(port['power_wave_valid_S'][:])
            assert np.all(np.isfinite(port['S'][:]))
            assert np.all(port['mode_tracking/numerical_valid'][:])
            assert port['mode_tracking/unresolved_interval_modes'].size == 0
            neff = port['anchor_complex_neff'][:].real
            assert (neff[0, 0]-neff[0, 1])*(neff[-1, 0]-neff[-1, 1]) < 0
            candidates = port['mode_tracking/candidate_indices'][:]
            assert candidates[0, 2] != candidates[-1, 2]
        local_mode = mode-3
        # The automatic initial grid includes the band centre just above the crossing.
        # Verify physical channel labels against the independent probe.
        reference = source['mode_tracking'].attrs['ReferenceAnchorIndex']
        assert source.attrs['AnchorFrequencies'][reference] == pytest.approx(14.45e9)
        dominant, transverse = ("Ex", "Ey") if mode == 3 else ("Ey", "Ex")
        probe = output['rxs/rx1']
        assert np.max(np.abs(probe[transverse][:])) < 1e-6 * np.max(np.abs(probe[dominant][:]))
        reflection = 20*np.log10(abs(source['S'][local_mode]))
        transmission = 20*np.log10(abs(receiver['S'][local_mode]))
        record_property('maximum_s11_db', float(np.max(reflection)))
        record_property('maximum_s21_error_db', float(np.max(abs(transmission))))
        assert np.max(reflection) < -55
        assert np.max(abs(transmission)) < .01
        assert np.max(abs(receiver['S'][1-local_mode])) < 1e-5


@pytest.mark.integration
@pytest.mark.parametrize(
    "model",
    (
        "examples/features/eigenmode_ports/example_7_auto_degenerate_te11/auto_degenerate_te11.in",
        "testing/eigenmode/ports/cases/straight_waveguide/cylindrical_waveguide.in",
    ),
)
def test_circular_hash_models_preserve_pec_wall_samples(tmp_path, monkeypatch, model):
    """Audit full-resolution hash geometry without solving its large modal bank."""
    class GeometryAudited(Exception):
        pass

    def audit(grid):
        if model.startswith("examples/"):
            assert grid._matched_apertures == {1, 2}
            ports = [grid.eigenmodeportdefs[i] for i in (1, 2)]
            for port in ports:
                assert port.anchors == "auto" and port.tracking == "auto"
                assert port.tracking_config.midpoint_refinement
            # Check that the hash model also ends the PEC block exactly at both planes.
            lo, hi = (round(port.p1[2] / grid.dz) for port in ports)
            pml = grid.pmls["thickness"]
            assert pml["z0"] < lo < hi < grid.nz - pml["zmax"]
            air = next(m.numID for m in grid.materials if m.ID == "free_space")
            occupied = np.any(grid.solid != air, axis=(0, 1))
            np.testing.assert_array_equal(np.flatnonzero(occupied), np.arange(lo, hi))
        # Matched feeds already resolved their planes before building the
        # one-sided stencil. Ordinary apertures still need resolving here.
        grid._resolve_eigenmode_planes()
        ports = [*grid.eigenmodesources, *grid.eigenmodereceivers]
        assert len(ports) == 2
        for port in ports:
            masks = port._yee_pec_electric_component_masks(grid)
            tensors = port._extract_local_complex_property_tensors(grid, electric=True)
            for component, (mask, values) in enumerate(zip(masks, tensors)):
                # Tangential samples on the artificial port rim are always
                # PEC. Interior wall constraints must still follow Yee IDs.
                interior = tuple(
                    slice(None) if axis == component else slice(1, -1)
                    for axis in range(2)
                )
                np.testing.assert_array_equal(mask[interior], ~np.isfinite(values[interior]))
        raise GeometryAudited()

    monkeypatch.setattr(FDTDGrid, "_eigenmode_port_grid_init", audit)
    with pytest.raises(GeometryAudited):
        gprMax.run(
            inputfile=Path(__file__).resolve().parents[3] / model,
            outputfile=tmp_path / "geometry_audit",
            geometry_only=True,
            cpu_precision="double",
            hide_progress_bars=True,
            log_level=40,
        )


@pytest.mark.integration
@pytest.mark.slow
def test_evanescent_transmission_uses_the_incident_field_below_cutoff(tmp_path):
    """A spectral hole in the source makes these bins depend on record leakage."""
    from scipy.constants import c

    from examples.features.eigenmode_ports.example_6_near_cutoff.near_cutoff import build_scene

    path = tmp_path / "cutoff"
    gprMax.run(scenes=[build_scene()], outputfile=path, hide_progress_bars=True, log_level=40)
    with h5py.File(path.with_suffix(".h5")) as output:
        port = output["eigenmode_ports/port2"]
        f = port["frequency"][:].astype(float)
        below = f < c / (2 * 0.006)
        assert below.sum() == 7
        np.testing.assert_array_equal(port["power_wave_valid_S"][0], ~below)
        assert port["coefficient_valid_S"][0].all()
        decay = np.sqrt((np.pi / 0.006)**2 - (2 * np.pi * f[below] / c)**2)
        measured = port["S"][0, below]
        expected = np.exp(-0.012 * decay)
        assert np.all(np.diff(abs(measured)) > 0)
        assert max(abs(20 * np.log10(abs(measured) / expected))) < 0.3
        assert max(abs(np.angle(measured, deg=True))) < 1.
