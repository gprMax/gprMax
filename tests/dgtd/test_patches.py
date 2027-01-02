"""Shared-host assembly, ownership, scan reuse and output for multiple DGTD regions."""

from importlib.util import find_spec

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.user_objects import _DegreePolicy
from gprMax.toolboxes.Utilities.outputfiles_merge import merge_files
from testing.dgtd.hp_refinement.controls import OrderSolver
from tests.dgtd.fixtures.multiple_subgrids import scene

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh"),
]


def run(model, path, **kwargs):
    g.run(
        scenes=[model],
        outputfile=path,
        log_level=40,
        hide_progress_bars=True,
        cpu_precision="double",
        gpu_precision=kwargs.pop("gpu_precision", "double"),
        **kwargs,
    )


@pytest.mark.parametrize("mode", ["TM", "TE", "3D"])
@pytest.mark.parametrize(
    "backend", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu),
                pytest.param("metal", marks=pytest.mark.gpu),
                pytest.param("metal64", marks=pytest.mark.gpu)]
)
def test_independent_regions(tmp_path, mode, backend, request):
    field = "Hz" if mode == "TE" else "Ez"
    traces = []
    for reverse in (False, True):
        gpu = [request.getfixturevalue("gpu_device")] if reverse and backend == "cuda" else None
        path = tmp_path / ("reverse" if reverse else "forward")
        options = {}
        if reverse and backend.startswith("metal"):
            request.getfixturevalue("metal_dgtd_device")
            options = dict(metal=True, gpu_precision="single" if backend == "metal" else "double")
        model = scene(mode, reverse)
        if mode == "3D":
            # Reversing two empty patches tests ownership and time ordering.
            # Match their flat interfaces to Yee faces to reduce fine substeps.
            for patch in model.dgtd_regions:
                patch.mesh = g.DGTDMesh("coarser", max_frequency=6e9, geometry_order=1, match_yee=True)
        run(model, path, gpu=gpu, **options)
        with h5py.File(path.with_suffix(".h5")) as out:
            assert out["dgtd"].attrs["patch_count"] == 2
            fields = []
            for group in ("dgtd/near/", "dgtd/far/", ""):
                data = out[f"{group}rxs/rx1/{field}"][:]
                assert np.isfinite(data).all() and np.linalg.norm(data) > 0
                fields.append(data)
            near, far, host = (np.argmax(abs(data)) for data in fields)
            assert near < far < host
            assert abs(fields[2][-1]) < 0.1 * abs(fields[2][host])
            traces.append(np.stack(fields))
    if backend == "metal":
        for actual, reference in zip(traces[1], traces[0]):
            np.testing.assert_allclose(actual, reference, rtol=1e-4, atol=2e-5 * abs(reference).max())
    else:
        np.testing.assert_allclose(*traces, rtol=1e-7, atol=1e-9)


def test_scan_and_preview(tmp_path):
    path = tmp_path / "preview"
    run(scene(), path, geometry_only=True, geometry_fixed=True, n=2)
    for name in ("near", "far"):
        for ext in ("msh", "vtkhdf", "scan.json"):
            assert list(tmp_path.glob(f"preview*.dgtd.{name}.{ext}"))
    run(scene(), tmp_path / "scan", geometry_fixed=True, n=2)
    paths = [tmp_path / f"scan{i}.h5" for i in (1, 2)]
    merged = tmp_path / "merged.h5"
    merge_files(paths, merged)
    with h5py.File(merged) as out, h5py.File(paths[0]) as ref:
        assert out["dgtd"].attrs["patch_count"] == 2
        for patch in ("near", "far"):
            name = f"dgtd/{patch}/rxs/rx1/Ez"
            np.testing.assert_array_equal(out[name][:, 1], ref[name][:])


def test_overlap_and_duplicate(tmp_path):
    model = scene()
    with pytest.raises(ValueError, match="Duplicate subgrid"):
        model.add(g.SubGridDGTD(id="near"))
    other = model.dgtd_regions[1]
    other.p1, other.p2 = model.dgtd_region.p1, model.dgtd_region.p2
    other.children.clear()
    with pytest.raises(ValueError, match="overlap including"):
        run(model, tmp_path / "overlap")


def test_unnamed_patches_share_waveform(tmp_path):
    """A passive patch can infer its bandwidth from a later transmitter."""
    model = g.Scene()
    model.add(g.Domain((0.165, 0.09, np.inf)))
    model.add(g.Discretisation((0.003,) * 3))
    model.add(g.OMPThreads(2))
    model.add(g.PMLThickness(3))
    model.add(g.TimeWindow(iterations=100))
    for x in (0.09, 0.03):
        patch = g.SubGridDGTD((x, 0.03, 0), (x + 0.03, 0.06, np.inf))
        if x == 0.03:
            patch.add(g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="pulse"))
            patch.add(g.HertzianDipole((0.045, 0.045, np.inf), "z", "pulse"))
        patch.add(g.Rx((x + 0.018, 0.045, np.inf), outputs=["Ez"]))
        model.add(patch)

    settings = model.validate().settings
    assert "max_frequency=1.2e+10" in settings["dgtd.DGTDMesh"]
    assert settings["dgtd.DGTDMesh"] == settings["dgtd2.DGTDMesh"]
    run(model, tmp_path / "unnamed")
    with h5py.File(tmp_path / "unnamed.h5") as out:
        far = out["dgtd/dgtd/rxs/rx1/Ez"][:]
        near = out["dgtd/dgtd2/rxs/rx1/Ez"][:]
        assert np.isfinite([near, far]).all() and near.any() and far.any()
        assert np.argmax(abs(near)) < np.argmax(abs(far))


@pytest.mark.parametrize("planar", [True, pytest.param(False, marks=pytest.mark.slow)])
def test_shared_pilot_and_independent_clocks(tmp_path, monkeypatch, planar):
    """A source on the first patch illuminates two siblings on the same pilot host."""
    from gprMax.solvers import Solver

    def point(x, y, z):
        return (x, y, np.inf if planar else z)

    model = g.Scene()
    model.add(g.Domain(point(0.135, 0.075, 0.075)))
    model.add(g.Discretisation((0.003,) * 3))
    model.add(g.TimeWindow(iterations=40))
    model.add(g.PMLThickness(3))
    model.add(g.OMPThreads(2))
    model.add(g.Waveform(wave_type="ricker", amp=1, freq=5e9, id="pulse"))
    mesh = g.DGTDMesh(
        "coarser", max_frequency=6e9, geometry_order=1, min_size=0.001 if planar else 0.005
    )
    for index, x in enumerate((0.03, 0.072, 0.108)):
        patch = g.SubGridDGTD(
            (x - 0.006, 0.03, 0 if planar else 0.03),
            point(x + 0.006, 0.042, 0.042),
            mesh=mesh,
            interface_matching="none",
        )
        if index < 2:
            policy = g.DGTDMeshRefinement(
                max_passes=2 if planar and index == 0 else 1,
                pilot_duration=(1.4e-10, 2.1e-10)[index],
                target_size=0.0015 if planar else 0.0025,
                max_work_ratio=50,
            )
            patch.add(g.DGTDSolver(field_order=1, mesh_refinement=policy))
        else:
            hp = _DegreePolicy(pilot_cache=tmp_path / "cache")
            patch.add(OrderSolver(field_order=2, hp_refinement=hp))
        if index == 0:
            patch.add(g.HertzianDipole(point(x - 0.002, 0.036, 0.036), "z", "pulse"))
        patch.add(g.Rx(point(x, 0.036, 0.036), outputs=["Ez"]))
        model.add(patch)

    solves = []
    solve = Solver._solve

    def record(self, iterator, **kwargs):
        solves.append((hasattr(self.updates.grid, "dgtd_pilot_targets"), len(iterator)))
        return solve(self, iterator, **kwargs)

    monkeypatch.setattr(Solver, "_solve", record)
    run(model, tmp_path / "shared")
    with h5py.File(tmp_path / "shared.h5") as out:
        dt = out.attrs["dt"]
        short, long = (1 + int(np.ceil(duration / dt)) for duration in (1.4e-10, 2.1e-10))
        expected = [(True, 40), (True, short)] if planar else [(True, 40)]
        assert solves == [*expected, (False, 40)]
        assert out["dgtd"].attrs["patch_count"] == 3
        clocks = set()
        for name, samples in (("dgtd", short), ("dgtd2", long), ("dgtd3", 33)):
            patch = out[f"dgtd/{name}"]
            trace = patch["rxs/rx1/Ez"]
            assert trace.shape == (40,) and trace[0] == 0
            assert np.isfinite(trace[:]).all() and np.linalg.norm(trace[:]) > 0
            assert trace.attrs["SampleInterval"] == dt == patch.attrs["host_dt"]
            steps = patch.attrs["substeps_per_half_step"]
            clocks.add(steps)
            np.testing.assert_allclose(2 * steps * patch.attrs["integration_dt"], dt)
            report = patch["mesh_refinement"]
            assert len(report) == (2 if planar and name == "dgtd" else 1)
            limit = samples if planar else min(samples, 33)
            assert report["pass_1"].attrs["samples"] == limit
            if name == "dgtd3":
                assert np.max(report["pass_1/hp_residual"][:]) > 0
                assert "multiple DGTD regions" in report["pass_1"].attrs["pilot_cache_bypass"]
                assert not (tmp_path / "cache").exists()
            else:
                assert np.max(report["pass_1/scores"][:]) > 0
        assert len(clocks) > 1


def _port_scene():
    model = g.Scene()
    model.add(g.DomainMode(mode="TE"))
    model.add(g.Domain((0.2, 0.12, np.inf)))
    model.add(g.Discretisation((0.005,) * 3))
    model.add(g.TimeWindow(iterations=64))
    model.add(g.PMLThickness(3))
    model.add(g.OMPThreads(2))
    model.add(g.Waveform(wave_type="ricker", amp=1, freq=3.5e9, id="incident"))
    return model


def _feed(shift=0.0, name="feed", *, plot=False):
    mesh = g.DGTDMesh("coarser", max_frequency=6e9, geometry_order=1)
    feed = g.SubGridDGTD(
        (shift + 0.04, 0.04, 0), (shift + 0.08, 0.08, np.inf), id=name, mesh=mesh
    )
    feed.add(g.DGTDSolver(field_order=1))
    for y in (0.045, 0.070):
        feed.add(g.Box(p1=(shift + 0.047, y, 0), p2=(shift + 0.073, y + 0.005, np.inf), material_id="pec"))
    feed.add(g.EigenmodeBand(id="band", fmin=3e9, fmax=3e9, points=1))
    for number, x, direction in ((1, 0.055, "+"), (2, 0.065, "-")):
        feed.add(
            g.EigenmodePort(
                port=number,
                p1=(shift + x, 0.05, np.inf),
                p2=(shift + x, 0.07, np.inf),
                direction=direction,
                modes=1,
                plot_fields=plot and number == 1,
            )
        )
    return feed


@pytest.mark.parametrize("enabled", [True, False])
def test_yee_modal_response_counts_driven_patch(tmp_path, enabled):
    model = _port_scene()
    model.add(g.EigenmodeBand(id="band", fmin=3e9, fmax=3e9, points=1))
    model.add(
        g.EigenmodePort(
            port=1, p1=(0.12, 0.02, np.inf), p2=(0.12, 0.1, np.inf),
            direction="-", modes=1, plot_fields=False,
        )
    )
    model.add(g.EigenmodeExcitation(port=1, mode=1, waveform="incident", plot_waveform=False))
    model.add(g.Waveform(wave_type="ricker", amp=int(enabled), freq=3.5e9, id="local"))
    patch = g.SubGridDGTD((0.04, 0.04, 0), (0.08, 0.08, np.inf), interface_matching="none")
    patch.add(g.DGTDMesh("coarser", max_frequency=6e9, geometry_order=1))
    patch.add(g.DGTDSolver(field_order=1))
    patch.add(g.MagneticDipole((0.06, 0.06, np.inf), "z", "local"))
    model.add(patch)
    run(model, tmp_path / "host")
    with h5py.File(tmp_path / "host.h5") as out:
        port = out["eigenmode_ports/port1"]
        assert port.attrs["ResponseType"] == ("driven" if enabled else "s_parameter_column")
        assert ("active_S" in port) == enabled
        assert ("S" in port) != enabled


@pytest.mark.parametrize("other", ["host", "sibling", "passive", "disabled"])
def test_patch_modal_response_counts_external_drives(tmp_path, other):
    model = _port_scene()
    feed = _feed()
    feed.add(g.EigenmodeExcitation(port=1, mode=1, waveform="incident"))
    model.add(feed)
    if other in ("host", "disabled"):
        model.add(g.Waveform(wave_type="ricker", amp=int(other == "host"), freq=3.5e9, id="host"))
        model.add(g.MagneticDipole((0.025, 0.060, np.inf), "z", "host"))
        root = "dgtd"
    else:
        peer = _feed(0.08, "peer")
        if other == "sibling":
            peer.add(g.EigenmodeExcitation(port=1, mode=1, waveform="incident"))
        model.add(peer)
        root = "dgtd/feed"
    run(model, tmp_path / "guide")
    mixed = other in ("host", "sibling")
    with h5py.File(tmp_path / "guide.h5") as out:
        port = out[f"{root}/eigenmode_ports/port1"]
        assert port.attrs["ResponseType"] == ("driven" if mixed else "s_parameter_column")
        assert ("S" in port) == (not mixed)
        assert ("active_S" in port) == mixed
        key = "active_S" if mixed else "S"
        assert port["coefficient_valid_" + key][:].all()
        np.testing.assert_allclose(port[key][:], port["outgoing"][:] / port["incident"][:])
    assert (tmp_path / "guide_feed_active_sparameters.csv").exists() == mixed
    assert (tmp_path / "guide_feed_sparameters.csv").exists() == (not mixed)


@pytest.mark.parametrize("other", ["host", "patch"])
def test_duplicate_mode_filename_precedes_export(tmp_path, other):
    model = _port_scene()
    feed = _feed()
    feed.add(g.EigenmodeFieldOutput())
    model.add(feed)
    if other == "patch":
        model.add(_feed(0.08, "peer"))
    owner = model if other == "host" else model.dgtd_regions[1]
    owner.add(g.EigenmodeFieldOutput())
    with pytest.raises(ValueError, match="Duplicate.*filename.*port_modes"):
        run(model, tmp_path / "guide", geometry_only=True)
    assert not (tmp_path / "port_modes.modes.h5").exists()


def test_patch_mode_previews_are_distinct(tmp_path):
    model = _port_scene()
    for shift, name in ((0.0, "feed.1"), (0.08, "feed.2")):
        feed = _feed(shift, name, plot=True)
        feed.add(g.EigenmodeFieldOutput(name))
        model.add(feed)
    run(model, tmp_path / "guide", geometry_only=True)
    for name, x in (("feed.1", 0.055), ("feed.2", 0.135)):
        assert (tmp_path / f"guide_{name}_Port1_Mode1.png").is_file()
        with h5py.File(tmp_path / f"{name}.modes.h5") as out:
            assert out["ports/1"].attrs["plane_m"] == pytest.approx(x)


@pytest.mark.parametrize("feed_first", [False, True])
def test_eigenmode_study_finds_driven_patch(tmp_path, feed_first):
    """Switch the TEM drive on a reused mesh and keep the passive probe independent."""
    model = _port_scene()
    feed = _feed()
    probe = g.SubGridDGTD((0.115, 0.05, 0), (0.135, 0.07, np.inf), id="probe", mesh=feed.mesh)
    probe.add(g.DGTDSolver(field_order=1, mesh_refinement=True))
    probe.add(g.Rx((0.125, 0.06, np.inf), outputs=["Hz"]))
    drive = g.EigenmodeExcitation(port=1, mode=1, waveform="incident")
    feed.add(drive)
    for patch in ((feed, probe) if feed_first else (probe, feed)):
        model.add(patch)
    cases = [g.StudyCase(f"p{i}", [g.ObjectState(drive, port=i, mode=1)]) for i in (1, 2)]
    study = g.EigenmodeStudy(cases)
    run(model, tmp_path / "ports", study=study)
    assert study.result.s.shape == (1, 2, 2) and np.isfinite(study.result.s).all()
    for i in (1, 2):
        with h5py.File(tmp_path / f"ports{i}.h5") as out:
            assert out["study"].attrs["GeometryReused"] == (i == 2)
            for j in (1, 2):
                assert out[f"dgtd/feed/eigenmode_ports/port{j}"].attrs["IsSource"] == (j == i)
            probe = out["dgtd/probe"]
            assert "eigenmode_ports" not in probe
            assert np.any(probe["rxs/rx1/Hz"][:])
            assert np.any(probe["mesh_refinement/pass_1/scores"][:])
            assert "mesh_refinement" not in out["dgtd/feed"]


@pytest.mark.parametrize("reverse", [False, True])
def test_planar_snapshots_keep_host_and_patch_origins(tmp_path, reverse):
    model = scene("TM", reverse)
    for ext in (".h5", ".vtkhdf"):
        for patch in model.dgtd_regions:
            patch.add(g.Snapshot(
                patch.p1, patch.p2, (0.005, 0.005, 0), "field", fileext=ext, iterations=8
            ))
        model.add(g.Snapshot(
            (0.09, 0.05, 0), (0.11, 0.07, np.inf), (0.005,) * 3, "field", fileext=ext, iterations=8
        ))
    run(model, tmp_path / "scan")
    folder = tmp_path / "scan_snaps"
    for region, x in (("near", 0.05), ("far", 0.15), ("", 0.09)):
        with h5py.File(folder / region / "field.h5") as snap:
            assert snap.attrs["origin"][0] == pytest.approx(x)
        with h5py.File(folder / region / "field.vtkhdf") as snap:
            assert snap["VTKHDF"].attrs["Origin"][0] == pytest.approx(x)


def _scatterer(planar, *, extra=None, reverse=False, raw=False):
    def point(x, y, z):
        return (x, y, np.inf if planar else z)

    def patch(name, lo, hi):
        region = g.SubGridDGTD(lo, hi, id=name, interface_matching="none")
        region.add(g.DGTDMesh(
            "coarser", max_size=0.003 if planar else 0.007, max_frequency=6e9, geometry_order=1
        ))
        region.add(g.DGTDSolver(time_integrator="lts-verlet", field_order=1))
        return region

    model = g.Scene()
    model.add(g.Domain(point(0.165, 0.09, 0.09)))
    model.add(g.Discretisation((0.003,) * 3))
    model.add(g.OMPThreads(2))
    model.add(g.PMLThickness(3))
    model.add(g.TimeWindow(iterations=24))
    model.add(g.Waveform(wave_type="sine", amp=1, freq=2e9, id="pulse"))
    active = patch("antenna", (0.03, 0.03, 0 if planar else 0.03), point(0.06, 0.06, 0.06))
    active.add(g.DiscretePlaneWaveAxial(
        axis="x", psi=90, waveform_id="pulse", p1=point(0.039, 0.039, 0.039), p2=point(0.051, 0.051, 0.051)
    ))
    active.add(g.NTFFSurface(point(0.036, 0.036, 0.036), point(0.054, 0.054, 0.054), "scatter"))
    active.add(g.NTFFFrequencyTransform("scatter", "band", [2e9]))
    quantity = "scattering_width" if planar else "rcs"
    active.add(g.NTFFFarField(
        transform_id="band", theta=90, phi=180, id="back", outputs=["Ez" if raw else quantity]
    ))
    other = patch("other", (0.102, 0.039, 0 if planar else 0.039), point(0.114, 0.051, 0.051))
    other.add(g.Rx(point(0.109, 0.045, 0.045), outputs=["Ez"]))
    if extra == "host":
        model.add(g.HertzianDipole(point(0.132, 0.045, 0.045), "z", "pulse"))
    elif extra in ("sibling", "disabled"):
        if extra == "disabled":
            model.add(g.Waveform(wave_type="sine", amp=0, freq=2e9, id="off"))
        other.add(g.HertzianDipole(
            point(0.108, 0.045, 0.045), "z", "off" if extra == "disabled" else "pulse"
        ))
    for region in ((other, active) if reverse else (active, other)):
        model.add(region)
    return model


@pytest.mark.parametrize("planar", [True, False])
@pytest.mark.parametrize("extra,reverse", [("host", False), ("sibling", False), ("sibling", True)])
def test_scattering_excludes_other_drives(tmp_path, planar, extra, reverse):
    with pytest.raises(ValueError, match="Scattering width requires|DGTD RCS requires"):
        run(_scatterer(planar, extra=extra, reverse=reverse), tmp_path / "scattering")


@pytest.mark.parametrize("planar", [True, False])
@pytest.mark.parametrize("extra", [None, "disabled", "sibling"])
def test_raw_far_field_records_model_wide_validity(tmp_path, planar, extra):
    run(_scatterer(planar, extra=extra, raw=True), tmp_path / "raw")
    with h5py.File(tmp_path / "raw.h5") as out:
        group = out["dgtd/antenna/ntff/scatter/frequency/band"]
        valid = group["scattering_width_valid" if planar else "rcs_valid"]
        assert bool(valid[0]) == (extra != "sibling")


@pytest.mark.parametrize("rcs", [False, True])
def test_yee_scattering_detects_a_driven_patch(tmp_path, rcs):
    model = g.Scene()
    patch = g.SubGridDGTD((0.039,) * 3, (0.051,) * 3, interface_matching="none")
    patch.add(g.DGTDMesh("coarser", max_frequency=6e9, geometry_order=1))
    patch.add(g.DGTDSolver(time_integrator="lts-verlet", field_order=1))
    patch.add(g.HertzianDipole((0.045,) * 3, "z", "pulse"))
    for obj in (
        g.Domain((0.09,) * 3),
        g.Discretisation((0.003,) * 3),
        g.TimeWindow(iterations=32),
        g.PMLThickness(2),
        g.OMPThreads(2),
        g.Waveform(wave_type="sine", amp=1, freq=2e9, id="pulse"),
        g.DiscretePlaneWaveAxial(
            axis="x", psi=90, waveform_id="pulse", p1=(0.021,) * 3, p2=(0.069,) * 3
        ),
        patch,
        g.NTFFSurface((0.012,) * 3, (0.078,) * 3, "scatter"),
        g.NTFFFrequencyTransform("scatter", "band", [2e9], rcs_incident_floor_db=-40),
        g.NTFFFarField(
            transform_id="band", theta=90, phi=180, id="back", outputs=["rcs" if rcs else "Ez"]
        ),
    ):
        model.add(obj)
    if rcs:
        with pytest.raises(ValueError, match="Coupled RCS requires"):
            run(model, tmp_path / "host")
    else:
        run(model, tmp_path / "host")
        with h5py.File(tmp_path / "host.h5") as out:
            assert not out["ntff/scatter/frequency/band/rcs_valid"][0]


@pytest.mark.parametrize("enabled", [False, True])
def test_scattering_uses_case_bound_network_drive(tmp_path, enabled):
    model = _scatterer(False)
    model.add(g.RationalNetwork("load", conductance=0.001))
    model.add(g.NetworkTerminal((0.132, 0.045, 0.045), "z", "load", "feed"))
    model.add(g.Waveform(wave_type="sine", amp=0, freq=2e9, id="off"))
    drive = g.NetworkExcitation("feed", "off" if enabled else "pulse")
    model.add(drive)
    model.add(g.NetworkPort("feed", spectrum_limit="nyquist"))
    state = g.ObjectState(drive, active=enabled, waveform_id="pulse")
    study = g.SourceStudy([g.StudyCase("case", [state])])
    if enabled:
        with pytest.raises(ValueError, match="DGTD RCS requires"):
            run(model, tmp_path / "network", study=study)
    else:
        run(model, tmp_path / "network", study=study)
