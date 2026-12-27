"""Shared-host assembly, ownership, scan reuse and output for multiple DGTD regions."""

from importlib.util import find_spec

import h5py
import numpy as np
import pytest

import gprMax as g
from examples.dgtd_subgrid.multiple_patches.dgtd_patches import scene
from gprMax.toolboxes.Utilities.outputfiles_merge import merge_files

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
        gpu_precision="double",
        **kwargs,
    )


@pytest.mark.parametrize("mode", ["TM", "TE", "3D"])
@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_independent_regions(tmp_path, mode, backend, request):
    field = "Hz" if mode == "TE" else "Ez"
    traces = []
    for reverse in (False, True):
        gpu = [request.getfixturevalue("gpu_device")] if reverse and backend == "cuda" else None
        path = tmp_path / ("reverse" if reverse else "forward")
        run(scene(mode, reverse), path, gpu=gpu)
        with h5py.File(path.with_suffix(".h5")) as out:
            assert out["dgtd"].attrs["patch_count"] == 2
            fields = []
            for group in ("dgtd/near/", "dgtd/far/", ""):
                data = out[f"{group}rxs/rx1/{field}"][:]
                assert np.isfinite(data).all() and np.linalg.norm(data) > 0
                fields.append(data)
            assert np.argmax(abs(fields[0])) < np.argmax(abs(fields[1]))
            traces.append(np.stack(fields))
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
