"""Distributed DG field, trace and absorption equivalence to one CPU domain."""

import json
import os
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.distributed import partition


def test_partition_balanced_cuts_and_ties():
    points = np.array([[i // 3, i % 2, 0] for i in range(19)])
    groups = partition(points, (2, 3, 1))
    assert len(groups) == 6 and sorted(map(len, groups)) == [3, 3, 3, 3, 3, 4]
    np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(19))
    assert max(points[np.concatenate(groups[:3]), 0]) <= min(points[np.concatenate(groups[3:]), 0])
    with pytest.raises(ValueError, match="at least one"):
        partition(points, (4, 5, 1))


def _device_options(dims):
    ids = os.environ.get("GPRMAX_DGTD_TEST_DEVICES")
    if dims is not None and ids in ("metal", "metal64"):
        return dict(metal=True, gpu_precision="double" if ids == "metal64" else "single")
    if dims is not None and ids:
        return dict(gpu=list(map(int, ids.split(","))), gpu_precision="double")
    return {}


def _gated_line(output, dims, dt):
    scene = g.Scene()
    scene.add(g.DomainMode("TM"))
    scene.add(g.TimeWindow(iterations=22))
    scene.add(g.OMPThreads(1))
    scene.add(g.PMLThickness(0))
    region = g.DGTDDomain((0.06, 0.06, np.inf))
    region.add(g.DGTDMesh("coarse", max_frequency=1e9, max_size=0.012, geometry_order=1))
    region.add(g.DGTDSolver(field_order=1, time_integrator="rk4"))
    region.add(g.Waveform(wave_type="impulse", id="drive", amp=1, freq=1e9))
    region.add(g.HertzianDipole((0.021, 0.025, np.inf), "z", "drive", start=2.2 * dt, stop=2.3 * dt))
    region.add(g.Rx((0.024, 0.026, np.inf), outputs=["Ez"]))
    scene.add(region)
    g.run(scenes=[scene], outputfile=output, cpu_precision="double", hide_progress_bars=True,
          log_level=40, mpi=dims, **_device_options(dims))


def _run(output, dims, kind):
    if kind == "line2d":
        # Fit the entire gate between two RK stages on the actual mesh clock.
        if dims is None:
            _gated_line(output.parent / "clock", None, 1e-12)
        with h5py.File(output.parent / "clock.h5") as clock:
            dt = clock.attrs["dt"]
        return _gated_line(output, dims, dt)
    scene = g.Scene()
    planar = kind == "plane2d"
    if planar:
        scene.add(g.DomainMode("TM"))

    def point(x, y, z):
        return x, y, np.inf if planar else z

    region = g.DGTDDomain((0.0,) * 3, point(0.06, 0.06, 0.06))
    region.add(g.DGTDMesh("coarse", max_frequency=1e9, max_size=0.012, geometry_order=1))
    region.add(g.DGTDSolver(field_order=2, time_integrator="rk4"))
    region.add(g.Material(id="sample", er=1.8, mr=1.0, se=0.1, sm=0.0))
    region.add(g.AddDebyeDispersion(poles=1, er_delta=[1.0], tau=[3e-11], material_ids=["sample"]))
    region.add(
        g.Box(p1=(0.02, 0.02, 0 if planar else 0.02), p2=point(0.04, 0.04, 0.04), material_id="sample", tag="body")
    )
    region.add(g.Radiometry(frequencies=[0.25e9], waveform_id="drive", tags="body", id="abs"))
    if kind == "dipole":
        region.add(g.PMLThickness(thickness_m=0.003))
        region.add(g.DGTDVolumeDFT((0.022,) * 3, (0.038,) * 3, (3,) * 3, (0.25e9, 0.5e9)))
        # The sheet crosses the x partition. The two study cases excite it
        # from opposite sides, so both ranks must advance local pole states.
        region.add(g.SurfaceImpedance(id="film", preset="copper", fit_frequency_range=(1e8, 5e9), fit_order=3))
        region.add(g.Plate(p1=(0.020, 0.030, 0.020), p2=(0.040, 0.030, 0.040), material_id="film"))
    region.add(g.Waveform(wave_type="user", id="drive", user_func=lambda t: np.exp(-t / 1e-11)))
    study = None
    if kind == "dipole":
        source = g.HertzianDipole((0.024, 0.034, 0.03), "z", "drive")
        region.add(source)
        study = g.GPRStudy(
            [
                g.StudyCase("base", [g.ObjectState(source)]),
                g.StudyCase("moved", [g.ObjectState(source, position=(0.033, 0.023, 0.027), scale=-0.5)]),
            ]
        )
    else:
        source = g.DiscretePlaneWaveAxial(
            p1=point(0.015, 0.015, 0.015),
            p2=point(0.045, 0.045, 0.045),
            waveform_id="drive",
            axis="x",
            psi=90,
        )
        region.add(source)
        if planar:
            study = g.PlaneWaveStudy(
                [
                    g.StudyCase("base", [g.ObjectState(source)]),
                    g.StudyCase("scaled", [g.ObjectState(source, scale=-2.0)]),
                ]
            )
        region.add(g.NTFFSurface(p1=point(0.01, 0.01, 0.01), p2=point(0.05, 0.05, 0.05), id="box"))
        region.add(g.NTFFFrequencyTransform(surface_id="box", id="t", frequencies=[0.25e9]))
        region.add(g.NTFFFarField(transform_id="t", theta=90, phi=0, id="far"))
    region.add(g.Rx(point(0.036, 0.027, 0.034), outputs=["Ez", "Iz" if planar else "Ix"], current_loop=0.005))
    scene.add(g.TimeWindow(iterations=37))
    scene.add(g.OMPThreads(1))
    scene.add(region)
    g.run(
        scenes=[scene],
        mpi=dims,
        study=study,
        outputfile=output,
        cpu_precision="double",
        hide_progress_bars=True,
        log_level=40,
        **_device_options(dims),
    )


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize(
    "dims,kind",
    [
        ((2, 1, 1), "dipole"),
        ((1, 2, 2), "plane3d"),
        ((1, 2, 1), "plane2d"),
        ((2, 1, 1), "line2d"),
    ],
)
@pytest.mark.parametrize(
    "backend",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.gpu),
        pytest.param("metal", marks=pytest.mark.gpu),
        pytest.param("metal64", marks=pytest.mark.gpu),
    ],
)
def test_mpi_dgtd(tmp_path, dims, kind, backend, request):
    launcher = Path(sys.executable).parent / "mpiexec"
    executable = str(launcher) if launcher.is_file() else shutil.which("mpiexec")
    if not executable or find_spec("mpi4py") is None:
        pytest.skip("Requires mpi4py and mpiexec")
    if any(k in os.environ for k in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK")):
        pytest.skip("MPI launcher cannot run recursively")
    if backend.startswith("metal"):
        request.getfixturevalue("metal_dgtd_device")
    _run(tmp_path / "single", None, kind)
    size = int(np.prod(dims))
    cmd = [
        executable,
        "-n",
        str(size),
        sys.executable,
        str(Path(__file__).resolve()),
        str(tmp_path / "parallel"),
        kind,
        *map(str, dims),
    ]
    env = os.environ.copy()
    devices = env.pop("GPRMAX_DGTD_TEST_DEVICES", None)
    if backend == "cuda":
        device = request.getfixturevalue("gpu_device")
        env["GPRMAX_DGTD_TEST_DEVICES"] = devices or str(device)
    elif backend.startswith("metal"):
        env["GPRMAX_DGTD_TEST_DEVICES"] = backend
    project = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join([str(project), env.get("PYTHONPATH", "")])
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    subprocess.run(cmd, timeout=180, check=True, env=env)
    for suffix in ["1", "2"] if kind in ("dipole", "plane2d") else [""]:
        _compare(tmp_path, suffix, dims, kind, env.get("GPRMAX_DGTD_TEST_DEVICES"))


def _compare(tmp_path, suffix, dims, kind, devices):
    size = int(np.prod(dims))
    with (
        h5py.File(tmp_path / f"single{suffix}.h5") as base,
        h5py.File(tmp_path / f"parallel{suffix}.h5") as par,
    ):
        if suffix:
            assert par["study/resolved_case"][()] == base["study/resolved_case"][()]
        assert par.attrs["dt"] == base.attrs["dt"]
        meta = par["dgtd/mpi"]
        metal = devices == "metal"
        if devices in ("metal", "metal64"):
            assert par["dgtd"].attrs["backend"] == ("MPI+Metal" if metal else "MPI+Metal+OpenMP")
            assert par["dgtd"].attrs["field_precision"] == ("single" if metal else "double")
            assert par["dgtd/final_fields"].dtype == (np.float32 if metal else np.float64)
            np.testing.assert_array_equal(meta.attrs["metal_device_ids"], np.zeros(size))
        elif devices:
            assert par["dgtd"].attrs["backend"] == "MPI+CUDA"
            ids = list(map(int, devices.split(",")))
            np.testing.assert_array_equal(meta.attrs["cuda_device_ids"], np.resize(ids, size))
        np.testing.assert_array_equal(meta.attrs["partitions"], dims)
        assert np.all(meta["halo_values"][:] > 0)
        assert np.ptp(np.bincount(meta["element_rank"][:], minlength=size)) <= 1
        if kind == "dipole":
            dg = par["dgtd"]
            assert len(json.loads(dg["impedance_models"].asstr()[()])["film"]["A"]) == 3
            names = dg["tri_names"].asstr()[:][dg["tri_group"][:]]
            sheet = dg["tri"][:][names == "film"]
            touching = np.isin(dg["tet"][:], sheet).sum(axis=1) == 3
            # Compare each rank's smaller wall signal on its own scale.
            expected, actual = base["dgtd/final_fields"][:], dg["final_fields"][:]
            for rank in range(size):
                local = touching & (meta["element_rank"][:] == rank)
                scale = np.linalg.norm(expected[local])
                assert scale > 0
                tolerance = 3e-5 if metal else 2e-12
                assert np.linalg.norm(actual[local] - expected[local]) < tolerance * scale
        channels = ["dgtd/final_fields", "rxs/rx1/Ez"]
        if kind == "dipole":
            channels.extend(["volume_dft/volume1/Ez", "volume_dft/volume1/Hx"])
        if kind != "line2d":
            channels.extend(["rxs/rx1/Iz" if kind == "plane2d" else "rxs/rx1/Ix",
                             "radiometry/abs/absorbed_power_density"])
        if kind in ("plane2d", "plane3d"):
            channels.append("ntff/box/frequency/t/far_field/far/fields/Etheta")
        for path in channels:
            signal = base[path][:]
            assert np.max(np.abs(signal)) > 0
            if metal:
                # Use each observable's own L2 scale, including weak radiated fields.
                difference = par[path][:] - signal
                assert np.linalg.norm(difference) < 5e-5 * np.linalg.norm(signal), path
                continue
            atol = 2e-12 * np.max(np.abs(signal)) if devices else 0
            np.testing.assert_allclose(par[path][:], signal, rtol=2e-12, atol=atol)


if __name__ == "__main__":
    _run(Path(sys.argv[1]), [int(d) for d in sys.argv[3:]], sys.argv[2])
