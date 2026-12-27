"""Distributed DG field, trace and absorption equivalence to one CPU domain."""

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
    g.run(scenes=[scene], outputfile=output, cpu_precision="double", hide_progress_bars=True, log_level=40, mpi=dims)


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
def test_mpi_dgtd(tmp_path, dims, kind):
    launcher = Path(sys.executable).parent / "mpiexec"
    executable = str(launcher) if launcher.is_file() else shutil.which("mpiexec")
    if not executable or find_spec("mpi4py") is None:
        pytest.skip("Requires mpi4py and mpiexec")
    if any(k in os.environ for k in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK")):
        pytest.skip("MPI launcher cannot run recursively")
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
    project = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join([str(project), env.get("PYTHONPATH", "")])
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    subprocess.run(cmd, timeout=180, check=True, env=env)
    for suffix in ["1", "2"] if kind in ("dipole", "plane2d") else [""]:
        _compare(tmp_path, suffix, dims, kind)


def _compare(tmp_path, suffix, dims, kind):
    size = int(np.prod(dims))
    with (
        h5py.File(tmp_path / f"single{suffix}.h5") as base,
        h5py.File(tmp_path / f"parallel{suffix}.h5") as par,
    ):
        if suffix:
            assert par["study/resolved_case"][()] == base["study/resolved_case"][()]
        assert par.attrs["dt"] == base.attrs["dt"]
        meta = par["dgtd/mpi"]
        np.testing.assert_array_equal(meta.attrs["partitions"], dims)
        assert np.all(meta["halo_values"][:] > 0)
        assert np.ptp(np.bincount(meta["element_rank"][:], minlength=size)) <= 1
        channels = ["dgtd/final_fields", "rxs/rx1/Ez"]
        if kind != "line2d":
            channels.extend(["rxs/rx1/Iz" if kind == "plane2d" else "rxs/rx1/Ix",
                             "radiometry/abs/absorbed_power_density"])
        if kind in ("plane2d", "plane3d"):
            channels.append("ntff/box/frequency/t/far_field/far/fields/Etheta")
        for path in channels:
            signal = base[path][:]
            assert np.max(np.abs(signal)) > 0
            np.testing.assert_allclose(par[path][:], signal, rtol=2e-12, atol=0)


if __name__ == "__main__":
    _run(Path(sys.argv[1]), [int(d) for d in sys.argv[3:]], sys.argv[2])
