"""Measure transmission through a homogeneous conductive DGTD insert at full Courant."""

from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import h5py
import numpy as np

import gprMax as g

DX = 0.003


def trace(folder, se, sm, mode, gpu):
    scene = g.Scene()
    for obj in (
        g.Domain(p1=(64 * DX,) * 3),
        g.Discretisation(p1=(DX,) * 3),
        g.OMPThreads(n=2),
        g.PMLThickness(thickness=0),
        g.TimeWindow(iterations=210),
        g.Material(id="background", er=4, mr=1, se=se, sm=sm),
        g.Box(p1=(0.0,) * 3, p2=(64 * DX,) * 3, material_id="background"),
        g.Waveform(id="wave", wave_type="ricker", amp=1, freq=3e9),
        g.HertzianDipole(p1=(18 * DX, 32 * DX, 32 * DX), polarisation="z", waveform_id="wave"),
        g.Rx(id="probe", p1=(45 * DX, 32 * DX, 32 * DX), outputs=("Ez",)),
    ):
        scene.add(obj)
    if mode != "yee":
        lo, hi = (30 * DX,) * 3, (34 * DX,) * 3
        region = g.SubGridDGTD(lo, hi, interface_matching="none")
        region.add(g.Box(p1=lo, p2=hi, material_id="background"))
        region.add(g.DGTDMesh("coarser", max_frequency=6e9, max_size=0.004, match_yee=True))
        region.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet"))
        scene.add(region)

    # Diagnostic control only. Keep loss in the DG volume and the host,
    # but omit it on shared E edges and adjacent H samples.
    context = nullcontext()
    if mode == "omit":
        context = patch(
            "gprMax.dgtd.runtime.bind_yee_material", lambda backend, evaluate, *a, **k: (evaluate, None)
        )
    stem = folder / mode
    with context:
        g.run(
            scenes=[scene],
            outputfile=stem,
            cpu_precision="double",
            gpu_precision="double",
            gpu=None if gpu is None else [gpu],
            hide_progress_bars=True,
            log_level=40,
        )
    with h5py.File(stem.with_suffix(".h5")) as f:
        np.testing.assert_allclose(
            f.attrs["dt"], DX / (np.sqrt(3) * g.config.c), rtol=1e-12, atol=0
        )
        mesh = None
        if mode != "yee":
            dg = f["dgtd"]
            assert dg.attrs["interface_matching"] == "none"
            np.testing.assert_allclose(dg["volume_properties"][0], [4, se, 1, sm])
            mesh = dg.attrs["mesh_sha256"]
        data = f["rxs/rx1/Ez"][:]
        assert np.isfinite(data).all() and np.linalg.norm(data) > 0
        return data, mesh


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, help="CUDA device index (default OpenMP)")
    args = parser.parse_args()
    print("se,sm,relative_l2,relative_l2_omitted")
    for se, sm in ((0, 0), (0.05, 0), (0.2, 0), (0, 1000), (0.05, 1000)):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            reference, _ = trace(folder, se, sm, "yee", args.gpu)
            actual, mesh = trace(folder, se, sm, "dgtd", args.gpu)
            norm = np.linalg.norm(reference)
            error = np.linalg.norm(actual - reference) / norm
            omitted = ""
            if se or sm:
                control, control_mesh = trace(folder, se, sm, "omit", args.gpu)
                assert control_mesh == mesh
                omitted = np.linalg.norm(control - reference) / norm
            print(f"{se},{sm},{error},{omitted}", flush=True)


if __name__ == "__main__":
    main()
