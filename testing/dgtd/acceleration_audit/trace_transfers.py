"""Trace DGTD GPU reads and launches for a 36-sample standalone regression case.

Run as a separate script with PyCUDA, NVCC, a working host compiler and Gmsh.
The case uses device zero. All simulation outputs live in a temporary directory.
"""

import argparse
import sys
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import gprMax as g
from gprMax.dgtd import standalone
from gprMax.dgtd.backends import CUDAKernels
from gprMax.dgtd.cuda_graph import GraphLaunch
from tests.dgtd.test_mesh_refinement import run, scene_for


def standalone_case(*, save_surface_dft=True):
    """Build the same observation and refinement case for either GPU or the CPU."""
    s = scene_for(
        g.DGTDMeshRefinement(indicator="gradient", target_size=0.0017, max_work_ratio=12),
        method="lts-ab3",
    )
    d = s.dgtd_domain
    d.solver = replace(
        d.solver, convergence=g.DGTDConvergence(interval=1e-11, frequencies=(1e9, 2e9))
    )
    d.add(
        g.Snapshot(
            p1=(0.0405,) * 3,
            p2=(0.0415,) * 3,
            dl=(0.001,) * 3,
            iterations=15,
            filename="point",
            outputs=("Ez",),
            fileext=".h5",
        )
    )
    d.add(g.NTFFSurface(p1=(0.0363,) * 3, p2=(0.0477,) * 3, id="surface"))
    d.add(g.NTFFFrequencyTransform("surface", "ff", (1e9, 2e9), save_surface_dft=save_surface_dft))
    d.add(g.NTFFFarField(theta=(0, 90), phi=(0, 0), transform_id="ff", id="cut"))
    return s


def main():
    from pycuda import gpuarray

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-save-surface", action="store_true")
    args = parser.parse_args()
    replay0 = GraphLaunch.__call__
    replays = Counter()

    def replay(graph):
        replays[phase] += 1
        return replay0(graph)

    get0 = gpuarray.GPUArray.get
    launch0 = CUDAKernels._launch
    advance0 = standalone._advance
    copies = Counter()
    kernels = Counter()
    phase = "setup"

    def observe_get(arr, *args, **kw):
        frm = sys._getframe(1)
        if Path(frm.f_code.co_filename).parent.name == "dgtd":
            caller = Path(frm.f_code.co_filename).name + ":" + str(frm.f_lineno)
            parent = frm.f_back.f_code.co_name
            copies[phase, caller, parent, tuple(arr.shape), int(arr.nbytes)] += 1
        return get0(arr, *args, **kw)

    def observe_launch(self, name, count, *args, **kw):
        bound = launch0(self, name, count, *args, **kw)

        def invoke(*params):
            if count:
                kernels[phase, self.capture_stream is not None, name] += 1
            return bound(*params)

        return invoke

    def observe_advance(backend, op, medium, *args, **kw):
        nonlocal phase
        phase = "pilot" if getattr(medium, "pilot", None) is not None else "production"
        print(
            phase,
            "tetrahedra",
            op.k,
            "nodes per element",
            op.n,
            "sample count",
            medium.iterations,
            "output dt",
            medium.dt,
            "field bytes",
            op.size * 8,
        )
        return advance0(backend, op, medium, *args, **kw)

    with (
        patch.object(gpuarray.GPUArray, "get", observe_get),
        patch.object(GraphLaunch, "__call__", replay),
        patch.object(CUDAKernels, "_launch", observe_launch),
        patch.object(standalone, "_advance", observe_advance),
        tempfile.TemporaryDirectory(prefix="dgtd_transfer_check_") as work,
    ):
        work = Path(work)
        s = standalone_case(save_surface_dft=not args.no_save_surface)
        with (
            h5py.File(run(s, work / "example", gpu=[0])) as h,
            h5py.File(work / "example_snaps" / "point.h5") as sn,
        ):
            print("snapshot shape", sn["Ez"].shape, "bytes", sn["Ez"].nbytes)
            np.testing.assert_allclose(
                sn["Ez"][0, 0, 0], h["rxs/rx1/Ez"][15], rtol=1e-9, atol=1e-14
            )
            print("convergence checks", len(h["dgtd/convergence/time_s"]))
            print("pilot samples", h["dgtd/mesh_refinement/pass_1"].attrs["samples"])
            far = h["ntff/surface/frequency/ff/far_field/cut/fields"]
            for component in ("Etheta", "Ephi"):
                assert np.isfinite(far[component][:]).all()
            print("Snapshot agrees with receiver. Both far-field components are finite.")
    print("Device to host reads by callsite (bytes per call)")
    for key, count in copies.items():
        print(count, "x", key)
    for key in ("pilot", "production"):
        for captured in (False, True):
            calls = {name: n for (p, c, name), n in kernels.items() if p == key and captured == c}
            print(
                key,
                "captured nodes" if captured else "direct calls",
                calls,
                "sum",
                sum(calls.values()),
            )
        print(key, "graph launches", replays[key])


if __name__ == "__main__":
    main()
