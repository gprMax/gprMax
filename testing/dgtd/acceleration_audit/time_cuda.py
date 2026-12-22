"""Time the audit fixtures, including setup and output. Run as a module."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import h5py
import numpy as np
from pycuda import compiler, driver

import gprMax as g
from gprMax.dgtd import cuda_graph, standalone
from gprMax.dgtd.convergence import ConvergenceMonitor
from gprMax.dgtd.native_ntff import NativeNTFF
from gprMax.solvers import Solver
from tests.dgtd.test_dgtd_api import _run_coupled
from tests.dgtd.test_mesh_refinement import run, scene_for

from .trace_transfers import standalone_case


def radiation_case():
    scene = scene_for(False, method="lts-ab3")
    domain = scene.dgtd_domain
    domain.add(g.NTFFSurface(p1=(0.0363,) * 3, p2=(0.0477,) * 3, id="surface"))
    domain.add(
        g.NTFFFrequencyTransform("surface", "ff", (1e9, 2e9, 3e9, 4e9, 5e9), save_surface_dft=False)
    )
    domain.add(
        g.NTFFFarField(theta=tuple(np.arange(181.0)), phi=(0.0,) * 181, transform_id="ff", id="cut")
    )
    return scene


def measure(folder, case):
    folder.mkdir()
    stats = {"case": case, "peak_used": 0, "graphs": 0, "captures": 0}

    def clock():
        driver.Context.synchronize()
        free, total = driver.mem_get_info()
        stats["peak_used"] = max(stats["peak_used"], total - free)
        return perf_counter()

    def time_method(obj, key, label):
        original = getattr(obj, key)

        def timed(*args, **kw):
            name = label
            if key == "_advance" and getattr(args[2], "pilot", None) is not None:
                name = "pilot"
            start = clock()
            result = original(*args, **kw)
            stats[name] = stats.get(name, 0) + clock() - start
            return result

        stack.enter_context(patch.object(obj, key, timed))

    def counter(key, name):
        original = getattr(cuda_graph.GraphLaunch, key)

        def counted(*args):
            stats[name] += 1
            return original(*args)

        stack.enter_context(patch.object(cuda_graph.GraphLaunch, key, counted))

    with ExitStack() as stack:
        time_method(compiler, "compile", "compiler")
        time_method(standalone, "_advance", "advance")
        time_method(Solver, "_solve", "loop")
        time_method(ConvergenceMonitor, "check", "convergence")
        time_method(NativeNTFF, "write", "ntff")
        counter("__init__", "captures")
        counter("__call__", "graphs")
        t = perf_counter()
        if case in ("host", "network"):
            # Keep the maximum stable Yee step for both drive types.
            _run_coupled(
                folder,
                case,
                gpu=0,
                method="lts-verlet",
                host_courant=1.0,
                interface_matching="broadband-phase" if case == "host" else "none",
            )
            stats["wall"] = perf_counter() - t
            with h5py.File(folder / "gpu_double.h5") as h:
                stats["mesh"] = h["dgtd"].attrs["mesh_sha256"]
        else:
            if case == "observed":
                scene = standalone_case()
            elif case == "radiation":
                scene = radiation_case()
            else:
                scene = scene_for(False, method="lts-ab3")
            path = run(scene, folder / "model", gpu=[0])
            stats["wall"] = perf_counter() - t
            with h5py.File(path) as h:
                a = h["dgtd"].attrs
                stats.update(mesh=a["mesh_sha256"], loop=float(a["time_loop_seconds"]))
    print("AUDIT", json.dumps(stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cases = ("observed", "field", "network", "host", "radiation")
    parser.add_argument("root", type=Path)
    parser.add_argument("--cases", choices=cases, default=cases, nargs="+")
    parser.add_argument("--repeats", type=int, default=3, help="Additional trials after warm-up")
    args = parser.parse_args()
    args.root.mkdir()
    for trial in range(1 + args.repeats):
        for case in args.cases:
            measure(args.root / f"{case}-{trial}", case)
