"""Count direct Python CUDA copies and broadband source launches in five models.

Run from either checkout with its Python package and tests on PYTHONPATH.
Pass a fresh output directory to retain HDF5 and S-parameter files for comparison.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import gprMax as g
from examples.dgtd.buried_cylinder.run import scene as cylinder
from examples.features.eigenmode_ports.example_1_straight_waveguide.straight_waveguide import (
    build_scene as slab,
)
from examples.features.impedance_surface.matched_port_2d.matched_port_2d import (
    build_scene as copper,
)
from gprMax import convergence_device
from gprMax.updates.cuda_updates import CUDAUpdates
from tests.dgtd.test_coupled_sources2d import _run


def measure(path, run):
    from pycuda.gpuarray import GPUArray

    sync = convergence_device.sync_for_check
    configure = CUDAUpdates._set_eigenmode_source_knls
    counts = Counter()
    checking = False

    def checkpoint(*args, **kwargs):
        nonlocal checking
        counts["checks"] += 1
        checking = True
        try:
            return sync(*args, **kwargs)
        finally:
            checking = False

    def copy(method):
        original = getattr(GPUArray, method)

        def call(array, *args, **kwargs):
            caller = Path(sys._getframe(1).f_code.co_filename)
            if checking and method == "get":
                counts["checkpoint bytes read"] += array.nbytes
            if caller.parent.name == "dgtd":
                counts[f"{caller.name} {method} {array.nbytes} bytes"] += 1
            return original(array, *args, **kwargs)

        return call

    class Launch:
        def __init__(self, kernel):
            self.kernel = kernel

        def __call__(self, *args, **kwargs):
            counts["source launches"] += 1
            return self.kernel(*args, **kwargs)

        def prepared_call(self, *args):
            counts["source launches"] += 1
            return self.kernel.prepared_call(*args)

    def wrap(updates):
        configure(updates)
        for name in ("update_eigenmode_magnetic_dev", "update_eigenmode_electric_dev"):
            setattr(updates, name, Launch(getattr(updates, name)))

    with (
        patch.object(convergence_device, "sync_for_check", checkpoint),
        patch.object(CUDAUpdates, "_set_eigenmode_source_knls", wrap),
        patch.object(GPUArray, "get", copy("get")),
        patch.object(GPUArray, "set", copy("set")),
    ):
        run(path)
    print(path.name, dict(counts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    root = parser.parse_args().output
    root.mkdir(parents=True)
    for case in ("port", "plane"):
        measure(root / case, lambda path: _run(path, path.name, line=True, gpu=[0]))
    wall = copper("TM", "copper", 1200)
    wall.add(
        g.Convergence(frequencies=(18e9, 22e9, 26e9), interval=2e-10, min_time=2e-9)
    )
    for name, scene, precision in (
        ("cylinder", cylinder(), "double"),
        ("slab", slab(), "single"),
        ("copper", wall, "double"),
    ):
        measure(
            root / name,
            lambda path: g.run(
                scenes=[scene],
                outputfile=path,
                gpu=[0],
                gpu_precision=precision,
                log_level=40,
                hide_progress_bars=True,
            ),
        )


if __name__ == "__main__":
    main()
