"""Run a pulsed dipole through a conducting sample on CPU or CUDA ranks.

    mpiexec -n 2 python -m examples.dgtd.mpi.dgtd_mpi --output sample
    mpiexec -n 2 python -m examples.dgtd.mpi.dgtd_mpi --output sample_gpu --gpu 0 1

Running the script without an MPI launcher gives a serial reference.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

import gprMax as g


def scene(threads):
    model = g.Scene()
    model.add(g.OMPThreads(threads))
    model.add(g.TimeWindow(time=0.45e-9))
    domain = g.DGTDDomain((0.0,) * 3, (0.09,) * 3)
    model.add(domain)
    domain.add(g.DGTDMesh("coarse", max_frequency=4e9, max_size=0.008, geometry_order=1))
    domain.add(g.DGTDSolver(field_order=1, time_integrator="rk4"))
    domain.add(g.PMLThickness(thickness_m=0.01))
    domain.add(g.Material(id="load", er=2.5, se=0.1, mr=1, sm=0))
    domain.add(g.MaterialDensity(material_ids="load", density=920.0))
    domain.add(
        g.Box(
            p1=(0.039, 0.025, 0.025),
            p2=(0.051, 0.065, 0.065),
            material_id="load",
            tag="slab",
        )
    )
    domain.add(
        g.Waveform(wave_type="user", id="pulse", user_func=lambda t: 1e-6 * np.exp(-(((t - 75e-12) / 25e-12) ** 2)))
    )
    domain.add(g.HertzianDipole((0.025, 0.045, 0.045), "z", "pulse"))
    domain.add(g.Rx((0.065, 0.045, 0.045), outputs=["Ez", "Hy", "Iz"], current_loop=0.004))
    domain.add(
        g.SAR(
            frequencies=[0.5e9, 1e9],
            tags="slab",
            waveform_id="pulse",
            normalisation="current_moment",
            target_amplitude=1e-6,
            id="sample",
        )
    )
    return model


if __name__ == "__main__":
    from mpi4py import MPI

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("dgtd_mpi"))
    parser.add_argument("--threads", type=int, default=1, help="OpenMP threads per rank")
    parser.add_argument("--gpu", type=int, nargs="+", help="CUDA device IDs in node-local rank order")
    args = parser.parse_args()
    ranks = MPI.COMM_WORLD.size
    g.run(
        scenes=[scene(args.threads)],
        outputfile=args.output,
        mpi=(ranks, 1, 1) if ranks > 1 else None,
        gpu=args.gpu,
        cpu_precision="double",
        hide_progress_bars=True,
    )
