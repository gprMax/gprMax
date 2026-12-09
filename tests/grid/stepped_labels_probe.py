"""Subprocess helper running a small src_steps/rx_steps scan, serially or under MPI."""

import argparse
from pathlib import Path

import gprMax

DL = 0.001


def point(x, y, z):
    return (x * DL, y * DL, z * DL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--models", type=int, default=3)
    parser.add_argument("--geometry-fixed", action="store_true")
    parser.add_argument("--mpi", action="store_true")
    args = parser.parse_args()

    # The ranks meet at x = 12. Most items start left of it for a positive scan
    # and cross it; the last receiver starts on the other side. A negative scan
    # is the mirror image.
    x = (lambda i: i) if args.step > 0 else (lambda i: 24 - i)

    scene = gprMax.Scene()
    scene.add(gprMax.Discretisation(p1=point(1, 1, 1)))
    scene.add(gprMax.Domain(p1=point(24, 20, 20)))
    scene.add(gprMax.TimeWindow(iterations=100))
    scene.add(gprMax.PMLThickness(thickness=0))
    scene.add(gprMax.OMPThreads(1))
    scene.add(gprMax.Waveform(wave_type="ricker", amp=1, freq=2e10, id="pulse"))
    scene.add(gprMax.SrcSteps(p1=point(args.step, 0, 0)))
    scene.add(gprMax.RxSteps(p1=point(args.step, 0, 0)))
    scene.add(gprMax.HertzianDipole(p1=point(x(6), 8, 10), polarisation="z", waveform_id="pulse"))
    scene.add(gprMax.MagneticDipole(p1=point(x(7), 12, 10), polarisation="z", waveform_id="pulse"))
    scene.add(gprMax.Rx(p1=point(x(8), 10, 10)))
    scene.add(gprMax.Rx(p1=point(x(9), 10, 10), id="probe", outputs=["Ez"]))
    scene.add(gprMax.Rx(p1=point(x(10), 10, 10)))
    scene.add(gprMax.Rx(p1=point(x(14), 10, 10)))

    options = {"mpi": (2, 1, 1)} if args.mpi else {}
    gprMax.run(
        scenes=[scene] * (1 if args.geometry_fixed else args.models),
        n=args.models,
        i=args.start,
        geometry_fixed=args.geometry_fixed,
        outputfile=args.directory / "result",
        hide_progress_bars=True,
        **options,
    )


if __name__ == "__main__":
    main()
