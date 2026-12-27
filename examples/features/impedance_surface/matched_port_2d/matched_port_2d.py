"""Drive a 2D TE/TM guide through a matched port with PMC or impedance walls.

Run from the directory containing examples/.

    python examples/features/impedance_surface/matched_port_2d/matched_port_2d.py --mode TM --wall pmc
    python examples/features/impedance_surface/matched_port_2d/matched_port_2d.py --mode TE --wall foster --gpu 0
    python examples/features/impedance_surface/matched_port_2d/matched_port_2d.py --wall foster --metal
"""

import argparse
from math import inf
from pathlib import Path

import gprMax


def add_walls(scene, point, length, resistance):
    """Build the two walls in grid cells, with point mapping axial and transverse indices."""
    if resistance == "foster":
        scene.add(
            gprMax.SurfaceImpedance(
                id="wall", conductivity=1e4, fit_frequency_range=(1e9, 200e9), fit_order=4
            )
        )
    else:
        scene.add(gprMax.SurfaceImpedance(id="wall", resistance=resistance))
    for lo, hi in ((2, 5), (21, 24)):
        scene.add(gprMax.Box(
            p1=point(0, lo), p2=point(length, hi, inf), material_id="wall", averaging="n"
        ))


def build_scene(mode="TM", wall="pmc", steps=1200):
    """Drive the fundamental mode at 22 GHz in a guide invariant along z."""

    def point(x, y, z=0):
        return x * 0.001, y * 0.001, z

    scene = gprMax.Scene()
    for obj in (
        gprMax.DomainMode(mode=mode),
        gprMax.Domain(p1=(0.072, 0.026, inf)),
        gprMax.Discretisation(p1=(0.001,) * 3),
        gprMax.TimeWindow(iterations=steps),
        gprMax.PMLThickness(thickness=(8, 0, 0, 8, 0, 0)),
        gprMax.OMPThreads(1),
    ):
        scene.add(obj)
    resistance = {"pmc": inf, "resistive": 5.0, "foster": "foster"}[wall]
    add_walls(scene, point, 72, resistance)
    scene.add(gprMax.Waveform(wave_type="contsine", amp=1.0, freq=22e9, id="drive"))
    scene.add(gprMax.EigenmodeBand(id="band", fmin=22e9, fmax=22e9, points=1))
    scene.add(
        gprMax.EigenmodePort(
            port=1,
            p1=(0.024, 0.003, 0),
            p2=(0.024, 0.023, inf),
            direction="+",
            modes=(1,),
            anchors=(22e9,),
            matched=True,
            plot_fields=False,
        )
    )
    scene.add(gprMax.EigenmodeExcitation(port=1, mode=1, waveform="drive", plot_waveform=False))
    scene.add(gprMax.Rx(p1=(0.036, 0.010, inf), id="probe"))
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("TE", "TM"), default="TM")
    parser.add_argument("--wall", choices=("pmc", "resistive", "foster"), default="pmc")
    parser.add_argument("--steps", type=int, default=1200)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--gpu", type=int, help="CUDA device index")
    device.add_argument("--metal", action="store_true", help="Use Apple Metal in single precision")
    parser.add_argument("--output-dir", type=Path, default=Path("results/matched_port_2d"))
    args = parser.parse_args()
    scene = build_scene(args.mode, args.wall, args.steps)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gprMax.run(
        scenes=[scene],
        outputfile=args.output_dir / f"{args.mode}_{args.wall}",
        cpu_precision="double",
        gpu_precision="single" if args.metal else "double",
        gpu=[args.gpu] if args.gpu is not None else None,
        metal=True if args.metal else None,
        hide_progress_bars=True,
    )


if __name__ == "__main__":
    main()
