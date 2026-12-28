"""Measure broadband transmission between matched ports at two impedance-wall ends.

Run from the directory containing examples/.

    python examples/features/impedance_surface/matched_port_2d/matched_port_2d.py
    python examples/features/impedance_surface/matched_port_2d/matched_port_2d.py --mode TE --wall foster --gpu 0
    python examples/features/impedance_surface/matched_port_2d/matched_port_2d.py --wall resistive --metal
"""

import argparse
from math import inf
from pathlib import Path

import gprMax

WALLS = {"pmc": inf, "resistive": 5.0, "foster": "foster", "copper": "copper"}


def add_walls(scene, point, length, resistance, *, thickness=3, foster_band=(1e9, 200e9)):
    """Build two parallel walls in local grid coordinates."""
    if resistance == "foster":
        scene.add(
            gprMax.SurfaceImpedance(
                id="wall", conductivity=1e4, fit_frequency_range=foster_band, fit_order=4
            )
        )
    elif resistance == "copper":
        scene.add(gprMax.SurfaceImpedance(id="wall", preset="copper", fit_frequency_range=(1e9, 50e9)))
    else:
        scene.add(gprMax.SurfaceImpedance(id="wall", resistance=resistance))
    for lo, hi in ((5 - thickness, 5), (21, 21 + thickness)):
        scene.add(gprMax.Box(
            p1=point(0, lo), p2=point(length, hi, inf), material_id="wall", averaging="n"
        ))


def build_scene(mode="TM", wall="pmc", steps=1200):
    """Drive the fundamental mode between two matched ports in a z-invariant guide."""

    def point(x, y, z=0):
        # Local coordinates in mm, with air between the device and all four PMLs.
        return (20 + x) * 0.001, (13 + y) * 0.001, z

    scene = gprMax.Scene()
    for obj in (
        gprMax.DomainMode(mode=mode),
        gprMax.Domain(p1=(0.120, 0.052, inf)),
        gprMax.Discretisation(p1=(0.001,) * 3),
        gprMax.TimeWindow(iterations=steps),
        gprMax.PMLThickness(thickness=(8, 8, 0, 8, 8, 0)),
        gprMax.OMPThreads(1),
    ):
        scene.add(obj)

    length = 80
    # Include the 13–31 GHz pulse and the bilinear-warped modal anchors
    # while keeping the four-pole fit within the 0.2% tolerance.
    add_walls(scene, point, length, WALLS[wall], thickness=5, foster_band=(12e9, 36e9))
    scene.add(gprMax.EigenmodeBand(id="band", fmin=18e9, fmax=26e9, points=17, transition=5e9))
    for port, x, direction in ((1, 0, "+"), (2, length, "-")):
        # End the walls exactly at each matched plane. Extend the window
        # four cells into each opaque wall to keep the lossy face inside.
        scene.add(gprMax.EigenmodePort(
            port=port,
            p1=point(x, 1),
            p2=point(x, 25, inf),
            direction=direction,
            modes=(1,),
            anchors="auto",
            matched=True,
            plot_fields=False,
        ))
    scene.add(gprMax.EigenmodeExcitation(port=1, mode=1, waveform="auto", plot_waveform=False))
    scene.add(gprMax.Rx(p1=point(length / 2, 10, inf), id="probe"))
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("TE", "TM"), default="TM")
    parser.add_argument("--wall", choices=("all", *WALLS), default="all")
    parser.add_argument("--steps", type=int, default=1200)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--gpu", type=int, help="CUDA device index")
    device.add_argument("--metal", action="store_true", help="Use Apple Metal in single precision")
    parser.add_argument("--output-dir", type=Path, default=Path("results/matched_port_2d"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    walls = WALLS if args.wall == "all" else (args.wall,)
    for wall in walls:
        gprMax.run(
            scenes=[build_scene(args.mode, wall, args.steps)],
            outputfile=args.output_dir / f"{args.mode}_{wall}",
            cpu_precision="double",
            gpu_precision="single" if args.metal else "double",
            gpu=[args.gpu] if args.gpu is not None else None,
            metal=True if args.metal else None,
            hide_progress_bars=True,
        )


if __name__ == "__main__":
    main()
