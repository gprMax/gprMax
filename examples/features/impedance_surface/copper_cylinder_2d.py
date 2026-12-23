"""2D FDTD A-scan over a long copper cylinder buried in conductive soil.

Use --metal for Apple Silicon or --gpu 0 for CUDA. The CPU is the default.
The HDF5 receiver trace includes the direct wave and ground reflection.
"""

import argparse
from math import inf
from pathlib import Path

import gprMax as g


def cylinder_scene(mode):
    scene = g.Scene()
    scene.add(g.DomainMode(mode=mode))
    scene.add(g.Domain(p1=(0.36, 0.36, inf)))
    scene.add(g.Discretisation(p1=(0.0025,) * 3))
    scene.add(g.TimeWindow(time=4.6e-9))
    scene.add(g.PMLThickness(thickness=16))
    scene.add(g.OMPThreads(2))

    # The air/soil interface is at y = 180 mm. The cylinder runs along z.
    scene.add(g.Material(id="soil", er=4, se=0.01, mr=1, sm=0))
    scene.add(g.Box(p1=(0, 0, 0), p2=(0.36, 0.18, inf), material_id="soil"))
    scene.add(
        g.SurfaceImpedance(
            id="cu", preset="copper", fit_frequency_range=(0.1e9, 3e9), plot_fit=False
        )
    )
    scene.add(g.Cylinder(p1=(0.18, 0.105, 0), p2=(0.18, 0.105, inf), r=0.02, material_id="cu"))

    # Both probes sit 40 mm above the ground. Use the axial field for each mode.
    source, component = (g.HertzianDipole, "Ez") if mode == "TM" else (g.MagneticDipole, "Hz")
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=1e9, id="pulse"))
    scene.add(source(p1=(0.13, 0.22, inf), polarisation="z", waveform_id="pulse"))
    scene.add(g.Rx(p1=(0.23, 0.22, inf), id="rx", outputs=[component]))
    return scene


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("TM", "TE"), default="TM")
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--gpu", type=int, help="CUDA device index")
    device.add_argument("--metal", action="store_true", help="Use Apple Metal in single precision")
    parser.add_argument("--output-dir", type=Path, default=Path("results/copper_cylinder_2d"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    g.run(
        scenes=[cylinder_scene(args.mode)],
        outputfile=args.output_dir / f"copper_{args.mode}",
        gpu=[args.gpu] if args.gpu is not None else None,
        metal=True if args.metal else None,
        gpu_precision="single",
        hide_progress_bars=True,
    )
