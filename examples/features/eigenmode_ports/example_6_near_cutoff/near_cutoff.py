"""Example 6 - rectangular-waveguide S parameters across TE10 cutoff."""

import argparse
from pathlib import Path

import gprMax

OUTPUT = Path(__file__).resolve().with_suffix("")


def build_scene():
    """Create the geometry, modal ports, and requested outputs."""
    scene = gprMax.Scene()
    scene.add(
        gprMax.Title(name="Example 6 - rectangular-waveguide S parameters across TE10 cutoff")
    )

    scene.add(gprMax.Domain(p1=(0.028, 0.008, 0.006)))
    scene.add(gprMax.Discretisation(p1=(0.0002, 0.0002, 0.0002)))
    scene.add(gprMax.TimeWindow(time=4e-9))
    scene.add(gprMax.PMLThickness(thickness=(12, 0, 0, 12, 0, 0)))

    # The air-filled guide is 6 mm wide and 4 mm high, so its analytical TE10
    # cutoff is c/(2a) = 24.9827048 GHz. Seven of the 100 requested DFT points
    # are below cutoff and the first propagating point is 24.9924242 GHz.
    # End all four walls at the matched planes. Leave air between each
    # guide end and the main grid's x-directed absorbing layer.
    left, right = 0.004, 0.016
    scene.add(gprMax.Box(p1=(left, 0, 0), p2=(right, 0.001, 0.006), material_id="pec"))
    scene.add(gprMax.Box(p1=(left, 0.007, 0), p2=(right, 0.008, 0.006), material_id="pec"))
    scene.add(gprMax.Box(p1=(left, 0, 0), p2=(right, 0.008, 0.001), material_id="pec"))
    scene.add(gprMax.Box(p1=(left, 0, 0.005), p2=(right, 0.008, 0.006), material_id="pec"))

    scene.add(gprMax.EigenmodeBand(id="cutoff_band", fmin=24.25e9, fmax=34.75e9, points=100))

    # Both ports reconstruct TE10 across cutoff on the same 100 DFT bins.
    # Any extra aperture solves leave the measurement frequencies unchanged.
    for port, x, direction in ((1, left, "+"), (2, right, "-")):
        scene.add(
            gprMax.EigenmodePort(
                port=port,
                p1=(x, 0.001, 0.001),
                p2=(x, 0.007, 0.005),
                direction=direction,
                modes=(1,),
                anchors="auto",
                matched=True,
            )
        )
    scene.add(gprMax.EigenmodeExcitation(port=1, mode=1, waveform="auto"))
    scene.add(
        gprMax.GeometryView(
            p1=(0, 0, 0),
            p2=(0.028, 0.008, 0.006),
            dl=(0.0002,) * 3,
            filename="near_cutoff",
            output_type="n",
        )
    )
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--geometry-only", action="store_true", help="solve and plot modes without time stepping"
    )
    parser.add_argument("--gpu", type=int, help="CUDA device index; omit for CPU")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="output path without .h5")
    args = parser.parse_args()
    options = {"geometry_only": args.geometry_only}
    if args.gpu is not None:
        options.update(gpu=[args.gpu], gpu_precision="single")
    gprMax.run(scenes=[build_scene()], outputfile=args.output, **options)


if __name__ == "__main__":
    main()
