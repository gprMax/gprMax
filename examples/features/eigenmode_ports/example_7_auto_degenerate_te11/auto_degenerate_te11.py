"""Example 7 - automatic tracking of the degenerate circular TE11 pair.

Inspect the geometry-only dispersion and field plots before using the tracked
profiles in a simulation.
"""

import argparse
from pathlib import Path

import gprMax

EXAMPLE_DIR = Path(__file__).resolve().parent


def build_scene(mode=1):
    """Build a circular guide without a manually declared degenerate group."""
    if mode not in (1, 2):
        raise ValueError("Choose automatically oriented TE11 mode 1 or mode 2.")

    scene = gprMax.Scene()
    scene.add(gprMax.Title(name="Example 7 - automatically detected circular TE11 pair"))
    scene.add(gprMax.Domain(p1=(0.016, 0.016, 0.080)))
    scene.add(gprMax.Discretisation(p1=(0.001, 0.001, 0.001)))
    scene.add(gprMax.TimeWindow(time=3e-9))
    scene.add(gprMax.OMPThreads(n=1))
    scene.add(gprMax.PMLThickness(thickness=(0, 0, 8, 0, 0, 8)))

    # The PEC block and bore end at the port planes. Only air reaches the main PMLs.
    z1, z2 = 0.024, 0.064
    scene.add(gprMax.Box(p1=(0, 0, z1), p2=(0.016, 0.016, z2), material_id="pec"))
    scene.add(
        gprMax.Cylinder(
            p1=(0.008, 0.008, z1),
            p2=(0.008, 0.008, z2),
            r=0.006,
            material_id="free_space",
            # Preserve the PEC tangential-E samples shared with wall voxels.
            # Averaging="n" is also supported, but represents a different wall
            # on the Yee grid. The modal solver follows the final E samples.
            averaging="y",
        )
    )
    scene.add(gprMax.EigenmodeBand(id="te11", fmin=20e9, fmax=24e9, points=41))
    # Automatic tracking orients the pair along the same global axes at both
    # matched ports. Midpoint checks refine the automatic anchors as needed.
    for port, z, direction in ((1, z1, "+"), (2, z2, "-")):
        scene.add(
            gprMax.EigenmodePort(
                port=port,
                p1=(0.001, 0.001, z),
                p2=(0.015, 0.015, z),
                direction=direction,
                modes=(1, 2),
                anchors="auto",
                matched=True,
                plot_fields=True,
            )
        )
    scene.add(gprMax.EigenmodeExcitation(port=1, mode=mode, waveform="auto"))
    scene.add(gprMax.Rx(p1=(0.008, 0.008, 0.040), id="centre"))
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        type=int,
        choices=(1, 2),
        default=1,
        help="1: first transverse axis (x); 2: second transverse axis (y)",
    )
    parser.add_argument(
        "--geometry-only",
        action="store_true",
        help="solve and plot the tracked dispersion and modal fields",
    )
    parser.add_argument("--output", type=Path, help="output path without .h5")
    args = parser.parse_args()
    output = args.output or EXAMPLE_DIR / f"auto_degenerate_te11_mode{args.mode}"
    gprMax.run(
        scenes=[build_scene(mode=args.mode)],
        outputfile=output,
        geometry_only=args.geometry_only,
        cpu_precision="double",
    )


if __name__ == "__main__":
    main()
