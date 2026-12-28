"""Automatic branch-crossing simulation in a square anisotropic PEC bore.

Run this example in geometry mode first and verify that each label keeps the same
polarization while the two phase-index curves cross.
"""

import argparse
from pathlib import Path

import gprMax

EXAMPLE_DIR = Path(__file__).resolve().parent


def build_scene(mode=3):
    """Build one anisotropic PEC guide whose polarized branches cross."""
    if mode not in (3, 4):
        raise ValueError("Choose tracked mode 3 (TE02, Ex) or 4 (TE10, Ey).")

    scene = gprMax.Scene()
    scene.add(gprMax.Title(name="Square anisotropic guide: automatic branch-crossing simulation"))
    scene.add(gprMax.Domain(p1=(0.020, 0.020, 0.096)))
    scene.add(gprMax.Discretisation(p1=(0.001, 0.001, 0.001)))
    scene.add(gprMax.TimeWindow(time=20e-9))
    scene.add(gprMax.OMPThreads(n=1))
    scene.add(gprMax.PMLThickness(thickness=(0, 0, 8, 0, 0, 8)))
    scene.add(gprMax.Material(er=2.25, se=0, mr=1, sm=0, id="epsilon_x"))
    scene.add(gprMax.Material(er=1, se=0, mr=1, sm=0, id="epsilon_y"))
    scene.add(gprMax.Material(er=1, se=0, mr=1, sm=0, id="epsilon_z"))

    # The anisotropic fill and the PEC walls end at the matched port planes.
    # Leave air behind both planes, all the way through the main-grid PMLs.
    z1, z2 = 0.028, 0.080
    # Square 16 x 16 mm bore, eps_r = diag(2.25, 1, 1).
    # The automatic band-centre anchor at 14.45 GHz lies just above the
    # crossing. It assigns mode 3 to TE02 (Ex) and mode 4 to TE10 (Ey).
    scene.add(
        gprMax.Box(
            p1=(0.002, 0.002, z1),
            p2=(0.018, 0.018, z2),
            material_ids=("epsilon_x", "epsilon_y", "epsilon_z"),
            averaging="n",
        )
    )
    # Build the PEC walls after the anisotropic fill, whose Yee components are
    # assigned without averaging. This preserves the intended shared wall
    # samples; the modal solver follows the final Yee PEC mask in either order.
    for x0, y0, x1, y1 in (
        (0, 0, 0.002, 0.020),
        (0.018, 0, 0.020, 0.020),
        (0.002, 0, 0.018, 0.002),
        (0.002, 0.018, 0.018, 0.020),
    ):
        scene.add(gprMax.Box(p1=(x0, y0, z1), p2=(x1, y1, z2), material_id="pec"))

    # Keep the lower spectral guard above the TE02 cutoff.
    scene.add(
        gprMax.EigenmodeBand(
            id="crossing",
            fmin=13.1e9,
            fmax=15.8e9,
            points=55,
            transition=0.3e9,
        )
    )
    # Use automatic tracking and midpoint refinement on both matched ports.
    for port, z, direction in ((1, z1, "+"), (2, z2, "-")):
        scene.add(
            gprMax.EigenmodePort(
                port=port,
                p1=(0.001, 0.001, z),
                p2=(0.019, 0.019, z),
                direction=direction,
                modes=(3, 4),
                anchors="auto",
                matched=True,
                plot_fields=True,
            )
        )
    scene.add(gprMax.EigenmodeExcitation(port=1, mode=mode, waveform="auto"))
    scene.add(gprMax.Rx(p1=(0.010, 0.006, 0.058), id="polarization_probe"))
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", type=int, choices=(3, 4), default=3)
    parser.add_argument(
        "--geometry-only",
        action="store_true",
        help="solve and plot the crossing dispersion and tracked modal fields",
    )
    parser.add_argument("--output", type=Path, help="output path without .h5")
    args = parser.parse_args()
    output = args.output or EXAMPLE_DIR / f"square_crossing_mode{args.mode}"
    output.parent.mkdir(parents=True, exist_ok=True)
    gprMax.run(
        scenes=[build_scene(mode=args.mode)],
        outputfile=output,
        geometry_only=args.geometry_only,
        cpu_precision="double",
    )


if __name__ == "__main__":
    main()
