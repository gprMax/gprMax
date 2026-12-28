"""Measure TE10 transmission through 12 mm of PEC or copper waveguide.

The four walls end at the matched port planes. Both runs use the same
time step, receiver positions and port spacing to isolate copper loss.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import gprMax

RESULTS = Path("results/rectangular_waveguide_comparison")

DL = 0.1e-3
DOMAIN = (0.016, 0.0028, 0.0020)
PML_CELLS = (8, 0, 0, 8, 0, 0)
TIME_WINDOW = 350e-12

GUIDE_LOWER = (0.0006, 0.0006)
GUIDE_UPPER = (0.0022, 0.0014)
WALL_OUTER_LOWER = (0.0004, 0.0004)
WALL_OUTER_UPPER = (0.0024, 0.0016)
WALL_X = (0.002, 0.014)

RECEIVER_X = sum(WALL_X) / 2
FMIN = 130e9
FMAX = 150e9
FIT_FREQUENCY_RANGE = (80e9, 200e9)

COPPER_MODEL_ID = "copper_wall"
FIT_TOLERANCE = 2e-3


def wall_boxes(axial_bounds=WALL_X, *, padding=0.0):
    """Return four boxes around a fixed bore, adding optional outward padding in metres."""

    x0, x1 = axial_bounds
    y0, z0 = (value - padding for value in WALL_OUTER_LOWER)
    y1, z1 = (value + padding for value in WALL_OUTER_UPPER)
    yi0, zi0 = GUIDE_LOWER
    yi1, zi1 = GUIDE_UPPER
    return (
        ((x0, y0, z0), (x1, yi0, z1)),
        ((x0, yi1, z0), (x1, y1, z1)),
        ((x0, yi0, z0), (x1, yi1, zi0)),
        ((x0, yi0, zi1), (x1, yi1, z1)),
    )


def build_scene(case: str, threads: int = 1) -> gprMax.Scene:
    """Build one PEC or copper TE10 guide scene."""

    case = str(case).lower()
    if case not in {"pec", "copper"}:
        raise ValueError("case must be 'pec' or 'copper'")

    scene = gprMax.Scene()
    scene.add(
        gprMax.Title(
            name=f"Rectangular TE10 guide: {case} walls",
        )
    )
    scene.add(gprMax.Domain(p1=DOMAIN))
    scene.add(gprMax.Discretisation(p1=(DL, DL, DL)))
    scene.add(gprMax.TimeStepStabilityFactor(f=0.99))
    scene.add(gprMax.TimeWindow(time=TIME_WINDOW))
    scene.add(gprMax.PMLThickness(thickness=PML_CELLS))
    scene.add(gprMax.OMPThreads(n=threads))

    wall_material = "pec"
    if case == "copper":
        scene.add(
            gprMax.SurfaceImpedance(
                id=COPPER_MODEL_ID,
                preset="copper",
                fit_frequency_range=FIT_FREQUENCY_RANGE,
                fit_order="auto",
                fit_tolerance=FIT_TOLERANCE,
                plot_fit=True,
            )
        )
        wall_material = COPPER_MODEL_ID

    # The window extends two cells into each wall. Keep another opaque
    # cell beyond the rim to separate it from the outer metal surface.
    for lower, upper in wall_boxes(padding=DL):
        scene.add(
            gprMax.Box(
                p1=lower,
                p2=upper,
                material_id=wall_material,
                averaging="n",
            )
        )

    scene.add(
        gprMax.EigenmodeBand(
            id="te10_band",
            fmin=FMIN,
            fmax=FMAX,
            points=5,
            # Keep the pulse between the TE10 and next higher cutoffs.
            transition=32e9,
        )
    )
    for port, x, direction in ((1, WALL_X[0], "+"), (2, WALL_X[1], "-")):
        scene.add(
            gprMax.EigenmodePort(
                port=port,
                p1=(x, *WALL_OUTER_LOWER),
                p2=(x, *WALL_OUTER_UPPER),
                direction=direction,
                modes=(1,),
                anchors="auto",
                matched=True,
                plot_fields=port == 1,
            )
        )
    scene.add(
        gprMax.EigenmodeExcitation(
            port=1,
            mode=1,
            waveform="auto",
            plot_waveform=False,
        )
    )

    aperture_centre = (
        0.5 * (GUIDE_LOWER[0] + GUIDE_UPPER[0]),
        0.5 * (GUIDE_LOWER[1] + GUIDE_UPPER[1]),
    )
    # TE10 has dominant Ez for propagation along x. At the y-normal side
    # wall Ez is tangential: PEC forces it to zero, while copper permits the
    # small finite value required by E_t = Z_s (n x H).
    scene.add(
        gprMax.Rx(
            p1=(RECEIVER_X, aperture_centre[0], aperture_centre[1]),
            id="aperture_centre",
            outputs=["Ez"],
        )
    )
    scene.add(
        gprMax.Rx(
            p1=(RECEIVER_X, GUIDE_LOWER[0], aperture_centre[1]),
            id="lower_sidewall_tangential",
            outputs=["Ez"],
        )
    )
    return scene


def _preserve_eigenmode_plot(output_stem: Path) -> None:
    """Rename the standard port plot to a stable, ignored example output."""

    generated = output_stem.with_name(f"{output_stem.name}_Port1_Mode1.png")
    destination = output_stem.with_name(f"{output_stem.name}_eigenmode_fields.png")
    if generated.is_file():
        generated.replace(destination)
        print(f"Wrote {destination}")


def run_case(
    case: str,
    *,
    output_dir: Path,
    threads: int,
    geometry_only: bool,
) -> None:
    """Run one case in double precision and retain its modal-field plot."""

    output_stem = output_dir / f"{case}_rectangular_waveguide"
    gprMax.run(
        scenes=[build_scene(case, threads)],
        outputfile=output_stem,
        geometry_only=geometry_only,
        cpu_precision="double",
        hide_progress_bars=False,
        log_level=logging.INFO,
    )
    _preserve_eigenmode_plot(output_stem)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=("both", "pec", "copper"),
        default="both",
        help="run both matched cases or only one of them",
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS,
        help="directory for HDF5 and modal-field outputs",
    )
    parser.add_argument(
        "--geometry-only",
        action="store_true",
        help="build geometry and FDFD mode plots without advancing FDTD",
    )
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cases = ("pec", "copper") if args.case == "both" else (args.case,)
    for case in cases:
        run_case(
            case,
            output_dir=args.output_dir,
            threads=args.threads,
            geometry_only=args.geometry_only,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
