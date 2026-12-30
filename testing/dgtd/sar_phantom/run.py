"""Check cubical SAR sampling on a short transient in a 13.824 g phantom."""

import argparse
from pathlib import Path

import h5py
import numpy as np

import gprMax as g


def build_scene(case: str) -> g.Scene:
    """Place the dipole at the same physical location in the three solvers."""
    scene = g.Scene()
    scene.add(g.TimeWindow(time=175e-12))
    scene.add(g.OMPThreads(n=1))
    scene.add(g.Waveform(wave_type="user", id="pulse", user_func=lambda t: np.exp(-t / 30e-12)))
    size = (0.090,) * 3
    if case == "dg":
        region = g.DGTDDomain(size)
        region.add(g.DGTDSolver(field_order=2, time_integrator="rk4"))
        region.add(g.DGTDMesh("coarse", max_frequency=2e9, max_size=0.006, geometry_order=1))
        region.add(g.PMLThickness(thickness_m=0.012))
        source = (0.021, 0.045, 0.0465)
    elif case in ("yee", "coupled"):
        scene.add(g.Domain(p1=size))
        scene.add(g.Discretisation(p1=(0.003,) * 3))
        scene.add(g.PMLThickness(thickness=4))
        scene.add(g.TimeStepStabilityFactor(f=0.5))
        # The 3 mm Ez edge starts at z = 45 mm and is centred at 46.5 mm.
        source = (0.021, 0.045, 0.045)
        region = scene
        if case == "coupled":
            region = g.SubGridDGTD((0.030,) * 3, (0.060,) * 3)
            region.add(g.DGTDSolver(field_order=2, time_integrator="verlet"))
            region.add(g.DGTDMesh("coarse", max_frequency=2e9, match_yee=True, geometry_order=1))
    else:
        raise ValueError(f"Unknown phantom case {case!r}")

    scene.add(g.HertzianDipole(source, "z", "pulse"))
    region.add(g.Material(id="tissue", er=1.5, se=0.04, mr=1, sm=0))
    region.add(g.Box(p1=(0.033,) * 3, p2=(0.057,) * 3, material_id="tissue", tag="body"))
    region.add(g.MaterialDensity(material_ids="tissue", density=1000.0))
    region.add(g.SAR(
        frequencies=500e6,
        waveform_id="pulse",
        tags="body",
        averaging_masses=(1e-3, 1e-2),
        normalisation="current_moment",
        target_amplitude=1e-6,
    ))
    if region is not scene:
        scene.add(region)
    return scene


def report(path: Path) -> None:
    """Print whole-phantom absorption and the two mass-averaged peaks."""
    with h5py.File(path, "r") as f:
        group = f["dgtd/sar/sar1"] if "dgtd/sar/sar1" in f else f["sar/sar1"]
        if not group["valid"][0]:
            raise ValueError(f"Invalid 500 MHz result in {path}")
        body = group["tags/body"]
        print(f"{path.name}  {body.attrs['Mass'] * 1e3:.3f} g  {body['absorbed_power'][0] * 1e9:.5f} nW")
        for key in ("1g", "10g"):
            average = group["spatial_average"][key]
            print(f"  {key}  {average['peak_sar'][0] * 1e6:.5f} µW/kg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("yee", "dg", "coupled"))
    parser.add_argument("--output", type=Path, required=True, help="Directory for HDF5 files.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output / f"phantom-{args.case}"
    # Standalone DGTD already defaults to double precision.
    options = {} if args.case == "dg" else {"cpu_precision": "double"}
    g.run(scenes=[build_scene(args.case)], outputfile=stem, hide_progress_bars=True, log_level=30, **options)
    report(stem.with_suffix(".h5"))


if __name__ == "__main__":
    main()
