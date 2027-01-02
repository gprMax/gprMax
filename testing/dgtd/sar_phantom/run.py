"""Compare peak and centred 500 MHz SAR in a 13.824 g phantom over 12 ns."""

import argparse
from pathlib import Path

import h5py
import numpy as np

import gprMax as g


def build_scene(case: str) -> g.Scene:
    """Place the dipole at the same physical location in the three solvers."""
    scene = g.Scene()
    scene.add(g.TimeWindow(time=12e-9))
    scene.add(g.OMPThreads(n=1))
    scene.add(g.Waveform(wave_type="user", id="pulse", user_func=lambda t: np.exp(-t / 30e-12)))
    size = (0.090,) * 3
    if case == "dg":
        region = g.DGTDDomain(size)
        region.add(g.DGTDSolver(field_order=2, time_integrator="rk4"))
        region.add(g.DGTDMesh("coarse", max_frequency=2e9, max_size=0.004, geometry_order=1))
        region.add(g.PMLThickness(thickness_m=0.012))
        source = (0.021, 0.045, 0.0465)
    elif case in ("yee", "coupled"):
        spacing = 0.0006 if case == "yee" else 0.001
        scene.add(g.Domain(p1=size))
        scene.add(g.Discretisation(p1=(spacing,) * 3))
        scene.add(g.PMLThickness(thickness=round(0.012 / spacing)))
        scene.add(g.TimeStepStabilityFactor(f=0.5))
        # Yee specifies the start of the Ez edge. Keep its midpoint at z = 46.5 mm.
        source = (0.021, 0.045, 0.0465 - spacing / 2)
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


def yee_cube_sar(group: h5py.Group, centre: np.ndarray, side: float, target: float) -> float:
    """Integrate each Yee cell's loss over its overlap with a cube in metres."""
    spacing = group.file.attrs["dx_dy_dz"]
    start = group.attrs["CellIndexOrigin"] + group["cell_indices"][:] * spacing
    overlap = np.minimum(start + spacing, centre + side / 2) - np.maximum(start, centre - side / 2)
    volume = np.maximum(overlap, 0).prod(axis=1)
    mass = volume @ group["density"][:]
    if not np.isclose(mass, target, rtol=1e-10, atol=0):
        raise ValueError("Reference cube misses the requested tissue mass")
    return float(volume @ group["absorbed_power_density"][0] / mass)


def centre_sar(group: h5py.Group, average: h5py.Group) -> float:
    """Use the same cube at the phantom centre for all three field solutions."""
    centre = np.full(3, 0.045)
    if "position" in average:
        # DGTD includes the centre of a homogeneous rectangular block.
        at_centre = np.all(np.abs(average["position"][:] - centre) < 1e-12, axis=1)
        rows = np.flatnonzero(at_centre & (average["orientation"][0] == 7))
        if not rows.size:
            raise ValueError("Missing centred DGTD cube")
        return float(average["sar"][0, rows[0]])

    # The phantom centre falls between Yee cell centres.
    target = average.attrs["TargetMass"]
    return yee_cube_sar(group, centre, np.cbrt(target / group["density"][0]), target)


def report(path: Path) -> None:
    """Print absorbed power and compare each peak with a fixed reference cube."""
    with h5py.File(path, "r") as f:
        group = f["dgtd/sar/sar1"] if "dgtd/sar/sar1" in f else f["sar/sar1"]
        if not group["valid"][0]:
            raise ValueError(f"Invalid 500 MHz result in {path}")
        body = group["tags/body"]
        print(f"{path.name}  {body.attrs['Mass'] * 1e3:.3f} g  {body['absorbed_power'][0] * 1e9:.5f} nW")
        for key in ("1g", "10g"):
            average = group["spatial_average"][key]
            peak = average["peak_sar"][0] * 1e6
            centre = centre_sar(group, average) * 1e6
            print(f"  {key}  peak {peak:.5f} µW/kg  centre {centre:.5f} µW/kg")
        if "position" not in group["spatial_average/1g"]:
            # Both recorded DGTD 1 g peaks were on the same upper edge.
            # Only half this cube lies in tissue, so its volume is 2 cm³.
            side = np.cbrt(2e-6)
            point = np.array([0.033, 0.045, 0.057 - side / 2])
            edge = yee_cube_sar(group, point, side, 1e-3)
            print(f"  1g  upper-edge reference {edge * 1e6:.5f} µW/kg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("yee", "dg", "coupled"))
    parser.add_argument("--output", type=Path, required=True, help="Directory for HDF5 files.")
    parser.add_argument("--gpu", type=int, help="CUDA device index. Omit to run on the CPU.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output / f"phantom-{args.case}"
    options = {} if args.gpu is None else {"gpu": [args.gpu]}
    # Standalone DGTD already defaults to double precision on both backends.
    if args.case != "dg":
        options["cpu_precision" if args.gpu is None else "gpu_precision"] = "double"
    g.run(scenes=[build_scene(args.case)], outputfile=stem, hide_progress_bars=True, log_level=30, **options)
    report(stem.with_suffix(".h5"))


if __name__ == "__main__":
    main()
