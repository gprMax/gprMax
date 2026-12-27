"""Compare a thin copper screen and an oblique copper cylinder against air.

The screen is electrically opaque. Waves reach the far side of the finite
screen by diffraction around the edges. Use --gpu 0 for CUDA or --metal for Apple Metal.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

import gprMax as g


def scene_for(target):
    scene = g.Scene()
    scene.add(g.Domain(p1=(0.064, 0.052, 0.048)))
    scene.add(g.Discretisation(p1=(0.001,) * 3))
    scene.add(g.TimeWindow(time=0.9e-9))
    scene.add(g.PMLThickness(thickness=6))
    # Use the same clock in air and with an impedance boundary.
    scene.add(g.TimeStepStabilityFactor(f=0.99))
    scene.add(g.OMPThreads(2))
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=10e9, id="pulse"))
    scene.add(g.HertzianDipole(p1=(0.016, 0.026, 0.024), polarisation="z", waveform_id="pulse"))
    scene.add(g.Rx(p1=(0.048, 0.026, 0.024), outputs=["Ez"]))
    # At the screen this second probe records both independent Ez traces.
    scene.add(g.Rx(p1=(0.032, 0.026, 0.024), outputs=["Ez"]))
    if target == "air":
        return scene

    scene.add(g.SurfaceImpedance(
        id="cu", preset="copper", fit_frequency_range=(0.5e9, 40e9), plot_fit=False,
    ))
    if target == "screen":
        scene.add(g.Plate(p1=(0.032, 0.010, 0.010), p2=(0.032, 0.042, 0.038), material_id="cu"))
    elif target == "cylinder":
        scene.add(g.Cylinder(
            p1=(0.025, 0.021, 0.020), p2=(0.039, 0.031, 0.028), r=0.003, material_id="cu",
        ))
    else:
        raise ValueError(target)
    return scene


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--gpu", type=int, help="CUDA device index")
    device.add_argument("--metal", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("results/screen_3d"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    peaks = {}
    for target in ("air", "screen", "cylinder"):
        path = args.output_dir / target
        g.run(
            scenes=[scene_for(target)], outputfile=path,
            gpu=[args.gpu] if args.gpu is not None else None,
            metal=True if args.metal else None, gpu_precision="single",
        )
        with h5py.File(path.with_suffix(".h5")) as result:
            peaks[target] = np.max(np.abs(result["rxs/rx1/Ez"][:]))
            if target == "screen":
                primary = result["rxs/rx2/Ez"]
                extra = result[primary.attrs["ExtraTraces"]]
                masks = [primary.attrs["RegionMask"], *extra.attrs["RegionMasks"]]
                traces = np.column_stack((primary[:], extra[:]))
                for side, mask in enumerate(masks):
                    print(f"Screen Ez mask {mask}, peak = {np.max(abs(traces[:, side])):.6g} V/m")
    for target in ("screen", "cylinder"):
        print(f"{target} peak |Ez| relative to air = {peaks[target] / peaks['air']:.6f}")
