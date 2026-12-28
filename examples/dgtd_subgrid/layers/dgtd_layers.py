"""Send a pulse through a shallow target across the Yee and DG air–soil boundary."""

import argparse
from math import inf

import gprMax as g


def scene(mode="TM", *, coupled=True, target=True):
    """Compare the same two layers on a Yee host with and without a DGTD subgrid."""
    model = g.Scene()
    planar = mode != "3D"
    if planar:
        model.add(g.DomainMode(mode=mode))
    height = inf if planar else 0.16
    model.add(g.Domain(p1=(0.16, 0.16, height)))
    model.add(g.Discretisation(p1=(0.005,) * 3))
    model.add(g.TimeWindow(time=1.7e-9))
    model.add(g.OMPThreads(n=2))
    model.add(g.PMLThickness(thickness=5))
    model.add(g.Material(id="soil", er=4, mr=1, se=0.01, sm=0))
    model.add(g.Box(p1=(0, 0, 0), p2=(0.16, 0.08, height), material_id="soil"))
    owner = model
    if coupled:
        lo = (0.06, 0.06, 0 if planar else 0.06)
        hi = (0.10, 0.10, inf if planar else 0.10)
        owner = g.SubGridDGTD(p1=lo, p2=hi, id="shallow")
        # The two representations of the soil end on the same Yee plane.
        owner.add(g.Box(p1=lo, p2=(hi[0], 0.08, hi[2]), material_id="soil"))
        owner.add(g.DGTDMesh(preset="coarse", max_frequency=4e9))
        owner.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet"))
        model.add(owner)
    if target:
        owner.add(
            g.Cylinder(
                p1=(0.08, 0.07, 0 if planar else 0.07),
                p2=(0.08, 0.07, inf if planar else 0.09),
                r=0.005,
                material_id="pec",
            )
        )
    axial = inf if planar else 0.08
    drive = g.MagneticDipole if mode == "TE" else g.HertzianDipole
    component = "Hz" if mode == "TE" else "Ez"
    model.add(g.Waveform(wave_type="ricker", amp=1, freq=2e9, id="pulse"))
    model.add(drive(p1=(0.08, 0.12, axial), polarisation="z", waveform_id="pulse"))
    model.add(g.Rx(p1=(0.08, 0.04, axial), id="transmitted", outputs=[component]))
    model.add(g.Rx(p1=(0.09, 0.115, axial), id="reflected", outputs=[component]))
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["TM", "TE", "3D"], default="TM")
    parser.add_argument("--yee", action="store_true", help="Keep the whole domain on the Yee grid")
    parser.add_argument("--empty", action="store_true", help="Omit the cylinder")
    args = parser.parse_args()
    geometry = scene(args.mode, coupled=not args.yee, target=not args.empty)
    method = "yee" if args.yee else "coupled"
    case = "layers" if args.empty else "target"
    g.run(scenes=[geometry], outputfile=f"{method}_{args.mode}_{case}", cpu_precision="double")
