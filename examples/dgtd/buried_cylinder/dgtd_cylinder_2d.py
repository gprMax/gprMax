"""A 1 GHz air-launched pulse over an infinite PEC cylinder in conductive soil.

Run python -m examples.dgtd.buried_cylinder.dgtd_cylinder_2d --solver dgtd --mode TM
or use --compare to run four discretizations, both polarizations and controls.
The fine standalone P3 Q3 DGTD mesh with AMR is the comparison reference.
"""

import argparse
from math import inf
from pathlib import Path

import h5py
import numpy as np

import gprMax as g

REFERENCE = "dgtd"
CASES = {
    "dgtd": ("Fine DGTD · P3 Q3 + AMR", "#047b71", "-"),
    "fine": ("1 mm FDTD", "#243b53", "--"),
    "fdtd": ("5 mm FDTD", "#bc6816", ":"),
    "subgrid": ("5 mm FDTD + P2 Q2 subgrid", "#7756ab", "-."),
}


def scene(case="dgtd", mode="TM", *, target=True, interface_matching="auto"):
    """Use the same physical line drive and probe within each polarization."""
    if case not in CASES or mode not in ("TM", "TE"):
        raise ValueError("Choose a supported discretization and TM or TE")
    model = g.Scene()
    model.add(g.DomainMode(mode=mode))
    model.add(g.TimeWindow(time=4.6e-9))
    model.add(g.OMPThreads(2))
    model.add(g.Material(id="soil", er=4, mr=1, se=0.01, sm=0))
    lo, hi = (0.0, 0.0, 0.0), (0.36, 0.36, inf)
    dx = 0.001 if case == "fine" else 0.005
    if case == "dgtd":
        exterior = g.DGTDDomain(p1=lo, p2=hi)
        exterior.add(g.DGTDMesh(preset="fine", max_frequency=2e9, geometry_order=3))
        exterior.add(g.DGTDSolver(field_order=3, mesh_refinement=True))
        model.add(exterior)
    else:
        exterior = model
        model.add(g.Domain(p1=hi))
        model.add(g.Discretisation(p1=(dx,) * 3))

    exterior.add(g.PMLThickness(thickness_m=0.045))
    exterior.add(g.Box(p1=lo, p2=(0.36, 0.18, inf), material_id="soil"))
    owner = exterior
    if case == "subgrid":
        a, b = (0.135, 0.060, 0.0), (0.225, 0.150, inf)
        owner = g.SubGridDGTD(p1=a, p2=b, id="target", interface_matching=interface_matching)
        owner.add(g.Box(p1=a, p2=b, material_id="soil"))
        owner.add(g.DGTDMesh(max_frequency=2e9, geometry_order=2))
        owner.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet"))
        model.add(owner)
    if target:
        owner.add(
            g.Cylinder(p1=(0.18, 0.105, 0.0), p2=(0.18, 0.105, inf), r=0.020, material_id="pec")
        )

    # Hz is a cell-centred Yee sample. Place both magnetic lines at the
    # physical centres of the 5 mm grid across all the TE simulations.
    yee = case != "dgtd"
    offset = (0.0025 - (dx / 2 if yee else 0)) if mode == "TE" else 0.0
    tx = (0.13 + offset, 0.22 + offset, inf)
    rx = (0.23 + offset, 0.22 + offset, inf)
    # Yee takes a magnetic dipole moment per cell. DG takes a magnetic
    # current integrated over the transverse plane, independent of h.
    amplitude = dx if mode == "TE" and yee else 1.0
    exterior.add(g.Waveform(wave_type="ricker", amp=amplitude, freq=1e9, id="pulse"))
    source = g.HertzianDipole if mode == "TM" else g.MagneticDipole
    exterior.add(source(p1=tx, polarisation="z", waveform_id="pulse"))
    component = "Ez" if mode == "TM" else "Hz"
    exterior.add(g.Rx(p1=rx, id="probe", outputs=[component]))
    return model


def echo(directory, case, mode, time):
    """Subtract the background after aligning each channel's physical sample times."""
    result = np.zeros_like(time)
    for target, sign in ((1, 1), (0, -1)):
        with h5py.File(directory / f"{case}_{mode}_{target}.h5") as h:
            ds = h["rxs/rx1/" + ("Ez" if mode == "TM" else "Hz")]
            t = np.arange(len(ds)) * ds.attrs["SampleInterval"] + ds.attrs["TimeSampleOffset"]
            result += sign * np.interp(time, t, ds[:])
    return result


def compare(directory):
    """Compare each background-subtracted echo with the fine standalone DGTD echo."""
    import matplotlib.pyplot as plt

    time = np.linspace(0, 4.59e-9, 2200)
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 6.6),
        sharex=True,
        layout="constrained",
        gridspec_kw={"width_ratios": (1.7, 1)},
    )
    fig.suptitle("Air–soil interface   /   Buried PEC cylinder   /   1 GHz", fontsize=15)
    print(f"Reference echo from {CASES[REFERENCE][0]}")
    for row, (mode, unit, factor) in enumerate((("TM", "Ez  (V/m)", 1), ("TE", "Hz  (mA/m)", 1e3))):
        traces = {case: factor * echo(directory, case, mode, time) for case in CASES}
        ref = traces[REFERENCE]
        left, right = axes[row]
        left.set_ylabel(f"{mode}z     {unit}")
        for case, (label, color, style) in CASES.items():
            values = traces[case]
            legend = f"{label} (reference)" if case == REFERENCE else label
            left.plot(time * 1e9, values, color=color, label=legend, ls=style, lw=1.8)
            if case != REFERENCE:
                error = np.linalg.norm(values - ref) / np.linalg.norm(ref)
                print(f"{mode}z   {label:30s}   {error:7.2%}")
                right.plot(
                    time * 1e9,
                    100 * (values - ref) / np.max(abs(ref)),
                    color=color,
                    ls=style,
                    label=f"{error:.2%}",
                    lw=1.6,
                )
        right.legend(title="Relative L2", frameon=False, loc="upper right", fontsize=9)
        for ax in (left, right):
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(1.45, 4.5)
            if row:
                ax.set_xlabel("Time (ns)")
    axes[0, 0].set_title("Cylinder echo after background subtraction")
    axes[0, 1].set_title("Difference (% of fine DGTD peak)")
    axes[0, 0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.savefig(directory / "cylinder_echoes.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=CASES, default="dgtd")
    parser.add_argument("--mode", choices=("TM", "TE"), default="TM")
    parser.add_argument("--output", type=Path, default=Path("cylinder_2d"))
    parser.add_argument("--compare", action="store_true")
    parser.add_argument(
        "--interface-matching",
        choices=("auto", "none", "compact"),
        default="auto",
        help="Yee interface profile for the three cells between the subgrid and lower PML",
    )
    parser.add_argument("--geometry-only", action="store_true")
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--gpu", type=int)
    device.add_argument("--metal", action="store_true")
    args = parser.parse_args()
    if args.compare and args.geometry_only:
        parser.error("The comparison requires time-domain results")
    args.output.mkdir(parents=True, exist_ok=True)
    backend = {}
    if args.gpu is not None:
        backend["gpu"] = [args.gpu]
    elif args.metal:
        backend.update(metal=True, gpu_precision="single")
    for mode in ("TM", "TE") if args.compare else [args.mode]:
        for case in CASES if args.compare else [args.solver]:
            for target in (1, 0) if args.compare else [1]:
                g.run(
                    scenes=[
                        scene(case, mode, target=target, interface_matching=args.interface_matching)
                    ],
                    outputfile=args.output / f"{case}_{mode}_{target}",
                    geometry_only=args.geometry_only,
                    **backend,
                )
    if args.compare:
        compare(args.output)


if __name__ == "__main__":
    main()
