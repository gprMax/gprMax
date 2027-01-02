"""Scan across a buried metal pipe with a 1.5 GHz pulse. FDTD with a DGTD subgrid."""

import argparse
from math import inf
from pathlib import Path

import h5py
import numpy as np

import gprMax as g


def make_scene(single=False):
    """Build a TMz profile in metres, with air above y = 0.18 m."""
    scene = g.Scene()
    scene.add(g.DomainMode("TM"))
    scene.add(g.OMPThreads(2))
    scene.add(g.TimeWindow(time=3.2e-9))
    scene.add(g.Material(id="soil", er=4, se=0.01, mr=1, sm=0))
    scene.add(g.PMLThickness(thickness_m=0.040))

    # The transmitter and receiver stay on the 5 mm FDTD grid.
    scene.add(g.Domain(p1=(0.36, 0.30, inf)))
    scene.add(g.Discretisation(p1=(0.005,) * 3))
    scene.add(g.Box(p1=(0, 0, 0), p2=(0.36, 0.18, inf), material_id="soil"))

    # Replace an 80 mm square entirely inside the soil. Match the material
    # on both sides of the interface, then cut the pipe into the subgrid.
    lower, upper = (0.14, 0.06, 0), (0.22, 0.14, inf)
    subgrid = g.SubGridDGTD(p1=lower, p2=upper, id="pipe", interface_matching="auto")
    subgrid.add(g.Box(p1=lower, p2=upper, material_id="soil"))
    subgrid.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet"))
    subgrid.add(g.DGTDMesh("coarse", max_frequency=2.4e9, geometry_order=2, max_size=0.016))
    subgrid.add(g.Cylinder(p1=(0.18, 0.10, 0), p2=(0.18, 0.10, inf), r=0.020, material_id="pec"))
    scene.add(subgrid)

    # Keep a 40 mm antenna separation and a 20 mm lift above the ground.
    midpoint = 0.18 if single else 0.10
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=1.5e9, id="pulse"))
    scene.add(g.HertzianDipole((midpoint - 0.02, 0.20, inf), "z", "pulse"))
    scene.add(g.Rx((midpoint + 0.02, 0.20, inf), outputs=["Ez"]))
    if not single:
        scene.add(g.SrcSteps((0.020, 0, 0)))
        scene.add(g.RxSteps((0.020, 0, 0)))
    return scene


def run_scan(output, single=False):
    """Run one or nine shots and stack measured Ez traces in acquisition order."""
    output.mkdir(parents=True, exist_ok=True)
    shots = 1 if single else 9
    g.run(
        scenes=[make_scene(single)],
        n=shots,
        geometry_fixed=True,
        outputfile=output / "pipe",
        cpu_precision="double",
        hide_progress_bars=True,
        log_level=40,
    )
    midpoints, traces = [], []
    for shot in range(1, shots + 1):
        filename = "pipe.h5" if single else f"pipe{shot}.h5"
        with h5py.File(output / filename) as file:
            receiver = file["rxs/rx1"]
            field = receiver["Ez"]
            if shot == 1:  # Fixed geometry gives all shots the same output clock.
                time_s = np.arange(len(field)) * field.attrs["SampleInterval"] + field.attrs["TimeSampleOffset"]
            midpoints.append(1000 * (receiver.attrs["Position"][0] - 0.02))
            traces.append(field[:])
    return np.asarray(midpoints), time_s * 1e9, np.column_stack(traces)


def summarise(output, x_mm, time_ns, ez):
    """Pick the positive crest in the pipe return window and plot the raw field."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Rectangle

    center = len(x_mm) // 2
    start_ns, stop_ns = 1.65, 2.40
    gate = (time_ns >= start_ns) & (time_ns <= stop_ns)
    samples = np.flatnonzero(gate)[np.argmax(ez[gate], axis=0)]
    picks = np.column_stack((x_mm, time_ns[samples], ez[samples, np.arange(len(x_mm))]))
    trace = np.column_stack((time_ns, ez[:, center]))
    np.savetxt(output / "center_trace.csv", trace, fmt="%.8g", delimiter=",", header="time_ns,Ez_V_m", comments="")
    np.savetxt(
        output / "picks.csv", picks, fmt="%.8g", delimiter=",", header="midpoint_mm,crest_ns,Ez_V_m", comments=""
    )
    print(f"Center crest at {picks[center, 1]:.3f} ns, Ez = {picks[center, 2]:.1f} V/m")

    scan = len(x_mm) > 1
    fig = Figure(figsize=(13 if scan else 8, 4), layout="constrained")
    axes = fig.subplots(1, 3 if scan else 2)
    fig.suptitle("Buried pipe   /   FDTD with a DGTD subgrid   /   1.5 GHz", fontsize=15)
    view, signal = axes[:2]
    view.set(title="Center shot", xlabel="x (mm)", ylabel="y (mm)", xlim=(0, 360), ylim=(0, 300), aspect="equal")
    view.set_facecolor("#e4edf2")
    view.add_patch(Rectangle((40, 40), 280, 220, fc="#f7fbff"))
    view.add_patch(Rectangle((40, 40), 280, 140, fc="#ead8bc"))
    view.add_patch(Circle((180, 100), 20, fc="#243748"))
    view.add_patch(Rectangle((140, 60), 80, 80, fill=False, ls="--", ec="#087f80", lw=2))
    view.text(228, 94, "DGTD", color="#046767")
    view.text(180, 270, "PML", ha="center")
    view.text(55, 220, "Air")
    view.text(55, 145, "Soil")
    view.scatter([160, 200], [200, 200], c=["#c85221", "#087f80"], marker="v", s=75)
    view.text(160, 216, "Tx", ha="center")
    view.text(200, 216, "Rx", ha="center")

    signal.set(title="Center A-scan", xlabel="Time (ns)", ylabel="Ez (V/m)", xlim=(0, 3.2))
    signal.axvspan(start_ns, stop_ns, color="#f7e6cb", label="Echo window")
    signal.plot(time_ns, ez[:, center], color="#185b73", lw=1.7)
    signal.scatter(*picks[center, 1:], color="#c85221", zorder=3, label=f"{picks[center, 1]:.2f} ns")
    signal.grid(alpha=0.2)
    signal.legend(framealpha=0.95, loc="lower right")
    if scan:
        section = axes[2]
        limit = np.max(abs(ez[gate]))
        image = section.pcolormesh(
            x_mm, time_ns, ez, cmap="RdBu_r", shading="nearest", vmin=-limit, vmax=limit
        )
        section.scatter(x_mm, picks[:, 1], c="white", edgecolors="#243748", s=22)
        section.set(
            title="B-scan and picked crests", xlabel="Midpoint x (mm)", ylabel="Time (ns)",
            xticks=x_mm[::2], ylim=(stop_ns, start_ns),
        )
        fig.colorbar(image, ax=section, label="Ez (V/m)")
    fig.savefig(output / ("scan.png" if scan else "trace.png"), dpi=130)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/dgtd_subgrid_buried_pipe"))
    parser.add_argument("--single", action="store_true", help="Run just the center shot")
    args = parser.parse_args()
    summarise(args.output, *run_scan(args.output, args.single))


if __name__ == "__main__":
    main()
