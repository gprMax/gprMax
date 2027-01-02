"""Calculate reflection and directivity of a loop antenna with a 50 Ω feed."""

import argparse
from pathlib import Path

import h5py
import numpy as np

import gprMax as g
from gprMax import cad

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gpu", type=int, help="CUDA device index, e.g. 0")
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--geometry-only", action="store_true", help="Stop after meshing")
mode.add_argument(
    "--export-only",
    "--plot-only",
    action="store_true",
    help="Recreate the CSVs from an existing HDF5 run",
)
parser.add_argument("--output", type=Path, default=Path("runs/loop_antenna"))
parser.add_argument(
    "--comparison",
    action="store_true",
    help="Use the comparison subdirectory under --output for compatibility with earlier runs",
)
args = parser.parse_args()
if args.comparison:
    args.output = args.output / "comparison"
args.output.mkdir(parents=True, exist_ok=True)
stem = args.output / "loop_antenna"
# Scale the antenna drawing and local sizes, keeping the outer air box fixed.
mm = 1.104e-3

# The straight wire runs along u (+y). The bend axis v is parallel to z.
radius = 15 * mm
wire_radius = 1.25 * mm
gap = 3 * mm
half_length = np.pi * radius - gap / 4
frame = cad.WCS(origin=(-radius, 0, 0), u=(0, 1, 0), normal=(1, 0, 0))
wire = cad.Cylinder(
    (-half_length, 0, 0),
    (half_length, 0, 0),
    wire_radius,
    wcs=frame,
    material_id="pec",
)
bent = wire.bend(radius, wcs=frame)

# Trim the angled ends into parallel contact faces separated by the feed gap.
cut = cad.Box((0, -gap / 2, -2 * wire_radius), (2 * radius, gap / 2, 2 * wire_radius))
loop = bent.subtract(cut)
antenna = cad.Assembly().add(loop, name="loop")

# Place the line where the wire centreline meets the two contact planes.
feed_x = np.sqrt(radius**2 - (gap / 2) ** 2)
start = (feed_x, -gap / 2, 0)
end = (feed_x, gap / 2, 0)
antenna.add_marker("port1", start, end)
frequencies = (2.5e9, 3.0e9, 3.125e9, 3.5e9)

if args.geometry_only:
    cad.save_preview(
        antenna,
        args.output / "geometry.png",
        "Bent-wire loop",
        "16.56 mm bend radius   •   2.76 mm wire diameter   •   3.312 mm feed gap in red",
        camera=(1, -0.64, 0.96),
    )

scene = g.Scene()
scene.add(g.TimeWindow(time=4e-9))
scene.add(g.Convergence(energy_db=-40, interval=0.125e-9))
scene.add(g.OMPThreads(n=3))
domain = g.DGTDDomain((-0.046, -0.046, -0.036), (0.046, 0.046, 0.036))
domain.add(
    g.DGTDMesh(
        preset="coarse",
        max_frequency=4.55e9,
        max_size=5.5 * mm,
        curvature_points=14,
        geometry_order=2,
    )
)
refinement = g.DGTDMeshRefinement(max_passes=2, target_size=0.45e-3)
domain.add(
    g.DGTDSolver(
        field_order=2,
        time_integrator="lts-ab3",
        lts_levels=4,
        mesh_refinement=refinement,
    )
)
domain.add(g.PMLThickness(thickness_m=12 * mm))

# Partition the air outside the transform surface to keep its neighbours clear of PML.
domain.add(
    g.Box(
        p1=(-0.029, -0.029, -0.019), p2=(0.029, 0.029, 0.019), material_id="free_space"
    )
)
domain.add(antenna)
domain.add(g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="pulse"))
domain.add(
    g.TransmissionLine(
        p1=start,
        p2=end,
        radius=0.30 * mm,
        resistance=50,
        waveform_id="pulse",
    )
)
domain.add(
    g.NTFFSurface(
        id="box",
        p1=(-0.024, -0.024, -0.014),
        p2=(0.024, 0.024, 0.014),
        origin=(0, 0, 0),
    )
)

# Two complete principal-plane cuts. Negative angles view the opposite azimuth.
angle = np.arange(-180, 181, 3)
theta = np.tile(abs(angle), 2)
phi = np.concatenate([np.where(angle < 0, 180, 0), np.where(angle < 0, 270, 90)])
domain.add(g.NTFFFrequencyTransform("box", "ff", frequencies, save_surface_dft=True))
domain.add(
    g.NTFFFarField(
        id="cuts",
        transform_id="ff",
        theta=theta,
        phi=phi,
        outputs=("directivity_dbi", "Etheta", "Ephi"),
    )
)
scene.add(domain)

if not args.export_only:
    g.run(
        scenes=[scene],
        outputfile=stem,
        geometry_only=args.geometry_only,
        gpu=None if args.gpu is None else [args.gpu],
    )
    if args.geometry_only:
        raise SystemExit(0)

# Voltage and current use the same sampling times. Transform both at each
# frequency so the DFT time step cancels in the impedance ratio.
with h5py.File(stem.with_suffix(".h5")) as f:
    if f["dgtd/convergence"].attrs["reason"] != "converged":
        raise ValueError("The loop did not reach the −40 dB energy threshold")
    for number in (1, 2):
        step = f[f"dgtd/mesh_refinement/pass_{number}"]
        if not step.attrs["accepted"]:
            raise ValueError(f"Refinement pass {number} failed: {step.attrs['reason']}")
    line = f["tls/tl1"]
    time = line["time"][:]
    voltage = line["Vtotal"][:]
    current = line["Itotal"][:]
    transform = f["ntff/box/frequency/ff"]
    cuts = transform["far_field/cuts"]
    if not (
        np.array_equal(transform["frequencies"][:], frequencies)
        and np.array_equal(cuts["theta"][:], theta)
        and np.array_equal(cuts["phi"][:], phi)
    ):
        raise ValueError(
            "The saved far-field samples do not match this example. Rerun without --export-only."
        )
    directivity = cuts["fields/directivity_dbi"][:]
    if (
        directivity.shape != (len(frequencies), len(theta))
        or not np.isfinite(directivity).all()
    ):
        raise ValueError("The directivity data are incomplete or non-finite.")

freq = np.linspace(2.0e9, 4.25e9, 451)
impedance = np.empty(len(freq), dtype=complex)
for i, hz in enumerate(freq):
    phase = np.exp(-2j * np.pi * hz * time)
    impedance[i] = (phase @ voltage) / (phase @ current)
s11 = (impedance - 50) / (impedance + 50)
np.savetxt(
    args.output / "reflection.csv",
    np.c_[freq, impedance.real, impedance.imag, s11.real, s11.imag],
    header="frequency_hz,R_ohm,X_ohm,S11_real,S11_imag",
    delimiter=",",
    comments="",
    fmt="%.10g",
)

# Keep all angular samples, including values below the polar plot floor.
xz, yz = np.split(directivity, 2, axis=1)
columns = [
    f"{plane}_{hz / 1e9:g}GHz_dBi" for plane in ("xz", "yz") for hz in frequencies
]
np.savetxt(
    args.output / "cuts.csv",
    np.column_stack((angle, xz.T, yz.T)),
    delimiter=",",
    header="angle_deg," + ",".join(columns),
    comments="",
    fmt="%.10g",
)
