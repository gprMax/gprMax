"""Check a cylindrical DGTD transmission-line feed against a PEC cavity solution.

Run from the repository root with gprMax and Gmsh installed.

    python -m testing.validation.cylindrical_feed --csv feed.csv
    python -m testing.validation.cylindrical_feed --geometry-order 1 --csv linear.csv
    python -m testing.validation.cylindrical_feed --integrator lts-ab3 --promote layer --csv local.csv

The second run measures the effect of faceting the cylinders at fixed P2
field order. Both runs report the same accuracy limits and exit nonzero if
any limit is exceeded. The CSV is written even when a comparison fails.

The complex frequencies have positive real part. This damps the long-lived
cavity modes before the end of the record. S11 here is evaluated at those
same Laplace points, so compare it with the analytical values in this file.
The CSV reports Z in ohms, Ez/I in ohms per metre and Hy/I in inverse metres.
S11 is dimensionless. Relative errors in the CSV are fractions.
"""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.constants import c, epsilon_0, mu_0
from scipy.special import iv, kv

import gprMax as g
from gprMax.dgtd.operator import read_mesh
from testing.validation.feed_polynomial import lateral_neighbors

FEED_RADIUS = 4e-3
CAVITY_RADIUS = 12e-3
LENGTH = 4e-3
RADII = (2e-3, 7e-3, 10e-3)
Z0 = 50.0
FREQUENCIES_GHZ = (3, 7, 11)
DECAY_RATE = 27e9

# Apply each limit to the complex difference at every frequency and probe.
# Relative errors are fractions. An absolute limit keeps the S11 check
# meaningful even for a nearly matched input.
LIMITS = {"Z": 5e-4, "S11": 2.5e-4, "Ez/I": 2e-3, "Hy/I": 4e-3}


def build_scene(directory, h_mm, geometry_order, integrator="lts-ab3", order=2, promote=None, local_mm=None):
    """Mesh two conforming vacuum volumes. Only their exterior is PEC."""
    path = directory / "gap.geo"
    # Gmsh coordinates are in millimetres. Keep the inner volume after
    # subtraction so its name selects the complete physical feed.
    path.write_text(
        f"""SetFactory("OpenCASCADE");
Cylinder(1)={{0,0,0,0,0,{LENGTH * 1e3:g},{CAVITY_RADIUS * 1e3:g}}};
Cylinder(2)={{0,0,0,0,0,{LENGTH * 1e3:g},{FEED_RADIUS * 1e3:g}}};
v()=BooleanDifference{{Volume{{1}};Delete;}}{{Volume{{2}};}};
Physical Volume("air")={{v()}};
Physical Volume("feed")={{2}};
walls()=CombinedBoundary{{Volume{{v(),2}};}};
Physical Surface("pec")={{walls()}};
Mesh.MeshSizeMin={h_mm}; Mesh.MeshSizeMax={h_mm};
""",
        encoding="utf-8",
    )
    if local_mm is not None:
        if not 0 < local_mm < h_mm:
            raise ValueError("Local sizing requires a smaller positive size than the background")
        # Keep the local spacing through r=5 mm, then grade linearly
        # to the background size at r=9 mm. Keep the wall at that size.
        with path.open("a", encoding="utf-8") as geo:
            geo.write(f"""Mesh.MeshSizeMin={local_mm};
Mesh.MeshSizeExtendFromBoundary=0;
Field[1]=MathEval;
Field[1].F="{local_mm}+{h_mm - local_mm}*Min(1,Max(0,(Sqrt(x*x+y*y)-5)/4))";
Background Field=1;
""")
    scene = g.Scene()
    scene.add(g.OMPThreads(n=2))
    scene.add(g.TimeWindow(time=8e-10))
    region = g.DGTDDomain()
    materials = {"feed": "free_space", "air": "free_space"}
    region.add(g.GmshGeometry(path, length_scale=1e-3, materials=materials))
    region.add(g.DGTDMesh(preset=None, geometry_order=geometry_order))
    hp = None
    if promote:
        mesh = read_mesh(region.make_spec())
        tet = mesh["tet"]
        high = mesh["tet_names"][mesh["tet_group"]] == "feed"
        if promote == "layer":
            high |= lateral_neighbors(tet, high, mesh["vertices"][:, 2])
        hp = g.DGTDHPRefinement(orders=np.where(high, order + 1, order), min_order=order)
    region.add(g.DGTDSolver(
        field_order=order + int(bool(promote)), time_integrator=integrator, hp_refinement=hp
    ))
    region.add(g.Waveform(wave_type="ricker", amp=1, freq=14e9, id="drive"))
    region.add(g.TransmissionLine(gap="feed", polarisation="z", resistance=Z0, waveform_id="drive"))
    for radius in RADII:
        # On the positive x axis the azimuthal magnetic field is Hy.
        region.add(g.Rx(p1=(radius, 0, LENGTH / 2), outputs=["Hy", "Ez"]))
    scene.add(region)
    return scene


def analytical_solution(s, radii=RADII):
    """Return input impedance and (Ez, H_phi) per ampere at the selected radii."""
    # Uniform current density Jz = 1/(pi*a^2) spans the entire cavity height.
    # With no z dependence, (radial Laplacian - k^2) Ez = mu_0*s*Jz.
    # The particular solution inside the feed is -Jz/(s*epsilon_0).
    k = s / c
    ka = k * FEED_RADIUS
    offset = 1 / (s * epsilon_0 * np.pi * FEED_RADIUS**2)
    # I0 is regular at r=0. Outside, K0 - eta*I0 vanishes at the PEC wall.
    # Match Ez and H_phi = (dEz/dr)/(mu_0*s) at the feed radius.
    eta = kv(0, k * CAVITY_RADIUS) / iv(0, k * CAVITY_RADIUS)
    inner, outer = np.linalg.solve(
        [
            [iv(0, ka), -kv(0, ka) + eta * iv(0, ka)],
            [iv(1, ka), kv(1, ka) + eta * iv(1, ka)],
        ],
        [offset, 0],
    )
    # The voltage functional is -L times the feed-volume average of Ez.
    # The disk average of I0(kr) is 2*I1(ka)/(ka).
    impedance = -LENGTH * (inner * 2 * iv(1, ka) / ka - offset)
    fields = []
    for radius in radii:
        kr = k * radius
        if radius < FEED_RADIUS:
            electric = inner * iv(0, kr) - offset
            magnetic = inner * iv(1, kr)
        else:
            electric = outer * (kv(0, kr) - eta * iv(0, kr))
            magnetic = -outer * (kv(1, kr) + eta * iv(1, kr))
        fields.append((electric, magnetic * k / (mu_0 * s)))
    return impedance, fields


def compare(output, h_mm):
    """Evaluate the Laplace sums on the common output clock."""
    port = output["tls/tl1"]
    time = port["time"][:]
    current = port["Itotal"][:]
    voltage = port["Vtotal"][:]
    probes = [
        (output[f"rxs/rx{i}/Ez"][:], output[f"rxs/rx{i}/Hy"][:])
        for i in range(1, len(RADII) + 1)
    ]
    dom = output["dgtd"]
    mesh = dom.attrs
    orders = dom["hp/orders"][:] if "hp" in dom else np.full(
        mesh["tetrahedra"], mesh["order"]
    )
    rows = []
    for frequency in FREQUENCIES_GHZ:
        s = DECAY_RATE + 2j * np.pi * frequency * 1e9
        z_ref, fields = analytical_solution(s)
        # Use the measured total current. The uniform sample interval cancels
        # in every ratio, including the incident and reflected voltage waves.
        weights = np.exp(-s * time)
        i_total = current @ weights
        v_total = voltage @ weights
        if not np.isfinite(i_total) or abs(i_total) <= 1e-12 * (abs(current) @ abs(weights)):
            raise ValueError(f"Unresolved feed current at {frequency} GHz")

        def record(quantity, reference, computed, radius=None):
            absolute = quantity == "S11"
            error = abs(computed - reference)
            if not absolute:
                error /= abs(reference)
            rows.append(
                dict(
                    h_mm=h_mm,
                    geometry_order=mesh["geometry_order"],
                    tetrahedra=mesh["tetrahedra"],
                    integrator=mesh["time_integrator"],
                    P1_cells=(orders == 1).sum(),
                    P2_cells=(orders == 2).sum(),
                    P3_cells=(orders == 3).sum(),
                    fine_dt_fs=mesh["integration_dt"] * 1e15,
                    frequency_GHz=frequency,
                    decay_rate_per_s=DECAY_RATE,
                    quantity=quantity,
                    radius_mm=None if radius is None else radius * 1e3,
                    reference_real=reference.real,
                    reference_imag=reference.imag,
                    dgtd_real=computed.real,
                    dgtd_imag=computed.imag,
                    error_type="absolute" if absolute else "relative",
                    error=error,
                    limit=LIMITS[quantity],
                    passed=np.isfinite(error) and error <= LIMITS[quantity],
                )
            )

        record("Z", z_ref, v_total / i_total)
        gamma = (v_total - Z0 * i_total) / (v_total + Z0 * i_total)
        record("S11", (z_ref - Z0) / (z_ref + Z0), gamma)
        for radius, (ez, hy), (e_ref, h_ref) in zip(RADII, probes, fields):
            record("Ez/I", e_ref, (ez @ weights) / i_total, radius)
            record("Hy/I", h_ref, (hy @ weights) / i_total, radius)
    return rows


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--h-mm", type=float, default=3.5, help="Gmsh target edge size in mm (default 3.5)"
    )
    parser.add_argument(
        "--geometry-order", type=int, choices=(1, 2, 3), default=2, help="Geometry order (1 to 3)"
    )
    parser.add_argument("--integrator", choices=("rk4", "lts-ab3"), default="lts-ab3")
    parser.add_argument("--order", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument(
        "--promote", choices=("gap", "layer"),
        help="Raise the order by one on the feed (gap) or also on its side neighbours (layer)",
    )
    parser.add_argument("--gpu", type=int, help="CUDA device index (default OpenMP)")
    parser.add_argument("--csv", type=Path, help="Write all complex comparisons to this CSV file")
    args = parser.parse_args()
    if not np.isfinite(args.h_mm) or args.h_mm <= 0:
        parser.error("--h-mm must be positive and finite")
    if args.order == 3 and args.promote:
        parser.error("This comparison uses orders up to P3")

    with TemporaryDirectory() as directory:
        root = Path(directory)
        scene = build_scene(root, args.h_mm, args.geometry_order, args.integrator, args.order, args.promote)
        g.run(
            scenes=[scene], outputfile=root / "simulation", hide_progress_bars=True,
            gpu=None if args.gpu is None else [args.gpu],
        )
        with h5py.File(root / "simulation.h5") as output:
            if args.promote:
                mesh = output["dgtd"]
                gap = mesh["tet_names"].asstr()[:][mesh["tet_group"][:]] == "feed"
                if args.promote == "layer":
                    gap |= lateral_neighbors(mesh["tet"][:], gap, mesh["vertices"][:, 2])
                np.testing.assert_array_equal(mesh["hp/orders"][:], np.where(gap, args.order + 1, args.order))
            rows = compare(output, args.h_mm)

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for quantity, limit in LIMITS.items():
        group = [row for row in rows if row["quantity"] == quantity]
        peak = max(group, key=lambda row: row["error"] if np.isfinite(row["error"]) else np.inf)
        location = f"{peak['frequency_GHz']} GHz"
        if peak["radius_mm"] is not None:
            location += f", r = {peak['radius_mm']:g} mm"
        status = "PASS" if peak["passed"] else "FAIL"
        fmt = ".6g" if peak["error_type"] == "absolute" else ".5%"
        print(
            f"{status} {quantity} maximum {peak['error_type']} error {peak['error']:{fmt}} "
            f"(limit {limit:{fmt}}) at {location}"
        )
    if not all(row["passed"] for row in rows):
        raise SystemExit("Cylindrical feed accuracy limits exceeded")


if __name__ == "__main__":
    main()
