"""Compare a lossless PEC patch with a copper patch on a lossy substrate at 2.45 GHz."""

import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

import gprMax as g
from examples.dgtd._shared.runner import case_parser, run_case
from gprMax.utilities.host_info import get_host_info

GEOMETRY = json.loads(Path(__file__).with_name("geometry.json").read_text())
SWEEP = np.linspace(1.715e9, 3.185e9, 51)
PATTERNS = (2.205e9, 2.45e9, 2.695e9)
FREQUENCIES = np.union1d(SWEEP, PATTERNS)
CASES = ("pec", "copper")


def point(mm):
    """Coordinates relative to the probe centre on the top face of the ground."""
    return tuple((np.asarray(mm) + np.asarray(GEOMETRY["domain_size"]) / 2) * 1e-3)


def add_patch(region, case):
    p = GEOMETRY
    if case == "copper":
        region.add(g.SurfaceImpedance(
            id="copper", conductivity=p["copper_S_per_m"], fit_frequency_range=(0.25e9, 5e9)
        ))
    region.add(g.Material(
        id="board", er=p["relative_permittivity"], mr=1, sm=0,
        se=p["conductivity_S_per_m"] if case == "copper" else 0,
    ))

    def box(a, b, material):
        region.add(g.Box(p1=point(a), p2=point(b), material_id=material))

    def cylinder(radius, bottom, top, material):
        centre = p["feed_axis_xy"]
        region.add(g.Cylinder(
            p1=point([*centre, bottom]), p2=point([*centre, top]),
            r=radius * 1e-3, material_id=material,
        ))

    # Partition the surrounding air to keep both NTFF traces clear of the PML.
    clearance = np.asarray(p["domain_size"]) / 2 - p["pml_thickness"] - 1
    box(-clearance, clearance, "free_space")
    a, b = p["board_min"], p["board_max"]
    box([*a[:2], p["ground_bottom"]], [*b[:2], a[2]], case)
    box(a, b, "board")
    # A common PEC coax keeps the reference mode power-normalized in both runs.
    cylinder(p["housing_radius"], p["housing_bottom"], a[2], "pec")
    cylinder(p["bore_radius"], p["port_z"], a[2], "free_space")
    cylinder(p["pin_radius"], p["port_z"], b[2], "pec")
    box(p["patch_min"], p["patch_max"], case)


def build_scene(
    case, *, passes=0, order=1, geometry_order=None, cap_ns=30, min_ns=0, geometry_only=False, verify_feed=False,
):
    if case not in CASES:
        raise ValueError(f"Unknown material case {case!r}")
    if not 0 <= min_ns < cap_ns or not np.isfinite(cap_ns):
        raise ValueError("Expected 0 <= min_ns < cap_ns with a finite cap")
    p = GEOMETRY
    scene = g.Scene()
    scene.add(g.OMPThreads(n=4))
    scene.add(g.TimeWindow(time=cap_ns * 1e-9))
    scene.add(g.Convergence(
        energy_tolerance=1e-4, dft_tolerance=1e-3, consecutive=3, min_time=min_ns * 1e-9,
    ))
    region = g.DGTDDomain(p1=tuple(np.asarray(p["domain_size"]) * 1e-3))
    region.add(g.DGTDSolver(
        field_order=order, time_integrator="lts-ab3", lts_levels=4,
        mesh_refinement=g.DGTDMeshRefinement(max_passes=passes) if passes else False,
    ))
    region.add(g.PMLThickness(thickness_m=p["pml_thickness"] * 1e-3))
    add_patch(region, case)
    region.add(g.EigenmodeBand(
        id="band", fmin=SWEEP[0], fmax=SWEEP[-1], points=len(SWEEP),
        frequencies=(PATTERNS[0], PATTERNS[2]),
    ))
    centre, aperture = np.array(p["feed_axis_xy"]), p["aperture_half_width"]
    region.add(g.EigenmodePort(
        port=1, modes=(1,), direction="+", matched=True, verification="full" if verify_feed else "fast",
        p1=point([*(centre - aperture), p["port_z"]]),
        p2=point([*(centre + aperture), p["port_z"]]),
    ))
    region.add(g.EigenmodeExcitation(port=1, mode=1, waveform="auto"))
    if geometry_only:
        region.add(g.EigenmodeFieldOutput(filename=f"{case}_feed", ports=(1,)))
    else:
        region.add(g.DGTDVolumeDFT(
            p1=point(p["volume_min"]), p2=point(p["volume_max"]),
            shape=(25, 25, 17), frequencies=(PATTERNS[1],),
        ))
    region.add(g.NTFFSurface(
        id="box", p1=point(p["surface_min"]), p2=point(p["surface_max"]), origin=point([0, 0, 0]),
    ))
    region.add(g.NTFFFrequencyTransform("box", "ff", PATTERNS, save_surface_dft=True))
    region.add(g.NTFFAntennaPorts(transform_id="ff", port_ids=("port1",)))
    theta = np.arange(0, 181, 5)
    region.add(g.NTFFFarField(
        id="cuts", transform_id="ff", theta=np.tile(theta, 2),
        phi=np.repeat([0, 90], len(theta)),
        outputs=("Etheta", "Ephi", "gain", "realized_gain", "radiation_efficiency", "total_efficiency"),
    ))
    region.add(g.DGTDMesh(
        preset="coarse", max_frequency=SWEEP[-1], max_size=0.008, curvature_points=16,
        geometry_order=order if geometry_order is None else geometry_order,
    ))
    scene.add(region)
    return scene


def revision():
    """Record a checkout when available, including whether it has local edits."""
    root = Path(__file__).resolve().parents[3]
    if (root / ".git").exists():
        try:
            head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True)
            status = subprocess.check_output(["git", "status", "--porcelain"], cwd=root)
            return dict(sha=head.strip(), dirty=bool(status))
        except (OSError, subprocess.CalledProcessError):
            pass
    return None


def main():
    parser = case_parser(__file__, __doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--passes", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--order", type=int, choices=(1, 2), default=1)
    parser.add_argument("--geometry-order", type=int, choices=(1, 2, 3), help="Override the geometry order")
    parser.add_argument("--cap-ns", type=float, default=30)
    parser.add_argument("--min-ns", type=float, default=0, help="Delay early stopping for a longer repeat")
    parser.add_argument("--verify-feed", action="store_true", help="Apply the full aperture refinement checks")
    args = parser.parse_args()
    scene = build_scene(
        args.case, passes=args.passes, order=args.order, geometry_order=args.geometry_order,
        cap_ns=args.cap_ns, min_ns=args.min_ns, geometry_only=args.geometry_only, verify_feed=args.verify_feed,
    )
    stem = f"{args.case}_p{args.order}_pass{args.passes}"
    if not args.geometry_only and (args.output / (stem + ".h5")).exists():
        raise FileExistsError("Choose a fresh output directory for a repeat")
    metadata = dict(
        command=["python", "-m", "examples.dgtd.patch_2450.run", *sys.argv[1:]],
        start_revision=revision(), case=args.case, geometry=GEOMETRY, gpu=args.gpu,
        requested_passes=args.passes, min_ns=args.min_ns, cap_ns=args.cap_ns,
        verify_feed=args.verify_feed, pid=os.getpid(), cpu=get_host_info()["cpuID"],
    )
    start = perf_counter()
    prefix = run_case(scene, args, stem)
    if args.geometry_only:
        return
    metadata.update(wall_seconds=perf_counter() - start, end_revision=revision())
    if sys.platform.startswith("linux"):
        import resource
        metadata["host_peak_rss_KiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    prefix.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
