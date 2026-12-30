"""Move the complete GSSI-like antenna over a buried metal cylinder."""

import argparse
from pathlib import Path

import gprMax as g
from gprMax.toolboxes.GPRAntennaModels.GSSI import antenna_like_GSSI_1500

DL = 0.001
DOMAIN = (0.480, 0.148, 0.235)
SHOTS = range(1, 55)
CENTRE = 27
SOIL_PROBE = (0.240, 0.073, 0.106)


def centre_mm(shot):
    """Antenna centre in millimetres for one-based A-scan numbers."""
    if shot not in SHOTS:
        raise ValueError("Choose a shot number from 1 to 54")
    return 105 + 5 * shot


def add_bowtie(patch, role, x_mm, *, include_sheets=True):
    """Use the same physical tips, extensions and loads for each DGTD solver."""

    def point(dx, y, z=174):
        # Dimensions relative to the bowtie axis and the lower edge of the case.
        return ((x_mm + dx) * DL, (20 + y) * DL, z * DL)

    if include_sheets:
        # Each 22 mm by 14 mm triangle meets a 22 mm by 15 mm rectangular extension.
        for base, tip in [(39, 53), (68, 54)]:
            patch.add(
                g.Triangle(
                    p1=point(-11, base),
                    p2=point(11, base),
                    p3=point(0, tip),
                    thickness=0,
                    material_id="pec",
                )
            )
        for low, high in [(24, 39), (68, 83)]:
            patch.add(
                g.Plate(p1=point(-11, low), p2=point(11, high), material_id="pec")
            )

    # Both terminals span the same 1 mm between the two triangular tips.
    p1, p2 = point(0, 53), point(0, 54)
    if role == "tx":
        patch.add(
            g.VoltageSource(
                p1=p1,
                p2=p2,
                resistance=230,
                waveform_id="my_gaussian",
                id="source",
            )
        )
    elif role == "rx":
        patch.add(g.RationalNetwork("load", conductance=1 / 925))
        patch.add(g.NetworkTerminal(p1=p1, p2=p2, network_id="load", id="receive"))
        patch.add(g.NetworkPort("receive", spectrum_limit="nyquist"))
    else:
        raise ValueError("Choose 'tx' or 'rx'")


def bowtie(role, x_mm, preset, geometry=None):
    """Model the nominal PEC sheets at the HDPE–PCB interface in each cavity."""

    def point(dx, y, z=174):
        # Dimensions relative to the bowtie axis and the lower edge of the case.
        return ((x_mm + dx) * DL, (20 + y) * DL, z * DL)

    patch = g.SubGridDGTD(point(-16, 18, 172), point(16, 89, 180), id=role)
    patch.add(g.DGTDSolver(field_order=2, receiver_trace="average"))
    if geometry is not None:
        patch.add(geometry)
    else:
        patch.add(g.DGTDMesh(preset=preset, max_frequency=5.6e9, geometry_order=1))

        # Preserve the host interfaces at z=174 and 176 mm on the four side faces.
        for z1, z2, material in [
            (172, 174, "hdpe"),
            (174, 176, "pcb"),
            (176, 180, "absorber1"),
        ]:
            patch.add(
                g.Box(p1=point(-16, 18, z1), p2=point(16, 89, z2), material_id=material)
            )

    add_bowtie(patch, role, x_mm, include_sheets=geometry is None)
    return patch


def add_target(owner):
    """Use the full 148 mm PEC cylinder and soil interface on either mesh."""
    owner.add(g.Material(er=6, se=0, mr=1, sm=0, id="half_space"))
    owner.add(g.Box(p1=(0, 0, 0), p2=(*DOMAIN[:2], 0.170), material_id="half_space"))
    owner.add(
        g.Cylinder(
            p1=(0.240, 0, 0.080),
            p2=(0.240, DOMAIN[1], 0.080),
            r=0.010,
            material_id="pec",
        )
    )


def antenna(x_mm):
    """Build the current toolbox model at the original physical position."""
    return antenna_like_GSSI_1500(x_mm * DL, 0.074, 0.170, resolution=DL)


def build_scene(shot, *, subgrid=False, preset="fine", meshes=None):
    """Use the same host, antenna, half-space and cylinder for both calculations."""
    x_mm = centre_mm(shot)
    scene = g.Scene()
    scene.add(g.Title(name="GSSI 1500 cylinder B-scan"))
    scene.add(g.Domain(p1=DOMAIN))
    scene.add(g.Discretisation(p1=(DL,) * 3))
    scene.add(g.TimeWindow(time=6e-9))
    scene.add(g.OMPThreads(n=2))
    add_target(scene)

    # Each trace needs its own scene because the whole antenna moves.
    for obj in antenna(x_mm):
        # The subgrids replace all stepped plates, wire links, the loaded
        # receiving edge and the voltage source. Keep the common waveform.
        if subgrid and isinstance(obj, (g.Plate, g.Edge, g.VoltageSource, g.Rx)):
            continue
        scene.add(obj)

    scene.add(g.Rx(p1=SOIL_PROBE, id="soil", outputs=["Ey"]))
    if subgrid:
        origin = ((x_mm - centre_mm(CENTRE)) * DL, 0, 0)
        for role, offset in (("tx", 29), ("rx", -30)):
            geometry = g.GmshGeometry(meshes[role], origin=origin) if meshes else None
            scene.add(bowtie(role, x_mm + offset, preset, geometry))
    return scene


def reference_meshes(output, preset):
    """Mesh both bowties once at shot 27 to keep the terminal discretisation fixed."""
    prefix = Path(output).absolute()
    centre = build_scene(CENTRE, subgrid=True, preset=preset)
    g.run(
        scenes=[centre], outputfile=prefix, geometry_only=True, hide_progress_bars=True
    )
    return {role: prefix.with_suffix(f".dgtd.{role}.msh") for role in ("tx", "rx")}


def run(output, *, shots=SHOTS, subgrid=False, preset="fine", gpu=None, meshes=None):
    if subgrid and len(shots) > 1 and not meshes:
        meshes = reference_meshes(f"{output}_mesh", preset)
    scenes = [
        build_scene(shot, subgrid=subgrid, preset=preset, meshes=meshes)
        for shot in shots
    ]
    return g.run(
        scenes=scenes,
        n=len(scenes),
        outputfile=output,
        gpu=None if gpu is None else [gpu],
        hide_progress_bars=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subgrid", action="store_true", help="Use continuous triangular DGTD bowties"
    )
    parser.add_argument("--preset", choices=g.DGTDMesh.presets, default="fine")
    parser.add_argument("--gpu", type=int, help="CUDA device index")
    parser.add_argument("--output", type=Path, help="Output prefix")
    args = parser.parse_args()
    stem = Path(__file__).with_suffix("")
    if args.subgrid:
        stem = stem.with_name(stem.name + "_subgrid")
    run(args.output or stem, subgrid=args.subgrid, preset=args.preset, gpu=args.gpu)
