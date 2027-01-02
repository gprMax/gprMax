"""Coax-fed PEC monopole on a finite circular ground plane, 3 to 6 GHz."""

import numpy as np

import gprMax as g

PORT_Z_MM = -6


def point(x, y, z):
    """Antenna dimensions in mm, relative to the top centre of the ground disk."""
    return tuple(0.048 + 0.001 * v for v in (x, y, z))


def add_conductors(region, position=point):
    def cylinder(radius, bottom, top, material):
        region.add(
            g.Cylinder(
                p1=position(0, 0, bottom),
                p2=position(0, 0, top),
                r=radius * 1e-3,
                material_id=material,
            )
        )

    # The built-in materials are vacuum and perfect electric conductor.
    cylinder(7, -15, 0, "pec")  # Feed housing
    cylinder(14, -1, 0, "pec")  # Ground disk
    # The matched guide continues the bore and pin behind the reference plane.
    cylinder(4.6, PORT_Z_MM, 0, "free_space")  # Bore through housing and disk
    cylinder(2, PORT_Z_MM, 12, "pec")  # Centre conductor and radiator


def add_monopole(region):
    add_conductors(region)
    frequencies = tuple(np.linspace(3e9, 6e9, 7))
    region.add(
        g.EigenmodeBand(id="band", fmin=0.15e9, fmax=18e9, points=2, frequencies=frequencies)
    )
    region.add(
        g.EigenmodePort(
            port=1,
            modes=(1,),
            direction="+",
            p1=point(-4.65, -4.65, PORT_Z_MM),
            p2=point(4.65, 4.65, PORT_Z_MM),
            matched=True,
        )
    )
    region.add(g.Waveform(wave_type="ricker", amp=1, freq=4.5e9, id="pulse"))
    region.add(g.EigenmodeExcitation(port=1, mode=1, waveform="pulse"))

    add_radiation_cut(region)
    region.add(g.DGTDMesh(preset="coarse", max_frequency=7e9, max_size=0.005, curvature_points=20))


def add_radiation_cut(region, position=point):
    region.add(
        g.NTFFSurface(
            id="box", p1=position(-18, -18, -18), p2=position(18, 18, 18), origin=position(0, 0, 0)
        )
    )
    region.add(g.NTFFFrequencyTransform("box", "ff", (3e9, 4.5e9, 6e9), save_surface_dft=False))
    region.add(
        g.NTFFFarField(
            id="cut",
            transform_id="ff",
            theta=np.arange(0, 181, 5),
            phi=np.zeros(37),
            outputs=("directivity_dbi", "Etheta", "Ephi"),
        )
    )


def make_scene():
    scene = g.Scene()
    scene.add(g.TimeWindow(time=1.2e-9))
    scene.add(g.OMPThreads(n=4))
    domain = g.DGTDDomain(id="feed", p1=point(-30, -30, -30), p2=point(30, 30, 30))
    # Partition the vacuum between the radiation surface and the PML.
    domain.add(g.Box(p1=point(-20, -20, -20), p2=point(20, 20, 20), material_id="free_space"))
    add_monopole(domain)
    domain.add(g.PMLThickness(thickness_m=0.009))
    scene.add(domain)
    return scene


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-only", action="store_true", help="Preview the mesh without stepping")
    parser.add_argument("--output", type=Path, default=Path("monopole"), help="Output file stem")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    g.run(scenes=[make_scene()], outputfile=args.output, geometry_only=args.geometry_only)
