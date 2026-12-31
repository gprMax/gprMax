"""COMSOL RF 6.4 reference for the square-arm dipole with a cylindrical volume feed."""

import argparse
from pathlib import Path

import mph
import numpy as np


def geometry(client, radius):
    model = client.create()
    comp = model.java.component().create("comp1", True)
    geom = comp.geom().create("geom1", 3)
    geom.create("air", "Sphere").set("r", radius)
    geom.create("octant", "Block").set("size", [radius * 1.1] * 3)
    cut = geom.create("sect", "Intersection")
    cut.selection("input").set(["air", "octant"])
    arm = geom.create("arm", "Block")
    arm.set("size", [0.002, 0.002, 0.023])
    arm.set("pos", [0.0, 0.0, 0.002])
    diff = geom.create("dif", "Difference")
    diff.selection("input").set(["sect"])
    diff.selection("input2").set(["arm"])
    gap = geom.create("gap", "Cylinder")
    gap.set("r", 0.0005)
    gap.set("h", 0.002)
    geom.create("quarter", "Block").set("size", [0.001, 0.001, 0.003])
    geom.create("feed", "Intersection").selection("input").set(["gap", "quarter"])
    geom.run()
    vacuum = comp.material().create("air", "Common").propertyGroup("def")
    vacuum.set("relpermittivity", "1")
    vacuum.set("relpermeability", "1")
    vacuum.set("electricconductivity", "0")
    em = comp.physics().create("emw", "ElectromagneticWaves", "geom1")
    return model, comp, em


def solve(client, level, output):
    """Use one octant. Two magnetic planes preserve Jz and the electric plane mirrors the arm."""
    far, arm, gap = [(11.0, 1.0, 0.24), (7.0, 0.5, 0.12)][level]
    radius = 0.09
    model, comp, em = geometry(client, radius)
    assert em.prop("ShapeProperty").getString("order_electricfield") == "2"
    em.create("pmc", "PerfectMagneticConductor", 2).selection().set([1, 2, 5, 6])
    sbc = em.create("sbc", "Scattering", 2)
    sbc.selection().set([8])
    sbc.set("Order", "SecondOrder")
    # The default PEC covers z=0 and the four exposed conductor faces.
    current = em.create("j", "ExternalCurrentDensity", 3)
    current.selection().set([1])
    current.set("Je", ["0", "0", "1[A]/(pi*(0.5[mm])^2)"])
    average = comp.cpl().create("feedavg", "Average")
    average.selection().geom("geom1", 3)
    average.selection().set([1])

    integral = comp.cpl().create("feedint", "Integration")
    integral.selection().geom("geom1", 3)
    integral.selection().set([1])

    mesh = comp.mesh().create("mesh1")
    tet = mesh.create("tet", "FreeTet")
    size = mesh.feature("size")
    size.set("custom", "on")
    size.set("hmax", f"{far}[mm]")
    size.set("hmin", "0.04[mm]")
    size.set("hgrad", "1.4")
    for name, dim, ids, step in [("arm", 2, [4, 7, 11, 12, 13], arm), ("feed", 3, [1], gap)]:
        local = tet.create(name, "Size")
        local.selection().geom("geom1", dim)
        local.selection().set(ids)
        local.set("custom", "on")
        local.set("hmaxactive", True)
        local.set("hmax", f"{step}[mm]")
    mesh.run()
    # Check COMSOL entity numbering before using geometry-specific selections.
    xyz = np.asarray(mesh.getVertex()).T
    faces = np.asarray(mesh.getElem("tri")).T
    labels = np.asarray(mesh.getElemEntity("tri"))
    for axis, ids in enumerate(([1, 5], [2, 6], [3, 10])):
        np.testing.assert_allclose(xyz[faces[np.isin(labels, ids)], axis], 0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(xyz[faces[labels == 8]], axis=2), radius)
    cells = np.asarray(mesh.getElem("tet")).T
    feed = cells[np.asarray(mesh.getElemEntity("tet")) == 1]
    np.testing.assert_allclose(xyz[feed].max(axis=(0, 1)), [0.0005, 0.0005, 0.002])
    print("Mesh", level, len(cells), "tetrahedra,", len(feed), "in the feed", flush=True)
    study = model.java.study().create("std")
    freq = study.create("freq", "Frequency")
    freq.set("punit", "Hz")
    freq.set("plist", "range(2e9,125e6,3e9)")
    study.run()
    # One quarter of the 1 A current crosses the octant. Voltage doubles across z=0.
    frequency, v, centre, volume = model.evaluate(
        ["freq", "-4[mm]*feedavg(emw.Ez)", "feedavg(z)", "feedint(1)"]
    ).T
    # Normalize by the actual meshed section to account for curvature error.
    amps = 4 * volume.real / (0.002 * np.pi * 0.0005**2)
    np.testing.assert_allclose(amps, 1.0, atol=0.001)
    z = v / amps
    np.testing.assert_allclose(centre, 0.001, atol=1e-8)
    np.testing.assert_allclose(frequency, np.linspace(2e9, 3e9, 9))
    assert np.all(np.isfinite(z)) and np.all(z.real > 0)
    print(frequency, z, flush=True)
    s = (z - 50) / (z + 50)
    np.savetxt(output, np.c_[frequency.real, z.real, z.imag, s.real, s.imag],
               delimiter=",", header="frequency_hz,R_ohm,X_ohm,S_real,S_imag", comments="")
    client.remove(model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--level", type=int, choices=(0, 1), required=True)
    parser.add_argument("--cores", type=int, default=4)
    args = parser.parse_args()
    mph.option("session", "stand-alone")
    solve(mph.start(cores=args.cores), args.level, args.output)
