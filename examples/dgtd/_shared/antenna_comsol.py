"""Run the loop antenna in COMSOL RF 6.4 with MPh. All geometry uses millimetres."""

import argparse
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("antenna", choices=["loop_antenna"])
parser.add_argument("output", type=Path, help="New CSV file")
parser.add_argument("--fine", action="store_true", help="Use the finer fixed mesh")
parser.add_argument("--cores", type=int, default=6)
parser.add_argument("--far-field", action="store_true", help="Write principal-plane directivity cuts in dBi")
args = parser.parse_args()
out = args.output
if out.exists():
    parser.error("Choose a new output file")
out.parent.mkdir(parents=True, exist_ok=True)
fine = args.fine

import mph

mph.option("session", "stand-alone")
client = mph.start(cores=args.cores)
m = client.create()
c = m.java.component().create("comp1", True)
g = c.geom().create("geom1", 3)
g.lengthUnit("mm")
em = c.physics().create("emw", "ElectromagneticWaves", "geom1")
assert em.prop("ShapeProperty").getString("order_electricfield") == "2"


def block(name, p, size):
    obj = g.create(name, "Block")
    obj.set("pos", list(map(float, p)))
    obj.set("size", list(map(float, size)))


def op(name, kind, first, second=None):
    obj = g.create(name, kind)
    obj.selection("input").set(first)
    if second:
        obj.selection("input2").set(second)


def material(name, er, sig, ids=None):
    mat = c.material().create(name, "Common")
    if ids:
        mat.selection().set(ids)
    prop = mat.propertyGroup("def")
    prop.set("relpermittivity", str(er))
    prop.set("relpermeability", "1")
    prop.set("electricconductivity", str(sig))


material("vac", 1, 0)
mesh = c.mesh().create("mesh1")


def build(hmax, hmin, grad, curvature=None):
    g.run()
    tet = mesh.create("tet", "FreeTet")
    size = mesh.feature("size")
    size.set("custom", "on")
    for key, val in zip(["hmax", "hmin", "hgrad"], [hmax, hmin, grad]):
        size.set(key, str(val))
    if curvature:
        size.set("hcurve", str(curvature))
    mesh.run()
    return tet


def local(tet, name, dim, ids, h):
    size = tet.create(name, "Size")
    size.selection().geom("geom1", dim)
    size.selection().set(ids)
    size.set("custom", "on")
    size.set("hmaxactive", True)
    size.set("hmax", str(h))


def entities(kind):
    xyz = np.asarray(mesh.getVertex()).T
    face = np.asarray(mesh.getElem(kind)).T
    labels = np.asarray(mesh.getElemEntity(kind))
    return {int(i): xyz[np.unique(face[labels == i])] for i in np.unique(labels)}


def bc(name, kind, ids):
    f = em.create(name, kind, 2)
    f.selection().set(ids)
    return f


def far_field(study, boundaries, radius):
    """Evaluate COMSOL's far field along two meridians and over the sphere."""
    freqs = [2.5, 3, 3.125, 3.5]
    air = [i for i, v in entities("tet").items() if np.isclose(v[:, 0].min(), -radius)]
    assert len(air) == 1
    domain = em.create("ffd", "FarFieldDomain", 3)
    domain.selection().set(air)
    field = domain.feature("ffc1")
    field.selection().set(boundaries)
    # COMSOL calls the y=0 PEC symmetry in H and the z=0 PMC symmetry in E.
    field.set("SymmetryInPlane1", True)
    field.set("SymmetryInPlane2", True)
    field.set("SymmetryType1", "SymmetryInHy")
    field.set("SymmetryType2", "SymmetryInEz")

    angle = np.arange(-180, 181, 3)
    u = np.sin(np.deg2rad(angle))
    z = np.cos(np.deg2rad(angle))
    directions = [np.c_[u, 0 * u, z], np.c_[0 * u, u, z]]
    weights = []
    for n in (16, 24):
        # Gauss-Legendre in cos(theta), uniform in azimuth. Weights sum to one.
        mu, w = np.polynomial.legendre.leggauss(n)
        phi = np.arange(2 * n) * np.pi / n
        r = np.sqrt(1 - mu**2)
        directions.append(
            np.column_stack(
                ((r[:, None] * np.cos(phi)).ravel(), (r[:, None] * np.sin(phi)).ravel(), np.repeat(mu, 2 * n))
            )
        )
        weights.append(np.repeat(w / (4 * n), 2 * n))
    xyz = np.vstack(directions)
    xyz[:, 1:] = abs(xyz[:, 1:])
    # The radial position selects a point in air. normEfar uses its direction.
    coords, index = np.unique(np.round(xyz, 13), axis=0, return_inverse=True)
    step = study.create("freq", "Frequency")
    step.set("punit", "GHz")
    cuts = []
    for ghz in freqs:
        step.set("plist", str(ghz))
        study.run()
        f = m.evaluate("freq", dataset=m.datasets()[0])
        np.testing.assert_allclose(f, ghz * 1e9)
        points = m.java.result().numerical().create(f"far{len(cuts)}", "Interp")
        points.set("expr", ["emw.normEfar"])
        points.setInterpolationCoordinates((0.8 * radius * coords.T).copy())
        values = np.asarray(points.getData()).reshape(len(coords))
        intensity = values[index.ravel()] ** 2
        if not np.isfinite(intensity).all() or not intensity.max() > 0:
            raise ValueError("Invalid COMSOL radiation samples")
        xz, yz, coarse, fine_grid = np.split(intensity, np.cumsum([len(x) for x in directions[:-1]]))
        mean = fine_grid @ weights[1]
        error = abs(10 * np.log10((coarse @ weights[0]) / mean))
        print(ghz, "GHz, normalization change (dB)", error)
        if error > 0.01:
            raise ValueError("Increase the angular integration order")
        cuts.append(10 * np.log10(np.stack([xz, yz]) / mean))
    columns = [f"{plane}_{ghz:g}GHz_dBi" for plane in ("xz", "yz") for ghz in freqs]
    table = np.concatenate(np.stack(cuts, axis=1), axis=0).T
    np.savetxt(
        out,
        np.column_stack((angle, table)),
        delimiter=",",
        header="angle_deg," + ",".join(columns),
        comments="",
        fmt="%.10g",
    )


def sweep(study, freqs):
    freq = study.create("freq", "Frequency")
    freq.set("punit", "Hz")
    freq.set("plist", " ".join(str(round(f * 1e9)) for f in freqs))
    print("Solving", freqs, len(mesh.getElemEntity("tet")), "tets")
    study.run()
    print(m.problems())


def solve_loop():
    k = 1.104
    R, a, h, r = 15 * k, 1.25 * k, 1.5 * k, 0.30 * k
    x = (R**2 - h**2) ** 0.5

    L = 68.0
    g.create("air", "Sphere").set("r", L)
    block("quarter", [-75, 0, 0], [150, 75, 75])
    op("sector", "Intersection", ["air", "quarter"])
    t = g.create("ring", "Torus")
    t.set("rmaj", R)
    t.set("rmin", a)
    block("cut", [0, -h, -3], [22, 2 * h, 6])
    op("metal", "Difference", ["ring"], ["cut"])
    op("space", "Difference", ["sector"], ["metal"])
    feed = g.create("feed", "Cylinder")
    feed.set("r", r)
    feed.set("h", h)
    feed.set("axis", [0.0, 1.0, 0.0])
    feed.set("pos", [x, 0.0, 0.0])
    block("half", [x - 1, 0, 0], [2, 3, 1])
    op("source", "Intersection", ["feed", "half"])
    tet = build(9 if fine else 12, 0.04, 1.5)
    faces = entities("tri")
    pmc = []
    sbc = []
    pec = []
    for i, v in faces.items():
        if np.allclose(v[:, 2], 0):
            pmc.append(i)
        elif np.allclose(np.linalg.norm(v, axis=1), L):
            sbc.append(i)
        elif not np.allclose(v[:, 1], 0) and np.ptp(v[:, 0]) > 0.7:
            pec.append(i)
    ids = [i for i, v in entities("tet").items() if np.allclose(v.max(0), [x + r, h, r])]

    assert pmc and sbc and pec and len(ids) == 1
    bc("pmc", "PerfectMagneticConductor", pmc)
    bc("sbc", "Scattering", sbc).set("Order", "SecondOrder")
    j = em.create("j", "ExternalCurrentDensity", 3)
    j.selection().set(ids)
    j.set("Je", ["0", f"1[A]/(pi*({r}[mm])^2)", "0"])
    for name, kind in [("av", "Average"), ("vol", "Integration")]:
        sel = c.cpl().create(name, kind).selection()
        sel.geom("geom1", 3)
        sel.set(ids)
    local(tet, "wire", 2, pec, 1.05 if fine else 1.7)
    local(tet, "gap", 3, ids, 0.15 if fine else 0.21)
    mesh.run()
    st = m.java.study().create("std")
    if args.far_field:
        far_field(st, sbc, L)
        return
    fs = np.linspace(2, 4.25, 37)
    sweep(st, fs)
    f, V, vol = np.atleast_2d(m.evaluate(["freq", f"-{2*h}[mm]*av(emw.Ey)", "vol(1)"])).reshape(-1, 3).T
    I = 2 * vol.real / (h * np.pi * r * r * 1e-9)
    print("current", I)
    np.testing.assert_allclose(I, 1, atol=0.003)
    z = V / I
    s = (z - 50) / (z + 50)
    print(f, z, 20 * np.log10(abs(s)))
    np.savetxt(
        out,
        np.c_[f.real, z.real, z.imag, s.real, s.imag],
        delimiter=",",
        header="frequency_hz,R_ohm,X_ohm,S11_real,S11_imag",
        comments="",
    )


solve_loop()
