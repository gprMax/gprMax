"""Best local magnetic-field approximation on a meshed DGTD volume feed.

Compare P1-P6 on the actual affine tetrahedra with the magnetostatic field
of an infinite uniform current in the same convex prismatic cross section.
Only the geometry is read from the simulation. No transient samples are used.
"""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import ConvexHull

from gprMax.dgtd.geometry import quadrature
from gprMax.dgtd.reference import Simplex


def radial_span_ratio(order, tolerance):
    """Largest h/a with a degree-p relative minimax fit of 1/r on [a, a+h]."""
    if order < 0 or not 0 < tolerance < 1:
        raise ValueError("Expected nonnegative order and relative tolerance in (0, 1)")
    return 2 / (np.cosh(np.arccosh(1 / tolerance) / (order + 1)) - 1)


def polygon_field(z, corners):
    """Return 2*pi*(Hy + i*Hx) for one ampere and CCW complex vertices.

    The field is the gradient of the area integral of log(distance), rotated
    through 90 degrees. Move the gradient to the source point and integrate
    by parts. Each straight side then contributes an elementary log integral.
    """
    def primitive(u, v):
        # Antiderivative of log(hypot(u,v)), continuous also at a vertex.
        return u * (np.log(np.maximum(np.hypot(u, v), 1e-150)) - 1) + v * np.arctan2(u, v)

    field = np.zeros_like(z, dtype=complex)
    area = 0.0
    for start, stop in zip(corners, np.roll(corners, -1)):
        length = abs(stop - start)
        tangent = (stop - start) / length
        local = (z - start) * tangent.conjugate()
        u, v = -local.real, abs(local.imag)
        integral = primitive(u + length, v) - primitive(u, v)
        field -= (-1j * tangent).conjugate() * integral
        area += (start.conjugate() * stop).imag / 2
    if area <= 0:
        raise ValueError("Expected a counterclockwise polygon")
    return field / area


def lateral_neighbors(tet, inside, axial_coordinate):
    """Find the exterior cells that share a side face of an axial prism."""
    gap = tet[inside]
    height = np.ptp(axial_coordinate[gap])
    if not height:
        raise ValueError("The feed must have positive length")
    indices = np.flatnonzero(~inside)
    indices = indices[np.isin(tet[indices], gap).sum(axis=1) >= 3]
    faces = list(combinations(range(4), 3))
    triangles = gap[:, faces].reshape(-1, 3)
    side = np.ptp(axial_coordinate[triangles], axis=1) > 1e-10 * height
    keys = {tuple(face) for face in np.sort(triangles[side], axis=1)}
    neighbor = np.zeros(len(tet), dtype=bool)
    neighbor[indices] = [
        any(tuple(face) in keys for face in cell)
        for cell in np.sort(tet[indices][:, faces], axis=2)
    ]
    if not neighbor.any():
        raise ValueError("No neighboring cells on the lateral surface")
    return neighbor


def feed_mesh(path, port):
    """Select the tagged gap and tetrahedra sharing a lateral face."""
    with h5py.File(path) as f:
        mesh = f["dgtd"]
        if "tet10" in mesh or "tet20" in mesh:
            raise ValueError("This projection requires affine tetrahedra")
        line = f[f"tls/tl{port}"]
        tag = line.attrs["GapVolumeGroup"]
        axis = "xyz".index(line.attrs["Polarisation"].lower())
        points = np.roll(mesh["vertices"][:], 2 - axis, axis=1)
        tet = mesh["tet"][:]
        group = mesh["tet_names"].asstr()[:][mesh["tet_group"][:]]
        inside = group == tag
    if not tag or not inside.any():
        raise ValueError("Select a transmission line with a named gap")
    gap = tet[inside]
    vertices = points[np.unique(gap)]
    length = np.ptp(vertices[:, 2])
    hull = ConvexHull(vertices[:, :2])
    ring = vertices[hull.vertices, :2]
    volume = abs(np.linalg.det(points[gap[:, 1:]] - points[gap[:, :1]])).sum() / 6
    if not np.isclose(volume, length * hull.volume, rtol=1e-9, atol=0):
        raise ValueError("Expected a straight convex prism with parallel end faces")

    neighbor = lateral_neighbors(tet, inside, points[:, 2])
    return ring[:, 0] + 1j * ring[:, 1], points[gap], points[tet[neighbor]], hull.volume


def projection(corners, cells, degree):
    """Quadrature approximation of the relative L2 best error, per degree."""
    if degree < 12:
        raise ValueError("Use at least degree 12 to integrate the P6 mass matrix")
    bary, weights = quadrature(3, degree)
    z = cells[:, :, 0] + 1j * cells[:, :, 1]
    field = polygon_field(bary @ z.T, corners) * np.sqrt(weights[:, None])
    jac = abs(np.linalg.det(cells[:, 1:] - cells[:, :1]))
    energy = np.sum(abs(field)**2, axis=0)
    for p in range(1, 7):
        basis = Simplex(p, 3).basis(bary)
        q, _ = np.linalg.qr(np.sqrt(weights[:, None]) * basis, mode="reduced")
        residual = field - q @ (q.T @ field)
        error = np.sum(abs(residual)**2, axis=0)
        yield p, np.sqrt((error @ jac) / (energy @ jac)), np.sqrt(np.max(error / energy))


def analyze(path, port=1, degree=18):
    corners, gap, outside, area = feed_mesh(path, port)
    radius = np.sqrt(area / np.pi)
    center = corners.mean()
    for location, cells in (("gap", gap), ("outside", outside)):
        cells[:, :, 0] -= center.real
        cells[:, :, 1] -= center.imag
        z = cells[:, :, 0] + 1j * cells[:, :, 1]
        h = abs(z[:, :, None] - z[:, None, :]).max(axis=(1, 2))
        for order, rms, worst in projection(corners - center, cells, degree):
            yield dict(
                region=location,
                cells=len(cells),
                area_mm2=area * 1e6,
                equivalent_radius_mm=radius * 1e3,
                median_span_over_radius=np.median(h) / radius,
                max_span_over_radius=h.max() / radius,
                order=order,
                relative_L2=rms,
                max_cell_relative_L2=worst,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solution", type=Path)
    parser.add_argument("--port", type=int, default=1, help="One-based HDF5 transmission line index")
    parser.add_argument("--degree", type=int, default=18, help="Quadrature degree")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = list(analyze(args.solution, args.port, args.degree))
    if args.csv:
        with args.csv.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for row in rows:
        print(
            f"{row['region']:>7} P{row['order']}  relative L2 {row['relative_L2']:.5%}"
            f"  worst cell {row['max_cell_relative_L2']:.5%}"
        )


if __name__ == "__main__":
    main()
