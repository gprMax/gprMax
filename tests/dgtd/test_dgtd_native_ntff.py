"""Spatial coverage, phase and normalization on native DG Huygens boxes."""

from itertools import permutations
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.native_ntff import NativeNTFF, _port_power, _surface_rule
from gprMax.dgtd.reference import ReferenceTet


def cube():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    tets = []
    for axes in permutations(range(3)):
        tets.append(
            vertices[[0, axes[0] + 1]].tolist()
            + [(vertices[axes[0] + 1] + vertices[axes[1] + 1]).tolist(), [1.0, 1.0, 1.0]]
        )
    xyz = np.array(tets)
    ref = ReferenceTet(4)
    return SimpleNamespace(
        xyz=xyz,
        physical_count=len(xyz),
        ref=ref,
        n=ref.count,
        inverse=np.linalg.inv((xyz[:, 1:] - xyz[:, :1]).transpose(0, 2, 1)),
        medium=np.tile([1.0, 1.0, 0.0, 0.0, 1.0], (6, 1)),
    )


@pytest.mark.parametrize("lo,hi", [((0, 0, 0), (1, 1, 1)), ((0.11, 0.23, 0.07), (0.85, 0.96, 0.79))])
def test_clipped_box_integrates_nodal_polynomials(lo, hi):
    op = cube()
    surface = g.NTFFSurface(p1=lo, p2=hi, id="box")
    x, normals, area, owners, basis = _surface_rule(op, surface)
    nodes = op.ref.nodes @ op.xyz
    interpolated = np.einsum("qn,qn->q", basis, nodes[owners, :, 0] ** 2 * nodes[owners, :, 2] ** 2)
    np.testing.assert_allclose(interpolated, x[:, 0] ** 2 * x[:, 2] ** 2, atol=1e-13)
    # Gauss' theorem for F=x gives the enclosed volume on each axis.
    np.testing.assert_allclose((area[:, None] * normals * x).sum(axis=0), np.prod(np.subtract(hi, lo)))


def test_plane_wave_on_closed_surface_cancels(tmp_path):
    op = cube()
    f = 0.08
    nodes = op.ref.nodes @ op.xyz
    objects = [
        g.NTFFSurface(p1=(0.05, 0.03, 0.07), p2=(0.94, 0.89, 0.96), id="box"),
        g.NTFFFrequencyTransform(surface_id="box", id="freq", frequencies=(f,), save_surface_dft=False),
        g.NTFFFarField(theta=(30.0, 90.0, 135.0), phi=(10.0, 90.0, 275.0), transform_id="freq", id="pattern"),
    ]
    steps, dt = 24, 1 / (24 * f)
    transform = NativeNTFF(op, objects, dt, steps)
    fields = np.zeros((*nodes.shape[:2], 6))
    for i in range(steps):
        traveling = np.cos(2 * np.pi * f * (i * dt - nodes[:, :, 2]))
        fields[:, :, 0] = fields[:, :, 4] = traveling
        transform.record(fields, i * dt)
    with h5py.File(tmp_path / "plane.h5", "w") as output:
        transform.write(output)
        far = output["ntff/box/frequency/freq/far_field/pattern/fields"]
        for component in ("Etheta", "Ephi"):
            np.testing.assert_allclose(far[component][:], 0, atol=3e-6)


def test_modal_antenna_power_counts_external_drives(tmp_path):
    frequencies = np.array([1.0, 2.0])
    with h5py.File(tmp_path / "ports.h5", "w") as output:
        for name, driven in (("port1", True), ("port2", False)):
            group = output.create_group("eigenmode_ports/" + name)
            group.attrs["IsSource"] = driven
            group["frequency"] = frequencies
            group["power_wave_valid"] = np.array([[True, True]])
            group["incident_valid"] = np.array([[False, True]])
            group["incident"] = [[2.0, 2.0]] if driven else [[0.25, 0.25]]
            group["outgoing"] = [[1.0, 1.0]] if driven else [[0.5, 0.5]]
        ports = g.NTFFAntennaPorts(transform_id="band", port_ids=("port1", "port2"))
        inc, acc, valid = _port_power(output, ports, frequencies)
        np.testing.assert_array_equal(valid, [False, True])
        np.testing.assert_allclose(inc, 4.0)
        np.testing.assert_allclose(acc, 2.8125)
