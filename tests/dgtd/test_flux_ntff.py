"""Analytical checks of paired Huygens observations on synchronized DG states."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.flux_ntff import FacePairs, Flux
from gprMax.dgtd.native_ntff import NativeNTFF
from tests.dgtd.test_dgtd_native_ntff import cube


def surface(omit=()):
    return g.NTFFSurface((0.1,) * 3, (0.9,) * 3, "box", omit_faces=omit)


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("sign", (-1, 1))
@pytest.mark.parametrize("subgrid", (False, True))
@pytest.mark.parametrize("outgoing", (False, True))
def test_inside_wave_at_one_face(axis, sign, subgrid, outgoing):
    """An inside-only wave gives the full outgoing trace or no incoming trace.

    A centered flux instead takes half the trace in either direction.
    """
    op = cube()
    z = 2.7
    op.medium[:, 4] = z
    labels = [a + suffix for a in "xyz" for suffix in ("0", "max")]
    labels.pop(2 * axis + int(sign > 0))
    transform = g.NTFFFrequencyTransform("box", "f", [0.5])
    observer = NativeNTFF(op, [surface(labels), transform], 0.1, 1, subgrid=subgrid)
    monitor = observer.monitors["f"]
    normal = sign * np.eye(3)[axis]
    electric = np.eye(3)[(axis + 1) % 3]
    magnetic = (1 if outgoing else -1) * np.cross(normal, electric) / z
    fields = np.zeros((op.k, op.n, 6))
    # Normal jumps should never radiate.
    fields[monitor.pairs.inside] = np.r_[electric + 3 * normal, magnetic - 7 * normal]
    observer.record(fields, 0)
    flux = monitor.currents()
    factor = 0.1 * (0.5 if subgrid else float(outgoing))
    for actual, vector in (
        (flux.electric_current, np.cross(normal, magnetic)),
        (flux.magnetic_current, -np.cross(normal, electric)),
    ):
        np.testing.assert_allclose(actual, np.broadcast_to(factor * vector, actual.shape), atol=2e-15)
    assert monitor.total.shape == (1, 2 * op.nf * 4)


def test_no_one_sided_fallback():
    op = cube()
    with pytest.raises(ValueError, match="0 of .* face x0.*Remesh"):
        FacePairs(op, g.NTFFSurface((0.12,) * 3, (0.88,) * 3, "box"))
    pairs = FacePairs(op, surface())
    face = op.plus[pairs.inside[0], pairs.faces[0]]
    face[[0, 1]] = face[[1, 0]]
    with pytest.raises(ValueError, match="pairing on x0"):
        FacePairs(op, surface())
    face[:] = -1
    with pytest.raises(ValueError, match="two physical neighbours"):
        FacePairs(op, surface())


def test_duplicate_and_omitted_surfaces_share_cad_planes():
    domain = g.DGTDDomain((0,) * 3, (1,) * 3)
    domain.add(g.DGTDMesh("coarse", max_frequency=1e9))
    for name in ("a", "b"):
        domain.add(g.NTFFSurface((0.1,) * 3, (0.9,) * 3, name, omit_faces=("zmax",)))
    planes = domain.make_spec().solid_cad["planes"]
    assert len(planes) == 5
    assert all(a[2] != 0.9 or b[2] != 0.9 for a, b in planes)


def test_ksir_same_normal_jump_and_centered_trace(tmp_path):
    op = cube()
    objects = [surface(), g.KSIRFrequencyTransform("box", "f", [0.5])]
    observer = NativeNTFF(op, objects, 0.1, 1)
    monitor = observer.monitors["f"]
    fields = np.zeros((op.k, op.n, 6))
    nodes = op.ref.nodes @ op.xyz
    fields[..., 0] = 10 * nodes[..., 0]
    fields[monitor.pairs.inside, :, 0] *= 3
    observer.record(fields, 0)
    with h5py.File(tmp_path / "ksir.h5", "w") as h5:
        observer.write(h5)
        group = h5["ntff/box/frequency/f"]
        saved = group["surface_dft"]
        np.testing.assert_allclose(saved["field"][0, :, 0], 2 * monitor.xyz[:, 0])
        expected = 2 * monitor.normals[:, 0]
        for name in ("normal_derivative", "normal_derivative_jump"):
            np.testing.assert_allclose(saved[name][0, :, 0], expected, atol=2e-12)
        assert group["normal_derivative_jump_rms"][0, 0] == pytest.approx(2 / np.sqrt(3))


@pytest.mark.parametrize("tm", [False, True])
@pytest.mark.parametrize("subgrid", [False, True])
def test_contour_upwind_and_centered_limits(tm, subgrid):
    edges = []
    normals = np.vstack((np.eye(2), -np.eye(2)))
    for i, normal in enumerate(normals):
        t = np.array([-normal[1], normal[0]])
        edges.append(SimpleNamespace(
            transverse=abs(t).argmax(), tangent=t, ids=np.array([2 * i, 2 * i + 1])[:, None, None]
        ))
    z = 2.3
    flux = Flux.contour(edges, tm, z, subgrid=subgrid)
    fields = np.random.default_rng(3).normal(size=(8, 3))
    means, jumps = fields.reshape(4, 2, 3).mean(axis=1), fields[::2] - fields[1::2]
    if subgrid:
        jumps[:] = 0
    tangent = np.array([edge.tangent for edge in edges])
    if tm:
        scalar = means[:, 0] - 0.5 * z * (tangent * jumps[:, 1:]).sum(axis=1)
        transverse = (tangent * means[:, 1:]).sum(axis=1) - 0.5 * jumps[:, 0] / z
    else:
        scalar = means[:, 2] + 0.5 * (tangent * jumps[:, :2]).sum(axis=1) / z
        transverse = (tangent * means[:, :2]).sum(axis=1) + 0.5 * z * jumps[:, 2]
    np.testing.assert_allclose(flux.sample(fields).reshape(4, 2), np.column_stack((scalar, transverse)))


def test_frequency_dependent_layer_penalty():
    op = cube()
    pairs = FacePairs(op, surface(("x0", "xmax", "y0", "ymax", "z0")))
    z = np.array([[2 + 0.3j], [3 + 0.1j]])
    flux = Flux.surface(pairs, z, np.zeros(len(pairs.inside), int), subgrid=False)
    fields = np.zeros((op.k, op.n, 6))
    fields[pairs.inside, :, 0] = 1
    currents = flux.sample(fields).reshape(2, -1, 4)
    np.testing.assert_allclose(currents[:, :, 0], np.broadcast_to(-0.5 / z, currents.shape[:2]))
    np.testing.assert_allclose(currents[:, :, 3], -0.5)
