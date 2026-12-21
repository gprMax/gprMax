"""Curved modal cuts, virtual extrusions, and reciprocal excitation tests."""

from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.constants import c, epsilon_0, mu_0
from scipy.special import jnp_zeros

import gprMax as g
from gprMax.dgtd import _RegionSpec
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.geometry import mass_matrices, quadrature
from gprMax.dgtd.mode_output import export_port_fields
from gprMax.dgtd.native_ports import NativePorts, _terminal_rows
from gprMax.dgtd.operator import DGOperator, read_mesh
from gprMax.dgtd.port_projection import trace_projection, triangle_map
from gprMax.dgtd.reference import Simplex
from gprMax.dgtd.vector_modes import ApertureFEM
from gprMax.dgtd.vector_port import _power_and_duals, validate_uniform_backing
from gprMax.dgtd.virtual_guide import attach_virtual_guides
from gprMax.materials import Material

from .test_dgtd_port_order import _rings


def _circular_cut(q, inner=0.0, resistance=None):
    xy, tri = _rings(inner=inner)
    ref = Simplex(q, 2)
    geometry = ref.nodes @ xy[tri]
    # Move only high-order rim nodes to their analytic circle.
    radius = np.linalg.norm(xy[tri], axis=2)
    for r in [0.012, inner] if inner else [0.012]:
        keep = np.isclose(np.isclose(radius, r) @ ref.nodes.T, 1)
        geometry[keep] *= r / np.linalg.norm(geometry[keep], axis=1, keepdims=True)
    laws = {}
    if resistance is not None:
        edges, count = np.unique(
            np.sort(tri[:, ApertureFEM.pairs].reshape(-1, 2), axis=1), axis=0, return_counts=True
        )
        laws = {tuple(edge): resistance for edge in edges[count == 1]}
    medium = np.tile([1 / epsilon_0, 1 / mu_0, 0, 0, np.sqrt(mu_0 / epsilon_0)], (len(tri), 1))
    return ApertureFEM(xy, tri, medium, ref.nodes, order=q, geometry=geometry, wall_impedances=laws)


@pytest.mark.parametrize("q", [2, 3])
def test_mapped_te11_pair_and_impedance_rim(q):
    fem = _circular_cut(q)
    freq = 14e9
    exact = np.sqrt((2 * np.pi * freq / c) ** 2 - (jnp_zeros(1, 1)[0] / 0.012) ** 2)
    pair = fem.track(fem.solve(freq, 3))
    assert pair.symmetry == 32 and pair.mesh_symmetry == 16
    assert (0, 1) in pair.groups
    assert _power_and_duals(pair.electric[:2], pair.magnetic[:2], fem.mass)[-1].all()
    np.testing.assert_allclose(fem.mass.sum(), np.pi * 0.012**2, rtol=6e-6)
    np.testing.assert_allclose(pair.beta[:2], exact, rtol=1e-5)
    other = fem.track(fem.solve(14.1e9, 3), pair)
    assert other.overlap[:2].min() > 0.999
    lossy = _circular_cut(q, resistance=0.03)
    beta = lossy.solve(freq, 2).beta
    assert np.all(beta.imag < 0)
    np.testing.assert_allclose(lossy.ez_mass.sum() * lossy.length, 2 * np.pi * 0.012, rtol=5e-6)


@pytest.mark.parametrize("q", [2, 3])
def test_mapped_coaxial_tem_voltage(q):
    fem = _circular_cut(q, inner=0.005)
    mode = fem.track(fem.solve(3e9, 3))
    np.testing.assert_allclose(mode.beta[0], 2 * np.pi * 3e9 / c, rtol=1e-9)
    volts = fem.terminal_voltages(mode)
    expected = np.sqrt(mu_0 / epsilon_0) * np.log(0.012 / 0.005) / (2 * np.pi)
    np.testing.assert_allclose(abs(volts[0]) ** 2 / 2, expected, rtol=3e-4)


def test_quartic_voltage_on_cubic_edge_with_auto_mode_order():
    xy, tri = _rings(inner=0.005)
    ref = Simplex(3, 2)
    geometry = ref.nodes @ xy[tri]
    # Give each radial edge a nonconstant quadratic tangent.
    geometry += 0.02 * geometry**3 / 0.012**2
    xy += 0.02 * xy**3 / 0.012**2
    medium = np.tile([1 / epsilon_0, 1 / mu_0, 0, 0, np.sqrt(mu_0 / epsilon_0)], (len(tri), 1))
    trace = Simplex(4, 2).nodes
    fem = ApertureFEM(xy, tri, medium, trace, order="auto", geometry=geometry)
    reference = ApertureFEM(xy, tri, medium, trace, order="match", geometry=geometry)
    assert fem.order == 2
    np.testing.assert_allclose(fem.voltage_path[1], reference.voltage_path[1], atol=1e-16)


def test_bowed_material_interface_in_port_backing():
    normals = np.zeros((1, 2, 3, 3))
    op = SimpleNamespace(
        bulk=SimpleNamespace(law_ids=np.array([0, 0, 1])),
        n=1,
        plus=np.array([[[1], [-1]], [[0], [2]], [[1], [-1]]]),
        faces=np.zeros((3, 2, 4)),
        curved=SimpleNamespace(lookup=np.array([-1, 0, -1]), normals=normals),
    )
    validate_uniform_backing(op, [0], [0], np.array([1, 2]), 2)
    normals[0, 1, 1, 2] = 0.1
    with pytest.raises(ValueError, match="axially uniform"):
        validate_uniform_backing(op, [0], [0], np.array([1, 2]), 2)


def test_curved_projection_resolves_small_source_and_thin_overlap():
    ref = Simplex(2, 2)
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.001, 0.0], [0.0, 0.001]])
    first = np.array([[0, 4, 5], [4, 1, 3], [4, 3, 5], [1, 2, 3]])
    second = np.array([[0, 1, 3], [1, 2, 3]])
    op = SimpleNamespace(ref=SimpleNamespace(triangle=ref), vertices=xy)
    a = ref.nodes @ xy[first]
    b = ref.nodes @ xy[second]
    for nodes, offset in ((a, 0.01), (b, 0.010002)):
        nodes[np.isclose(nodes, 0.5).all(axis=2), 1] += offset
    project, (rows, cols) = trace_projection(op, first, second, [0, 1], a, b)
    assert set(zip(rows, cols)) == {(0, 0), (0, 1), (0, 2), (0, 3), (1, 3)}
    np.testing.assert_allclose(project(a), b, atol=1e-10)
    pulse = np.zeros((4, ref.count, 1))
    pulse[0] = 1
    assert np.ptp(project(pulse)[0]) > 1e-6


@pytest.mark.parametrize("q", [2, 3])
def test_nonmatching_projection_on_curved_plane(q):
    # Two triangulations of the same square. Curve their interior diagonals
    # and verify that physical coordinates transfer exactly.
    ref = Simplex(q, 2)
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    first = np.array([[0, 1, 2], [0, 2, 3]])
    second = np.array([[1, 3, 2], [1, 3, 0]])
    op = SimpleNamespace(ref=SimpleNamespace(triangle=ref), vertices=xy)
    a = ref.nodes @ xy[first]
    b = ref.nodes @ xy[second]
    a[..., 0] += 0.2 * (a[..., 0] * (1 - a[..., 1]) * np.isclose(a[..., 0], a[..., 1]))
    b[..., 1] += 0.1 * (b[..., 0] * b[..., 1] * np.isclose(b.sum(axis=2), 1))
    project, _ = trace_projection(op, first, second, [0, 1], a, b)
    np.testing.assert_allclose(project(a), b, atol=1e-10)
    bary, w = quadrature(2, 3 * q)

    def integrate(nodes, field):
        _, jac = triangle_map(nodes, bary)
        return np.sum(w * abs(np.linalg.det(jac)) * (ref.basis(bary) @ field)[..., 0])

    jump = np.broadcast_to(np.array([2.0, -1.0])[:, None, None], (len(a), ref.count, 1))
    np.testing.assert_allclose(integrate(a, jump), integrate(b, project(jump)), atol=1e-12)


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("virtual", [True, False])
def test_native_curved_cut_launch_and_lumped_work(tmp_path, q, virtual):
    if find_spec("gmsh") is None:
        pytest.skip("Gmsh unavailable")
    cad = tmp_path / "cut.geo"
    backing = (
        ""
        if virtual
        else (
            "Cylinder(2) = {0,0,0.014,0,0,0.006,0.012};\n"
            "Cylinder(3) = {0,0,0.020,0,0,0.012,0.012};\n"
        )
    )
    cad.write_text(
        'SetFactory("OpenCASCADE"); Cylinder(1) = {0,0,0,0,0,0.014,0.012};\n'
        + backing
        + 'Coherence; Physical Volume("air") = Volume{:};\n'
        'Physical Surface("pec") = CombinedBoundary{Volume{:};};\n'
        "Mesh.MeshSizeMin = 0.006; Mesh.MeshSizeMax = 0.006;\n"
    )
    spec = _RegionSpec(cad, order=q, courant=0.7)
    mesh = read_mesh(spec)
    plane = 0 if virtual else 0.02
    options = {} if virtual else {"pml_backing": 0.012, "launch_offset": 0.006}
    port = g.EigenmodePort(
        port=1,
        p1=(-0.012, -0.012, plane),
        p2=(0.012, 0.012, plane),
        direction="+",
        modes=1,
        **options
    )
    objects = [port]
    if virtual:
        objects.append(
            g.VirtualWaveguide(port=1, length_cells=9, pml_cells=4, source_clearance_cells=2)
        )
    attach_virtual_guides(mesh, spec, objects)
    op = DGOperator(mesh, spec, [Material(0, "air")], {}, epsilon_0, mu_0)
    assert op.curved is not None and op.geometry_order == q
    freq = 14e9
    band = g.EigenmodeBand(id="test", fmin=freq, fmax=freq, points=1)
    source = g.EigenmodeExcitation(port=1, mode=1, waveform="tone")
    signal = SimpleNamespace(freq=freq, calculate_value=lambda t, dt: np.cos(2 * np.pi * freq * t))
    dt = 1 / (16 * freq)
    state = np.zeros(op.size)
    rhs = np.zeros_like(state)
    ports = NativePorts(
        [band, *objects, source],
        op,
        OpenMP(1),
        state,
        rhs,
        dt,
        64,
        {"tone": signal},
        integration_dt=op.dt_limit,
    )
    ports.stage(2 * dt)
    assert np.isfinite(rhs).all() and np.any(rhs)
    assert ports.modal[0].power_valid.all()
    exact = np.sqrt((2 * np.pi * freq / c) ** 2 - (jnp_zeros(1, 1)[0] / 0.012) ** 2)
    np.testing.assert_allclose(ports.modal[0].beta[0, 0], exact, rtol=5e-4)
    export_port_fields(
        [band, port, g.EigenmodeFieldOutput("basis", (1,))], op, dt, tmp_path / "run.h5"
    )
    with h5py.File(tmp_path / "basis.modes.h5") as h5:
        group = h5["ports/1"]
        assert group.attrs["CrossSectionGeometryOrder"] == q
        reference = Simplex(q, 2)
        mapped = reference.basis(group["barycentric"][:]) @ group["geometry_nodes"][:]
        np.testing.assert_allclose(group["sample_coordinates"][:], mapped)
        np.testing.assert_allclose(group["beta_rad_per_m"][0, 0], ports.modal[0].beta[0, 0])

    terminal = SimpleNamespace(point=(0, 0, 0.007), gap="air", polarisation="z")
    cells, length, measurement, lift, _ = _terminal_rows(op, terminal)
    mass = mass_matrices(op, cells)
    voltage = measurement.toarray().reshape(-1, op.n, 6)[cells, :, 2]
    current = lift.toarray().reshape(-1, op.n, 6)[cells, :, 2]
    np.testing.assert_allclose(voltage, epsilon_0 * (mass @ current[..., None])[..., 0], atol=1e-17)
    np.testing.assert_allclose(voltage.sum(), -length)
