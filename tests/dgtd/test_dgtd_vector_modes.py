"""Independent checks on the aperture spectrum, reciprocal projection, and repeated roots."""

from dataclasses import replace
from importlib.util import find_spec
from itertools import permutations
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.constants import c, epsilon_0, mu_0
from scipy.optimize import root

import gprMax as g
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.mode_output import export_port_fields
from gprMax.dgtd.native_ports import NativePorts
from gprMax.dgtd.operator import DGOperator
from gprMax.dgtd.reference import Simplex
from gprMax.dgtd.vector_modes import ApertureFEM
from gprMax.dgtd.vector_port import _drive_signals, _power_and_duals
from gprMax.materials import Material


def rectangle(
    nx,
    ny,
    *,
    lossy=False,
    loaded=False,
    square=False,
    resistance=None,
    tensors=None,
    order=1,
    magnetic_symmetry=False,
):
    a, b = 0.02286, 0.02286 if square else 0.01016
    points = np.array(
        [(x, y) for x in np.linspace(0, a, nx + 1) for y in np.linspace(0, b, ny + 1)]
    )
    faces = []
    for i in range(nx):
        for j in range(ny):
            k = (ny + 1) * i + j
            corners = [k, k + ny + 1, k + ny + 2, k + 1]
            centre = len(points)
            points = np.vstack((points, points[corners].mean(axis=0)))
            faces.extend((v, corners[(s + 1) % 4], centre) for s, v in enumerate(corners))
    faces = np.array(faces)
    eps = epsilon_0 * np.where(loaded & (points[faces, 0].mean(axis=1) < a / 2), 2.45, 1.0)
    se, sm = (0.08, 400.0) if lossy else (0.0, 0.0)
    medium = np.column_stack(
        np.broadcast_arrays(1 / eps, 1 / mu_0, se / eps, sm / mu_0, np.sqrt(mu_0 / eps))
    )
    walls = {}
    if magnetic_symmetry:
        walls.update({(j, j + 1): "pmc" for j in range(ny)})
    if resistance is not None:
        edges, counts = np.unique(
            np.sort(faces[:, ApertureFEM.pairs].reshape(-1, 2), axis=1), axis=0, return_counts=True
        )
        walls = {tuple(edge): resistance for edge in edges[counts == 1]}
    return ApertureFEM(
        points,
        faces,
        medium,
        Simplex(order, 2).nodes,
        order=order,
        wall_impedances=walls,
        frequency_tensors=tensors,
    )


@pytest.mark.parametrize("wall", [None, "pmc", 0.37], ids=["pec", "pmc", "impedance"])
def test_sheet_between_two_guides_has_independent_traces(wall):
    """A dividing wall must reproduce the two independently meshed half-guides."""
    # Each square is split into two triangles. Its interior wall has a
    # midpoint, so both nodal and edge continuity across the wall are tested.
    points = np.array([(x, y) for x in range(3) for y in range(3)]) * 0.01
    left = np.array([[0, 3, 1], [1, 3, 4], [1, 4, 2], [2, 4, 5]])
    both = np.vstack((left, left + 3))
    medium = np.tile([1 / epsilon_0, 1 / mu_0, 0, 0, np.sqrt(mu_0 / epsilon_0)], (8, 1))
    bary = Simplex(2, 2).nodes
    walls = {(3, 4): wall, (4, 5): wall}
    fem = ApertureFEM(points, both, medium, bary, order=2, wall_impedances=walls)
    coupled = fem._pencil(12e9)[:2]
    groups = []
    for part, offset in [(slice(0, 4), 0), (slice(4, 8), 3)]:
        laws = {(a - offset, b - offset): law for (a, b), law in walls.items()}
        half = ApertureFEM(
            points[offset:offset + 6], left, medium[part], bary, order=2, wall_impedances=laws
        )
        indices = np.empty(half.ndof, int)
        indices[half.et] = fem.et[part]
        indices[half.ne + half.ez] = fem.ne + fem.ez[part]
        group = np.searchsorted(fem.free, indices[half.free])
        np.testing.assert_array_equal(fem.free[group], indices[half.free])
        groups.append(group)
        for whole, reference in zip(coupled, half._pencil(12e9)[:2]):
            np.testing.assert_allclose(whole[group][:, group].toarray(), reference.toarray(), atol=1e-11)
    np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(len(fem.free)))


def test_magnetic_rim_is_half_of_a_double_width_guide():
    # At 5 GHz the full-width TE10 propagates. Replacing the plane of
    # magnetic symmetry by a conductor puts the mode below cutoff.
    fem = rectangle(6, 3, order=2, magnetic_symmetry=True)
    frame = fem.solve(5e9, 3)
    reference = np.sqrt((2 * np.pi * 5e9 / c) ** 2 - (np.pi / (2 * 0.02286)) ** 2)
    np.testing.assert_allclose(frame.beta[0], reference, rtol=5e-6)


@pytest.mark.parametrize("order,tolerance", [(1, 1e-3), (2, 5e-6), (3, 1e-8), (4, 1e-11)])
def test_fixed_mesh_wr90_order_convergence(order, tolerance):
    fem = rectangle(6, 3, order=order)
    frame = fem.solve(10e9, 3)
    reference = np.sqrt((2 * np.pi * 10e9 / c) ** 2 - (np.pi / 0.02286) ** 2)
    np.testing.assert_allclose(frame.beta[0], reference, rtol=tolerance)
    assert np.max(frame.residual) < 1e-7


@pytest.mark.parametrize("order", [2, 3, 4])
def test_impedance_edge_orientation(order):
    # A local vertex permutation must reverse both tangential sign and
    # Bernstein control order, including the axial impedance edge.
    fem = rectangle(4, 2, order=order, resistance=0.02)
    xy = np.empty((fem.tri.max() + 1, 2))
    xy[fem.tri] = fem.port_xy[:, np.argmax(fem.bary, axis=0)] * fem.length
    t = fem.tri.copy()
    t[::2] = t[::2, ::-1]
    edges, counts = np.unique(
        np.sort(t[:, fem.pairs].reshape(-1, 2), axis=1), axis=0, return_counts=True
    )
    other = ApertureFEM(
        xy,
        t,
        fem.medium,
        fem.bary,
        order=order,
        wall_impedances={tuple(edge): 0.02 for edge in edges[counts == 1]},
    )
    expected = fem.solve(10e9, 2).beta[0]
    assert expected.imag < 0
    np.testing.assert_allclose(other.solve(10e9, 2).beta[0], expected, rtol=1e-10)


def test_impedance_guide_attenuation_matches_perturbation():
    # First-order TE10 conductor attenuation from integrated magnetic wall current.
    a, b, frequency, resistance = 0.02286, 0.01016, 10e9, 0.12
    omega = 2 * np.pi * frequency
    k0, kc = omega / c, np.pi / a
    beta = np.sqrt(k0**2 - kc**2)
    expected = resistance * (a * k0**2 + 2 * b * kc**2) / (a * b * beta * omega * mu_0)
    mode = rectangle(12, 7, resistance=resistance).solve(frequency, 2)
    np.testing.assert_allclose(-mode.beta[0].imag, expected, rtol=0.025)


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the Gmsh mesher")
def test_copper_virtual_guide_exports_attenuating_te10(tmp_path):
    """Fit the conductor, extend its rim, then export the assembled FEM mode."""
    width, height, frequency = 0.02286, 0.01016, 10e9
    geo = tmp_path / "copper.geo"
    geo.write_text(
        'SetFactory("OpenCASCADE");\nBox(1)={0,0,0,22.86,10.16,12};\n'
        's()=Boundary{Volume{1};};\nPhysical Volume("free_space")={1};\n'
        'Physical Surface("copper")={s()};\n'
    )
    region = g.DGTDDomain()
    region.add(g.GmshGeometry(geo, length_scale=1e-3))
    region.add(g.DGTDMesh("fine", max_frequency=frequency, max_size=0.0024))
    region.add(
        g.SurfaceImpedance(
            id="copper", preset="copper", fit_frequency_range=(8e9, 12e9), fit_order=4
        )
    )
    region.add(g.EigenmodeBand(id="band", fmin=frequency, fmax=frequency, points=1))
    region.add(
        g.EigenmodePort(
            port=1, direction="+", modes=(1,), p1=(0, 0, 0), p2=(width, height, 0),
            matched={"length_cells": 10, "pml_cells": 4, "source_clearance_cells": 2},
        )
    )
    region.add(g.EigenmodeFieldOutput(filename="copper", ports=(1,)))
    scene = g.Scene()
    scene.add(g.TimeWindow(iterations=4))
    scene.add(region)
    g.run(
        scenes=[scene],
        geometry_only=True,
        outputfile=tmp_path / "copper",
        cpu_precision="double",
        hide_progress_bars=True,
        log_level=40,
    )
    # The virtual guide extends below z=0 and adds a PEC cap only in the solver.
    with h5py.File(tmp_path / "copper.dgtd.vtkhdf") as preview:
        grid = preview["VTKHDF"]
        assert grid["Points"][:, 2].min() >= -1e-12
        assert grid["Connectivity"][:].max() < len(grid["Points"])
        assert grid["FieldData/geometry_tag_names"].asstr()[:].tolist() == ["free_space", "copper"]
    omega = 2 * np.pi * frequency
    k0, kc = omega / c, np.pi / width
    beta = np.sqrt(k0**2 - kc**2)
    # Surface resistance of bulk copper at 293 K and first-order TE10 conductor loss.
    rs = np.sqrt(omega * mu_0 * 1.676e-8 / 2)
    alpha = rs * (width * k0**2 + 2 * height * kc**2) / (width * height * beta * omega * mu_0)
    with h5py.File(tmp_path / "copper.modes.h5") as modes:
        assert modes["ports/1"].attrs["CrossSectionFEMOrder"] == 2
        measured = modes["ports/1/beta_rad_per_m"][0, 0]
        np.testing.assert_allclose(measured.real, beta, rtol=0.02)
        np.testing.assert_allclose(-measured.imag, alpha, rtol=0.05)


def test_anisotropic_rectangular_guide_te10():
    def tensors(frequency):
        return (
            np.tile(epsilon_0 * np.array([1, 2.6, 1.4]), (4 * 10 * 6, 1)),
            np.tile(mu_0 * np.array([1.1, 1, 1.2]), (4 * 10 * 6, 1)),
        )

    frequency = 10e9
    beta = np.sqrt(1.1 * (2.6 * (2 * np.pi * frequency / c) ** 2 - (np.pi / 0.02286) ** 2 / 1.2))
    mode = rectangle(10, 6, tensors=tensors).solve(frequency, 2)
    np.testing.assert_allclose(mode.beta[0], beta, rtol=0.003)


def test_declared_polarization_tracks_y_minus_x_and_refuses_split_modes():
    fem = rectangle(6, 6, square=True)
    last = None
    for hz in (10e9, 12e9):
        last = fem.track(fem.solve(hz, 3), last, degenerate=(1, 2), mode_polarizations="y")
        moments = np.einsum("mfqd,f->md", last.electric[:2], fem.area)
        moments /= np.linalg.norm(moments, axis=1, keepdims=True)
        np.testing.assert_allclose(moments, [[0, 1], [-1, 0]], atol=1e-10)
    rectangular = rectangle(6, 5)
    with pytest.raises(ValueError, match="spectrally resolved"):
        rectangular.track(rectangular.solve(10e9, 3), degenerate=(1, 2), mode_polarizations="y")


@pytest.mark.parametrize("lossy", [False, True])
def test_wr90_propagation_constant_and_modal_impedance(lossy):
    fem = rectangle(10, 6, lossy=lossy)
    omega = 2 * np.pi * 10e9
    eps = epsilon_0 - 1j * (0.08 if lossy else 0) / omega
    mu = mu_0 - 1j * (400.0 if lossy else 0) / omega
    beta = np.sqrt(omega**2 * eps * mu - (np.pi / 0.02286) ** 2)
    frame = fem.solve(10e9, 2)
    np.testing.assert_allclose(frame.beta[0], beta, rtol=0.003)
    assert frame.beta[1].imag < 0
    mass = (fem.area * fem.length**2)[:, None, None] * (1 + np.eye(3)) / 12
    _, _, _, _, z, power = _power_and_duals(frame.electric, frame.magnetic, mass)
    np.testing.assert_allclose(z[0], omega * mu / beta, rtol=0.003)
    assert power[0] == (not lossy)


def test_degenerate_square_guide_tracks_rotated_nonorthogonal_pair():
    fem = rectangle(6, 6, square=True)
    reference = fem.track(fem.solve(10e9, 3))
    assert abs(reference.beta[0] / reference.beta[1] - 1) < 1e-8
    change = np.array([[1 + 1j, -0.3], [0.5j, 1.7 - 0.1j]])

    def rotate(x):
        out = x.copy()
        out[:2] = np.einsum("ifqd,ij->jfqd", x[:2], change)
        return out

    candidate = replace(
        reference,
        electric=rotate(reference.electric),
        magnetic=rotate(reference.magnetic),
        longitudinal_e=rotate(reference.longitudinal_e),
        longitudinal_h=rotate(reference.longitudinal_h),
    )
    aligned = fem.track(candidate, reference)
    np.testing.assert_allclose(aligned.overlap, 1, atol=1e-10)
    np.testing.assert_allclose(aligned.electric, reference.electric, atol=1e-10)
    np.testing.assert_allclose(aligned.magnetic, reference.magnetic, atol=1e-12)


def test_quadrature_launch_keeps_signed_complex_phase():
    dt = 0.001
    t = dt * np.arange(1000)
    envelope = np.exp(-(((t - 0.5) / 0.09) ** 2))
    carrier = np.exp(2j * np.pi * 32 * t)
    profiles = np.array([[1 + 0j, -1j, 0.3 + 0.65j]])
    signals = list(_drive_signals(envelope * carrier.real, dt, [32.0], profiles))
    np.testing.assert_allclose(signals, (profiles.T * envelope * carrier).real, atol=1e-10)


def _second_mode_guide(virtual, *, square=False, conductivity=0.08, strip=False):
    from gprMax.dgtd.virtual_guide import attach_virtual_guides

    a, b = 0.02286, 0.02286 if square else 0.01016
    axes = [np.linspace(0, a, 9), np.linspace(0, b, 9 if square else 5), [0, 0.02, 0.025, 0.03, 0.05]]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    ids = np.arange(points.size // 3).reshape(points.shape[:-1])
    base = np.indices(tuple(np.array(ids.shape) - 1)).reshape(3, -1).T
    tets = []
    for order in permutations(range(3)):
        path = np.vstack((np.zeros(3, int), np.cumsum(np.eye(3, dtype=int)[list(order)], axis=0)))
        tets.extend(ids[tuple((base[:, None] + path).transpose(2, 0, 1))])
    tets = np.asarray(tets)
    faces, counts = np.unique(
        np.sort(np.concatenate([np.delete(tets, i, axis=1) for i in range(4)])),
        axis=0,
        return_counts=True,
    )
    exterior = faces[counts == 1]
    if strip:
        # A zero-thickness, isolated PEC strip along z in a closed, air-filled guide.
        xyz = points.reshape(-1, 3)[faces]
        on_strip = (xyz[:, :, 1] == b / 2) & (xyz[:, :, 0] >= a / 4) & (xyz[:, :, 0] <= 3 * a / 4)
        exterior = np.vstack((exterior, faces[on_strip.all(axis=1)]))
    mesh = dict(
        vertices=points.reshape(-1, 3),
        tet=tets,
        tri=exterior,
        tet_names=["fill"],
        tri_names=["pec"],
        tet_group=np.zeros(len(tets), int),
        tri_group=np.zeros(len(exterior), int),
    )
    fill = Material(0, "fill")
    fill.se = conductivity
    spec = SimpleNamespace(order=2, materials={}, boundaries={}, courant=0.7)
    options = (
        {"matched": {"length_cells": 14, "pml_cells": 7, "source_clearance_cells": 3}}
        if virtual else {"matched": False, "launch_offset": 0.005}
    )
    port = g.EigenmodePort(
        port=1, direction="+", modes=2, p1=(0, 0, 0.03), p2=(a, b, 0.03), **options
    )
    objects = [port]
    attach_virtual_guides(mesh, spec, objects)
    op = DGOperator(mesh, spec, [fill], {}, epsilon_0, mu_0)
    return op, objects, fill, a, b


@pytest.mark.parametrize(("virtual", "verification"), [(False, "fast"), (True, "fast"), (True, "full")])
def test_isolated_sheet_carries_tem_below_empty_guide_cutoff(virtual, verification, tmp_path):
    """An air stripline has beta = omega/c, independently of the strip width."""
    op, objects, _, a, b = _second_mode_guide(virtual, conductivity=0, strip=True)
    if virtual:
        # Four strip edges, each swept into two wall triangles per layer.
        guide = op.virtual_guides[1]
        cells, faces = np.nonzero(op.plus[guide.elements, :, 0] == -1)
        vertices = np.array([np.delete(np.arange(4), i) for i in range(4)])
        xyz = op.vertices[op.tets[guide.elements[cells, None], vertices[faces]]]
        assert np.sum(np.all(xyz[:, :, 1] == b / 2, axis=1)) == 2 * 2 * 4 * guide.length
    freq = 3e9
    assert freq < c / (2 * a)
    band = g.EigenmodeBand(id="test", fmin=freq, fmax=freq, points=1)
    port = g.EigenmodePort(**dict(objects[0].kwargs, modes=(1,), verification=verification))
    export_port_fields([band, port, g.EigenmodeFieldOutput("strip", (1,))], op, 1 / (16 * freq), tmp_path / "run.h5")
    with h5py.File(tmp_path / "strip.modes.h5") as h:
        fields = h["ports/1"]
        if verification == "full":
            # The refined mesh resolves the edge singularity differently, but
            # its propagation constant must remain exactly that of air.
            assert fields["verification/mesh_beta_drift"][0, 0] < 1e-8
        else:
            assert fields["power_wave_valid"][0, 0]
        np.testing.assert_allclose(fields["neff"][0, 0], 1, rtol=1e-8)
        assert np.max(np.abs(fields["fields/Ez/values"][:])) < 1e-7 * np.max(abs(fields["fields/Ey/values"][:]))


def test_export_polarization_uses_physical_aperture_and_verified_fields(tmp_path):
    freq = 14.5e9
    band = g.EigenmodeBand(id="test", fmin=freq, fmax=freq, points=1)

    def export(square):
        op, objects, *_ = _second_mode_guide(False, square=square)
        port = g.EigenmodePort(**objects[0].kwargs, mode_polarizations="y")
        export_port_fields(
            [band, port, g.EigenmodeFieldOutput("basis", (1,))], op, 1 / (16 * freq), tmp_path / "run.h5"
        )
        return op.ref.triangle.mass.sum(axis=0)

    with pytest.raises(ValueError, match="mode_polarizations.*C2v"):
        export(False)
    weights = export(True)
    with h5py.File(tmp_path / "basis.modes.h5") as h:
        fields = h["ports/1"]
        assert fields["modal_basis/aperture_symmetry_group"].asstr()[0] == "C4v"
        assert fields["modal_basis/mesh_symmetry_group"].asstr()[0] == "C2v"
        # All triangles have equal area. Integrate the exported traces to
        # check the requested +y, -x axes on this slightly split TE pair.
        moments = np.array(
            [fields[f"fields/E{axis}/values"][0].sum(axis=1) @ weights for axis in "xy"]
        )
        moments /= np.linalg.norm(moments, axis=0)
        np.testing.assert_allclose(moments.T, [[0, 1], [-1, 0]], atol=1e-5)


@pytest.mark.parametrize("virtual", (False, True))
def test_second_mode_port_reference_and_network_column(tmp_path, virtual):
    from gprMax.dgtd.lts import ab_step_limits, rk_step_limit
    from gprMax.dgtd.vector_port import backing_profile

    op, objects, fill, a, b = _second_mode_guide(virtual)
    port, freq = objects[0], 14.5e9
    if not virtual:
        # An ordinary domain absorber still limits the step independently of the port.
        from gprMax.dgtd.native_pml import NativePML

        thickness = 1e-5
        layer = NativePML(op, [0, 0, thickness, 0, 0, 0])
        dt_cap = min(rk_step_limit(op, objects), layer.dt_limit)
        expected = thickness * np.sqrt(epsilon_0 * mu_0) / (-2 * np.log(1e-6))
        assert dt_cap < op.dt_limit
        np.testing.assert_allclose(dt_cap, expected, atol=0)
        np.testing.assert_allclose(ab_step_limits(op, objects, layer).min(), 0.35 * expected, atol=0)
    signal = SimpleNamespace(freq=freq, calculate_value=lambda t, dt: np.cos(2 * np.pi * freq * t))
    band = g.EigenmodeBand(id="test", fmin=freq, fmax=freq, points=1)
    drive = g.EigenmodeExcitation(port=1, mode=2, waveform="tone")
    steps, dt = 128, 1 / (16 * freq)
    state = np.zeros(op.size)
    rhs = np.zeros_like(state)
    ports = NativePorts(
        [band, *objects, drive],
        op,
        OpenMP(1),
        state,
        rhs,
        dt,
        steps,
        {"tone": signal},
        integration_dt=op.dt_limit,
    )
    peak, fast = backing_profile(op, objects)
    np.testing.assert_array_equal(peak, ports.modal[0].pml.peak)
    assert fast[peak > 0].all() and fast[ports.modal[0].elements].all()
    export_port_fields(
        [band, port, g.EigenmodeFieldOutput("basis", (1,))], op, dt, tmp_path / "run.h5"
    )
    with h5py.File(tmp_path / "basis.modes.h5") as h:
        fields = h["ports/1"]
        assert fields.attrs["CrossSectionFEMOrder"] == 2
        assert fields.attrs["CrossSectionElement"] == "Nedelec-2 / P2"
        np.testing.assert_allclose(
            fields["modal_basis/native_beta_rad_per_m"][0, :2], fields["beta_rad_per_m"][0]
        )
        np.testing.assert_array_equal(fields["mode_indices"], [1, 2])
        exported = fields["fields/Ey/values"][:]
        assert exported.shape == (1, 2, len(fields["triangles"]), op.nf)
        assert np.isfinite(exported).all() and np.any(exported[0, 1])
        np.testing.assert_allclose(fields["beta_rad_per_m"][0], ports.modal[0].beta[:, 0])
    omega = 2 * np.pi * freq
    beta = np.sqrt(omega**2 * mu_0 * (epsilon_0 - 1j * fill.se / omega) - (2 * np.pi / a) ** 2)
    shape = np.sin(2 * np.pi * (op.ref.nodes @ op.xyz)[..., 0] / a)
    reflected = 0.25 + 0.2j
    u = state.reshape(op.k, op.n, 6)
    ports.stage(5 * dt)
    assert np.any(rhs)
    for j in range(steps):
        phase = np.exp(1j * omega * j * dt)
        u[..., 1] = shape * ((1 + reflected) * phase).real
        u[..., 3] = -shape * ((1 - reflected) * phase * beta / (omega * mu_0)).real
        ports.sample(j, j * dt)
    with h5py.File(tmp_path / "port.h5", "w") as h5:
        ports.write_hdf5(h5)
        output = h5["eigenmode_ports/port1"]
        assert output.attrs["CrossSectionFEMOrder"] == 2
        basis = output["modal_basis"]
        assert basis["aperture_symmetry_group"].asstr()[0] == "C2v"
        assert basis["mesh_symmetry_group"].asstr()[0] == "C2"
        assert basis["mirror_parity"].shape == basis["angular_index"].shape == basis["native_residual"].shape
        np.testing.assert_allclose(basis["mirror_point_m"][0], [a / 2, b / 2])
        assert basis["native_from_channel"].shape[0] == 1
        assert np.max(output["modal_basis/native_residual"][:]) < 1e-7
        if virtual:
            assert output.attrs["Termination"] == "Matched"
            spacing = output.attrs["AxialSpacing_m"]
            np.testing.assert_allclose(output.attrs["PMLThickness_m"], 7 * spacing)
            np.testing.assert_allclose(output.attrs["LaunchOffset_m"], 4 * spacing)
        else:
            assert output.attrs["Termination"] == "Domain boundary"
            assert output.attrs["PMLThickness_m"] == 0
        assert output.attrs["ExcitationMode"] == 2
        assert output["S"].shape == (2, 1) and output["coefficient_valid_S"][:].all()
        assert not output["power_wave_valid_S"][:].any()
        np.testing.assert_allclose(output["S"][1, 0], reflected, atol=0.035)
        assert abs(output["S"][0, 0]) < 0.03


def _modal_transient(backend, path, op, objects, method):
    """Use the same tone, mesh, and record length for all three clocks."""
    from gprMax.dgtd.lts import ab_step_limits
    from gprMax.dgtd.native_pml import NativePML
    from gprMax.dgtd.standalone import _advance

    freq = 14.5e9
    h = ab_step_limits(op, objects).min() / 2
    band = g.EigenmodeBand(id="band", fmin=freq, fmax=freq, points=1)
    drive = g.EigenmodeExcitation(port=1, mode=2, waveform="tone")
    signal = SimpleNamespace(
        ID="tone", freq=freq, calculate_value=lambda t, dt: np.sin(2 * np.pi * freq * t)
    )
    stride = 2 if method == "lts-ab3" else 1
    plan = None
    if method != "rk4":
        # Start with all slow elements to exercise the port's tier assignment.
        plan = SimpleNamespace(dt=h, steps=stride, strides=np.full(op.k, stride, np.uint8))
    medium = SimpleNamespace(
        dt=stride * h,
        iterations=1 + 512 // stride,
        waveforms=[signal],
        ab=plan,
        rcs_incident_floor_db=-40,
    )
    with h5py.File(path, "w") as h5:
        dg = h5.create_group("dgtd")
        _advance(backend, op, medium, [band, *objects, drive], NativePML(op, np.zeros(6)), h5)
        if stride == 2:
            assert set(dg["element_time_stride"][:]) == {1, 2}
        assert np.isfinite(h5["eigenmode_ports/port1/S"][:]).all()
        return dg["final_fields"][:]


@pytest.mark.parametrize("virtual", [False, True])
def test_modal_ab_integrates_drive_and_backing(tmp_path, virtual):
    op, objects, *_ = _second_mode_guide(virtual)
    reference = _modal_transient(OpenMP(1), tmp_path / "rk.h5", op, objects, "rk4")
    assert np.linalg.norm(reference) > 0
    for method in ("ab3", "lts-ab3"):
        result = _modal_transient(OpenMP(1), tmp_path / (method + ".h5"), op, objects, method)
        assert np.linalg.norm(result - reference) / np.linalg.norm(reference) < 2e-3


@pytest.mark.gpu
def test_modal_lts_cuda(tmp_path, gpu_device, monkeypatch):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    import gprMax.config as config
    from gprMax.dgtd.backends import CUDA

    op, objects, *_ = _second_mode_guide(True)
    reference = _modal_transient(OpenMP(1), tmp_path / "cpu.h5", op, objects, "lts-ab3")
    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    context = driver.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(
            gpuarray=gpuarray, Ex=np.empty(1), dgtd_geometry=SimpleNamespace(op=op)
        )
        backend = CUDA(SimpleNamespace(grid=grid, source_module=SourceModule))
        result = _modal_transient(backend, tmp_path / "gpu.h5", op, objects, "lts-ab3")
        np.testing.assert_allclose(result, reference, atol=1e-10 * abs(reference).max(), rtol=1e-9)
    finally:
        context.pop()
        context.detach()


def test_partially_loaded_guide_and_complex_reciprocal_projection():
    fem = rectangle(10, 6, loaded=True, lossy=True)
    f = 14e9
    frame = fem.track(fem.solve(f, 3))
    assert np.all((frame.beta.real > 0) & (frame.beta.imag < 0))
    assert frame.beta[0].real < 2 * np.pi * f * np.sqrt(2.45) / c
    # For a slab filling half the width, the fundamental has only Ey. Match
    # Ey and its normal derivative across the dielectric interface.
    omega = 2 * np.pi * f
    k2 = omega**2 * (mu_0 - 400j / omega) * (epsilon_0 * np.array([2.45, 1]) - 0.08j / omega)

    def dispersion(x):
        q = np.sqrt(k2 - complex(*x) ** 2)
        value = np.sum(q / np.tan(q * 0.02286 / 2))
        return [value.real, value.imag]

    # Start at the first half-sinusoid of the more strongly guiding slab.
    estimate = np.sqrt(k2[0] - (np.pi / (0.75 * 0.02286)) ** 2)
    reference = root(dispersion, [estimate.real, estimate.imag])
    assert reference.success
    np.testing.assert_allclose(frame.beta[0], complex(*reference.x), rtol=0.003)
    # Higher modes of the asymmetric section have both axial components.
    assert any(
        np.linalg.norm(ez) > 0.01 and np.linalg.norm(hz) > 1e-5
        for ez, hz in zip(frame.longitudinal_e, frame.longitudinal_h)
    )
    mass = (fem.area * fem.length**2)[:, None, None] * (1 + np.eye(3)) / 12
    E, H, dual_h, dual_e, _, _ = _power_and_duals(frame.electric, frame.magnetic, mass)
    a, b = np.array([1 + 0.2j, 0.4j, 0.21]), np.array([0.3j, 0.06, -0.12j])
    e = np.einsum("m,mfqd->fqd", a + b, E)
    h = np.einsum("m,mfqd->fqd", a - b, H)
    v = np.einsum("fqd,mfqd->m", e, mass @ dual_h)
    i = np.einsum("fqd,mfqd->m", h, mass @ dual_e)
    np.testing.assert_allclose((v + i) / 2, a, atol=1e-11)
    np.testing.assert_allclose((v - i) / 2, b, atol=1e-11)
