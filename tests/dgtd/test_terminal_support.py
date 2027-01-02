"""Physical support, incident waves and reciprocity of native DG terminals."""

from dataclasses import replace
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.current_loop import segment_weights
from gprMax.dgtd.native_ports import NativePorts
from gprMax.dgtd.operator2d import DGOperator2D
from gprMax.dgtd.reference import Simplex
from gprMax.dgtd.segment_intersections import _face_cuts
from gprMax.dgtd.terminal import _segment, terminal_bounds, terminal_metadata
from gprMax.dgtd.voltage2d import VoltageTerminals
from gprMax.materials import Material
from tests.dgtd.test_dgtd_native_ports import _box
from tests.dgtd.test_standalone2d import _pair


@pytest.mark.parametrize("invariant", [-np.inf, np.inf])
def test_planar_terminal_reports_physical_plane(invariant):
    op = _pair("TE", "rk4")
    op.spec = replace(op.spec, bounds=((0, 0, 0.22), (1, 1, np.inf)))
    source = g.VoltageSource(
        p1=(0.25, 0.25, invariant), polarisation="x", resistance=50, waveform_id="w"
    )
    point = (0.25, 0.25, 0.22)
    np.testing.assert_array_equal(terminal_metadata(op, source)["Position"], point)
    np.testing.assert_array_equal(terminal_bounds(op, source), [point])


@pytest.mark.parametrize("planar", [False, True])
def test_segment_overlap_and_independent_constraints(planar):
    op = _pair("TE", "rk4") if planar else _box()
    z = 0 if planar else 0.22
    waves = {"src": SimpleNamespace(calculate_value=lambda t, dt: 1.0)}

    def build(x, y, hard=False):
        objects = [
            g.VoltageSource(
                p1=(0.12, 0.15, z), p2=(0.22, 0.15, z),
                resistance=0 if hard else 50, waveform_id="src", id="a",
            ),
            g.VoltageSource(
                p1=(x, y, z), p2=(0.12, y, z), resistance=50, waveform_id="src", id="b"
            ),
        ]
        if planar:
            return VoltageTerminals(op, objects, waves, 0.001, 10)
        return NativePorts(
            objects, op, OpenMP(1), np.zeros(op.size), np.zeros(op.size), 0.001, 10, waves,
        )

    for end in (0.22, 0.19):
        with pytest.raises(ValueError, match="Overlapping"):
            build(end, 0.15)
    assert build(0.22, 0.20)
    with pytest.raises(ValueError, match="own gap"):
        build(0.22, 0.20, hard=True)


def test_planar_parallel_resistors_use_one_exact_relaxation():
    op = _pair("TE", "rk4")
    waves = {"a": SimpleNamespace(calculate_value=lambda t, dt: 1.0),
             "b": SimpleNamespace(calculate_value=lambda t, dt: -2.0)}
    branches = [
        g.VoltageSource((0.52, 0.2, 0), "x", r, key, id=key)
        for r, key in ((10, "a"), (5, "b"))
    ]
    results = []
    for objects in (branches, branches[::-1]):
        terminals = VoltageTerminals(op, objects, waves, 0.01, 10)
        state = np.zeros(op.size)
        terminals.bind(OpenMP(1), state, np.zeros_like(state), 0.01)
        terminals.relax(0.0025)
        p = terminals.bound[0]
        # Two parallel branches have conductance 0.3 S and open-circuit voltage -1 V.
        voltage = np.expm1(-0.005 * p.beta * 0.3)
        np.testing.assert_allclose(p.voltage_row @ state, voltage, rtol=1e-12)
        results.append(state)
    np.testing.assert_allclose(*results, rtol=1e-12)


@pytest.mark.parametrize("amplitude", [0.0, 1e-11])
@pytest.mark.parametrize("kind", [g.VoltageSource, g.TransmissionLine])
def test_independent_signal_cannot_manufacture_incident_wave(tmp_path, kind, amplitude):
    op, count, dt = _box(), 64, 0.025
    obj = kind(gap="gap", polarisation="x", resistance=1200, waveform_id="src")
    wave = SimpleNamespace(calculate_value=lambda t, h: amplitude * np.cos(6 * t))
    state = np.zeros(op.size)
    ports = NativePorts([obj], op, OpenMP(1), state, np.zeros_like(state), dt, count, {"src": wave})
    for i in range(count):
        state[::6] = 1000 * np.sin(i * 0.3)
        ports.sample(i, i * dt)
    with h5py.File(tmp_path / "incident.h5", "w") as h:
        ports.write_hdf5(h)
        group = h["ports/port1" if kind is g.VoltageSource else "tls/tl1"]
        scale = 0.5 if kind is g.VoltageSource else 1.0
        reference = dt * np.fft.rfft(group["Vgenerator"][:] * scale)
        np.testing.assert_array_equal(group["Vincident_spectrum"], reference[:len(group["frequency"])])
        if not amplitude:
            assert not group["valid_S11"][:].any()
            assert np.isnan(group["S11"][:]).all()


@pytest.mark.parametrize("order", [2, 3])
def test_mapped_edge_excursion(order):
    # On the shared edge y = .58 - .32*(x-.5)^2. A path can enter and
    # leave one element between two probes with identical ownership.
    initial = _pair("TE", "rk4")
    mesh = initial.mesh
    mesh.geometry_order = order
    mesh.bary = Simplex(order, 2).nodes
    corners = np.array([[0.5, 0.0], [1.0, 0.5], [0.0, 0.5], [0.5, 1.0]])
    nodes = mesh.bary @ corners[mesh.tri]
    nodes[0, :, 1] += 0.32 * mesh.bary[:, 1] * mesh.bary[:, 2]
    nodes[1, :, 1] += 0.32 * mesh.bary[:, 0] * mesh.bary[:, 1]
    mesh.tri_nodes = 4 + np.arange(2 * len(mesh.bary)).reshape(2, -1)
    mesh.points = np.vstack((corners, nodes.reshape(-1, 2)))
    op = DGOperator2D(
        mesh, replace(initial.spec, geometry_order=order), [Material(0, "free_space")], {}, 1.0, 1.0
    )
    y = 0.58 - 0.32 * 0.003**2
    a, b = np.array([0.2, y, 0.0]), np.array([0.81, y, 0.0])
    for start, end, sign in [(a, b, 1), (b, a, -1)]:
        gap = _segment(op, SimpleNamespace(point=start, p2=end), True, 0)
        assert gap.measure[gap.cells == 0].sum() == pytest.approx(-sign * 0.006, abs=1e-11)
        cells, weights = segment_weights(op, None, None, start, end)
        leg = (end[0] - start[0]) * weights[cells[:, 0] == 0].sum()
        assert leg == pytest.approx(sign * 0.006, abs=1e-11)


@pytest.mark.parametrize("order", [2, 3])
def test_rotated_face_two_nearby_crossings(order):
    face = Simplex(order, 2)
    x = face.nodes[:, 1]
    z = face.nodes[:, 2] - 0.1
    y = (x - 0.5)**2 - 0.003**2
    nodes = np.column_stack([x, y + z, y - z])
    cuts = np.array(_face_cuts(face, nodes, 1e-12))
    for hit in (0.497, 0.503):
        assert np.min(abs(cuts - hit)) < 1e-11
    assert np.max(abs(abs(cuts - 0.5) - 0.003)) < 1e-11
