"""Native DG terminal work and network loads, including GPU transfers."""

from itertools import permutations, product
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.native_ports import NativePorts
from gprMax.dgtd.operator import DGOperator
from gprMax.materials import Material


def _box():
    verts = np.array(list(product((0, 2.0), (0, 1.0), (0, 1.0))))
    tets = np.array([[0, a, a + b, 7] for a, b, c in permutations((1, 2, 4))])
    faces, counts = np.unique(
        np.sort(np.array([np.delete(k, n) for k in tets for n in range(4)])),
        axis=0,
        return_counts=True,
    )
    exterior = faces[counts == 1]
    mesh = dict(
        vertices=verts,
        tet=tets,
        tet_names=np.array(["gap"]),
        tet_group=np.zeros(6, int),
        tri=exterior,
        tri_names=np.array(["pec"]),
        tri_group=np.zeros(len(exterior), int),
    )
    spec = SimpleNamespace(order=2, materials={"gap": "air"}, boundaries={}, courant=0.7)
    return DGOperator(mesh, spec, [Material(0, "air")], {}, 1.0, 1.0)


def _copy(buffer, values):
    if hasattr(buffer, "set"):
        buffer.set(values)
    else:
        buffer[:] = values


def _check_ports(backend, tmp_path):
    op = _box()
    dt, steps = 0.025, 200
    freq = 0.4
    source = SimpleNamespace(calculate_value=lambda t, dt: np.cos(2 * np.pi * freq * t))
    state, rhs = backend.zeros(op.size), backend.zeros(op.size)
    u = np.zeros((op.k, op.n, 6))
    for constructor, resistance in [
        (gprMax.VoltageSource, 6.0),
        (gprMax.TransmissionLine, 6.0),
        (gprMax.VoltageSource, 0.0),
    ]:
        source_obj = constructor(
            gap="gap", polarisation="x", waveform_id="src", resistance=resistance
        )
        _copy(state, np.zeros(op.size))
        _copy(rhs, np.zeros(op.size))
        term = NativePorts([source_obj], op, backend, state, rhs, dt, steps, {"src": source})
        # Prescribe uniform terminal voltage V=1.5 or V=1 for the hard source.
        u.fill(0.0)
        voltage = 1.5 if resistance else 1.0
        u[:, :, 0] = -voltage / 2
        _copy(state, u.flatten())
        if not resistance:
            u[:, :, 0] = -0.5  # Free evolution would produce dV/dt=1.
            _copy(rhs, u.flatten())
        term.sample(0, 0.0)
        term.stage(0.0)
        slope = rhs.get() if hasattr(rhs, "get") else rhs
        slope = slope.reshape(op.k, op.n, 6)
        total_current = ((2 if constructor is gprMax.TransmissionLine else 1) - voltage) / 6
        expected = -total_current if resistance else 0.0
        np.testing.assert_allclose(slope[:, :, 0], expected, atol=3e-5)
        np.testing.assert_allclose(term.lumped[0].projection.read()[0, 0], voltage)
        with h5py.File(tmp_path / "terminal.h5", "w") as data:
            term.write_hdf5(data)
            output = data["tls/tl1" if constructor is gprMax.TransmissionLine else "ports/port1"]
            assert np.isfinite(output["Itotal"][0])
            assert output.attrs["FeedModel"] == "volume"
            assert output.attrs["FeedArea"] == pytest.approx(1)
            assert output.attrs["GapLength"] == pytest.approx(2)
            np.testing.assert_allclose(output.attrs["P1"], [0, 0.5, 0.5])
            np.testing.assert_allclose(output.attrs["P2"], [2, 0.5, 0.5])
            np.testing.assert_allclose(output.attrs["FeedBounds"], [[0, 0, 0], [2, 1, 1]])
            if constructor is gprMax.VoltageSource:
                np.testing.assert_allclose(source_obj.result.s11, output["S11"][:], equal_nan=True)
        if resistance:
            term.bind_interval_fields(backend, state)
            _copy(rhs, np.zeros(op.size))
            term.interval(0.0, dt)
            slope = rhs.get() if hasattr(rhs, "get") else rhs
            mean = np.sinc(2 * freq * dt)
            current = ((2 if constructor is gprMax.TransmissionLine else 1) * mean - voltage) / 6
            np.testing.assert_allclose(slope.reshape(op.k, op.n, 6)[:, :, 0], -current, atol=1e-9)


def test_native_dg_ports_openmp(tmp_path):
    _check_ports(OpenMP(1), tmp_path)


@pytest.mark.parametrize(
    "constructor", [gprMax.VoltageSource, gprMax.TransmissionLine, gprMax.NetworkTerminal]
)
def test_directed_terminal_support_and_pilot_inputs(constructor):
    from gprMax.dgtd.geometry import mass_matrices
    from gprMax.dgtd.hp_cache import _inputs
    from gprMax.dgtd.terminal import terminal_metadata, terminal_rows

    op = _box()
    args = (
        dict(network_id="net", id="feed")
        if constructor is gprMax.NetworkTerminal
        else dict(waveform_id="src", resistance=50)
    )
    medium = SimpleNamespace(waveforms=[])
    named = constructor(**args, gap="gap", polarisation="x")
    with pytest.warns(UserWarning, match="overrides p1 and p2"):
        redundant = constructor(**args, gap="gap", polarisation="x", p1=(-3, -4, -5), p2=(1, 3, 4))
    assert _inputs([named], medium) == _inputs([redundant], medium)
    assert _inputs([named], medium) != _inputs(
        [constructor(**args, p1=(1, 0.4, 0.5), polarisation="x")], medium
    )
    np.testing.assert_allclose(terminal_metadata(op, redundant)["Position"], [1, 0.5, 0.5])
    assert len(terminal_rows(op, named)[0]) == 6
    for first, second in zip(terminal_rows(op, named)[2:4], terminal_rows(op, redundant)[2:4]):
        np.testing.assert_array_equal(first.toarray(), second.toarray())
    with pytest.raises(ValueError, match="missing"):
        terminal_rows(op, constructor(**args, gap="missing", polarisation="x"))

    # Integrate a quadratic along each axis. The second path lies on a
    # shared face, where the two traces must contribute only once.
    for axis, a, b in (
        (0, (0, 0.3, 0.55), (2, 0.3, 0.55)),
        (0, (0, 0.55, 0.55), (2, 0.55, 0.55)),
        (1, (0.6, 0, 0.55), (0.6, 1, 0.55)),
        (2, (0.6, 0.55, 0), (0.6, 0.55, 1)),
    ):
        forward = constructor(**args, p1=a, p2=b)
        backward = constructor(**args, p1=b, p2=a)
        assert forward.polarisation == backward.polarisation == "xyz"[axis]
        assert _inputs([forward], medium) != _inputs([backward], medium)
        cells, length, measure, lift, beta = terminal_rows(op, forward)
        assert len(cells) > 1 and length == b[axis] - a[axis]
        fields = np.zeros((op.k, op.n, 6))
        x = (op.ref.nodes @ op.xyz)[..., axis]
        fields[..., axis] = 3 + x + x**2
        exact = -(3 * length + length**2 / 2 + length**3 / 3)
        np.testing.assert_allclose(measure @ fields.ravel(), exact)
        mass = mass_matrices(op, cells)
        rhs = lift.toarray().reshape(fields.shape)[cells, :, axis]
        work = np.einsum("ki,kij,kj->", fields[cells, :, axis], mass, rhs)
        np.testing.assert_allclose(measure @ fields.ravel(), work)
        assert beta > 0
        reverse = terminal_rows(op, backward)
        np.testing.assert_allclose(reverse[2].toarray(), -measure.toarray())
        np.testing.assert_allclose(reverse[3].toarray(), -lift.toarray())
    with pytest.raises(ValueError, match="domain boundary"):
        terminal_rows(op, constructor(**args, p1=(0, 0.3, 0.55), p2=(3, 0.3, 0.55)))


def _check_network(backend, tmp_path):
    """A closed gap driven from a G+C+pole network has a matrix-exponential solution."""
    from scipy.linalg import expm

    from gprMax.dgtd.rk4 import RK_A, RK_B, RK_C

    op = _box()
    source = SimpleNamespace(calculate_value=lambda t, dt: 1.0)
    dt, steps = 0.025, 41
    for name, g, c, p, r in [
        ("resistor", 0.3, 0.0, (), ()),
        ("reactive", 0.1, 0.25, (-2 + 1j, -2 - 1j), (0.4 + 0.1j, 0.4 - 0.1j)),
    ]:
        model = gprMax.RationalNetwork("load", conductance=g, capacitance=c, poles=p, residues=r)
        terminal = gprMax.NetworkTerminal(None, "x", "load", "feed", gap="gap")
        excitation = gprMax.NetworkExcitation("feed", "src")
        output = gprMax.NetworkPort("feed", spectrum_limit="nyquist")
        objects = [model, terminal, excitation, output]
        state, rhs, residual = (backend.zeros(op.size) for _ in range(3))
        step = backend.integrator(state, residual, rhs)
        ports = NativePorts(objects, op, backend, state, rhs, dt, steps, {"src": source})
        for k in range(steps):
            t = k * dt
            ports.sample(k, t)
            if k == steps - 1:
                rhs.fill(0.0)
                ports.stage(t)
                break
            for a, b, s in zip(RK_A, RK_B, RK_C):
                rhs.fill(0.0)
                ports.stage(t + s * dt, a, b, dt)
                step(a, b, dt)
        with h5py.File(tmp_path / f"{name}.h5", "w") as data:
            ports.write_hdf5(data)
            group = data["ports/feed"]
            beta = ports.networks[0].beta
            m = np.zeros((1 + len(p), 1 + len(p)), complex)
            m[0, 0] = -g * beta / (1 + c * beta)
            m[0, 1:] = -beta / (1 + c * beta)
            m[1:, 0], m[1:, 1:] = r, np.diag(p)
            init = np.zeros(len(m))
            init[0] = -1.0
            solution = np.array([expm(m * t) @ init for t in output.result.time])
            expected_v = 1 + solution[:, 0].real
            expected_i = (g * solution[:, 0].real + solution[:, 1:].real.sum(axis=1)) / (
                1 + c * beta
            )
            np.testing.assert_allclose(group["Vtotal"], expected_v, rtol=2e-7, atol=1e-10)
            np.testing.assert_allclose(group["Inetwork"], expected_i, rtol=2e-7, atol=1e-9)
            np.testing.assert_allclose(group["Iterminal_spectrum"], -group["Inetwork_spectrum"][:])
            assert group["valid_S11"][:].any()
        with pytest.raises(ValueError, match="own gap"):
            NativePorts(
                [*objects, gprMax.NetworkTerminal(None, "x", "load", "other", gap="gap")],
                op,
                backend,
                state,
                rhs,
                dt,
                steps,
                {"src": source},
            )


def test_native_network_openmp(tmp_path):
    _check_network(OpenMP(1), tmp_path)


def test_explicit_gap_rates_share_the_wave_step():
    from gprMax.dgtd.lts import ab_step_limits, rk_step_limit

    op = _box()
    # Both loads act on the same two-metre gap, with beta = L² / volume = 2.
    loads = [
        gprMax.VoltageSource(None, "x", 1e-4, "drive", gap="gap"),
        gprMax.TransmissionLine(None, "x", 2e-4, "drive", gap="gap"),
    ]
    rate = 2 / 1e-4 + 2 / 2e-4
    assert rk_step_limit(op, []) == op.dt_limit
    assert rk_step_limit(op, loads) == pytest.approx(1 / (1 / op.dt_limit + rate / 2.5))
    assert np.all(rate * ab_step_limits(op, loads) < 0.5)
    hard = gprMax.VoltageSource(None, "x", 0, "drive", gap="gap")
    np.testing.assert_array_equal(ab_step_limits(op, [hard]), ab_step_limits(op, []))


def _check_verlet_network(backend):
    """Joint midpoint solve against the unsplit gap, Debye and circuit ODE."""
    from scipy.linalg import expm

    from gprMax.dgtd.bulk import BulkMedia
    from gprMax.dgtd.verlet import VerletTerminals
    from gprMax.materials import DispersiveMaterial

    op = _box()
    air, gap = Material(0, "air"), Material(1, "gap")
    m = DispersiveMaterial(2, "debye")
    m.type, m.poles, m.er, m.se, m.deltaer, m.tau = "debye", 1, 2.4, 0.2, [1.1], [0.18]
    gap.directional_materials = (m, air, air)
    mesh = dict(tet_names=["gap"], tet_group=np.zeros(op.k, dtype=int))
    op.bulk = BulkMedia(mesh, SimpleNamespace(materials={}), [gap], 1.0, 1.0)
    op.medium = op.bulk.medium
    source = SimpleNamespace(calculate_value=lambda t, dt: t)
    g, c = 0.3, 0.25
    poles, residues = (-2 + 1j, -2 - 1j), (0.4 + 0.1j, 0.4 - 0.1j)
    objects = [
        gprMax.RationalNetwork("net", conductance=g, capacitance=c, poles=poles, residues=residues),
        gprMax.NetworkTerminal(None, "x", "net", "drive", gap="gap"),
        gprMax.NetworkExcitation("drive", "ramp"),
        gprMax.NetworkPort("drive", spectrum_limit="nyquist"),
    ]
    # State [V, P, x1, x2, S, 1] with V=-2E, P=-2P_physical/epsilon_inf,
    # S=t, and I=G(V-S)+x1+x2+C(V'-S'). Here V'=-sigma/epsilon*V-P'-beta*I.
    beta = 2 / m.er
    a = np.zeros((6, 6), dtype=complex)
    a[1, :2] = np.array([m.deltaer[0] / m.er, -1]) / m.tau[0]
    a[2:4, 2:4] = np.diag(poles)
    a[2:4, 0], a[2:4, 4] = residues, -np.asarray(residues)
    a[4, 5] = 1
    a[0, 0] = -m.se / m.er
    a[0] -= a[1] + beta * np.array([g, 0, 1, 1, -g, -c])
    a[0] /= 1 + beta * c
    end = 0.8
    exact = expm(end * a)[:, -1]
    errors = []
    for steps in (16, 32, 64):
        h = end / steps
        state, rhs = backend.zeros(op.size), backend.zeros(op.size)
        ports = NativePorts(
            objects, op, backend, state, rhs, h, steps + 1, {"ramp": source}, verlet=True
        )
        terminals = VerletTerminals(ports, h)
        electric, _, (history,) = op.bulk.bind_verlet(
            backend, op, state, rhs, h, terminals=terminals
        )
        terminals.bind(backend, state, rhs)
        shear = backend.verlet_stage(state, rhs, op.size)
        for i in range(steps):
            # The scalar Maxwell kernel has already applied its reference loss.
            rhs[:] = -op.medium[0, 2] * state
            for solve in electric:
                solve()
            terminals.advance(i * h, (i + 1) * h)
            shear(0, h)
        port = ports.networks[0]
        v = state.get() if hasattr(state, "get") else state
        p = history.get() if hasattr(history, "get") else history
        x = port.x.get().view(complex) if hasattr(port.x, "get") else port.x
        solution = np.linalg.solve(np.eye(6) - h * a / 2, np.eye(6) + h * a / 2)
        target = np.linalg.matrix_power(solution, steps)[:, -1]
        np.testing.assert_allclose(-2 * v[::6], target[0], rtol=0, atol=2e-14)
        np.testing.assert_allclose(-2 * p[: op.k * op.n], target[1], rtol=0, atol=2e-14)
        np.testing.assert_allclose(x, target[2:4], rtol=0, atol=2e-14)
        errors.append(abs(-2 * v[0] - exact[0]))
    np.testing.assert_allclose(np.divide(errors[:-1], errors[1:]), 4, rtol=0.02)


def test_verlet_network_in_dispersive_gap():
    _check_verlet_network(OpenMP(1))


def _driven_gap(backend, method, file, levels=4):
    """Simultaneous orthogonal drives on one tet next to a slow neighbor."""
    from gprMax.dgtd.native_pml import NativePML
    from gprMax.dgtd.standalone import _advance

    op = _box()
    # Both orthogonal loads use the same single tetrahedron on the fine clock.
    op.volume_names[-1] = "src"
    pulse = SimpleNamespace(ID="pulse", calculate_value=lambda t, dt: np.sin(5 * t))
    objects = [
        gprMax.VoltageSource(None, "x", 0.0, "pulse", id="hard", gap="src"),
        gprMax.RationalNetwork(
            "net",
            conductance=0.3,
            capacitance=0.02,
            poles=(-2 + 1j, -2 - 1j),
            residues=(0.4 + 0.1j, 0.4 - 0.1j),
        ),
        gprMax.NetworkTerminal(None, "y", "net", "load", gap="src"),
        gprMax.NetworkExcitation("load", "pulse"),
        gprMax.NetworkPort("load", spectrum_limit="nyquist"),
    ]
    stride = 1 << (levels - 1) if method == "lts-ab3" else 1
    # Keep the longest element step fixed as levels are added. The gap
    # forces one of the six elements to 1 and shares vertices with all tiers.
    h = 0.001 / max(2, stride)
    strides = np.minimum([8, 2, 4, 2, 4, 8], stride).astype(np.uint8)
    plan = None if method == "rk4" else SimpleNamespace(dt=h, steps=stride, strides=strides)
    medium = SimpleNamespace(
        dt=h * stride,
        iterations=round(0.2 / (h * stride)) + 1,
        ab=plan,
        waveforms=[pulse],
        rcs_incident_floor_db=-40,
    )
    with h5py.File(file, "w") as h5:
        h5.create_group("dgtd")
        _advance(backend, op, medium, objects, NativePML(op, np.zeros(6)), h5)
        if stride > 1:
            actual = h5["dgtd/element_time_stride"][:]
            assert np.count_nonzero(actual == 1) == 1
            assert set(actual) == set(1 << np.arange(levels))
        v = h5["ports/hard/Vtotal"][:]
        np.testing.assert_allclose(v, np.sin(5 * medium.dt * np.arange(len(v))), atol=1e-14)
        return [
            h5[key][:]
            for key in (
                "dgtd/final_fields",
                "ports/hard/Itotal",
                "ports/load/Vtotal",
                "ports/load/Inetwork",
            )
        ]


@pytest.mark.parametrize(
    "method, levels", [("ab3", 1), ("lts-ab3", 2), ("lts-ab3", 3), ("lts-ab3", 4)]
)
def test_hard_voltage_and_dynamic_network_ab(tmp_path, method, levels):
    ref = _driven_gap(OpenMP(1), "rk4", tmp_path / "rk.h5")
    actual = _driven_gap(OpenMP(1), method, tmp_path / "ab.h5", levels)
    for i, (a, r) in enumerate(zip(actual, ref)):
        expected = r[::2] if i and method == "lts-ab3" else r
        np.testing.assert_allclose(a, expected, atol=1e-6 * abs(r).max(), rtol=0)


def test_delayed_hard_source_imposes_gap_voltage_at_its_start():
    op = _box()
    state = np.zeros(op.size)
    source = gprMax.VoltageSource(
        gap="gap",
        polarisation="x",
        waveform_id="src",
        resistance=0.0,
        start=0.5,
        stop=0.8,
    )
    ports = NativePorts(
        [source],
        op,
        OpenMP(1),
        state,
        np.zeros(op.size),
        0.01,
        100,
        {"src": SimpleNamespace(calculate_value=lambda t, dt: 1.0)},
    )
    ports.pre_stage(0.49)
    assert not state.any()
    ports.pre_stage(0.5)
    np.testing.assert_allclose(state[0::6], -0.5)
    with pytest.raises(ValueError, match="overlap the native PML"):
        ports.assert_outside_pml(op, np.array([0]))


@pytest.mark.gpu
def test_native_dg_ports_cuda(tmp_path, gpu_device, monkeypatch):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    from gprMax import config
    from gprMax.dgtd.backends import CUDA

    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    with_context = driver.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(gpuarray=gpuarray, Ex=np.empty(1))
        backend = CUDA(SimpleNamespace(grid=grid, source_module=SourceModule))
        _check_ports(backend, tmp_path)
        _check_network(backend, tmp_path)
        _check_verlet_network(backend)
        for method in ("ab3", "lts-ab3"):
            ref = _driven_gap(OpenMP(1), method, tmp_path / "cpu.h5")
            actual = _driven_gap(backend, method, tmp_path / "cuda.h5")
            for a, r in zip(actual, ref):
                np.testing.assert_allclose(a, r, rtol=1e-10, atol=1e-12)
    finally:
        with_context.pop()
        with_context.detach()


@pytest.mark.filterwarnings("error:.*coarse mesh.*:RuntimeWarning")
@pytest.mark.parametrize("limit", [10, "nyquist"])
def test_terminal_spectrum_clock_and_limit(limit):
    """A matched load observed a half step late still gives zero reflection."""
    from gprMax.dgtd.terminal_spectrum import terminal_spectrum

    def resolution(op, frequencies):
        return np.where(frequencies <= 2, 12.0, 5.0)

    op = SimpleNamespace(bulk=SimpleNamespace(wavelength_resolution=resolution))
    dt = 1 / 32
    t = np.arange(32) * dt
    v = np.cos(4 * np.pi * t)
    i = np.cos(4 * np.pi * (t + dt / 2)) / 50
    _, _, inc, ref, result, meta = terminal_spectrum(
        op, v, i, dt, 50, limit, current_offset=dt / 2,
    )
    assert len(inc) == 17
    assert meta["MeshFrequencyLimit"] == 2
    assert meta["CurrentTimeSampleOffset"] == dt / 2
    np.testing.assert_allclose(inc[2], 0.5, atol=1e-14)
    np.testing.assert_allclose(ref[2], 0, atol=1e-14)
    for key in ("valid_s11", "valid_zin", "valid_yin"):
        np.testing.assert_array_equal(np.flatnonzero(result[key]), [2])
    np.testing.assert_allclose(result["zin"][2], 50)
    np.testing.assert_allclose(result["yin"][2], 0.02)
    assert not result["mesh_valid"][3:].any()


def test_coarse_port_warns_and_retains_excited_bins():
    from gprMax.dgtd.terminal_spectrum import terminal_spectrum

    op = SimpleNamespace(bulk=SimpleNamespace(
        wavelength_resolution=lambda op, f: np.where(f <= 2, 12., 5.)
    ))
    v = np.cos(2 * np.pi * 4 * np.arange(32) / 32)
    with pytest.warns(RuntimeWarning, match=r"coarse mesh.*4 Hz.*10 polynomial intervals") as caught:
        *_, result, meta = terminal_spectrum(op, v, v / 50, 1 / 32, 50, 10, port_id="feed")
    assert len(caught) == 1
    assert meta["MeshFrequencyLimit"] == 2
    assert not result["mesh_valid"][4]
    for key in ("valid_s11", "valid_zin", "valid_yin"):
        np.testing.assert_array_equal(np.flatnonzero(result[key]), [4])
    np.testing.assert_allclose(result["zin"][4], 50)
    np.testing.assert_allclose(result["s11"][4], 0, atol=1e-14)
