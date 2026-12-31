"""Mixed sparse and contiguous terminal rows in the same device buffers."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.cuda_opencl.terminal import pack_volume_edges


def test_sparse_rows_follow_voltage_gates_and_state():
    # The fixed prefix carries xyz and axis, then the active interval for
    # each source. The real prefix holds the resistances and prior voltages.
    rows = np.array([[1, 2, 3, 2], [4, 5, 6, 1], [7, 8, 9, 5]], dtype=np.int32)
    gates = np.array([0, 7, 8, 19, 2, 11], dtype=np.int32)
    state = np.array([50, 0, 75, 0.1, 0.2, 0.3], dtype=np.float32)
    corners = np.array([[1, 2, 3], [1, 3, 3], [2, 2, 3], [2, 3, 3]], dtype=np.int32)
    first = SimpleNamespace(volume_edges=corners, volume_weights=np.full(4, 0.25))
    last = SimpleNamespace(
        volume_edges=np.vstack((corners + 6, corners + (6, 6, 7))).astype(np.int32),
        volume_weights=np.full(8, 0.25),
    )
    info, values = pack_volume_edges(
        [first, SimpleNamespace(), last], np.concatenate((rows.ravel(), gates)), state, stride=4
    )
    assert info.dtype == np.int32 and values.dtype == np.float32
    np.testing.assert_array_equal(info[4:8], rows[1])
    np.testing.assert_array_equal(info[12:18], gates)
    np.testing.assert_array_equal(values[:6], state)
    for row, terminal in [(0, first), (2, last)]:
        x, count, offset, axis = info[4 * row : 4 * row + 4]
        assert x < 0 and axis == rows[row, 3]
        np.testing.assert_array_equal(
            info[-x : -x + 3 * count].reshape(-1, 3), terminal.volume_edges
        )
        assert values[offset] == terminal.volume_weights @ terminal.volume_weights
        np.testing.assert_array_equal(
            values[offset + 1 : offset + 1 + count], terminal.volume_weights
        )


def _mixed_scene():
    scene = g.Scene()
    scene.add(g.Domain((0.024, 0.020, 0.014)))
    scene.add(g.Discretisation((0.001,) * 3))
    scene.add(g.PMLThickness(2))
    scene.add(g.OMPThreads(1))
    scene.add(g.TimeWindow(iterations=100))
    scene.add(g.Waveform(wave_type="gaussian", amp=1, freq=15e9, id="pulse"))
    scene.add(g.RationalNetwork(id="load", poles=(-5e10,), residues=(1e9,)))

    # Each kernel sees a one-layer volume, a point, a reversed segment and
    # a larger volume. The sparse offsets must skip all fixed-size records.
    for row, kind in enumerate(("voltage", "line", "network")):
        for column, x in enumerate((4, 9, 14, 19)):
            name = f"{kind}_{column}"
            lo = np.array([x, 4 + row * 5, 5]) * 1e-3
            if column == 1:
                where = dict(p1=tuple(lo), polarisation="z")
            elif column == 2:
                where = dict(p1=tuple(lo + (0, 0, 0.002)), p2=tuple(lo))
            else:
                size = (0.001, 0.002, 0.001) if column == 0 else (0.002, 0.002, 0.003)
                scene.add(
                    g.Box(p1=tuple(lo), p2=tuple(lo + size), material_id="free_space", tag=name)
                )
                where = dict(gap=name, polarisation="z")
            if kind == "voltage":
                resistance = 0 if column == 3 else 50
                scene.add(
                    g.VoltageSource(**where, id=name, resistance=resistance, waveform_id="pulse")
                )
            elif kind == "line":
                scene.add(g.TransmissionLine(**where, resistance=50, waveform_id="pulse"))
            else:
                scene.add(g.NetworkTerminal(**where, id=name, network_id="load"))
                scene.add(g.NetworkExcitation(name, "pulse"))
                scene.add(g.NetworkPort(name, reference_impedance=50))
            scene.add(g.Rx(p1=tuple(lo), outputs=["Ez"]))
    return scene


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["cuda", "opencl", "metal"])
def test_mixed_terminal_device_parity(tmp_path, request, backend):
    if backend == "cuda":
        device = dict(gpu=[request.getfixturevalue("gpu_device")])
    elif backend == "opencl":
        device = dict(opencl=[request.getfixturevalue("opencl_device")])
    else:
        if pytest.importorskip("Metal").MTLCreateSystemDefaultDevice() is None:
            pytest.skip("No Apple Metal device")
        device = dict(metal=True)
    precision = "double" if backend == "cuda" else "single"
    for name, options in [
        ("cpu", dict(cpu_precision=precision)),
        (backend, dict(gpu_precision=precision, **device)),
    ]:
        g.run(
            scenes=[_mixed_scene()],
            outputfile=tmp_path / name,
            hide_progress_bars=True,
            log_level=40,
            **options,
        )

    paths = [f"rxs/rx{i + 1}/Ez" for i in range(12)]
    for i in range(4):
        paths.append(f"ports/voltage_{i}/Vtotal")
        paths.extend(f"tls/tl{i + 1}/{field}" for field in ("Vtotal", "Itotal"))
        paths.extend(f"ports/network_{i}/{field}" for field in ("Vtotal", "Inetwork"))
    tol = 2e-10 if precision == "double" else 3e-5
    with h5py.File(tmp_path / "cpu.h5") as cpu, h5py.File(tmp_path / f"{backend}.h5") as gpu:
        for path in paths:
            expected = cpu[path][:]
            peak = np.max(abs(expected))
            assert np.isfinite(peak) and peak > 0, path
            np.testing.assert_allclose(
                gpu[path][:], expected, rtol=tol, atol=tol * peak, err_msg=path
            )
