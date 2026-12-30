"""Check the MALA model and archived traces without meshing or time stepping."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import gprMax as g
from examples.gpr.antennas import compare_mala_1200 as mala


def test_nominal_yee_control_changes_only_conductivities():
    original, matched = (mala.yee_model(change) for change in (False, True))
    for a, b in zip(original.geometry_objects, matched.geometry_objects, strict=True):
        assert type(a) is type(b) and a.kwargs == b.kwargs
    changed = set()
    for a, b in zip(original.grid_objects, matched.grid_objects, strict=True):
        assert type(a) is type(b)
        if a.kwargs != b.kwargs:
            key = b.kwargs["id"]
            changed.add(key)
            assert isinstance(b, g.Material)
            assert b.kwargs == a.kwargs | {"se": b.kwargs["se"]}
            n = 3 if key.endswith("lower") else 4
            resistance = n / (2 * mala.DL * b.kwargs["se"])
            assert resistance == pytest.approx(470 if key.startswith("tx") else 150)
    assert changed == {"txreslower", "txresupper", "rxreslower", "rxresupper"}


def test_dgtd_links_and_chips(monkeypatch, tmp_path):
    monkeypatch.setattr(mala, "make_mesh", lambda path, sizes, objects: path.touch())
    domain = mala.dgtd_model(tmp_path / "model.msh", mala.MESHES["fine"]).dgtd_domain
    networks = [c.kwargs for c in domain.children if isinstance(c, g.RationalNetwork)]
    assert {n["id"]: n["conductance"] for n in networks} == {"tx": 1 / 470, "rx": 1 / 150, "open": 0}
    terminals = [c.kwargs for c in domain.children if isinstance(c, g.NetworkTerminal)]
    assert Counter(t["network_id"] for t in terminals) == {"tx": 6, "rx": 6, "open": 1}
    sources = [c.kwargs for c in domain.children if isinstance(c, g.VoltageSource)]
    assert sorted(t["resistance"] for t in sources) == [0, 0, 0, 0, 1000]
    for terminal in sources + [t for t in terminals if t["network_id"] == "open"]:
        np.testing.assert_allclose(np.subtract(terminal["p2"], terminal["p1"]), (0, 0.001, 0))


def test_reported_mesh_and_traces():
    with np.load(Path(mala.__file__).with_name("mala_1200.npz")) as data:
        assert data["fine_tetrahedra"] > data["coarse_tetrahedra"]
        faces = data["tx_faces_mm"]
        arms = faces[np.all(abs(faces.mean(axis=1) - (103, 93.5)) < 30, axis=1)]
        assert len(arms) == data["fine_tx_triangles"] > data["coarse_tx_triangles"]
        upper = arms[:, :, 1].mean(axis=1) > 93
        for half in (arms[upper], arms[~upper]):
            assert abs(np.linalg.det(half[:, 1:] - half[:, :1])).sum() / 2 == pytest.approx(650)
        time = data["time_s"]
        assert time.size == 3116 and time[0] == 0 and np.all(np.diff(time) > 0)
        assert time[-1] <= mala.STOP < time[-1] + time[1]
        for name in mala.CASES:
            field = data[name + "_ey_v_per_m"]
            assert field.shape == (2, len(time)) and np.isfinite(field).all()
            assert (field.min(axis=1) < 0).all() and (field.max(axis=1) > 0).all()
        for a, b, percent in (
            ("matched", "fdtd", [1.44, 1.24]),
            ("coarse", "fine", [18.91, 20.50]),
            ("fine", "matched", [53.91, 53.95]),
        ):
            x, ref = data[a + "_ey_v_per_m"], data[b + "_ey_v_per_m"]
            measured = 100 * np.linalg.norm(x - ref, axis=1) / np.linalg.norm(ref, axis=1)
            np.testing.assert_allclose(measured, percent, atol=0.005)
