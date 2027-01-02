"""Constitutive response, ownership and full-Courant dispersive Yee/DGTD runs."""

from copy import copy
from unittest.mock import patch

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.bulk import bind_yee_material, pole_matrices
from gprMax.dgtd.coupling import YeeCoupling
from gprMax.dgtd.operator import DGOperator
from gprMax.dgtd.runtime import DGTDRuntime
from gprMax.materials import DispersiveMaterial
from gprMax.updates.cpu_updates import CPUUpdates
from testing.dgtd.lossy_matching.cavity import _scene
from testing.dgtd.subgrid_interface_matching.compare import mesh
from testing.dgtd.subgrid_interface_matching.dispersive import (
    _add_dispersion,
    _properties,
)
from tests.dgtd.test_dgtd import _nonmatching_box


@pytest.mark.unit
@pytest.mark.parametrize("law", ["debye", "lorentz", "drude"])
@pytest.mark.parametrize("gamma", [0, 0.13])
def test_shared_pole_work_balance(law, gamma):
    """Check the discrete midpoint work, including two independent pole pairs."""
    material = DispersiveMaterial(2, "soil")
    material.er, material.type, material.poles = 3.0, law, 2
    material.tau, material.deltaer, material.alpha = [0.1, 0.6], [1.3, 0.3], [0.2, 0.4]
    poles = pole_matrices(material)
    dt = 0.07
    rng = np.random.default_rng(487)
    field, forcing = rng.normal(size=(2, 17))
    rhs = np.empty_like(field)
    action, history = bind_yee_material(
        OpenMP(1), lambda: np.copyto(rhs, forcing), field, rhs, gamma, dt, poles=poles
    )
    history[:] = rng.normal(size=history.size)
    old = history.reshape(2, 2, -1).copy()
    action()
    after = field + dt * rhs
    mid = (field + after) / 2
    change = (after**2 - field**2) / 2
    work = dt * (forcing * mid - gamma * mid**2)
    for j, ((p, u), (p1, u1)) in enumerate(zip(old, history.reshape(old.shape))):
        strength = (1 if law == "drude" else material.deltaer[j]) / material.er
        if law != "drude":
            change += (p1**2 - p**2) / (2 * strength)
        if law == "debye":
            work -= material.tau[j] * (p1 - p) ** 2 / (dt * strength)
            np.testing.assert_array_equal(u1, u)
        else:
            change += (u1**2 - u**2) / (2 * strength)
            rate = material.alpha[j] * (2 if law == "lorentz" else 1)
            work -= dt * rate * ((u + u1) / 2) ** 2 / strength
    np.testing.assert_allclose(change, work, rtol=1e-12, atol=2e-14)


def _box(monkeypatch, *, two_poles=False):
    # Use normalized electromagnetic units and a genuinely nonmatching boundary.
    for key in ("e0", "m0", "c"):
        monkeypatch.setattr(g.config, key, 1.0)
    lattice, grid, spec = _nonmatching_box(2)
    soil = DispersiveMaterial(2, "air")
    soil.er, soil.type, soil.poles = 1, "debye", 1
    soil.tau, soil.deltaer = [0.8], [2.0]
    if two_poles:
        soil.poles = 2
        soil.tau.append(0.3)
        soil.deltaer.append(1.1)
    grid.dt, grid.maxpoles = 1 / np.sqrt(3), soil.poles
    spec.time_integrator, spec.interface_matching = "verlet", "auto"
    op = DGOperator(lattice, spec, [soil], {}, 1.0, 1.0)
    grid.materials = [copy(soil)]
    return grid, op


@pytest.mark.unit
def test_pole_matching_and_face_validation(monkeypatch):
    grid, op = _box(monkeypatch, two_poles=True)
    host = grid.materials[0]
    host.ID = "different_name"
    host.tau = host.tau[::-1]
    host.deltaer = host.deltaer[::-1]
    for name in ("auto", "none"):
        grid.dgtd.interface_matching = name
        assert YeeCoupling(op, grid, 1.0).profile == "none"
    for name in ("compact", *g.dgtd.BROADBAND_PROFILES):
        grid.dgtd.interface_matching = name
        with pytest.raises(ValueError, match="nondispersive"):
            YeeCoupling(op, grid, 1.0)
    grid.dgtd.interface_matching = "none"
    host.tau[-1] = 0.81
    with pytest.raises(ValueError, match="same material properties and electric poles"):
        YeeCoupling(op, grid, 1.0)
    host.inclusive_w = [1.0]
    with pytest.raises(ValueError, match="single homogeneous dispersion"):
        YeeCoupling(op, grid, 1.0)


@pytest.mark.unit
@pytest.mark.parametrize("nested", [False, True])
def test_shared_debye_relaxation_on_fine_clock(monkeypatch, nested):
    """At zero applied curl, D stays constant on both full faces and creases."""
    from types import SimpleNamespace

    grid, op = _box(monkeypatch)
    link = YeeCoupling(op, grid, 1.0)
    for matrix in (link.curl, link.feedback, link.faraday_shared):
        matrix.data.fill(0)
    steps = 8
    dt = grid.dt / (2 * steps)
    grid.dgtd_region = g.SubGridDGTD()
    grid.dgtd_geometry = SimpleNamespace(
        op=op,
        link=link,
        steps=steps,
        dt=dt,
        integrator="lts-verlet" if nested else "verlet",
        strides=np.array([1, 2, 2, 1, 1, 2], dtype=np.uint8),
    )
    for name in ("Ey", "Ez", "Hy", "Hz"):
        setattr(grid, name, np.zeros_like(grid.Ex))
    runtime = DGTDRuntime(grid, OpenMP(1))
    edges = runtime.state[op.size :]
    initial = np.linspace(-1.0, 1.0, len(edges))
    edges[:] = initial
    for half in (1, 2):
        runtime._half_step()
        x = 3 * dt / (2 * 0.8)
        relaxation = ((1 - x) / (1 + x)) ** (half * steps)
        np.testing.assert_allclose(edges, initial * (1 + 2 * relaxation) / 3, atol=2e-15)
        np.testing.assert_allclose(edges + runtime.histories[0][: len(edges)], initial, atol=2e-15)


def _run(path, law, gpu=None, *, precision="double"):
    dx = 0.003
    scene = _scene(*_properties(law), dx, 160, 4e9, 3.2 / 4e9)
    poles = _add_dispersion(scene, law, "medium")
    lattice = mesh(size=np.full(3, 2), spacing=2 * dx, midpoint=4)
    lattice["tet_names"] = np.array(["medium"])
    with patch("gprMax.dgtd.require_gmsh"), patch("gprMax.dgtd.runtime.read_mesh", return_value=lattice):
        g.run(
            scenes=[scene],
            outputfile=path,
            cpu_precision=precision,
            gpu_precision=precision,
            gpu=gpu,
            hide_progress_bars=True,
            log_level=40,
        )
    with h5py.File(path.with_suffix(".h5")) as f:
        assert f.attrs["dt"] == pytest.approx(dx / (np.sqrt(3) * g.config.c), rel=1e-12, abs=0)
        dg = f["dgtd"]
        assert dg.attrs["yee_electric_poles"] == poles
        assert dg.attrs["interface_matching"] == "none"
        assert "nondispersive" in dg.attrs["interface_matching_reason"]
        assert dg.attrs["field_precision"] == "double" and "yee_storage" not in dg
        traces = np.stack([rx[k][:] for rx in f["rxs"].values() for k in ("Ez", "Hy")])
        assert np.isfinite(traces).all() and np.all(np.linalg.norm(traces, axis=1) > 0)
        return traces


@pytest.mark.integration
def test_host_dispersive_history_cannot_drive_shared_or_interior_samples(tmp_path, monkeypatch):
    reference = _run(tmp_path / "reference", "debye2")
    original = CPUUpdates.update_electric_a
    touched = set()

    def disturb_host_history(updates):
        grid = updates.grid
        link = grid.dgtd_geometry.link
        owned = np.r_[link.edge_ids, link.sample_e[0]]
        assert not np.intersect1d(owned, link.outer_e_ids).size
        component, *ijk = np.unravel_index(owned, (3, *grid.Ex.shape))
        for axis, history in enumerate((grid.Tx, grid.Ty, grid.Tz)):
            selection = (slice(None), *(indices[component == axis] for indices in ijk))
            history[selection] = 123.0
            touched.add(axis)
        original(updates)

    monkeypatch.setattr(CPUUpdates, "update_electric_a", disturb_host_history)
    modified = _run(tmp_path / "perturbed", "debye2")
    assert touched == {0, 1, 2}
    np.testing.assert_array_equal(modified, reference)


@pytest.mark.integration
@pytest.mark.parametrize("gpu", [False, pytest.param(True, marks=pytest.mark.gpu)])
def test_soil_with_single_precision_host(tmp_path, request, gpu):
    device = [request.getfixturevalue("gpu_device")] if gpu else None
    reference = _run(tmp_path / "reference", "soil")
    actual = _run(tmp_path / "mixed", "soil", device, precision="single")
    for a, b in zip(actual, reference):
        assert np.linalg.norm(a - b) < 1e-5 * np.linalg.norm(b)


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("law", ["debye2", "lorentz", "drude"])
def test_dispersive_interface_cuda(tmp_path, gpu_device, law):
    reference = _run(tmp_path / "openmp", law)
    actual = _run(tmp_path / "cuda", law, [gpu_device])
    for a, b in zip(actual, reference):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-11 * np.max(abs(b)))
