"""Local material storage, energy balance and propagation through a layered insert."""

import json
from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from examples.dgtd_subgrid.layers.dgtd_layers import scene
from gprMax.cython.yee_cell_build import build_electric_components, build_magnetic_components
from gprMax.dgtd import _RegionSpec
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.bulk import bind_yee_material
from gprMax.dgtd.coupling import YeeCoupling
from gprMax.dgtd.coupling2d import YeeCoupling2D
from gprMax.dgtd.operator import DGOperator
from gprMax.dgtd.operator2d import DGOperator2D
from gprMax.dgtd.subgrid2d import _coupled_rate
from gprMax.grid.fdtd_grid import FDTDGrid
from gprMax.materials import Material
from gprMax.mode2d import mode2d_geometry
from tests.dgtd.test_interface_matching import DX, _mesh


def _layered(axis, mode=None, *, harmonic=True, profile="auto"):
    """Two slabs on a normalized Yee lattice with the plane at index seven."""
    grid = FDTDGrid()
    grid.size = np.full(3, 14)
    grid.dt, grid.dl = 0.5, np.ones(3)
    if mode:
        grid.size[mode.invariant_axis] = mode.live_index + 1
    grid.pmls["thickness"].update({k: 0 for k in grid.pmls["thickness"]})
    grid.Ex = np.zeros(grid.size + 1)
    grid.Hx = np.zeros_like(grid.Ex)
    grid.dgtd = _RegionSpec(
        None, solid_cad={}, time_integrator="verlet", mode=mode, interface_matching=profile
    )
    soil = Material(1, "soil")
    soil.er, soil.se, soil.mr, soil.sm = 4, 0.2, 2, 0.1
    grid.materials = [Material(0, "free_space"), soil]
    grid.initialise_geometry_arrays()
    grid.solid.swapaxes(0, axis)[:7] = 1
    build_electric_components(grid.solid, grid.rigidE, grid.ID, grid)
    build_magnetic_components(grid.solid, grid.rigidH, grid.ID, grid, harmonic)
    if mode is None:
        mesh = _mesh()
        # Nonmatching side triangles cover several Yee tiles, all in one layer.
        mesh["vertices"] = 5 + 2 * (mesh["vertices"] / DX - 6)
        centres = mesh["vertices"][mesh["tet"], axis].mean(axis=1)
        mesh.update(tet_names=np.array(["free_space", "soil"]), tet_group=(centres < 7).astype(int))
        return grid, DGOperator(mesh, grid.dgtd, grid.materials, {}, 1.0, 1.0)
    tri = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]])
    mesh = SimpleNamespace(
        points=np.array([[5, 5], [7, 5], [9, 5], [5, 9], [7, 9], [9, 9]], float),
        tri=tri,
        tri_nodes=tri,
        geometry_order=1,
        bary=np.eye(3),
        tri_group=["soil", "soil", "free_space", "free_space"],
        edge=np.array([[0, 1], [1, 2], [2, 5], [5, 4], [4, 3], [3, 0]]),
        edge_group=["yee"] * 6,
    )
    return grid, DGOperator2D(mesh, grid.dgtd, grid.materials, {}, 1.0, 1.0)


def _dual(grid, link, axis, magnetic, harmonic=True):
    """Integrate the clipped exterior dual by counting its incident voxels."""
    ids = link.h_ids if magnetic else link.edge_ids
    c, *xyz = np.unravel_index(ids, (3, *grid.Ex.shape))
    offset = 0.5 * np.eye(3)[c]
    position = np.array(xyz).T + (0.5 - offset if magnetic else offset)
    distance = position[:, axis] - 7
    if magnetic:
        mu = np.select([distance < 0, distance > 0], [2, 1], default=4 / 3 if harmonic else 1.5)
        sm = np.select([distance < 0, distance > 0], [0.1, 0], default=0 if harmonic else 0.05)
        np.testing.assert_allclose(link.magnetic_loss, sm / mu)
        density = mu
    else:
        density = np.interp(distance, [-0.5, 0, 0.5], [4, 2.5, 1])
        se = np.interp(distance, [-0.5, 0, 0.5], [0.2, 0.1, 0])
        np.testing.assert_allclose(link.electric_loss, se / density)
    # At each end of a dual interval include half of the two incident cells.
    fraction = np.ones(len(ids))
    for d in link.active_axes:
        x = position[:, d]
        fraction *= np.interp(x, [4.5, 5, 5.5, 8.5, 9, 9.5], [0, 0.5, 1, 1, 0.5, 0])
    return density * (1 - fraction)


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("harmonic", [True, False])
def test_tetrahedron_layered_power(monkeypatch, axis, harmonic):
    monkeypatch.setattr(g.config, "m0", 1.0)
    grid, op = _layered(axis, harmonic=harmonic)
    link = YeeCoupling(op, grid, 1.0)
    assert link.profile == "none" and link.can_reuse(grid)
    link.prepare_exchange(op, host_dt=10.0)
    me, mh = (_dual(grid, link, axis, mag, harmonic) for mag in (False, True))
    rng = np.random.default_rng(534)
    volume = rng.normal(size=op.size)
    e, h = rng.normal(size=len(me)), rng.normal(size=len(mh))
    e_power = (e * me) @ (link.curl @ h)
    h_power = (h * mh) @ (link.faraday_shared @ e)
    assert abs(e_power) > 1e-4
    np.testing.assert_allclose(e_power, -h_power, atol=1e-12)
    lifted = (link.magnetic_lift @ e).reshape(op.k, op.n, 6)[:, :, 3:]
    jac = abs(np.linalg.det(op.xyz[:, 1:] - op.xyz[:, :1]))
    mu = np.where(op.xyz[:, :, axis].mean(axis=1) < 7, 2, 1)
    dg_h = volume.reshape(op.k, op.n, 6)[:, :, 3:]
    dg_power = np.einsum("i,ijk,ijk->", jac * mu, dg_h, op.ref.mass @ lifted)
    assert abs(dg_power) > 1e-4
    np.testing.assert_allclose(dg_power, -(e * me) @ (link.feedback @ volume), atol=1e-12)


@pytest.mark.parametrize("family", ["TE", "TM"])
@pytest.mark.parametrize("axis", range(3))
def test_planar_layered_power(axis, family):
    mode = mode2d_geometry("2D " + family + "xyz"[(axis + 2) % 3])
    grid, op = _layered(axis, mode)
    link = YeeCoupling2D(op, grid)
    me, mh = (_dual(grid, link, axis, mag) for mag in (False, True))
    np.testing.assert_allclose(link.e_mass, me)
    np.testing.assert_allclose(link.h_mass, mh)
    rate = _coupled_rate(op, link)
    state = np.random.default_rng(210).normal(size=rate.shape[0])
    volume = state[: op.size].reshape(op.k, op.n, 3)
    gradient = np.r_[
        ((op.mass @ volume) / op.inverse_mass[:, None, :]).ravel(),
        me * state[op.size : op.size + len(me)],
        mh * state[-len(mh) :],
    ]
    assert abs(gradient @ (rate @ state)) < 2e-12


@pytest.mark.parametrize("impulse", [False, True])
def test_shared_ohmic_rows_advance_once(monkeypatch, impulse):
    """The change in stored energy equals the input work less Joule loss."""
    monkeypatch.setattr(g.config, "m0", 1.0)
    grid, op = _layered(1, harmonic=False)
    link = YeeCoupling(op, grid, 1.0)
    mass = _dual(grid, link, 1, impulse, harmonic=False)
    gamma = link.magnetic_loss if impulse else link.electric_loss
    assert len(np.unique(gamma)) == 3
    step = 0.015
    field, drive = np.random.default_rng(625).normal(size=(2, len(gamma)))
    rhs = np.empty_like(field)
    scale = step if impulse else 1.0
    action, history = bind_yee_material(
        OpenMP(1), lambda: np.copyto(rhs, scale * drive), field, rhs, gamma, step, impulse=impulse
    )
    action()
    assert history is None
    after = field + (step / scale) * rhs
    mid = (field + after) / 2
    np.testing.assert_allclose(after - field, step * (drive - gamma * mid), atol=1e-15)
    energy_change = 0.5 * mass @ (after**2 - field**2)
    dissipation = step * (mass * gamma) @ mid**2
    work = step * (mass * drive) @ mid
    assert dissipation > 0
    np.testing.assert_allclose(energy_change + dissipation, work, atol=1e-13)


def test_layered_rejections():
    grid, op = _layered(1, profile="compact")
    with pytest.raises(ValueError, match="homogeneous exterior"):
        YeeCoupling(op, grid, 1.0)
    grid, op = _layered(1)
    link = YeeCoupling(op, grid, 1.0)
    grid.solid[6, 6, 4] = 0
    with pytest.raises(ValueError, match="continuous"):
        link.check_ownership(grid)
    grid.solid[6, 6, 4] = 1
    grid.ID[0, 6, 7, 5] = 1
    with pytest.raises(ValueError, match="averaging"):
        YeeCoupling(op, grid, 1.0)
    grid, op = _layered(1)
    op.bulk.groups.fill(0)
    with pytest.raises(ValueError, match="match Yee layer"):
        YeeCoupling(op, grid, 1.0)
    grid, op = _layered(1)
    op.xyz[:, :, 1] += 0.125
    with pytest.raises(ValueError, match="straddles"):
        YeeCoupling(op, grid, 1.0)
    grid.materials[1].poles = 1
    with pytest.raises(ValueError, match="nondispersive"):
        YeeCoupling(op, grid, 1.0)


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("mode", ["TM", "TE", pytest.param("3D", marks=pytest.mark.slow)])
@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_layered_pulse(tmp_path, request, mode, backend):
    """Absolute timing and raw amplitudes against the full Yee two-layer model."""
    traces = []
    gpu = [request.getfixturevalue("gpu_device")] if backend == "cuda" else None
    component = "Hz" if mode == "TE" else "Ez"
    for coupled in (False, True):
        path = tmp_path / ("coupled" if coupled else "yee")
        g.run(
            scenes=[scene(mode, coupled=coupled, target=False)],
            outputfile=path,
            gpu=gpu if coupled else None,
            gpu_precision="double",
            cpu_precision="double",
            hide_progress_bars=True,
            log_level=40,
        )
        with h5py.File(path.with_suffix(".h5")) as out:
            traces.append(np.array([out[f"rxs/rx{i}/{component}"][:] for i in (1, 2)]))
            if coupled:
                attrs = out["dgtd"].attrs
                assert attrs["backend"] == ("CUDA" if gpu else "OpenMP")
                assert attrs["interface_matching"] == "none"
                assert attrs["yee_layer_axis"] == "y" and attrs["yee_layer_index"] == 16
                assert json.loads(attrs["yee_layer_materials"]) == ["soil", "free_space"]
    reference, actual = traces
    strength = np.linalg.norm(reference, axis=1)
    assert np.all(strength > 0)
    transmission, upstream = np.linalg.norm(actual - reference, axis=1) / strength
    # The host resolves the 2 GHz pulse with 15 cells per wavelength in soil.
    assert transmission < 0.10 and upstream < 0.025
