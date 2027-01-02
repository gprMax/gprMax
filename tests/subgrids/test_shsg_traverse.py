"""Check SHSG on a physical interface crossing both Huygens surfaces."""

from copy import deepcopy

import h5py
import numpy as np
import pytest

import gprMax as g
from tests.subgrids.test_shsg import LOWER, UPPER, add_grid, dipole, point, read_signals, scene, solve

pytestmark = pytest.mark.integration


def add_layer(owner, medium, axis, lower, upper, *, averaging):
    # The material name and position in the list need not be the same on
    # both grids. Compare physical coefficients, not integer material IDs.
    name = "coarse" if isinstance(owner, g.Scene) else "fine"
    if name == "fine":
        owner.add(g.Material(er=1.1, se=0, mr=1, sm=0, id="unused"))
    if medium in ("pec", "pmc"):
        name = medium
    else:
        mr, sm = (2, 1e3) if medium == "magnetic" else (1, 0)
        owner.add(g.Material(er=3, se=0.01, mr=mr, sm=sm, id=name))
        if medium == "debye":
            owner.add(g.AddDebyeDispersion(poles=2, er_delta=(3, 1), tau=(5e-11, 2e-10), material_ids=[name]))
        if medium == "lorentz":
            owner.add(g.AddLorentzDispersion(poles=1, er_delta=(2,), omega=(4e9,), delta=(2e9,), material_ids=[name]))
        if medium == "drude":
            owner.add(g.AddDrudeDispersion(poles=1, omega=(1e9,), alpha=(2e9,), material_ids=[name]))
    high = np.asarray(upper, dtype=float).copy()
    high[axis] = 13
    owner.add(g.Box(p1=point(lower), p2=point(high), material_id=name, averaging=averaging))


def layer_scene(medium, axis, ratio, averaging="n"):
    model = scene(iterations=260)
    if averaging == "y":
        model.add(g.DispersiveAveraging(enabled=True))
    add_layer(model, medium, axis, [0, 0, 0], [29, 29, 30], averaging=averaging)
    target = model
    if ratio:
        target = add_grid(model, ratio)
        padding = 3 + 1 / ratio
        add_layer(target, medium, axis, LOWER - padding, UPPER + padding, averaging=averaging)
    dipole(model, (23, 15, 15), "z", frequency=3e9)
    model.add(g.Rx(p1=point([22, 16, 16]), id="outside"))
    target.add(g.Rx(p1=point([15, 15, 15]), id="inside"))
    return model


@pytest.mark.parametrize("medium", ["salt", "magnetic", "debye", "lorentz", "drude", "pec", "pmc"])
@pytest.mark.parametrize("axis", range(3))
def test_unity_traverse_matches_uniform(tmp_path, medium, axis):
    plain = solve(layer_scene(medium, axis, None), tmp_path / "plain", subgrid=False)
    switched = solve(layer_scene(medium, axis, 1), tmp_path / "switched")
    with h5py.File(plain) as ref, h5py.File(switched) as actual:
        expected = read_signals(ref["rxs"])
        observed = read_signals(actual["rxs"]) | read_signals(actual["subgrids/box/rxs"])
        assert observed.keys() == expected.keys()
        for key, values in expected.items():
            name, component = key
            peak = max(np.max(abs(v)) for (n, c), v in expected.items() if n == name and c[0] == component[0])
            assert peak > 0
            np.testing.assert_allclose(observed[key], values, rtol=0, atol=peak * 1e-11)


@pytest.mark.parametrize("medium", ["debye", "drude", "magnetic"])
def test_additional_loss_matches_conductivity_rebuild(monkeypatch, tmp_path, medium):
    """Recalculate constitutive coefficients independently, including ADE terms."""
    from gprMax import config
    from gprMax.subgrids.shsg_loss import apply_loss
    from gprMax.subgrids.updates import SwitchedSubgridUpdates

    start = SwitchedSubgridUpdates.time_start
    checked = []

    def verify(updates):
        grid = updates.updaters[0].grid
        original = grid.ID.copy()
        lo = np.ones(3, dtype=int)
        hi = np.array([grid.nx, grid.ny, grid.nz]) - lo
        material = deepcopy(next(m for m in grid.materials if m.ID == "fine"))
        material.se += 0.2 * config.sim_config.em_consts["e0"] * material.er / grid.dt
        material.sm += 0.2 * config.m0 * material.mr / grid.dt
        material.calculate_update_coeffsE(grid)
        material.calculate_update_coeffsH(grid)
        with apply_loss(grid, [(lo, hi)], fine=True, factors=grid.fine_loss):
            changed = (original == material.numID) & (grid.ID != original)
            row, = np.unique(grid.ID[changed])
            assert row >= len(grid.materials)
            e = [material.CA, material.CBx, material.CBy, material.CBz, material.srce]
            h = [material.DA, material.DBx, material.DBy, material.DBz, material.srcm]
            np.testing.assert_allclose(grid.updatecoeffsE[row], e, rtol=2e-13)
            np.testing.assert_allclose(grid.updatecoeffsH[row], h, rtol=2e-13)
            if grid.maxpoles:
                poles = grid.updatecoeffsdispersive
                np.testing.assert_array_equal(poles[row], poles[material.numID])
        np.testing.assert_array_equal(grid.ID, original)
        checked.append(True)
        start(updates)

    monkeypatch.setattr(SwitchedSubgridUpdates, "time_start", verify)
    solve(layer_scene(medium, 2, 1), tmp_path / "conductivity")
    assert checked == [True]


@pytest.mark.gpu
@pytest.mark.parametrize("medium", ["debye", "magnetic", "lorentz"])
def test_refined_traversal_cuda_matches_cpu(tmp_path, gpu_device, medium):
    for backend, options in (("cpu", {}), ("cuda", {"gpu": [gpu_device], "gpu_precision": "double"})):
        solve(layer_scene(medium, 2, 3, "y"), tmp_path / backend, **options)
    with h5py.File(tmp_path / "cpu.h5") as ref, h5py.File(tmp_path / "cuda.h5") as device:
        for group in ("rxs", "subgrids/box/rxs"):
            expected = read_signals(ref[group])
            actual = read_signals(device[group])
            for key, values in expected.items():
                peak = max(np.max(abs(v)) for (_, c), v in expected.items() if c[0] == key[1][0])
                assert peak > 0
                np.testing.assert_allclose(actual[key], values, rtol=0, atol=1e-9 * peak)
