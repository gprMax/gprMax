"""Public controls for numerical losses; never alter the physical material."""

import h5py
import numpy as np
import pytest

import gprMax
from tests.subgrids.test_shsg import add_grid, dipole, point, read_signals, scene, solve


@pytest.mark.parametrize("key", ["main_loss", "fine_loss"])
@pytest.mark.parametrize("bad", [0.1, (), (1,), (1, 2, 3), (-1, 0), (0, np.nan), (np.inf, 0), (False, 0), ("1", 0)])
def test_invalid_loss_pair(key, bad):
    with pytest.raises(ValueError, match=key):
        gprMax.SubGridSHSG(**{key: bad})


def test_loss_inputs_are_copied():
    main = [0, 0.05]
    fine = np.array([0.1, 0.2])
    grid = gprMax.SubGridSHSG(main_loss=main, fine_loss=fine)
    main[1] = fine[1] = 0
    assert grid.kwargs["main_loss"] == (0, 0.05)
    assert grid.kwargs["fine_loss"] == (0.1, 0.2)


def pulse(**settings):
    model = scene()
    fine = add_grid(model, **settings)
    dipole(model, (6, 14, 14), "y")
    fine.add(gprMax.Rx(p1=point((14, 14, 14)), id="inside"))
    model.add(gprMax.Rx(p1=point((22, 14, 14)), id="outside"))
    return model


def traces(path, main_loss, fine_loss):
    with h5py.File(path) as result:
        box = result["subgrids/box"]
        np.testing.assert_array_equal(box.attrs["shsg_main_loss_EH"], main_loss)
        np.testing.assert_array_equal(box.attrs["shsg_fine_loss_EH"], fine_loss)
        return read_signals(result["rxs"]) | read_signals(box["rxs"])


@pytest.mark.integration
def test_default_and_tuned_losses_are_local_to_each_model(tmp_path):
    defaults = dict(main_loss=(0, 0.0375), fine_loss=(0.1, 0.1))
    ref = traces(solve(pulse(**defaults), tmp_path / "explicit"), **defaults)
    for name in defaults:
        settings = {**defaults, name: (0, 0)}
        sample = traces(solve(pulse(**settings), tmp_path / name), **settings)
        assert np.max(abs(ref["inside", "Ey"])) > 0
        assert not np.array_equal(ref["inside", "Ey"], sample["inside", "Ey"])
    implicit = traces(solve(pulse(), tmp_path / "implicit"), **defaults)
    for key in ref:
        np.testing.assert_array_equal(implicit[key], ref[key])


@pytest.mark.integration
def test_two_boxes_share_materials_but_not_loss_settings(tmp_path, monkeypatch):
    from gprMax.subgrids.updates import SwitchedSubgridUpdates

    pairs = {"left": ((0.0, 0.03), (0.1, 0.15)), "right": ((0.02, 0.06), (0.0, 0.0))}
    model = scene((45, 29, 30), iterations=40)
    for center, (name, (main, fine)) in zip((13, 32), pairs.items()):
        box = gprMax.SubGridSHSG(
            p1=point((center - 3, 11, 11)), p2=point((center + 3, 17, 17)),
            id=name, main_loss=main, fine_loss=fine,
        )
        box.add(gprMax.Rx(p1=point((center, 14, 14))))
        model.add(box)
    dipole(model, (6, 14, 14), "y")

    # In vacuum the centred conductivity term alone gives (1-l)/(1+l).
    start = SwitchedSubgridUpdates.time_start
    checked = []

    def check(updates):
        start(updates)
        for updater in updates.updaters:
            fine = updater.grid
            main_pair, fine_pair = pairs[fine.name]
            for grid, index, factors in (
                (updates.grid, tuple(fine.lower + 1), main_pair),
                (fine, (0, 0, 0), fine_pair),
            ):
                for family, loss in zip("EH", factors):
                    row = grid.ID[grid.IDlookup[family + "x"]][index]
                    table = getattr(grid, "updatecoeffs" + family)
                    assert table[row, 0] == pytest.approx((1 - loss) / (1 + loss))
            checked.append(fine.name)

    monkeypatch.setattr(SwitchedSubgridUpdates, "time_start", check)
    with h5py.File(solve(model, tmp_path / "two")) as output:
        assert sorted(checked) == sorted(pairs)
        for name, (main, fine) in pairs.items():
            meta = output["subgrids/" + name].attrs
            np.testing.assert_array_equal(meta["shsg_main_loss_EH"], main)
            np.testing.assert_array_equal(meta["shsg_fine_loss_EH"], fine)


@pytest.mark.integration
@pytest.mark.gpu
def test_independent_losses_cuda_and_geometry_reuse(tmp_path, gpu_device):
    settings = dict(main_loss=(0.02, 0.05), fine_loss=(0.15, 0.08))
    reference = traces(solve(pulse(**settings), tmp_path / "cpu"), **settings)
    solve(
        pulse(**settings), tmp_path / "gpu", n=2, geometry_fixed=True,
        gpu=[gpu_device], gpu_precision="double",
    )
    for i in (1, 2):
        device = traces(tmp_path / f"gpu{i}.h5", **settings)
        for key, signal in reference.items():
            peak = max(np.max(abs(x)) for (name, field), x in reference.items()
                       if name == key[0] and field[0] == key[1][0])
            assert peak > 0
            np.testing.assert_allclose(device[key], signal, rtol=0, atol=1e-10 * peak)
