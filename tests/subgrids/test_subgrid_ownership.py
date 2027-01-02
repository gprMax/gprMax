"""Model-level steps and inner-face material ownership for both couplings."""

import h5py
import pytest

import gprMax
from gprMax.subgrids import ownership
from tests.subgrids.test_shsg import DL, LOWER, UPPER, dipole, point, scene, solve

pytestmark = [
    pytest.mark.integration,
    pytest.mark.parametrize("grid_type", [gprMax.SubGridHSG, gprMax.SubGridSHSG]),
]


@pytest.fixture
def messages(monkeypatch):
    recorded = []
    monkeypatch.setattr(ownership.logger, "warning", recorded.append)
    return recorded


def _model(grid_type, ratio):
    model = scene(iterations=12)
    fine = grid_type(p1=point(LOWER), p2=point(UPPER), ratio=ratio, id="box")
    model.add(fine)
    dipole(fine, (13, 14, 14), "z")
    fine.add(gprMax.Rx(p1=point((15, 14, 14))))
    return model, fine


@pytest.mark.parametrize("ratio", [1, 3])
@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("side", ["min", "max"])
def test_main_only_plate_on_inner_face(tmp_path, grid_type, messages, ratio, axis, side):
    model, _ = _model(grid_type, ratio)
    low, high = LOWER + 1, UPPER - 1
    low[axis] = high[axis] = (LOWER if side == "min" else UPPER)[axis]
    model.add(gprMax.Plate(p1=point(low), p2=point(high), material_id="pec"))
    solve(model, tmp_path / "plate")
    assert len(messages) == 1
    assert f"inner {'xyz'[axis]}{side} face" in messages[0]


@pytest.mark.parametrize("owner", ["both", "fine"])
def test_intended_plate_and_normal_edge_are_allowed(tmp_path, grid_type, messages, owner):
    model, fine = _model(grid_type, 3)
    for grid in ([model, fine] if owner == "both" else [fine]):
        grid.add(gprMax.Plate(p1=point((11, 13, 12)), p2=point((11, 16, 17)), material_id="pec"))
    model.add(gprMax.Edge(p1=point((11, 14, 15)), p2=point((12, 14, 15)), material_id="pec"))
    solve(model, tmp_path / "control")
    assert not messages


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_steps_only_affect_main_grid(tmp_path, grid_type, messages, reuse, mixed):
    model, _ = _model(grid_type, 3)
    model.add(gprMax.SrcSteps(p1=(DL, 0, 0)))
    model.add(gprMax.RxSteps(p1=(DL, 0, 0)))
    if mixed:
        dipole(model, (5, 14, 14), "y")
        model.add(gprMax.Rx(p1=point((22, 14, 14))))
    solve(model, tmp_path / "scan", n=2, geometry_fixed=reuse)
    assert {msg.split()[0] for msg in messages} == (set() if mixed else {"SrcSteps", "RxSteps"})
    for i in range(2):
        with h5py.File(tmp_path / f"scan{i + 1}.h5") as result:
            for key, child_x, main_x in (("srcs/src1", 13, 5), ("rxs/rx1", 15, 22)):
                assert result["subgrids/box"][key].attrs["Position"][0] == pytest.approx(child_x * DL)
                if mixed:
                    assert result[key].attrs["Position"][0] == pytest.approx((main_x + i) * DL)
