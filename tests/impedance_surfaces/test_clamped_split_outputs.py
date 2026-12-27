"""A PEC-covered sheet retains normal H samples even with no live E rows."""

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax import impedance_outputs
from tests.impedance_surfaces.test_impedance_sheets import _wall
from tests.updates.test_hard_source_timing_solve import backend_options

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("suppress_sibc_fit_plots")]


@pytest.mark.parametrize("backend", ["cpu", *[pytest.param(b, marks=pytest.mark.gpu) for b in ("cuda", "metal")]])
@pytest.mark.parametrize("case", ["no_request", "clamped", "with_volume"])
def test_fully_clamped_sheet_retains_native_samples(tmp_path, monkeypatch, request, backend, case):
    options = backend_options(request, backend, "single")
    scene = _wall("3D", 0, True, True, steps=8)
    scene.add(g.Plate(p1=(0.012, 0.001, 0), p2=(0.012, 0.017, 0.016), material_id="pec"))
    if case == "with_volume":
        # The volume has active E rows but none references a split field.
        scene.add(g.Box(p1=(0.004, 0.003, 0.002), p2=(0.006, 0.005, 0.004), material_id="wall"))
    if case != "no_request":
        scene.add(g.Rx(p1=(0.012, 0.009, 0.008), outputs=["Hx"]))
        scene.add(
            g.Snapshot(
                p1=(0.011, 0.009, 0.008), p2=(0.013, 0.010, 0.009), dl=(0.001,) * 3,
                outputs=["Hx"], iterations=0, filename="cut", fileext=".h5",
            )
        )
    prepare = impedance_outputs.prepare_split_outputs

    def seed(grid):
        system = grid.impedance_surfaces
        assert bool(system.edge_count) == (case == "with_volume")
        assert system.split.extra_e.size == 0
        assert not np.any(system.split.h_trace >= 0)
        # A zero field would also pass if the device silently skipped the gather.
        grid.Hx[12, 9, 8] = 2
        system.split.extra_h.fill(4)
        plan = prepare(grid)
        assert (plan is None) == (case == "no_request")
        if plan is not None:
            for batch in (plan.receivers, *plan.snapshots.values()):
                assert bool(batch._parts) == (backend == "cpu")
        return plan

    monkeypatch.setattr(impedance_outputs, "prepare_split_outputs", seed)
    g.run(scenes=[scene], outputfile=tmp_path / "wall", hide_progress_bars=True, log_level=50, **options)
    with h5py.File(tmp_path / "wall.h5") as result:
        if case == "no_request":
            assert "impedance_fields" not in result
            return
        assert result["rxs/rx3/Hx"][0] == 2
        assert result["impedance_fields/rxs/rx3/Hx"][0, 0] == 4
    with h5py.File(next(tmp_path.rglob("cut.h5"))) as snap:
        np.testing.assert_array_equal(snap["impedance_fields/Hx/Values"][:], [2, 4])
        np.testing.assert_array_equal(snap["Hx"][:, 0, 0], [1, 2])
