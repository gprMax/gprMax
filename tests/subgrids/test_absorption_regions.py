"""Absorption must use total electric fields, including the four edges per component."""

import numpy as np
import pytest

import gprMax
from tests.subgrids.test_shsg import LOWER, UPPER, dipole, point, scene, solve

pytestmark = pytest.mark.integration


def _model(method, interval, owner, monitor_type):
    model = scene(iterations=128)
    grids = {"main": model}
    if method:
        fine = method(p1=point(LOWER), p2=point(UPPER), id="box", ratio=1)
        model.add(fine)
        grids["fine"] = fine
    dipole(model, (23, 14, 14), "z", frequency=4e9)
    x0, x1 = interval
    for name, grid in grids.items():
        if name == "fine" and x0 < 7:  # outside the padded box
            continue
        grid.add(gprMax.Material(er=4, se=0.5, mr=1, sm=0, id="tissue"))
        grid.add(gprMax.MaterialDensity(density=1000, material_ids="tissue"))
        grid.add(gprMax.Box(
            p1=point((x0, 13, 13)), p2=point((x1, 16, 16)), material_id="tissue",
            tag="target", averaging="n",
        ))
    monitor = monitor_type(
        frequencies=(4e9,), waveform_id="z", tags="target", id="probe",
        spectrum_limit="nyquist", normalisation="current_moment", target_amplitude=0.003,
    )
    grids[owner].add(monitor)
    return model, monitor


@pytest.mark.parametrize("monitor_type", [gprMax.SAR, gprMax.Radiometry])
@pytest.mark.parametrize("method,interval,owner,count", [
    (gprMax.SubGridHSG, (13, 15), "main", 18),
    (gprMax.SubGridHSG, (9, 10), "fine", 9),
    (gprMax.SubGridHSG, (9, 10), "main", 9),
    (gprMax.SubGridSHSG, (13, 15), "main", 18),
    (gprMax.SubGridSHSG, (9, 15), "main", 45),  # includes the face at x=11
    (gprMax.SubGridSHSG, (17, 18), "main", 9),
    (gprMax.SubGridSHSG, (7, 8), "fine", 9),  # auxiliary guard
])
def test_rejects_partial_or_auxiliary_fields(tmp_path, method, interval, owner, count, monitor_type):
    model, _ = _model(method, interval, owner, monitor_type)
    with pytest.raises(ValueError, match=rf"probe.*target.*{count} cell.*total field.*box"):
        solve(model, tmp_path / "invalid")
    assert not (tmp_path / "invalid.h5").exists()


@pytest.mark.parametrize("method,interval,owner", [
    (gprMax.SubGridHSG, (11, 17), "fine"),
    (gprMax.SubGridHSG, (5, 7), "main"),
    (gprMax.SubGridSHSG, (8, 10), "main"),
    (gprMax.SubGridSHSG, (8, 10), "fine"),
    (gprMax.SubGridSHSG, (9, 15), "fine"),
])
def test_physical_cells_match_uniform_grid(tmp_path, method, interval, owner):
    plain, expected = _model(None, interval, "main", gprMax.Radiometry)
    model, actual = _model(method, interval, owner, gprMax.Radiometry)
    solve(plain, tmp_path / "reference", subgrid=False)
    solve(model, tmp_path / "coupled")
    reference = expected.result.absorbed_power_density
    assert np.all(reference > 0)
    np.testing.assert_allclose(actual.result.absorbed_power_density, reference, rtol=1e-11)
