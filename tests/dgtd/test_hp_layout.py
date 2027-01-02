"""Transfers at the boundary of the compact affine volume solver."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.hp import configure
from gprMax.dgtd.hp_volume import PackedVolume
from gprMax.dgtd.native_ports import _row
from gprMax.dgtd.standalone import _compact_eligible
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.volume.run import cube


def test_sparse_sources_observations_and_export(tmp_path):
    op = cube(1, 6)
    op.spec.hp_refinement = _DegreePolicy(orders=[2, 1, 6, 4, 3, 5])
    hp = configure(op, [])
    layout = PackedVolume(op)
    rng = np.random.default_rng(163)
    values = rng.normal(size=layout.size)
    ids = rng.integers(0, op.size, 500)
    row = _row(ids, rng.normal(size=ids.size), op.size)
    expanded = hp.prolongation @ values.reshape(-1, 6)
    obs = layout.row(row)
    lift = layout.row(row, lift=True)
    np.testing.assert_allclose(obs @ values, row @ expanded.ravel(), atol=1e-12)
    source = hp.restriction @ row.toarray().reshape(-1, 6)
    np.testing.assert_allclose(lift.toarray().ravel(), source.ravel(), atol=1e-12)
    assert obs.has_canonical_format and lift.has_canonical_format
    np.testing.assert_array_equal(layout.starts([2]), hp.offsets[[2]])
    with pytest.raises(ValueError, match="maximum degree"):
        layout.starts([0, 2])
    mask = np.array([True, False, True, False, True, False])
    nodes = np.concatenate(
        [np.arange(hp.offsets[k], hp.offsets[k + 1]) for k in np.flatnonzero(mask)]
    )
    np.testing.assert_array_equal(layout.nodes(mask), nodes)
    expected = expanded.reshape(op.k, op.n, 6)
    np.testing.assert_allclose(layout.expand(values, 1, 5), expected[1:5], atol=1e-13)
    with h5py.File(tmp_path / "fields.h5", "w") as h:
        layout.write(h, values)
        np.testing.assert_allclose(h["final_fields"][:], expected, atol=1e-13)


def test_diagnostics_require_expanded_fields():
    op = cube(1, 5)
    assert _compact_eligible(op, SimpleNamespace(), [])
    assert not _compact_eligible(op, SimpleNamespace(convergence=object()), [])
    assert not _compact_eligible(op, SimpleNamespace(pilot=object()), [])
    for cls in (g.EigenmodePort, g.Snapshot, g.SAR, g.Radiometry, g.NTFFSurface):
        assert not _compact_eligible(op, SimpleNamespace(), [object.__new__(cls)])
    op.curved = object()
    assert not _compact_eligible(op, SimpleNamespace(), [])


def test_smooth_mode_on_larger_tetrahedra():
    from testing.dgtd.hp_refinement.volume.run import run

    small = run(2, "small56", 1)
    large = run(2, "large56", 1)
    assert small["active_dofs"] == large["active_dofs"]
    assert large["steps"] < small["steps"]
    assert large["field_error"] < small["field_error"] / 5
    assert 0.999999 < large["energy_ratio"] <= 1
