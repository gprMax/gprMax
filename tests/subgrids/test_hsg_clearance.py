"""Subgrid coupling must sample physical fields, not another interface."""

import h5py
import numpy as np
import pytest

import gprMax as g


pytestmark = pytest.mark.integration
DL = 0.003


def point(index):
    return tuple(np.broadcast_to(index, (3,)) * DL)


def scene(steps=5):
    model = g.Scene()
    model.add(g.Discretisation(p1=point(1)))
    model.add(g.Domain(p1=point(42)))
    model.add(g.PMLThickness(thickness=4))
    model.add(g.OMPThreads(n=1))
    model.add(g.TimeWindow(iterations=steps))
    return model


def pair(model, gap, *, reverse=False, first=None, second=None):
    lower = 18 + np.array(gap)
    left = g.SubGridHSG(p1=point(10), p2=point(18), id="left", **(first or {"ratio": 1}))
    right = g.SubGridHSG(p1=point(lower), p2=point(lower + 8), id="right",
                         **(second or {"ratio": 1}))
    for box in (right, left) if reverse else (left, right):
        model.add(box)
    return left, right


def solve(model, path, **opts):
    g.run(scenes=[model], outputfile=path, subgrid=True, autotranslate=True,
          cpu_precision="double", hide_progress_bars=True, **opts)


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("gap, options", [
    (4, {"ratio": 1}), (5, {"ratio": 3}), (4, {"ratio": 3, "filter": False}),
])
def test_hsg_rejects_sampling_a_neighbours_return(tmp_path, axis, reverse, gap, options):
    model = scene()
    delta = [-8] * 3
    delta[axis] = gap
    pair(model, delta, reverse=reverse, second=options)
    with pytest.raises(ValueError, match="sampling intersects"):
        solve(model, tmp_path / "adjacent", geometry_only=True)


@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("gap, allowed", [(5, False), (6, True)])
def test_use_donor_separation_and_receiving_filter(tmp_path, reverse, gap, allowed):
    model = scene()
    pair(model, (gap, -8, -8), reverse=reverse,
         first={"ratio": 1, "is_os_sep": 3}, second={"ratio": 3, "is_os_sep": 1})
    if allowed:
        solve(model, tmp_path / "separated", geometry_only=True)
    else:
        with pytest.raises(ValueError, match="right: inner-surface sampling.*left"):
            solve(model, tmp_path / "adjacent", geometry_only=True)


@pytest.mark.parametrize("child, x, allowed", [
    (False, 12, False), (True, 12, True), (True, 6, False),
    (False, 9, True), (True, 9, True),
])
def test_hsg_drives_only_where_grid_contributes(tmp_path, child, x, allowed):
    model = scene()
    box = g.SubGridHSG(p1=point(10), p2=point(18), ratio=1, id="local")
    model.add(box)
    owner = box if child else model
    owner.add(g.Waveform(wave_type="impulse", amp=1, freq=1e9, id="pulse"))
    owner.add(g.HertzianDipole(p1=point((x, 14, 14)), polarisation="z", waveform_id="pulse"))
    if allowed:
        solve(model, tmp_path / "valid", geometry_only=True)
    else:
        with pytest.raises(ValueError, match="HertzianDipole.*outside its working region"):
            solve(model, tmp_path / "invalid", geometry_only=True)


@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("gap, allowed", [
    ((3, 3, 3), False), ((4, 3, 2), False), ((4, 3, 3), True),
    ((4, 0, 0), False), ((5, 0, 0), True),
])
def test_equal_resolution_neighbours_against_uniform(tmp_path, reverse, gap, allowed):
    """Reject shared H corrections, even when only one ordering is wrong."""
    def simulate(embedded):
        model = scene(95)
        a, b = pair(model, gap, reverse=reverse) if embedded else (model, model)
        a.add(g.Waveform(wave_type="ricker", freq=4e9, amp=1, id="pulse"))
        a.add(g.HertzianDipole(p1=point((14, 16, 15)), polarisation="z", waveform_id="pulse"))
        b.add(g.Rx(p1=point(np.array(gap) + (21, 22, 21)), outputs=["Ez"]))
        path = tmp_path / ("embedded" if embedded else "uniform")
        g.run(scenes=[model], outputfile=path, subgrid=embedded, autotranslate=True,
              cpu_precision="double", hide_progress_bars=True)
        prefix = "subgrids/right/" if embedded else ""
        with h5py.File(path.with_suffix(".h5")) as out:
            return out[prefix + "rxs/rx1/Ez"][:]

    if not allowed:
        with pytest.raises(ValueError, match="sampling intersects"):
            simulate(True)
        return
    reference = simulate(False)
    peak = np.max(np.abs(reference))
    assert peak > 0
    np.testing.assert_allclose(simulate(True), reference, atol=peak * 1e-12, rtol=0)
