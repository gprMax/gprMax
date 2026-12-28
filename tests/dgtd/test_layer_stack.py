"""Propagation through multiple interfaces, including local dispersion on shared edges."""

from importlib.util import find_spec

import h5py
import numpy as np
import pytest

import gprMax as g
from examples.dgtd_subgrid.layers.dgtd_layers import scene


def test_mixed_edge_keeps_both_pole_histories():
    from types import SimpleNamespace

    from gprMax.dgtd.bulk import pole_matrices
    from gprMax.dgtd.layers import LayerBoundary
    from gprMax.materials import DispersiveMaterial, Material

    layers = []
    for i, er in enumerate((2.0, 4.0)):
        medium = DispersiveMaterial(i, f"soil{i}")
        medium.er = er
        medium.type = "debye"
        medium.poles = 1
        medium.tau.append((i + 1) * 20e-12)
        medium.deltaer.append(0.5)
        layers.append(medium)
    mixed = Material(2, Material.create_compound_id(*layers))
    grid = SimpleNamespace(materials=[*layers, mixed])
    layer = LayerBoundary(1, (5,), tuple(layers))
    edges = layer.edge_poles(grid, np.array([0, 2, 1, 2]))
    assert len(edges) == 2
    first, second = edges.laws[2]
    for i, pole in enumerate((first, second)):
        original = pole_matrices(layers[i])[0]
        assert pole[0] == pytest.approx(original[0] * layers[i].er / 6)
        np.testing.assert_array_equal(pole[1:], original[1:])
    rows = list(edges.blocks(3, np.zeros(4)))
    np.testing.assert_array_equal(rows[-1][0], [4, 6])
    assert sum(len(ids) * len(poles) for ids, _, poles in rows) == 6


def stack(mode, coupled):
    model = scene(mode, coupled=coupled, target=False)
    extent = 0.16 if mode == "3D" else np.inf
    model.add(g.DispersiveAveraging(True))
    model.add(g.AddDebyeDispersion(poles=1, er_delta=[0.5], tau=[60e-12], material_ids=["soil"]))
    model.add(g.Material(id="loam", er=2.5, mr=1, se=0.005, sm=0))
    model.add(g.Box(p1=(0, 0.07, 0), p2=(0.16, 0.08, extent), material_id="loam"))
    if coupled:
        region = model.dgtd_region
        region.add(
            g.Box(p1=(0.06, 0.07, region.p1[2]), p2=(0.10, 0.08, region.p2[2]), material_id="loam")
        )
    return model


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("mode", ["TM", "TE", "3D"])
@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_layer_stack(mode, backend, tmp_path, request):
    gpu = [request.getfixturevalue("gpu_device")] if backend == "cuda" else None
    traces = []
    for coupled in (False, True):
        path = tmp_path / ("insert" if coupled else "reference")
        g.run(
            scenes=[stack(mode, coupled)],
            outputfile=path,
            log_level=40,
            hide_progress_bars=True,
            cpu_precision="double",
            gpu_precision="double",
            gpu=gpu if coupled else None,
        )
        with h5py.File(path.with_suffix(".h5")) as out:
            channel = "Hz" if mode == "TE" else "Ez"
            traces.append(np.asarray([out[f"rxs/rx{i}/{channel}"][:] for i in (1, 2)]))
            if coupled:
                meta = out["dgtd"].attrs
                np.testing.assert_array_equal(meta["yee_layer_index"], [14, 16])
                assert meta["yee_electric_poles"] == 1
    reference, actual = traces
    scale = np.linalg.norm(reference, axis=1)
    assert np.all(scale > 0)
    transmission, upstream = np.linalg.norm(actual - reference, axis=1) / scale
    assert transmission < 0.1 and upstream < 0.025
