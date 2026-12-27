"""Shared-host assembly, ownership, scan reuse and output for multiple DGTD regions."""

from importlib.util import find_spec

import h5py
import numpy as np
import pytest

import gprMax as g
from examples.features.subgrids.dgtd_patches import scene
from gprMax.toolboxes.Utilities.outputfiles_merge import merge_files

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh"),
]


def run(model, path, **kwargs):
    g.run(
        scenes=[model],
        outputfile=path,
        log_level=40,
        hide_progress_bars=True,
        cpu_precision="double",
        gpu_precision="double",
        **kwargs,
    )


@pytest.mark.parametrize("mode", ["TM", "TE", "3D"])
@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_independent_regions(tmp_path, mode, backend, request):
    field = "Hz" if mode == "TE" else "Ez"
    traces = []
    for reverse in (False, True):
        gpu = [request.getfixturevalue("gpu_device")] if reverse and backend == "cuda" else None
        path = tmp_path / ("reverse" if reverse else "forward")
        run(scene(mode, reverse), path, gpu=gpu)
        with h5py.File(path.with_suffix(".h5")) as out:
            assert out["dgtd"].attrs["patch_count"] == 2
            fields = []
            for group in ("dgtd/near/", "dgtd/far/", ""):
                data = out[f"{group}rxs/rx1/{field}"][:]
                assert np.isfinite(data).all() and np.linalg.norm(data) > 0
                fields.append(data)
            assert np.argmax(abs(fields[0])) < np.argmax(abs(fields[1]))
            traces.append(np.stack(fields))
    np.testing.assert_allclose(*traces, rtol=1e-7, atol=1e-9)


def test_scan_and_preview(tmp_path):
    path = tmp_path / "preview"
    run(scene(), path, geometry_only=True, geometry_fixed=True, n=2)
    for name in ("near", "far"):
        for ext in ("msh", "vtkhdf", "scan.json"):
            assert list(tmp_path.glob(f"preview*.dgtd.{name}.{ext}"))
    run(scene(), tmp_path / "scan", geometry_fixed=True, n=2)
    paths = [tmp_path / f"scan{i}.h5" for i in (1, 2)]
    merged = tmp_path / "merged.h5"
    merge_files(paths, merged)
    with h5py.File(merged) as out, h5py.File(paths[0]) as ref:
        assert out["dgtd"].attrs["patch_count"] == 2
        for patch in ("near", "far"):
            name = f"dgtd/{patch}/rxs/rx1/Ez"
            np.testing.assert_array_equal(out[name][:, 1], ref[name][:])


def test_overlap_and_duplicate(tmp_path):
    model = scene()
    with pytest.raises(ValueError, match="Duplicate subgrid"):
        model.add(g.SubGridDGTD(id="near"))
    other = model.dgtd_regions[1]
    other.p1, other.p2 = model.dgtd_region.p1, model.dgtd_region.p2
    other.children.clear()
    with pytest.raises(ValueError, match="overlap including"):
        run(model, tmp_path / "overlap")
