"""SourceStudy keeps a magnetic frill terminated when its generator is off."""

import json
from importlib.util import find_spec

import h5py
import numpy as np
import pytest

import gprMax as g
from tests.dgtd.test_native_frill import antenna


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_source_study_scales_frill_and_preserves_passive_load(tmp_path, backend, request):
    region, frill = antenna()
    # Keep the line centred 3 mm above the ground plane.
    line = g.TransmissionLine(
        (0.021, 0.015, 0.001), "z", 1200.0, "w", p2=(0.021, 0.015, 0.005)
    )
    region.add(line)
    scene = g.Scene()
    scene.add(region)
    scene.add(g.OMPThreads(1))
    scene.add(g.TimeWindow(iterations=16))
    study = g.SourceStudy(
        [
            g.StudyCase("frill", [g.ObjectState(frill)]),
            g.StudyCase("both", [g.ObjectState(frill, scale=-0.5), g.ObjectState(line)]),
            g.StudyCase("line", [g.ObjectState(line)]),
        ]
    )
    gpu = [request.getfixturevalue("gpu_device")] if backend == "cuda" else None
    g.run(
        scenes=[scene],
        study=study,
        outputfile=tmp_path / "scan",
        gpu=gpu,
        log_level=40,
        hide_progress_bars=True,
    )

    with (
        h5py.File(tmp_path / "scan1.h5") as first,
        h5py.File(tmp_path / "scan2.h5") as both,
        h5py.File(tmp_path / "scan3.h5") as last,
    ):
        key = "magnetic_frill_source_1"
        assert json.loads(both["study/resolved_case"][()])["objects"][key]["scale"] == -0.5
        assert not json.loads(last["study/resolved_case"][()])["objects"][key]["active"]
        assert both["study"].attrs["GeometryReused"]
        driven, scaled, passive = (case["frills/frill1"] for case in (first, both, last))
        assert driven["Vinc"][0] == 1.0
        np.testing.assert_allclose(scaled["Vinc"][:], -0.5 * driven["Vinc"][:])
        assert not np.any(passive["Vinc"][:])
        assert np.any(passive["Itotal"][:])
        np.testing.assert_allclose(passive["Vtotal"][:], -frill.zcoax * passive["Itotal"][:])
        for trace in ("Vtotal", "Itotal"):
            expected = passive[trace][:] - 0.5 * driven[trace][:]
            np.testing.assert_allclose(scaled[trace][:], expected, atol=1e-13)
