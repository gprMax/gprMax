"""A transverse STEP section must retain metal faces as interior curves."""

import json
from importlib.util import find_spec

import numpy as np
import pytest

import gprMax as g
from examples.dgtd.step_assembly.dgtd_step import ASSEMBLY
from gprMax.dgtd.operator import read_mesh


def _patch_section(cut, cache):
    region = g.DGTDDomain((0, 0, 0), (np.inf, 0.024, 0.008))
    region.add(g.SurfaceImpedance(id="lining", resistance=185.0))
    region.add(
        g.STEPGeometry(
            ASSEMBLY / "PROBE_FED.stp",
            materials={
                "SUB": "laminate",
                "GROUND": "lining",
                "PATCH": "pmc",
                "DIE": None,
                "INNER": None,
                "OUTER": None,
                "port1": None,
            },
            origin=(0.012, 0.012, 0.004),
            sheet_faces={"PATCH": "z-", "GROUND": "z+"},
            section=cut,
            cache_dir=cache,
        )
    )
    region.add(g.DGTDMesh(preset=None, geometry_order=2))
    return read_mesh(region.make_spec())


@pytest.mark.skipif(
    not (find_spec("gmsh") and (find_spec("OCP") or find_spec("OCC"))),
    reason="Requires the dgtd and step extras",
)
@pytest.mark.integration
def test_step_sheet_section_preserves_hole_and_placement(tmp_path):
    # The ground plane has a 2.9 mm diameter hole. A cut through its centre
    # must give two separate curves. A cut outside it gives a single curve.
    for cut, pieces, length in ((0.012, 2, 0.0171), (0.015, 1, 0.020)):
        mesh = _patch_section(cut, tmp_path)
        assert not mesh.step_cache_hit
        parts = {p["name"]: p for p in json.loads(mesh.step_assembly)["parts"]}
        assert parts["GROUND"]["pieces"] == pieces
        assert parts["PATCH"]["pieces"] == 1
        for label, height, width in (("lining", 0.003492, length), ("pmc", 0.004, 0.00895)):
            nodes = mesh.vertices[mesh.edge_nodes[mesh.edge_group == label]]
            # x is projected onto the simulation plane. Heights and widths
            # are global metres, including the quadratic edge midpoints.
            np.testing.assert_allclose(nodes[:, :, 0], 0, atol=1e-12)
            np.testing.assert_allclose(nodes[:, :, 2], height, rtol=0, atol=1e-12)
            assert np.sum(abs(nodes[:, 1, 1] - nodes[:, 0, 1])) == pytest.approx(width)
        cached = _patch_section(cut, tmp_path)
        assert cached.step_cache_hit and cached.mesh_hash == mesh.mesh_hash
