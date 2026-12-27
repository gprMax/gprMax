"""Perfect-conductor material aliases must remove interiors from native DG meshes."""

from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.operator import read_mesh
from gprMax.materials import create_built_in_materials


@pytest.mark.parametrize("law", ["pec", "pmc"])
@pytest.mark.parametrize("owner", [g.DGTDDomain, g.SubGridDGTD])
def test_alias_inherited_from_scene_or_region(owner, law):
    region = owner((0,) * 3, (0.01,) * 3)
    region.add(g.DGTDMesh(max_frequency=2e9))
    region.add(g.Plate(p1=(0.003,) * 3, p2=(0.007, 0.007, 0.003), material_id="wall"))
    declared = g.MaterialFromDatabase(database="fundamental", material=law, id="wall")
    spec = region.make_spec([declared])
    assert spec.solid_cad["solids"][0][1]["material_id"] == law
    assert region.solids[0][1]["material_id"] == "wall"
    region.add(declared)
    assert region.make_spec().solid_cad["solids"] == spec.solid_cad["solids"]


def test_alias_is_specific_to_the_current_build():
    region = g.DGTDDomain((0.01,) * 3, mesh=g.DGTDMesh(max_frequency=2e9))
    solid = g.Box(p1=(0.003,) * 3, p2=(0.007,) * 3, material_id="load")
    for se, sm, expected in (("inf", 0, "pec"), (0, np.inf, "pmc"), (1e8, 0, "load")):
        material = g.Material(id="load", er=1, mr=1, se=se, sm=sm)
        spec = region.make_spec([material], scene_geometry=[solid])
        assert spec.solid_cad["solids"][0][1]["material_id"] == expected
        assert solid.kwargs["material_id"] == "load"


def test_ambiguous_conductors_rejected_before_meshing():
    region = g.DGTDDomain((0.01,) * 3, mesh=g.DGTDMesh(max_frequency=2e9))
    material = g.Material(id="metal", er=1, mr=1, se=np.inf, sm=0)
    dual = g.Material(id="metal", er=1, mr=1, se=np.inf, sm=np.inf)
    bounds = dict(p1=(0.003,) * 3, p2=(0.007,) * 3)
    with pytest.raises(ValueError, match="both se=inf and sm=inf"):
        region.make_spec([dual], scene_geometry=[g.Box(**bounds, material_id="metal")])
    directional = g.Box(**bounds, material_ids=["free_space", "metal", "free_space"])
    with pytest.raises(ValueError, match="perfect conductor 'metal'"):
        region.make_spec([material], scene_geometry=[directional])
    with pytest.raises(ValueError, match="bulk volume"):
        region.make_spec([material], scene_geometry=[g.Box(**bounds, material_id="metal", tag="wall")])
    terrain = g.FractalBox(**bounds, id="terrain", mixing_model_id="metal", n_materials=1)
    with pytest.raises(ValueError, match="FractalBox requires bulk media"):
        region.make_spec([material], scene_geometry=[terrain])


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("dim", [2, 3])
def test_alias_excludes_conductor_interior_from_mesh(monkeypatch, dim):
    monkeypatch.setattr(
        g.config, "sim_config", SimpleNamespace(em_consts=g.config.SimulationConfig.em_consts)
    )
    grid = SimpleNamespace(materials=[])
    create_built_in_materials(grid)
    material = g.Material(id="mirror", er=1, mr=1, se=0, sm=np.inf)
    material.build(grid)
    extent = (0.01, 0.01, np.inf if dim == 2 else 0.01)
    lower = (0.003, 0.003, 0.0 if dim == 2 else 0.003)
    upper = (0.007, 0.007, np.inf if dim == 2 else 0.007)
    region = g.DGTDDomain(extent, mesh=g.DGTDMesh(max_frequency=2e9, max_size=0.003, geometry_order=1))
    region.add(g.Box(p1=lower, p2=upper, material_id="mirror"))
    mesh = read_mesh(region.make_spec([material]), materials=grid.materials)
    if dim == 2:
        assert set(mesh.edge_group) == {"pec", "pmc"}
        assert set(mesh.tri_group) == {"free_space"}
        points = mesh.points[mesh.tri]
    else:
        assert set(mesh["tri_names"]) == {"pec", "pmc"}
        assert set(mesh["tet_names"]) == {"free_space"}
        points = mesh["vertices"][mesh["tet"]]
    measure = np.abs(np.linalg.det(points[:, 1:] - points[:, :1])).sum() / (2 if dim == 2 else 6)
    assert measure == pytest.approx(0.01**dim - 0.004**dim, abs=1e-14)
