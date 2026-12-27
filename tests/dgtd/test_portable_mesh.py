"""Yee length, mesh and absorber conventions on standalone DGTD scenes."""

import json
from importlib.util import find_spec
from math import inf

import h5py
import numpy as np
import pytest
from scipy.constants import c

import gprMax as g
from gprMax.dgtd.pml_profiles import Profiles
from gprMax.dgtd.portable_mesh import prepare_mesh
from gprMax.dgtd.standalone import _objects, _pml_thickness


def _scene(extent=(0.1, 0.1, 0.1)):
    scene = g.Scene()
    region = g.DGTDDomain(p1=extent)
    scene.add(region)
    return scene, region


@pytest.mark.parametrize("axis", [None, 0, 1, 2])
def test_automatic_mesh_and_default_pml(axis):
    extent = [0.1, 0.1, 0.1]
    spacing = [0.002, 0.003, 0.004]
    expected = [0.02, 0.03, 0.04]
    if axis is not None:
        extent[axis], spacing[axis], expected[axis] = inf, 1e-6, 0.0
    scene, region = _scene(extent)
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=2e8, id="src"))
    prepare_mesh(scene, region, spacing, axis)
    assert region.p2 == tuple(extent)
    assert region.mesh.preset == "normal"
    assert region.mesh.max_size == (0.006 if axis == 0 else 0.004)
    assert region.mesh.max_frequency == 8e8
    np.testing.assert_allclose(_pml_thickness(_objects(scene), None), expected * 2)


def test_convergence_band_and_symmetry_with_deprecated_pml():
    scene, region = _scene()
    scene.add(g.PMLProps(formulation="UPML", thickness=4))
    scene.add(g.SymmetryBoundary(face="ymax", type="pmc"))
    region.add(g.PMLCFS(sigmascalingprofile="quartic"))
    region.add(g.DGTDSolver(convergence=g.DGTDConvergence(frequencies=(2e9,))))
    prepare_mesh(scene, region, (0.001, 0.002, 0.003), None)
    assert region.mesh.max_frequency == 2e9
    objects = _objects(scene)
    assert Profiles(objects).default.order == 4
    assert any(isinstance(obj, g.PMLFormulation) for obj in objects)
    assert any(isinstance(obj, g.SymmetryBoundary) for obj in objects)
    np.testing.assert_allclose(
        _pml_thickness(objects, None), [0.004, 0.008, 0.012, 0.004, 0.0, 0.012]
    )


def test_metric_thickness_and_explicit_mesh_override_spacing():
    scene, region = _scene((inf, 0.1, 0.1))
    region.add(g.PMLThickness(thickness_m=0.005))
    mesh = g.DGTDMesh(preset="fine", max_size=0.013, max_frequency=3.5e9)
    region.add(mesh)
    prepare_mesh(scene, region, (0.001, 0.002, 0.003), 0)
    assert region.mesh is mesh
    np.testing.assert_array_equal(_pml_thickness(_objects(scene), None), [0, 0.005, 0.005] * 2)


def test_no_band_uses_nominal_free_space_wavelength(caplog):
    scene, region = _scene()
    scene.add(g.PMLThickness(thickness=0))
    prepare_mesh(scene, region, (0.01,) * 3, None)
    assert region.mesh.max_size == 0.02
    assert c / region.mesh.max_frequency == pytest.approx(0.1)
    assert "DGTDMesh(max_frequency" in caplog.text
    np.testing.assert_array_equal(_pml_thickness(_objects(scene), None), np.zeros(6))


def test_supplied_mesh_keeps_elements_and_uses_yee_pml_units(tmp_path):
    scene, region = _scene()
    path = tmp_path / "supplied.msh"
    path.touch()  # Building the specification checks the file before Gmsh reads it.
    region.add(g.GmshGeometry(path))
    prepare_mesh(scene, region, (0.001,) * 3, None)
    assert region.make_spec().mesh_sizing is None
    np.testing.assert_allclose(_pml_thickness(_objects(scene), None), [0.01] * 6)


@pytest.mark.parametrize("counts", [-1, True, 1.0, (1, 2), (0, True, 1, 2, 3, 4)])
def test_invalid_pml_counts(counts):
    scene, region = _scene()
    scene.add(g.PMLThickness(thickness=counts))
    with pytest.raises(ValueError, match="integer cell counts"):
        prepare_mesh(scene, region, (0.001,) * 3, None)


@pytest.mark.parametrize(
    "obj, reason",
    [
        (g.PMLFormulation("HORIPML"), "UPML"),
        (g.PMLProps(formulation="MRIPML"), "UPML"),
        (g.PMLCFS(alphamax=1), "alpha"),
        (g.PMLThickness(thickness=3), "only one PML"),
    ],
)
def test_reject_incompatible_or_duplicate_pml(obj, reason):
    scene, region = _scene()
    scene.add(g.PMLThickness(thickness=4))
    region.add(obj)
    with pytest.raises(ValueError, match=reason):
        prepare_mesh(scene, region, (0.001,) * 3, None)


def test_default_absorbers_must_leave_an_interior():
    scene, region = _scene()
    with pytest.raises(ValueError, match="Reduce PMLThickness"):
        prepare_mesh(scene, region, (0.005,) * 3, None)


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_planar_solution_records_asymmetric_face_depths_and_mesh(tmp_path):
    scene, _ = _scene((0.06, 0.08, inf))
    scene.add(g.Discretisation((0.004, 0.005, 0.001)))
    scene.add(g.TimeWindow(iterations=2))
    scene.add(g.OMPThreads(n=1))
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=3e8, id="src"))
    scene.add(g.PMLThickness(thickness=(3, 4, 5, 6, 7, 8)))
    g.run(scenes=[scene], outputfile=tmp_path / "portable", log_level=40)
    with h5py.File(tmp_path / "portable.h5") as output:
        attrs = output["dgtd"].attrs
        assert attrs["pml_formulation"] == "Cartesian UPML"
        np.testing.assert_allclose(attrs["pml_thickness_m"], [0.012, 0.02, 0, 0.024, 0.035, 0])
        sizing = json.loads(attrs["mesh_sizing"])
        assert sizing["max_frequency_hz"] == 1.2e9
        assert sizing["max_size"] == 0.008
