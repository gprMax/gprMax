"""The standalone solver accepts shared controls without mutating them."""

from math import inf

import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.portable import prepare_scene


def _scene(*controls, **kwargs):
    scene = g.Scene()
    scene.add(g.DGTDDomain(**kwargs))
    for obj in controls:
        scene.add(obj)
    return scene


@pytest.mark.parametrize("extent", [(1, 2, 3), (1, inf, 3)])
def test_extent_shorthand_and_explicit_controls(extent):
    mesh = g.DGTDMesh(max_frequency=1e9)
    solver = g.DGTDSolver(time_integrator="rk4")
    domain = g.DGTDDomain(p1=extent, mesh=mesh, solver=solver)
    assert domain.p1 == (0, 0, 0)
    assert domain.p2 == extent
    assert domain.mesh is mesh and domain.solver is solver
    translated = g.DGTDDomain((-1, -1, -1), extent)
    assert translated.p1 == (-1, -1, -1)
    assert translated.p2 == extent


@pytest.mark.parametrize("extent", [(True, 2, 3), (0, 2, 3), (inf, inf, 3), (1, 2)])
def test_invalid_extent(extent):
    with pytest.raises(ValueError):
        g.DGTDDomain(extent)


@pytest.mark.parametrize("keyword", ["mesh", "solver"])
def test_reject_untyped_settings(keyword):
    with pytest.raises(TypeError, match="DGTDDomain expected"):
        g.DGTDDomain((1, 2, 3), **{keyword: {}})


@pytest.mark.parametrize("integrator, default", [("auto", 0.25), ("rk4", 0.75), ("ab3", 0.25)])
def test_stability_scales_own_clock_once(integrator, default):
    solver = g.DGTDSolver(time_integrator=integrator)
    scene = _scene(g.TimeStepStabilityFactor(0.8), p1=(1, 2, 3), solver=solver)
    for _ in range(2):
        prepared, spacing = prepare_scene(scene)
        assert spacing is None
        assert prepared.dgtd_domain.solver.courant == pytest.approx(default * 0.8)
        assert not prepared.single_use_objects
        assert scene.dgtd_domain.solver is solver and solver.courant is None
        assert len(scene.single_use_objects) == 1


def test_native_domain_is_unchanged():
    scene = _scene(p1=(1, 2, 3))
    prepared, spacing = prepare_scene(scene)
    assert prepared is scene and spacing is None


def test_conflicting_controls():
    with pytest.raises(ValueError, match="either Domain or DGTDDomain"):
        prepare_scene(_scene(g.Domain((1, 2, 3)), p1=(1, 2, 3)))
    with pytest.raises(ValueError, match="explicit DGTDSolver"):
        prepare_scene(_scene(g.TimeStepStabilityFactor(0.8), solver=g.DGTDSolver(courant=0.1)))
    spacing = g.Discretisation((0.1,) * 3)
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_scene(_scene(spacing, spacing, p1=(1, 2, 3)))
    with pytest.raises(ValueError, match="explicit DGTDDomain size"):
        prepare_scene(_scene(spacing))
    with pytest.raises(ValueError, match="at least two cells"):
        prepare_scene(_scene(spacing, p1=(1, 2, 0.1)))


def test_repeat_prepare_preserves_original_domain_and_pml():
    spacing = g.Discretisation((0.001, 0.002, 0.003))
    pml = g.PMLThickness(thickness=4)
    scene = _scene(spacing, pml, p1=(0.1, inf, 0.1))
    for _ in range(2):
        prepared, steps = prepare_scene(scene)
        np.testing.assert_allclose(steps, [0.001, 0.002, 0.003])
        (width,) = prepared.single_use_objects
        np.testing.assert_allclose(width.thickness_m, [0.004, 0, 0.012] * 2)
        assert scene.single_use_objects == [spacing, pml]
        assert prepared.dgtd_domain.mesh.max_size == 0.002
        assert scene.dgtd_domain.mesh.max_size is None
