"""Exercise automatic FDTD spacing independently of the solver configuration."""

from math import ceil, inf

import h5py
import numpy as np
import pytest
from scipy.constants import c

import gprMax as g
from gprMax.auto_discretisation import infer_spacing

pytestmark = pytest.mark.unit


def _scene(size=(0.3, 0.4, 0.5), freq=1e9):
    scene = g.Scene()
    scene.add(g.Domain(size))
    if freq is not None:
        scene.add(g.Waveform(wave_type="ricker", amp=1, freq=freq, id="pulse"))
    return scene


def test_round_up_band_and_material_sampling_without_mutating_scene():
    size = (0.3, 0.4, 0.5)
    scene = _scene(size)
    original = list(scene.single_use_objects)
    scene.add(g.Material(id="slab", er=4, mr=2, se=0, sm=0))
    scene.add(g.Material(id="conductor", er=100, mr=1, se=inf, sm=0))
    scene.add(g.Waveform(wave_type="sine", amp=0, freq=1e12, id="inactive"))
    step = c / (10 * 4e9 * np.sqrt(4 * 2))
    expected = [length / ceil(length / step) for length in size]
    assert infer_spacing(scene) == pytest.approx(expected)
    assert scene.single_use_objects == original


def test_material_response_across_band_and_database():
    scene = _scene()
    scene.add(g.MaterialFromDatabase(database="fundamental", material="vacuum", id="vac"))
    scene.add(g.Material(id="a", er=1, mr=1, se=0, sm=0))
    base = infer_spacing(scene)
    scene.add(g.AddDebyeDispersion(material_ids=["a"], poles=1, er_delta=[15], tau=[1e-13]))
    assert np.all(np.array(infer_spacing(scene)) < 0.26 * np.array(base))
    # Detuned Lorentz resonance inside the band is shorter than the high-frequency limit.
    scene = _scene()
    scene.add(g.Material(id="b", er=1, mr=1, se=0, sm=0))
    scene.add(g.AddLorentzDispersion(material_ids=["b"], poles=1, er_delta=[1], omega=[2e9], delta=[1e8]))
    assert np.all(np.array(infer_spacing(scene)) < 0.28 * np.array(base))


@pytest.mark.parametrize("axis", range(3))
def test_invariant_axis_spacing_and_metric_absorber(axis):
    size = [0.3, 0.4, 0.5]
    size[axis] = inf
    scene = _scene(tuple(size))
    scene.add(g.PMLThickness(thickness_m=0.02))
    spacing = infer_spacing(scene)
    assert spacing[axis] == min(spacing)
    assert np.allclose(0.02 / np.array(spacing), np.round(0.02 / np.array(spacing)))
    for length, width in zip(size, spacing):
        if length != inf:
            assert length / width == pytest.approx(round(length / width))


def test_design_band_uses_highest_analysis_frequency():
    scene = _scene(freq=None)
    scene.add(g.EigenmodeBand(id="b", fmin=1e9, fmax=3e9, points=10))
    scene.add(g.NTFFFrequencyTransform("surface", "transform", [2e9, 6e9]))
    assert max(infer_spacing(scene)) <= c / (10 * 6e9)


def test_box_and_curved_features_limit_spacing_but_subcell_wire_does_not():
    scene = _scene((0.05, 0.05, 0.05))
    scene.add(g.PMLThickness(thickness=0))
    scene.add(g.Box(p1=(0, 0, 0), p2=(0.05, 0.05, 0.001), material_id="pec"))
    scene.add(g.Sphere(p1=(0.01, 0.01, 0.01), r=0.002, material_id="pec"))
    scene.add(g.ThinWire(p1=(0.01, 0.01, 0.01), p2=(0.02, 0.01, 0.01), radius=1e-6))
    assert infer_spacing(scene) == pytest.approx((0.001, 0.001, 0.0005))


def test_cell_absorber_and_point_clearance():
    scene = _scene((0.04, 0.04, inf))
    scene.add(g.PMLThickness(thickness=(14, 22, 0, 14, 22, 0)))
    scene.add(g.HertzianDipole((0.004, 0.02, inf), "z", "pulse"))
    scene.add(g.Rx((0.02, 0.038, inf)))
    dx, dy, _ = infer_spacing(scene)
    assert 0.004 / dx >= 15
    assert 0.002 / dy >= 23


@pytest.mark.parametrize("wave_type", [None, "impulse", "user"])
def test_missing_design_band_requests_explicit_spacing(wave_type):
    scene = _scene(freq=None)
    if wave_type:
        scene.add(g.Waveform(wave_type=wave_type, amp=1, freq=1e9, id="pulse"))
    with pytest.raises(ValueError, match="Discretisation.*design band"):
        infer_spacing(scene)


@pytest.mark.parametrize("size", [(inf, inf, 1), (0, 1, 1), (-inf, 1, 1), (1, np.nan, 1)])
def test_invalid_domain(size):
    with pytest.raises(ValueError, match="positive extents"):
        infer_spacing(_scene(size))


def test_unallocatable_submicron_sphere_is_reported_before_build():
    scene = _scene()
    scene.add(g.Sphere(p1=(0.1, 0.1, 0.1), r=1e-9, material_id="pec"))
    with pytest.raises(ValueError, match="Automatic FDTD Discretisation.*cells"):
        infer_spacing(scene)


def test_preserve_voxel_pitch_without_a_waveform_and_reject_conflicts(tmp_path):
    scene = _scene(freq=None)
    pitch = (0.001, 0.002, 0.0025)
    for i, dx in enumerate((pitch, pitch, (0.001,) * 3)):
        path = tmp_path / f"voxel_{i}.h5"
        with h5py.File(path, "w") as f:
            f.attrs["dx_dy_dz"] = dx
        scene.add(g.GeometryObjectsRead(p1=(0, 0, 0), geofile=path, material_database="local"))
        if i < 2:
            assert infer_spacing(scene) == pitch
    with pytest.raises(ValueError, match="conflicting dx_dy_dz"):
        infer_spacing(scene)


@pytest.mark.parametrize("shape", ["triangle", "cylinder"])
def test_thickness_refines_only_the_normal_axis(shape):
    scene = _scene((0.05, 0.05, 0.05))
    scene.add(g.PMLThickness(0))
    if shape == "triangle":
        scene.add(
            g.Triangle(
                p1=(0, 0, 0), p2=(0.05, 0, 0), p3=(0, 0.05, 0), thickness=0.0005, material_id="pec"
            )
        )
    else:
        scene.add(
            g.Cylinder(p1=(0.025, 0.025, 0), p2=(0.025, 0.025, 0.0005), r=0.01, material_id="pec")
        )
    dx, dy, dz = infer_spacing(scene)
    assert dx == dy > 0.001
    assert dz == pytest.approx(0.00025)


def test_unused_metric_face_does_not_refine_the_grid():
    def settings(depth):
        scene = _scene((0.04,) * 3)
        scene.add(g.SymmetryBoundary(face="x0", type="pec"))
        scene.add(g.PMLThickness(thickness_m=(depth,) + (0.004,) * 5))
        scene.add(g.TimeWindow(iterations=5))
        scene.add(g.HertzianDipole((0.02,) * 3, "z", "pulse"))
        return scene.validate().settings

    baseline = settings(0)
    assert baseline["Grid cells"][0] == 20
    # This width on an active face would force 40000 cells along x.
    assert settings(0.004123) == baseline


@pytest.mark.parametrize("kind", [g.VoltageSource, g.TransmissionLine, g.NetworkTerminal])
def test_auto_spacing_for_named_and_directed_terminals(kind):
    def spacing(**position):
        scene = _scene()
        kwargs = dict(network_id="load", id="feed") if kind is g.NetworkTerminal else dict(
            waveform_id="pulse", resistance=50
        )
        scene.add(kind(**position, **kwargs))
        return infer_spacing(scene)

    a, b = (0.15, 0.2, 0.25), (0.29, 0.2, 0.25)
    np.testing.assert_equal(spacing(gap="feed", polarisation="x"), infer_spacing(_scene()))
    forward = spacing(p1=a, p2=b)
    np.testing.assert_equal(forward, spacing(p1=b, p2=a))
    assert forward[0] < infer_spacing(_scene())[0]


@pytest.mark.parametrize("freq", [None, 1e9])
def test_auto_spacing_includes_dgtd_band(freq):
    scene = _scene(freq=freq)
    region = g.SubGridDGTD((0.05,) * 3, (0.15,) * 3, id="patch")
    region.add(g.Waveform(wave_type="ricker", amp=1, freq=5e9, id="high"))
    scene.add(region)
    np.testing.assert_equal(infer_spacing(scene), infer_spacing(_scene(freq=5e9)))
