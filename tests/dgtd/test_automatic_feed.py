"""Mesh-independent 3D terminal radii on native CAD and imported meshes."""

from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.constants import c

import gprMax as g
import gprMax.config as config
from gprMax.dgtd.geometry import mass_matrices
from gprMax.dgtd.operator import DGOperator, read_mesh
from gprMax.dgtd.terminal import terminal_metadata, terminal_rows
from gprMax.materials import Material
from tests.dgtd.test_dgtd_native_ports import _box


def test_imported_mesh_integrates_transverse_variation():
    """Integrating y² distinguishes a volume from the old directed path."""
    op = _box()
    a, b, radius = (0.1, 0.47, 0.4), (1.9, 0.47, 0.4), 0.075
    op.spec.terminal_columns = ((a, b, radius, 3.6 * radius),)
    source = g.VoltageSource(p1=a, p2=b, waveform_id="pulse", resistance=50)
    cells, length, measure, lift, beta = terminal_rows(op, source)
    u = np.zeros((op.k, op.n, 6))
    u[:, :, 0] = (op.ref.nodes @ op.xyz)[..., 1] ** 2
    expected = -length * (a[1]**2 + radius**2 / 4)
    np.testing.assert_allclose(measure @ u.ravel(), expected, atol=1e-13, rtol=1e-12)
    mass = mass_matrices(op, cells)
    current = lift.toarray().reshape(u.shape)[cells, :, 0]
    np.testing.assert_allclose(np.einsum("ki,kij,kj", u[cells, :, 0], mass, current), expected)
    assert 0 < beta < length / (np.pi * radius**2)
    reverse = g.VoltageSource(p1=b, p2=a, waveform_id="pulse", resistance=50)
    for x, y in zip(terminal_rows(op, reverse)[2:4], (measure, lift)):
        np.testing.assert_allclose(x.toarray(), -y.toarray(), atol=1e-13)


def _domain(coupled=False, **options):
    cls = g.SubGridDGTD if coupled else g.DGTDDomain
    region = cls((0,) * 3, (0.012,) * 3)
    region.add(g.DGTDMesh(max_frequency=3e9, **options))
    return region


@pytest.mark.parametrize("coupled", [False, True])
def test_line_keeps_fixed_dimensions_without_cad_partition(coupled):
    region = _domain(coupled)
    a, b = (0.006, 0.006, 0.004), (0.006, 0.006, 0.008)
    line = g.TransmissionLine(p1=b, p2=a, waveform_id="pulse", resistance=50)
    region.add(line)
    first = region.make_spec()
    other = region.make_spec()
    assert len(first.solid_cad["solids"]) == len(other.solid_cad["solids"]) == 0
    assert not region.solids
    radius = c / 3e11
    assert first.terminal_columns == other.terminal_columns == ((a, b, radius, 3.6 * radius),)
    assert line.point == b and line.p2 == a and line.gap is None


def test_spacing_and_contact_caps():
    region = _domain()
    for x in (0.006, 0.007):
        region.add(g.VoltageSource(
            p1=(x, 0.006, 0.004), p2=(x, 0.006, 0.008), waveform_id="drive", resistance=50
        ))
    spec = region.make_spec()
    np.testing.assert_allclose([col[2] for col in spec.terminal_columns], 0.000125)
    region.add(g.Box(p1=(0.0057, 0.005, 0.001), p2=(0.0063, 0.007, 0.004), material_id="pec"))
    np.testing.assert_allclose(region.make_spec().terminal_columns[0][2], 0.000075)


@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("order", [1, 2])
def test_unmeshed_two_point_feed_retains_dielectric(monkeypatch, coupled, order):
    monkeypatch.setattr(config, "sim_config", SimpleNamespace(em_consts=config.SimulationConfig.em_consts))
    region = _domain(coupled, geometry_order=order)
    region.add(g.Box(p1=(0.003,) * 3, p2=(0.009,) * 3, material_id="glass"))
    line = g.TransmissionLine(
        p1=(0.006, 0.006, 0.008), p2=(0.006, 0.006, 0.004), waveform_id="pulse", resistance=50
    )
    region.add(line)
    air, glass = Material(0, "free_space"), Material(1, "glass")
    glass.er = 4
    spec = region.make_spec()
    mesh = read_mesh(spec, materials=(air, glass))
    op = DGOperator(mesh, spec, (air, glass), {}, 1.0, 1.0)
    cells, length, measure, lift, beta = terminal_rows(op, line)
    area = np.pi * (c / 3e11)**2
    assert all(op.volume_names[cells] == "glass")
    assert length == pytest.approx(0.004)
    assert beta > 0
    assert measure.sum() == pytest.approx(length)
    current = lift.toarray().reshape(op.k, op.n, 6)[cells, :, 2]
    mass = mass_matrices(op, cells)
    integrated = np.einsum("kij,kj->ki", mass, current)
    np.testing.assert_allclose(4 * integrated, measure.toarray().reshape(op.k, op.n, 6)[cells, :, 2], atol=1e-14)
    assert terminal_metadata(op, line)["FeedArea"] == pytest.approx(area)


@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_automatic_line_output(tmp_path):
    scene = g.Scene()
    region = _domain(geometry_order=1, max_size=0.003)
    region.add(g.Waveform(id="pulse", amp=1, freq=1e9, wave_type="sine"))
    region.add(g.TransmissionLine(
        p1=(0.006, 0.006, 0.004), p2=(0.006, 0.006, 0.008), waveform_id="pulse", resistance=50
    ))
    scene.add(region)
    scene.add(g.OMPThreads(2))
    scene.add(g.TimeWindow(time=1e-12))
    with pytest.warns(UserWarning, match=r"regularization uses radius = 0\.000999308193 m.*volume feed"):
        g.run(scenes=[scene], outputfile=tmp_path / "feed", hide_progress_bars=True)
    with h5py.File(tmp_path / "feed.h5") as f:
        attrs = f["tls/tl1"].attrs
        assert attrs["FeedModel"] == "finite_radius"
        assert attrs["FeedRadius"] == pytest.approx(c / 3e11)
        assert attrs["FeedArea"] == pytest.approx(np.pi * (c / 3e11)**2)
        assert np.isfinite(f["tls/tl1/Itotal"][:]).all()


@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("single", [False, True])
def test_mesh_frequency_from_output_never_resizes_drive(coupled, single):
    from gprMax.dgtd.coupled_refinement import pilot_template, refine_regions
    from gprMax.dgtd.portable_mesh import prepare_mesh

    scene = g.Scene()
    cls = g.SubGridDGTD if coupled else g.DGTDDomain
    region = cls((0,) * 3, (0.012,) * 3)
    region.add(g.Waveform(id="pulse", amp=1, freq=1e9, wave_type="sine"))
    placement = (
        dict(p1=(0.006,) * 3, polarisation="z") if single
        else dict(p1=(0.006, 0.006, 0.004), p2=(0.006, 0.006, 0.008))
    )
    region.add(g.TransmissionLine(**placement, waveform_id="pulse", resistance=50))
    region.add(g.DGTDVolumeDFT((0.006,) * 3, (0.006,) * 3, (1,) * 3, (8e9,)))
    scene.add(region)
    spec = region.make_spec()
    assert spec.mesh_sizing.max_frequency == 8e9
    assert spec.terminal_columns[0][2] == pytest.approx(c / 4e11)
    if coupled:
        # A sibling's pilot rebuilds even a non-refining patch without its outputs.
        template = pilot_template(scene, None)
        refine_regions(SimpleNamespace(dgtd=spec, dgtd_region=region), template)
        region = template[0].dgtd_region
    else:
        prepare_mesh(scene, region, (0.0001,) * 3, None, preview=True)
    assert region.mesh.max_frequency == 8e9
    rebuilt = region.make_spec()
    assert rebuilt.terminal_columns == spec.terminal_columns
    assert rebuilt.solid_cad["solids"] == spec.solid_cad["solids"]


def test_wall_inside_terminal_and_mixed_overlaps_are_rejected():
    from gprMax.dgtd.terminal import validate_support

    line = g.TransmissionLine(p1=(0.1, 0.47, 0.4), p2=(1.9, 0.47, 0.4), waveform_id="w", resistance=50)
    op = _box()
    op.plus[:] = -1  # Internal PEC sheets split all six tetrahedra.
    with pytest.raises(ValueError, match="crosses a wall"):
        terminal_rows(op, line)
    resistor = g.VoltageSource(gap="gap", polarisation="x", resistance=10, waveform_id="w")
    with pytest.raises(ValueError, match="overlaps a named gap"):
        validate_support(_box(), [(line, False), (resistor, False)])
    region = _domain()
    for axis in (0, 1):
        a, b = np.full(3, 0.006), np.full(3, 0.006)
        a[axis], b[axis] = 0.004, 0.008
        region.add(g.VoltageSource(p1=tuple(a), p2=tuple(b), resistance=50, waveform_id="w"))
    with pytest.raises(ValueError, match="Overlapping"):
        region.make_spec()


@pytest.mark.parametrize("order", [2, 3])
def test_curved_cut_respects_physical_bounds_and_uniform_field(order):
    from tests.dgtd.test_curved_maxwell import _mesh

    op = _mesh(2, order)
    a, b = (0.2, 0.2, -0.1), (0.2, 0.2, 0.1)
    op.spec.terminal_columns = ((a, b, 0.02, 0.072),)
    source = g.TransmissionLine(p1=a, p2=b, waveform_id="w", resistance=50)
    cells, length, measure, _, _ = terminal_rows(op, source)
    assert set(cells) == {0, 1}
    assert measure.sum() == pytest.approx(-length)
    a, b = (0.2, -1e-6, -0.2), (0.2, 0.1, -0.2)
    op.spec.terminal_columns = ((a, b, 0.02, 0.072),)
    with pytest.raises(ValueError, match="domain boundary|outside"):
        terminal_rows(op, g.TransmissionLine(p1=a, p2=b, waveform_id="w", resistance=50))


@pytest.mark.parametrize("kind", [g.VoltageSource, g.TransmissionLine, g.NetworkTerminal])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_one_point_is_equivalent_to_centered_endpoints(kind, axis):
    op = _box()
    op.spec.feed_frequency = 100e6
    center = np.array([1.0, 0.5, 0.5])
    offset = np.eye(3)[axis] * (c / (20 * op.spec.feed_frequency))
    options = (
        dict(network_id="load", id="n") if kind is g.NetworkTerminal
        else dict(waveform_id="w", resistance=50)
    )
    point = kind(p1=tuple(center), polarisation="xyz"[axis], **options)
    pair = kind(p1=tuple(center - offset), p2=tuple(center + offset), **options)
    cells, length, voltage, current, beta = terminal_rows(op, point)
    other, span, measure, lift, rate = terminal_rows(op, pair)
    assert length == pytest.approx(c / 1e9)
    assert length == span and beta == rate
    np.testing.assert_array_equal(cells, other)
    np.testing.assert_array_equal(voltage.toarray(), measure.toarray())
    np.testing.assert_array_equal(current.toarray(), lift.toarray())
    assert point.p2 is None
    np.testing.assert_array_equal(terminal_metadata(op, point)["Position"], center)


def test_one_point_never_shortens_a_feed_or_uses_a_mesh_length():
    region = g.DGTDDomain((0.012,) * 3)
    region.add(g.VoltageSource(p1=(0.006,) * 3, polarisation="x", resistance=50, waveform_id="drive"))
    with pytest.raises(ValueError, match="one-point DGTD feed needs a design frequency"):
        region.make_spec()
    region.add(g.DGTDMesh(max_frequency=1e9))
    with pytest.raises(ValueError, match="outside the domain"):
        region.make_spec()
