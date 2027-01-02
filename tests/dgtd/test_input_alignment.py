"""Checks shared by native, standalone and embedded DGTD input declarations."""

from dataclasses import replace
from math import sin
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from tests.dgtd.gmsh_support import run_in_gmsh

import gprMax as g
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.field_monitors import FieldLocator, FieldMonitors, FieldSnapshot, array_points
from gprMax.dgtd.monitors2d import FieldMonitors2D, LineSources, planar_point
from gprMax.dgtd.patches import region_inputs
from gprMax.dgtd.portable_sources import prepare_reference_objects
from gprMax.toolboxes.Utilities.receiver_identity import (
    match_receiver,
    receiver_catalogue,
    select_receiver,
)
from gprMax.waveforms import Waveform
from tests.dgtd.test_dgtd_native_ports import _box
from tests.dgtd.test_standalone2d import _pair


@pytest.mark.parametrize("modal", [False, True])
@pytest.mark.parametrize("override", [None, 8e9])
@pytest.mark.parametrize("planar", [False, True])
def test_subgrid_resolves_referenced_waveform_in_sibling(planar, override, modal):
    def corners(lo, hi):
        return (lo, lo, 0 if planar else lo), (hi, hi, np.inf if planar else hi)

    scene = g.Scene()
    scene.add(g.Domain(corners(0, 0.2)[1]))
    scene.add(g.Discretisation((0.002,) * 3))
    scene.add(g.TimeWindow(iterations=3))
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=1e9, id="low"))
    a = g.SubGridDGTD(*corners(0.02, 0.08), id="a")
    b = g.SubGridDGTD(*corners(0.12, 0.18), id="b")
    scene.add(a)
    scene.add(b)
    a.add(g.DGTDMesh(max_frequency=override))
    if modal:
        a.add(g.EigenmodeExcitation(port=1, mode=1, waveform="high"))
    else:
        a.add(g.HertzianDipole((0.05, 0.05, np.inf if planar else 0.05), "z", "high"))
    b.add(g.Waveform(wave_type="ricker", amp=1, freq=5e9, id="high"))
    bands = {r.id: r.make_spec(objects).mesh_sizing.max_frequency for r, objects in region_inputs(scene)}
    assert bands == {"a": override or 20e9, "b": 20e9}


@pytest.mark.parametrize("lo, hi, reason", [
    ((0.4, 0, 0), (0.3, 0.1, 0.1), "strictly ordered"),
    ((1, 0, 0), (1.5, 0.1, 0.1), "outside"),
])
def test_box_rejects_empty_extents_before_meshing(lo, hi, reason):
    region = g.DGTDDomain((1, 1, 1))
    region.add(g.DGTDMesh(max_frequency=1e9))
    region.add(g.Box(p1=lo, p2=hi, material_id="pec"))
    with pytest.raises(ValueError, match=reason):
        region.make_spec()


@pytest.mark.parametrize("planar", [False, True])
def test_cad_rejects_empty_intersection_and_clips_partial_sheet(planar):
    run_in_gmsh(_check_sheet_intersection, planar)


def _check_sheet_intersection(planar):
    import gmsh

    from gprMax.dgtd import planar_cad, solid_cad

    bounds = ((0, 0, 0), (1, 1, np.inf if planar else 1))

    def build(x):
        plate = dict(
            p1=(x, 0.3, 0 if planar else 0.3),
            p2=(x, 1.2, np.inf if planar else 0.5), material_id="pec",
        )
        solids = [("Plate", plate)]
        if planar:
            planar_cad._partition(gmsh.model, 2, bounds, solids, [], "pec")
        else:
            solid_cad.build(gmsh, bounds, solids, [], "pec")

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        build(0.9)
        gmsh.clear()
        with pytest.raises(ValueError, match="Plate has no intersection"):
            build(1.2)
    finally:
        gmsh.finalize()


@pytest.mark.parametrize("axis", range(3))
def test_point_uses_translated_invariant_plane(axis):
    point = [1, 2, 3]
    point[axis] = np.inf
    assert planar_point(point, axis, 0.45)[axis] == 0.45
    point[axis] = 0
    with pytest.raises(ValueError, match="invariant"):
        planar_point(point, axis, 0.45)


@pytest.mark.parametrize("family, kind, unit, scale", [
    ("TM", g.HertzianDipole, "A", 1),
    ("TE", g.MagneticDipole, "V", 4),
])
def test_line_source_units_and_averaged_probe_work(tmp_path, family, kind, unit, scale):
    op = _pair(family, "rk4")
    op.spec = replace(op.spec, receiver_trace="average")
    point = (0.625, 0.375, np.inf)
    objects = [kind(point, "z", "drive"), g.Rx(point)]
    prepare_reference_objects(objects, (0.1, 0.1, 0.25), 2)
    wave = Waveform()
    wave.ID, wave.type, wave.userfunc = "drive", "user", lambda t: 1.0
    source = LineSources(op, objects, {"drive": wave}, 0.1)
    rhs = np.zeros((op.k, op.n, 3))
    source.add(rhs, 0)
    fields = np.random.default_rng(13).normal(size=rhs.shape)
    work = -np.sum((op.mass @ rhs) * fields) / scale
    probes = FieldMonitors2D(op, objects, 0.1, 2, tmp_path)
    probes.sample(fields, 0)
    assert probes.data[0, 0, op.scalar] == pytest.approx(work)
    probes.bind_device(OpenMP(1), fields.ravel())
    probes.sample(fields, 1)
    probes.read(1, 2)
    assert probes.data[1, 0, op.scalar] == pytest.approx(work)
    with h5py.File(tmp_path / "source.h5", "w") as h:
        source.write(h)
        attrs = h["line_sources/src1"].attrs
        assert attrs["units"] == unit
        assert attrs["input_scale"] == scale
    op.bulk.law_ids[1] += 1
    with pytest.raises(ValueError, match="material interface"):
        FieldMonitors2D(op, objects, 0.1, 1, tmp_path)


@pytest.mark.parametrize("planar", [False, True])
def test_receiver_layout_tracks_moving_repeated_names_and_pml(tmp_path, planar, caplog):
    op = _pair("TM", "rk4") if planar else _box()
    fields = np.zeros((op.k, op.n, 3 if planar else 6))
    if planar:
        op.pml_nodes[:] = True
    catalogues = []
    for i, x in enumerate((0.21, 0.31)):
        point = (x, 0.27, np.inf if planar else 0.47)
        objects = [g.Rx(point, id="pair") for _ in range(2)]
        # Arrays follow individual probes in the Yee receiver layout, even
        # when an array was the first command in the scene.
        objects.insert(0, g.RxArray(point, point, (0, 0, 0)))
        if planar:
            probes = FieldMonitors2D(op, objects, 0.1, 1, tmp_path)
        else:
            probes = FieldMonitors(
                op, OpenMP(1), fields.ravel(), objects, 0.1, 1, tmp_path,
                pml_nodes=np.arange(op.k) * op.n,
            )
        probes.sample(fields, 0)
        with h5py.File(tmp_path / f"shot{i}.h5", "w") as h:
            probes.write(h, 1)
            catalogues.append(receiver_catalogue(h))
            assert h["rxs/rx1"].attrs["Name"] == "pair"
            assert h["rxs/rx3"].attrs["NameKind"] == "generated"
            assert h["rxs/rx1"].attrs["InPML"]
            assert h["rxs/rx1/Ez"].attrs["Units"] == "V/m"
            assert h["rxs/rx1/Hx"].attrs["Units"] == "A/m"
            assert h["rxs/rx1/Hx"].attrs["TimeSampleOffset"] == 0
    assert caplog.text.count("3 DGTD receivers") == 2
    reference = select_receiver(catalogues[0], "build:1")
    assert reference.name_kind == "user" and reference.name == "pair"
    assert match_receiver(reference, catalogues[1]).path == "rxs/rx2"
    assert select_receiver(catalogues[1], "build:2").name_kind == "generated"


@pytest.mark.parametrize("end, count", [(0.024, 4), (0.02399, 3)])
def test_single_precision_pitch_preserves_complete_intervals(tmp_path, end, count):
    start, pitch = 0.012, np.float32(0.003)
    array = g.RxArray((start, 0.2, 0.1), (end, 0.2, 0.1), (pitch, 0, 0))
    points = array_points(array)
    assert len(points) == count + 1
    assert points[-1, 0] <= end
    snapshot = g.Snapshot((start,) * 3, (end,) * 3, (pitch,) * 3, "fields", time=0)
    output = FieldSnapshot(snapshot, FieldLocator(_box()), 0.1, 2, tmp_path)
    assert output.shape == (count,) * 3


def test_snapshot_rejects_an_empty_file_extension(tmp_path):
    snap = g.Snapshot((0,) * 3, (1,) * 3, (0.25,) * 3, "fields", time=0, fileext="")
    with pytest.raises(ValueError, match="fileext"):
        FieldSnapshot(snap, FieldLocator(_box()), 0.1, 2, tmp_path)


def test_snapshot_rejects_invalid_time_and_off_plane_bounds(tmp_path):
    op = _pair("TM", "rk4")
    for z, time, reason in ((0, False, "finite"), (1, 0, "active plane")):
        snap = g.Snapshot((0, 0, z), (1, 1, z + 1), (0.1,) * 3, "fields", time=time)
        with pytest.raises(ValueError, match=reason):
            FieldMonitors2D(op, [snap], 0.1, 2, tmp_path)


def test_current_loop_averages_shared_projected_leg(tmp_path):
    op = _pair("TE", "rk4")
    op.spec = replace(op.spec, receiver_trace="average")
    # The +z leg at x+y=1 follows the shared trace. The return leg sees Hz=1.
    request = g.Rx((0.625, 0.275, np.inf), outputs=["Ix"], current_loop=(0.2, 0.2, 0.4))
    probes = FieldMonitors2D(op, [request], 0.1, 1, tmp_path)
    fields = np.zeros((op.k, op.n, 3))
    fields[..., op.scalar] = [[1], [3]]
    probes.sample(fields, 0)
    assert probes.current_data[0, 0] == pytest.approx((2 - 1) * 0.4)


def test_restart_tracks_additional_operator_and_sheet():
    from gprMax.study_identity import bind_fdtd

    spec = SimpleNamespace(order=2, time_integrator="verlet", boundaries={}, mode=None,
                           precision="native", receiver_trace=None, virtual_lines=None,
                           origin=None, bounds=None, terminal_sheets={"gap": ([1, 2, 3], [1, 4, 5])})
    bulk = SimpleNamespace(groups=[], inverse_by_group=[], verlet_blocks=[])
    op = SimpleNamespace(spec=spec, bulk=bulk, mesh_hash="second")
    child = SimpleNamespace(dgtd_region=SimpleNamespace(id="second"),
                            dgtd_geometry=SimpleNamespace(op=op, dt=0.1, strides=None))
    grid = SimpleNamespace(dl=1., dt=1., iterations=4, ID=0, waveforms=[],
                           updatecoeffsE=[], updatecoeffsH=[], symmetry_boundaries=[],
                           pmls={"thickness": 0, "formulation": None}, dgtd_extra=[child])

    def identity():
        study = SimpleNamespace(_identity=None, _declarations="same")
        bind_fdtd(study, SimpleNamespace(G=grid, subgrids=[]))
        return study._identity

    before = identity()
    op.mesh_hash = "refined"
    assert identity() != before
    op.mesh_hash = "second"
    assert identity() == before
    spec.terminal_sheets["gap"] = ([2, 2, 3], [2, 4, 5])
    assert identity() != before


def _pulse_helper(t):
    return sin(t)


def test_restart_tracks_waveform_helpers(monkeypatch):
    from gprMax.study_identity import _callable_signature

    def pulse(t):
        return _pulse_helper(t) * sin(t)

    for func in (sin, np.sin, pulse):
        assert _callable_signature(func) == _callable_signature(func)
    before = _callable_signature(pulse)
    monkeypatch.setitem(globals(), "_pulse_helper", lambda t: sin(2 * t))
    assert _callable_signature(pulse) != before


def test_restart_distinguishes_waveforms_between_half_steps():
    from gprMax.study_identity import _waveforms, fingerprint

    def identity(peak):
        wave = Waveform()
        wave.type = "user"
        wave.userfunc = lambda t: peak * float(0.1 < t < 0.3)
        return fingerprint(_waveforms(SimpleNamespace(dt=1., iterations=3, waveforms=[wave])))

    assert identity(1.) == identity(1.)
    assert identity(1.) != identity(2.)


@pytest.mark.parametrize("kind", ["sar", "radiometry"])
def test_sibling_drive_cannot_share_absorption_reference(kind):
    from gprMax.dgtd.absorption import ElementAbsorption

    source = g.HertzianDipole((0.05,) * 3, "z", "pulse")
    local = SimpleNamespace(runtime_children=[source])
    other = SimpleNamespace(runtime_children=[source])
    host = SimpleNamespace(dgtd_region=local, dgtd_regions=(local, other))
    monitor = SimpleNamespace(port_id=None, waveform_id="pulse", kind=kind)
    with pytest.raises(ValueError, match="sibling DGTD"):
        ElementAbsorption._bind_reference(monitor, [source], {}, [], 1., host, None)


def test_open_ntff_rejects_driven_patch_beyond_opposite_face(monkeypatch):
    from gprMax.ntff import interface

    monitor = SimpleNamespace(surfaces={"s": object()}, closure=None,
                              external_source_faces=("x0",), name="s")
    monkeypatch.setattr(interface, "_completed_logical_bounds",
                        lambda *_: (np.zeros(3), np.full(3, 10.)))
    patch = SimpleNamespace(id="patch", runtime_children=[g.HertzianDipole((13, 4, 4), "z", "pulse")])
    link = SimpleNamespace(lo=np.array([12, 3, 3]), hi=np.array([14, 5, 5]))
    host = SimpleNamespace(ntff_monitors=[monitor], dgtd_region=patch, waveforms=[],
                           dl=np.ones(3), dgtd_geometry=SimpleNamespace(link=link))
    model = SimpleNamespace(G=host, subgrids=[])
    with pytest.raises(ValueError, match="driven DGTD subgrid"):
        interface.validate_ntff_source_enclosure(model, host)
    monitor.external_source_faces = ("x1",)
    interface.validate_ntff_source_enclosure(model, host)
