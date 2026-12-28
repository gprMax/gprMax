"""The FDTD matched extension takes its cross-section from the device side."""

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.virtual_waveguide import VirtualWaveguide


@pytest.mark.integration
def test_matched_impedance_wall_ignores_rear_dielectric(tmp_path):
    from testing.validation.impedance_surface.virtual_waveguide import guide_scene

    def guide(*, rear, legacy=False):
        scene = guide_scene(virtual=True, resistance=1000, steps=240)
        if not legacy:
            scene.grid_objects[:] = [
                g.EigenmodePort(**obj.kwargs, matched=True)
                if isinstance(obj, g.EigenmodePort)
                else obj
                for obj in scene.grid_objects
                if not isinstance(obj, g.VirtualWaveguide)
            ]
        if rear:
            # The dielectric meets the wall at y=4 mm and the port at z=24 mm.
            # Only the detached half of a surface edge's dual cell changes.
            scene.add(g.Material(er=1.2, se=0, mr=1, sm=0, id="rear"))
            scene.add(
                g.Box(p1=(0.004, 0.004, 0.017), p2=(0.009, 0.008, 0.024), material_id="rear")
            )
        return scene

    def solve(name, rear):
        path = tmp_path / name
        g.run(
            scenes=[guide(rear=rear)],
            outputfile=path,
            cpu_precision="double",
            hide_progress_bars=True,
            log_level=40,
        )
        with h5py.File(path.with_suffix(".h5")) as output:
            # Wall and centre probes, plus the outgoing wave of the passive port.
            fields = np.stack([output[f"rxs/rx{i}/Ex"][:] for i in (1, 2)])
            wave = output["eigenmode_ports/port1/outgoing"][:]
        assert np.isfinite(fields).all() and np.all(np.max(abs(fields), axis=1) > 0)
        assert np.isfinite(wave).all() and np.max(abs(wave)) > 0
        return fields, wave

    fields, wave = solve("uniform", rear=False)
    measured, response = solve("rear", rear=True)
    np.testing.assert_allclose(measured, fields, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(response, wave, rtol=1e-9, atol=1e-21)

    with pytest.warns(FutureWarning, match="VirtualWaveguide"), pytest.raises(
        ValueError, match="locally uniform guide"
    ):
        g.run(
            scenes=[guide(rear=True, legacy=True)],
            geometry_only=True,
            outputfile=tmp_path / "legacy",
            log_level=40,
        )


def _guide(axis, mode, drive, *, clearance=None, load=False, fill=None, exterior=False, plate=False):
    """Keep a 32 mm guide between the ports, with variable space behind each."""

    def xyz(x, y, z):
        coords = [y, z]
        coords.insert(axis, x)
        return tuple(value * 1e-3 for value in coords)

    # The reference continues the same guide for four cells past each port.
    # Flush internal ports leave one cell of unrelated material. Exterior
    # ports sit on the first and last Yee planes with no cells behind them.
    left = 4 if clearance is None else 1 + clearance
    if exterior:
        left = 0
    right = left + 32
    length = right + left
    depth = np.inf if mode else 10
    bottom, top = (0, np.inf) if mode else (1, 9)
    freq = 18.5e9
    scene = g.Scene()
    scene.add(g.OMPThreads(1))
    if mode:
        scene.add(g.DomainMode(mode=mode))
    scene.add(g.Discretisation(p1=(1e-3,) * 3))
    scene.add(g.Domain(p1=xyz(length, 12, depth)))
    scene.add(g.PMLThickness(thickness=0))
    scene.add(g.TimeWindow(time=0.5e-9))
    scene.add(g.Waveform(wave_type="contsine", amp=1, freq=freq, id="wave"))
    scene.add(g.Material(er=1.6, se=0, mr=1, sm=0, id="dielectric"))
    if fill:
        # Build the retained material first. A later PEC slab can overwrite
        # shared Yee edges even when dielectric averaging is disabled.
        start, stop = (0, length) if clearance is None else (left, right)
        width = 10 if fill in ("rigid", "debye") else 5
        if fill == "debye":
            scene.add(
                g.AddDebyeDispersion(poles=1, er_delta=(0.12,), tau=(1e-11,), material_ids=("dielectric",))
            )
        if fill == "anisotropic":
            scene.add(g.Material(er=1.3, se=0, mr=1, sm=0, id="y"))
            scene.add(g.Material(er=1.1, se=0, mr=1, sm=0, id="z"))
            options = {"material_ids": ["dielectric", "y", "z"]}
        else:
            options = {"material_id": "dielectric", "averaging": "y" if fill == "graded" else "n"}
        scene.add(g.Box(p1=xyz(start, 1, bottom), p2=xyz(stop, 1 + width, top), **options))
        if fill in ("split", "reverse"):
            scene.add(g.Material(er=1.2, se=0, mr=1, sm=0, id="second"))
            scene.add(
                g.Box(p1=xyz(start, 6, bottom), p2=xyz(stop, 11, top), material_id="second", averaging="n")
            )
            if fill == "reverse":
                scene.geometry_objects.reverse()
    scene.add(g.Box(p1=xyz(0, 0, 0), p2=xyz(length, 1, depth), material_id="pec"))
    scene.add(g.Box(p1=xyz(0, 11, 0), p2=xyz(length, 12, depth), material_id="pec"))
    if not mode:
        scene.add(g.Box(p1=xyz(0, 0, 0), p2=xyz(length, 12, 1), material_id="pec"))
        scene.add(g.Box(p1=xyz(0, 0, 9), p2=xyz(length, 12, 10), material_id="pec"))

    def slab(start, material):
        scene.add(g.Box(p1=xyz(start, 1, bottom), p2=xyz(start + 1, 11, top), material_id=material))

    if clearance is not None:
        slab(0, "pec")
        slab(length - 1, "pec" if fill else "dielectric")
    if plate:
        scene.add(g.Plate(p1=xyz(left, 6, 3), p2=xyz(right, 6, 7), material_id="pec"))
    if load:
        # The next slice inside the device is unrelated to the matched guide.
        slab(left + 1, "dielectric")
        slab(right - 2, "dielectric")
    scene.add(g.EigenmodeBand(id="band", fmin=freq, fmax=freq, points=1))
    for number, x, direction in ((1, left, "+"), (2, right, "-")):
        scene.add(
            g.EigenmodePort(
                port=number,
                p1=xyz(x, 1, bottom),
                p2=xyz(x, 11, top),
                direction=direction,
                modes=1,
                anchors=(freq,),
                matched=True,
            )
        )
    scene.add(g.EigenmodeExcitation(port=drive, mode=1, waveform="wave"))
    scene.add(g.Rx(p1=xyz(length // 2, 6, np.inf if mode else 5)))
    return scene


@pytest.fixture
def solve(tmp_path, monkeypatch):
    build = VirtualWaveguide._build_auxiliary_grid
    guides = {}

    def record(guide):
        aux = build(guide)
        # Smoothed materials can have different numeric IDs between solves.
        names = np.asarray([material.ID for material in aux.materials])
        guides[guide.spec.port] = names[aux.solid], names[aux.ID]
        return aux

    monkeypatch.setattr(VirtualWaveguide, "_build_auxiliary_grid", record)

    def run(name, axis, mode, drive, **geometry):
        guides.clear()
        path = tmp_path / name
        g.run(
            scenes=[_guide(axis, mode, drive, **geometry)],
            outputfile=path,
            cpu_precision="double",
            hide_progress_bars=True,
            log_level=40,
        )
        assert set(guides) == {1, 2}
        with h5py.File(path.with_suffix(".h5")) as output:
            fields = np.stack([v[:] for v in output["rxs/rx1"].values()])
            ports = output["eigenmode_ports"]
            waves = np.array(
                [[ports[f"port{n}/{k}"][0, 0] for k in ("incident", "outgoing", "S")] for n in (1, 2)]
            )
        assert np.isfinite(fields).all() and np.any(fields)
        assert np.isfinite(waves).all() and abs(waves[drive - 1, 0]) > 0
        assert abs(waves[2 - drive, 2]) > 0.1
        return fields, waves, guides.copy()

    return run


def _check_guides(actual, reference):
    for n in reference:
        for observed, expected in zip(actual[n], reference[n]):
            np.testing.assert_array_equal(observed, expected)


@pytest.mark.integration
@pytest.mark.parametrize(
    "axis, mode, drive",
    [(0, None, 1), (1, None, 2), (2, None, 1), (0, "TM", 1), (1, "TE", 2)],
)
def test_matched_ports_at_material_discontinuities(solve, axis, mode, drive):
    fields, waves, reference = solve("uniform", axis, mode, drive)
    for name, options in (
        ("flush", {"clearance": 0}),
        ("one_cell", {"clearance": 1}),
        ("exterior", {"exterior": True}),
    ):
        measured, response, actual = solve(name, axis, mode, drive, **options)
        np.testing.assert_allclose(measured, fields, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(response, waves, rtol=1e-9, atol=1e-21)
        _check_guides(actual, reference)

    # A discontinuity one cell into the device must scatter the wave without
    # changing the auxiliary guide or its modal reference cross-section.
    _, loaded, actual = solve("loaded", axis, mode, drive, clearance=0, load=True)
    assert abs(loaded[drive - 1, 2] - waves[drive - 1, 2]) > 1e-3
    _check_guides(actual, reference)


@pytest.mark.integration
@pytest.mark.parametrize("fill", ["graded", "rigid", "anisotropic", "split", "reverse"])
def test_flush_pec_preserves_device_materials(solve, fill):
    """Extrude a partially or fully loaded z-normal aperture up to a PEC slab."""
    fields, waves, reference = solve("uniform", 2, None, 1, fill=fill)
    measured, response, actual = solve("flush", 2, None, 1, fill=fill, clearance=0)
    expected = ["dielectric", "y", "z"] if fill == "anisotropic" else ["dielectric"] * 3
    for _, ids in actual.values():
        np.testing.assert_array_equal(ids[:, 2, 2, 5], expected * 2)
        if fill in ("split", "reverse"):
            np.testing.assert_array_equal(ids[:, 7, 2, 5], ["second"] * 6)
        elif fill != "rigid":
            np.testing.assert_array_equal(ids[:, 7, 2, 5], ["free_space"] * 6)
    np.testing.assert_allclose(measured, fields, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(response, waves, rtol=1e-9, atol=1e-21)
    _check_guides(actual, reference)


@pytest.mark.integration
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_plate_in_rigid_fill_survives_flush_pec(solve, axis):
    fields, waves, reference = solve("uniform", axis, None, 1, fill="rigid", plate=True)
    measured, response, actual = solve("flush", axis, None, 1, fill="rigid", clearance=0, plate=True)
    # The four tangential edges of the strip must remain PEC on both cuts.
    strip = [5, slice(2, 6)]
    strip.insert(axis, 5)
    component = 1 if axis == 2 else 2
    for _, ids in actual.values():
        np.testing.assert_array_equal(ids[(component, *strip)], ["pec"] * 4)
    np.testing.assert_allclose(measured, fields, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(response, waves, rtol=1e-9, atol=1e-21)
    _check_guides(actual, reference)


@pytest.mark.integration
@pytest.mark.parametrize("axis, mode, drive", [(1, None, 2), (0, "TE", 1), (1, "TM", 2)])
def test_exterior_ports_keep_dispersive_aperture_history(solve, axis, mode, drive):
    fields, waves, reference = solve("uniform", axis, mode, drive, fill="debye")
    measured, response, actual = solve("exterior", axis, mode, drive, fill="debye", exterior=True)
    np.testing.assert_allclose(measured, fields, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(response, waves, rtol=1e-9, atol=1e-21)
    _check_guides(actual, reference)


@pytest.mark.integration
@pytest.mark.parametrize(
    "conflict, message",
    [
        ("outward_lower", "must point into the device"),
        ("outward_upper", "must point into the device"),
        ("pml", "requires zero PML thickness"),
        ("pmc", "no symmetry condition"),
    ],
)
def test_exterior_port_rejects_incompatible_face(tmp_path, conflict, message):
    scene = _guide(0, None, 1, exterior=True)
    if conflict == "pml":
        objects = scene.single_use_objects
        index = next(i for i, obj in enumerate(objects) if isinstance(obj, g.PMLThickness))
        objects[index] = g.PMLThickness(thickness=(2, 0, 0, 0, 0, 0))
    elif conflict == "pmc":
        scene.add(g.SymmetryBoundary(face="xmax", type="pmc"))
    else:
        lower, upper = [obj for obj in scene.grid_objects if isinstance(obj, g.EigenmodePort)]
        if conflict == "outward_lower":
            lower.kwargs["direction"] = "-"
        else:
            upper.kwargs["direction"] = "+"
    with pytest.raises(ValueError, match=message):
        g.run(scenes=[scene], outputfile=tmp_path / "invalid", hide_progress_bars=True, log_level=40)


def _preview(scene, path):
    g.run(scenes=[scene], geometry_only=True, outputfile=path, hide_progress_bars=True, log_level=40)


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["TM", None])
def test_matched_ports_reject_overlapping_snapped_windows(tmp_path, mode):
    scene = _guide(0, mode, 1, exterior=True)
    source = next(obj for obj in scene.grid_objects if isinstance(obj, g.EigenmodePort))
    # This passive port snaps onto the active x=0 face and covers part of it.
    p1 = (0.0001, 0.003, 0 if mode else 0.002)
    p2 = (0.0001, 0.010, np.inf if mode else 0.008)
    scene.add(g.EigenmodePort(**dict(source.kwargs, port=3, p1=p1, p2=p2)))
    with pytest.raises(ValueError, match="ports 1 and 3 overlap"):
        _preview(scene, tmp_path / "overlap")


@pytest.mark.integration
@pytest.mark.parametrize(
    "p1, p2",
    [
        ((0.002, 0.003, 0.001), (0.002, 0.010, 0.009)),  # behind the x=4 mm cut
        ((0.002, 0.006, 0.001), (0.010, 0.006, 0.009)),  # crossing the same cut
    ],
)
def test_matched_ports_reject_intersecting_internal_guides(tmp_path, p1, p2):
    scene = _guide(0, None, 1)
    source = next(obj for obj in scene.grid_objects if isinstance(obj, g.EigenmodePort))
    scene.add(g.EigenmodePort(**dict(source.kwargs, port=3, p1=p1, p2=p2)))
    with pytest.raises(ValueError, match="ports 1 and 3 overlap"):
        _preview(scene, tmp_path / "internal")


@pytest.mark.integration
def test_matched_windows_can_share_a_pec_rim_and_measure_multiple_modes(tmp_path):
    scene = _guide(0, None, 1, exterior=True)
    objects = scene.single_use_objects
    index = next(i for i, obj in enumerate(objects) if isinstance(obj, g.Domain))
    objects[index] = g.Domain(p1=(0.032, 0.024, 0.010))
    scene.geometry_objects.clear()
    scene.add(g.Plate(p1=(0, 0.012, 0), p2=(0.032, 0.012, 0.010), material_id="pec"))
    ports = [obj for obj in scene.grid_objects if isinstance(obj, g.EigenmodePort)]
    for port in ports:
        x = port.kwargs["p1"][0]
        port.kwargs.update(p1=(x, 0, 0), p2=(x, 0.012, 0.010))
    second = dict(ports[0].kwargs, port=3, p1=(0, 0.012, 0), p2=(0, 0.024, 0.010), modes=(1, 2))
    scene.add(g.EigenmodePort(**second))
    _preview(scene, tmp_path / "touching")


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["x0", "xmax", "y0", "slab"])
def test_matched_port_accepts_flush_pml_but_rejects_device_overlap(tmp_path, kind):
    def preview(cells):
        scene = _guide(0, None, 1)
        if kind == "slab":
            scene.add(
                g.PMLSlab(
                    p1=(0, 0, 0), p2=(cells * 1e-3, 0.012, 0.010), maximum_face="x0", build_pec=False
                )
            )
        else:
            thickness = [0] * 6
            axis = {"x0": 0, "xmax": 3, "y0": 1}[kind]
            thickness[axis] = cells
            objects = scene.single_use_objects
            index = next(i for i, obj in enumerate(objects) if isinstance(obj, g.PMLThickness))
            objects[index] = g.PMLThickness(thickness=tuple(thickness))
        _preview(scene, tmp_path / f"pml{cells}")

    clearance = 1 if kind == "y0" else 4
    preview(clearance)
    with pytest.raises(ValueError, match="overlaps PML"):
        preview(clearance + 1)
