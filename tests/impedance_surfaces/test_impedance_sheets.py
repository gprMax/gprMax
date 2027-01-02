"""Opaque zero-thickness faces isolate adjacent dielectric regions."""

import h5py
import numpy as np
import pytest

import gprMax as g

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("suppress_sibc_fit_plots")]


def _wall(mode, axis, high, plate, steps=220, tag=None, receivers=True):
    scene = g.Scene()
    polarisation = (axis + 2) % 3
    thickness = 0.016 if mode == "3D" else np.inf

    def point(x, y, z):
        return tuple(np.roll([x, y, z], axis))

    for obj in (
        g.Domain(point(0.024, 0.018, thickness)),
        g.Discretisation((0.001,) * 3),
        g.DomainMode(mode),
        g.TimeWindow(iterations=steps),
        g.OMPThreads(1),
        g.PMLThickness(0),
        g.SurfaceImpedance(id="wall", conductivity=1e4, fit_frequency_range=(1e9, 200e9), fit_order=4),
        g.Waveform(wave_type="ricker", amp=1, freq=16e9, id="pulse"),
        g.Material(id="host", er=1.6, mr=1.2, se=0.01, sm=0),
        g.Box(p1=point(0.012, 0, 0), p2=point(0.024, 0.018, thickness), material_id="host", tag=tag),
    ):
        scene.add(obj)
    # PEC end caps keep the wall away from exterior faces in all modes.
    for lo, hi in ((0, 0.001), (0.017, 0.018)):
        scene.add(g.Box(p1=point(0, lo, 0), p2=point(0.024, hi, thickness), material_id="pec"))
    if mode == "3D":
        for end in ("0", "max"):
            scene.add(g.SymmetryBoundary(face="xyz"[polarisation] + end, type="pec"))
    left = right = 0.012
    if not plate:
        if high:
            left -= 0.001
        else:
            right += 0.001
    shape = g.Plate if plate else g.Box
    scene.add(shape(p1=point(left, 0.001, 0), p2=point(right, 0.017, thickness), material_id="wall"))
    source = g.MagneticDipole if mode == "TE" else g.HertzianDipole
    sign = 1 if high else -1
    scene.add(source(point(0.012 + sign * 0.006, 0.009, thickness / 2), "xyz"[polarisation], "pulse"))
    if receivers:
        for side in (1, -1):
            scene.add(g.Rx(p1=point(0.012 + side * sign * 0.003, 0.009, thickness / 2)))
    return scene


@pytest.mark.parametrize("mode,axis", [("3D", 0), ("TE", 1), ("TM", 2)])
@pytest.mark.parametrize("high", [False, True])
def test_sheet_matches_one_sided_wall_and_blocks_transmission(tmp_path, mode, axis, high):
    """Compare each side to its own independently voxelised metal wall."""
    def solve(plate, backing=False):
        name = tmp_path / ("backed" if backing else "sheet" if plate else "volume")
        scene = _wall(mode, axis, high, plate)
        if backing:
            z = 0.016 if mode == "3D" else np.inf
            left = 0.011 if high else 0.012
            scene.add(g.Box(
                p1=tuple(np.roll([left, 0.001, 0], axis)),
                p2=tuple(np.roll([left + 0.001, 0.017, z], axis)),
                material_id="pec",
            ))
        g.run(
            scenes=[scene], outputfile=name,
            cpu_precision="double", hide_progress_bars=True, log_level=50,
        )
        with h5py.File(name.with_suffix(".h5")) as result:
            if plate and not backing:
                attrs = result["surface_impedance_models"].attrs
                assert attrs["SheetFaceCount"] > 0
                assert attrs["ExtraElectricSamples"] > 0
                assert (attrs["ExtraMagneticSamples"] > 0) == (mode != "TE")
            return np.array([[v[:] for v in rx.values()] for rx in result["rxs"].values()])

    sheet, volume = solve(True), solve(False)
    assert np.isfinite(sheet).all()
    peak = np.max(abs(volume[0]))
    assert peak > 0
    assert np.max(abs(sheet[1])) < 1e-12 * peak
    np.testing.assert_allclose(sheet[0], volume[0], atol=1e-11 * peak, rtol=1e-11)

    # A PEC backing on the unilluminated side only clamps its own region.
    backed = solve(True, backing=True)
    np.testing.assert_allclose(backed[0], volume[0], atol=1e-11 * peak, rtol=1e-11)


def test_sheet_uses_directional_media_on_each_side(tmp_path, monkeypatch):
    """The two media have identical scalar means but different diagonal tensors."""
    from scipy.constants import epsilon_0, mu_0

    from gprMax.fdtd_convergence import _YeeEnergy
    from gprMax.grid.fdtd_grid import FDTDGrid

    scene = _wall("3D", 0, True, True, steps=1)
    for name, value in zip(("a", "b", "c"), (2, 4, 9)):
        scene.add(g.Material(id=name, er=value, mr=value, se=0, sm=0))
    for x, materials in ((0.010, ("a", "b", "c")), (0.012, ("c", "a", "b"))):
        scene.add(g.Box(
            p1=(x, 0.005, 0.005), p2=(x + 0.002, 0.010, 0.010),
            material_ids=materials, averaging="n",
        ))
    grids = []
    build = FDTDGrid.build

    def capture(grid):
        build(grid)
        grids.append(grid)

    monkeypatch.setattr(FDTDGrid, "build", capture)
    g.run(
        scenes=[scene], outputfile=tmp_path / "directional", geometry_only=True,
        cpu_precision="double", hide_progress_bars=True, log_level=50,
    )
    (grid,) = grids
    system = grid.impedance_surfaces
    split = system.split
    point = (12, 7, 7)
    rows = {
        axis: np.flatnonzero(np.all(system.edge_info[:, :4] == (axis, *point), axis=1))
        for axis in (1, 2)
    }
    for axis, expected in ((1, (4, 2)), (2, (9, 4))):
        # Dense and extra traces carry the lower and upper half faces here.
        effective = system.edge_params[rows[axis]].sum(axis=1) * grid.dt / (epsilon_0 * grid.dx**2)
        np.testing.assert_allclose(effective, expected, rtol=1e-12)

    (upper,) = np.flatnonzero(np.all(split.upper_faces == (0, *point), axis=1))
    assert grid.materials[grid.ID[(3, *point)]].mr == 2
    grid.Hx[point] = 1
    split.extra_h[upper] = 2
    expected_energy = 0.25 * grid.dx**3 * mu_0 * (2 + 9 * 2**2)
    np.testing.assert_allclose(_YeeEnergy(grid, None)(), expected_energy, rtol=1e-12)

    # A unit upper Ez supplies the y derivative of the upper Hx curl.
    split.extra_h.fill(0)
    split.extra_e[split.edge_trace[rows[2][1]]] = 1
    split.update_magnetic(grid, 1)
    np.testing.assert_allclose(split.extra_h[upper], grid.dt / (9 * mu_0 * grid.dy), rtol=1e-12)


def test_sheet_rejects_ambiguous_normal_magnetic_edge(tmp_path):
    scene = _wall("3D", 0, True, True, steps=1)
    scene.add(g.MagneticEdge(
        p1=(0.012, 0.007, 0.007), p2=(0.013, 0.007, 0.007), material_id="pmc",
    ))
    with pytest.raises(ValueError, match="MagneticEdge"):
        g.run(
            scenes=[scene], outputfile=tmp_path / "magnetic_edge", geometry_only=True,
            cpu_precision="double", hide_progress_bars=True, log_level=50,
        )


def _source_scene(plate, component, start):
    scene = g.Scene()
    shape = g.Plate if plate else g.Box
    dipole = g.HertzianDipole if component == "Ez" else g.MagneticDipole
    source = dipole(start, component[1], "pulse")
    for obj in (
        g.Domain((0.016,) * 3), g.Discretisation((0.001,) * 3),
        g.TimeWindow(iterations=2), g.OMPThreads(1), g.PMLThickness(0),
        g.SurfaceImpedance(id="wall", resistance=20),
        shape(
            p1=(0.008, 0.003, 0.003), p2=(0.008 if plate else 0.010, 0.013, 0.013),
            material_id="wall",
        ),
        g.Waveform(wave_type="ricker", amp=1, freq=16e9, id="pulse"),
        source,
    ):
        scene.add(obj)
    return scene, source


@pytest.mark.parametrize(
    "motion,plate,component,x,message",
    [
        ("fixed", False, "Ez", 9, "inside an opaque impedance volume"),
        ("fixed", False, "Hx", 9, "inside an opaque impedance volume"),
        ("scan", True, "Ez", 8, "impedance edge"),
        ("reuse", True, "Hx", 8, "normal H"),
        ("reuse", False, "Ez", 8, "impedance edge"),
        ("study", True, "Ez", 8, "impedance edge"),
        ("study", False, "Hx", 9, "inside an opaque impedance volume"),
    ],
)
def test_source_on_opaque_wall_rejected_at_final_position(
    tmp_path, motion, plate, component, x, message
):
    target = (x * 0.001, 0.008, 0.008)
    start = target if motion == "fixed" else (0.007, 0.008, 0.008)
    scene, source = _source_scene(plate, component, start)
    options = {}
    if motion == "study":
        options["study"] = g.GPRStudy([
            g.StudyCase("start", []),
            g.StudyCase("wall", [g.ObjectState(source, position=target)]),
        ])
    elif motion != "fixed":
        scene.add(g.SrcSteps(((x - 7) * 0.001, 0, 0)))
        options.update(n=2, geometry_fixed=motion == "reuse")
    with pytest.raises(ValueError, match=message):
        g.run(
            scenes=[scene], outputfile=tmp_path / "wall",
            hide_progress_bars=True, log_level=50, **options,
        )


@pytest.mark.parametrize("motion", ("study", "restart"))
@pytest.mark.parametrize("component", ("Ez", "Hx"))
def test_source_can_move_off_sheet_before_first_run(tmp_path, motion, component):
    scene, source = _source_scene(True, component, (0.008,) * 3)
    scene.add(g.Rx((0.004, 0.006, 0.006)))
    if motion == "study":
        options = {"study": g.GPRStudy([
            g.StudyCase(name, [g.ObjectState(source, position=(x, 0.008, 0.008))])
            for name, x in (("first", 0.007), ("second", 0.006))
        ])}
    else:
        scene.add(g.SrcSteps((-0.001, 0, 0)))
        options = {"i": 2, "n": 2, "geometry_fixed": True}
    g.run(
        scenes=[scene], outputfile=tmp_path / "scan",
        hide_progress_bars=True, log_level=50, **options,
    )
    for shot, x in enumerate((7, 6), start=options.get("i", 1)):
        with h5py.File(tmp_path / f"scan{shot}.h5") as result:
            np.testing.assert_array_equal(result["srcs/src1"].attrs["GridPosition"], (x, 8, 8))


@pytest.mark.parametrize("mode,axis", [("TM", 2), ("TE", 1)])
def test_2d_plane_wave_clears_closed_wall_in_physical_plane(tmp_path, mode, axis):
    """An enclosed cavity stays dark and scatters just like a solid conductor."""

    def point(x, y, z=np.inf):
        return tuple(np.roll((x, y, z), axis - 2))

    def solve(name, *, sheets, touching=False):
        scene = g.Scene()
        lo, hi = 0.009, 0.015
        wave = dict(
            p1=point(lo if touching else 0.005, 0.005), p2=point(0.019, 0.019),
            psi=90, waveform_id="pulse",
        )
        for obj in (
            g.Domain(point(0.024, 0.024)), g.DomainMode(mode), g.Discretisation((0.001,) * 3),
            g.TimeWindow(iterations=100), g.OMPThreads(1), g.PMLThickness(2),
            g.SurfaceImpedance(id="wall", resistance=20),
            g.Waveform(wave_type="ricker", amp=1, freq=15e9, id="pulse"),
            g.DiscretePlaneWaveVector(m_vec=(1, 0, 0), **wave) if sheets
            else g.DiscretePlaneWaveAngles(theta=90, phi=0, **wave),
            g.Rx(point(0.004, 0.011)), g.Rx(point(0.012, 0.012)),
        ):
            scene.add(obj)
        if sheets:
            for side in (lo, hi):
                scene.add(g.Plate(p1=point(side, lo, 0), p2=point(side, hi), material_id="wall"))
                scene.add(g.Plate(p1=point(lo, side, 0), p2=point(hi, side), material_id="wall"))
        else:
            scene.add(g.Box(p1=point(lo, lo, 0), p2=point(hi, hi), material_id="wall"))
        g.run(
            scenes=[scene], outputfile=tmp_path / name, cpu_precision="double",
            hide_progress_bars=True, log_level=50,
        )
        with h5py.File(tmp_path / f"{name}.h5") as result:
            return np.array([[v[:] for v in rx.values()] for rx in result["rxs"].values()])

    reference = solve("volume", sheets=False)
    screen = solve("sheets", sheets=True)
    peak = np.max(abs(reference[0]))
    assert peak > 0.1
    np.testing.assert_allclose(screen[0], reference[0], atol=1e-12 * peak, rtol=1e-12)
    assert np.max(abs(screen[1])) < 1e-12 * peak
    with pytest.raises(ValueError, match="strictly inside its TFSF box"):
        solve("touching", sheets=True, touching=True)
