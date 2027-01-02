"""Passive finite-radius lines and fitted current sheets in DGTD circuits."""

from contextlib import nullcontext
from importlib.util import find_spec
from itertools import permutations
from unittest.mock import patch

import h5py
import numpy as np
import pytest
from scipy.constants import epsilon_0, mu_0

import gprMax as g
from gprMax.dgtd.convergence import terminal_spectrum
from gprMax.dgtd.line_circuit import Correction, SheetFlux
from gprMax.dgtd.native_networks import NetworkGap
from gprMax.dgtd.native_ports import _Lumped
from gprMax.network_ports import RationalNetworkModel


@pytest.mark.parametrize(
    "load",
    [
        0.0,
        50.0,
        RationalNetworkModel("R", conductance=0.02),
        RationalNetworkModel("L", poles=(0.0,), residues=(1e9,)),
        RationalNetworkModel("C", capacitance=2e-12),
        RationalNetworkModel(
            "mixed",
            conductance=0.02,
            capacitance=1e-13,
            poles=(-1e10 + 2e10j, -1e10 - 2e10j),
            residues=(1e7, 1e7),
        ),
    ],
)
@pytest.mark.unit
def test_passive_series_impedance_and_terminal_voltage(load):
    correction = Correction.build(0.0005, 0.0018, 0.004, epsilon_0, mu_0)
    assert min(correction.series_l, correction.parallel_l, correction.parallel_c) > 0
    f = np.geomspace(1e6, 100e9, 300)
    s = 2j * np.pi * f
    z = correction.impedance(s)
    model, observation = correction.combine(load)
    assert all(p.real <= 0 for p in model.poles)
    if isinstance(load, RationalNetworkModel):
        y = load.admittance(f)
        direct, weights = observation
        state = model.residues / (s[:, None] - model.poles)
        np.testing.assert_allclose(direct + state @ weights, 1 / (1 + z * y), rtol=1e-8)
        expected = y / (1 + z * y)
    else:
        assert observation is None
        expected = 1 / (load + z)
    np.testing.assert_allclose(model.admittance(f), expected, rtol=1e-8)
    assert model.admittance(f).real.min() >= -1e-10


@pytest.mark.unit
def test_insufficient_clearance_for_passive_correction():
    with pytest.raises(ValueError, match="passive compensation"):
        Correction.build(0.001, 0.0018, 0.004, epsilon_0, mu_0)


@pytest.mark.parametrize(
    "kind", [g.VoltageSource, g.TransmissionLine, g.NetworkTerminal]
)
@pytest.mark.unit
def test_radius_validation(kind):
    options = (
        dict(network_id="R", id="n")
        if kind is g.NetworkTerminal
        else dict(waveform_id="w", resistance=50)
    )
    for value in [True, 0, -1, np.inf, np.nan, "1mm", None]:
        with pytest.raises(ValueError, match="radius"):
            kind(**options, p1=(0.0,) * 3, polarisation="x", radius=value)
    with pytest.raises(ValueError, match="radius"):
        kind(**options, gap="gap", polarisation="x", radius=0.001)


@pytest.mark.unit
def test_plate_gap_reuses_geometry(tmp_path):
    a, b = (0.1, 0.5, 0.2), (0.9, 0.5, 0.8)
    plate = g.Plate(p1=b, p2=a, tag="feed")
    line = g.TransmissionLine(gap="feed", polarisation="z", resistance=50, waveform_id="w")
    region = g.DGTDDomain((1,) * 3, mesh=g.DGTDMesh(max_frequency=1e9))
    spec = region.make_spec([line], scene_geometry=[plate])
    assert spec.solid_cad["planes"] == [(a, b)]
    assert not spec.solid_cad["solids"] and not spec.terminal_columns
    assert spec.terminal_sheets == {"feed": (a, b)}
    assert "feed" not in spec.materials

    # A region-level current sheet does not change the scene's material order.
    region.add(plate)
    medium = g.Box(p1=(0.05,) * 3, p2=(0.95,) * 3, material_id="glass")
    spec = region.make_spec([line], scene_geometry=[medium])
    assert spec.solid_cad["planes"] == [(a, b)]
    assert [p["material_id"] for _, p in spec.solid_cad["solids"]] == ["glass"]

    # An imported mesh already has its triangles. Only the bounds are needed.
    imported = g.DGTDDomain()
    mesh = tmp_path / "feed.msh"
    mesh.touch()
    imported.add(g.GmshGeometry(mesh))
    imported.add(plate)
    imported.add(line)
    spec = imported.make_spec()
    assert spec.solid_cad is None
    assert spec.terminal_sheets == {"feed": (a, b)}
    imported.add(g.Plate(p1=a, p2=b, tag="another"))
    with pytest.raises(ValueError, match="coincides with another fitted surface"):
        imported.make_spec()


@pytest.mark.unit
def test_plate_gap_rejects_ambiguous_geometry():
    region = g.DGTDDomain((1,) * 3)
    a, b = (0.1, 0.5, 0.2), (0.9, 0.5, 0.8)
    with pytest.raises(ValueError, match="wall"):
        region.add(g.Plate(p1=a, p2=b, tag="feed", material_id="pec"))
    region.add(g.Plate(p1=a, p2=b, tag="feed"))
    modal = g.EigenmodePort(port=1, p1=b, p2=a, direction="+", modes=(1,), anchors=(1e9,))
    with pytest.raises(ValueError, match="coincides with another fitted surface"):
        region.make_spec([modal])
    region.add(g.Box(p1=(0.1,) * 3, p2=(0.9,) * 3, material_id="free_space", tag="feed"))
    with pytest.raises(ValueError, match="conflicts with a volume group"):
        region.make_spec()


@pytest.mark.unit
def test_tagged_plate_requires_3d_dgtd():
    plate = g.Plate(p1=(0.1, 0.5, 0.2), p2=(0.9, 0.5, 0.8), tag="feed")
    with pytest.raises(ValueError, match="3D DGTD"):
        plate.declared_geometry_tags()
    planar = g.DGTDDomain((1, 1, np.inf))
    planar.add(plate)
    with pytest.raises(ValueError, match="3D DGTD"):
        planar.make_spec()


def _terminal_run(tmp_path, coupled, kind, gpu=None, *, sheet=False):
    scene = g.Scene()
    scene.add(g.OMPThreads(2))
    if coupled:
        for obj in (
            g.Domain(p1=(0.09,) * 3),
            g.Discretisation(p1=(0.003,) * 3),
            g.TimeWindow(iterations=5),
            g.PMLThickness(thickness=4),
            g.TimeStepStabilityFactor(f=0.5),
        ):
            scene.add(obj)
        region = g.SubGridDGTD((0.036,) * 3, (0.048,) * 3, id="core")
        x = 0.042
    else:
        scene.add(g.TimeWindow(time=4e-12))
        region = g.DGTDDomain((0.012,) * 3)
        x = 0.006
    region.add(
        g.DGTDMesh(
            max_frequency=3e9, geometry_order=1, max_size=0.003, feed_refinement=False
        )
    )
    for z1, z2 in [(-0.003, -0.001), (0.001, 0.003)]:
        region.add(
            g.Box(
                p1=(x - 0.002, x - 0.002, x + z1),
                p2=(x + 0.002, x + 0.002, x + z2),
                material_id="pec",
            )
        )
    region.add(g.Waveform(id="w", amp=1, freq=2.5e9, wave_type="sine"))
    if sheet:
        region.add(
            g.Plate(
                p1=(x - 0.001, x, x - 0.001), p2=(x + 0.001, x, x + 0.001), tag="sheet"
            )
        )
        ends = dict(gap="sheet", polarisation="z")
    else:
        ends = dict(p1=(x, x, x - 0.001), p2=(x, x, x + 0.001), radius=0.0005)
    if kind == "tl":
        region.add(g.TransmissionLine(**ends, waveform_id="w", resistance=50))
    elif kind == "network":
        region.add(g.RationalNetwork(id="load", conductance=0.02))
        region.add(g.NetworkTerminal(**ends, network_id="load", id="feed"))
        region.add(g.NetworkExcitation(terminal_id="feed", waveform_id="w"))
        region.add(g.NetworkPort(terminal_id="feed", reference_impedance=50.0))
    else:
        region.add(
            g.VoltageSource(
                **ends,
                id="feed",
                waveform_id="w",
                resistance=0 if kind == "hard" else 50,
            )
        )
    scene.add(region)
    frequencies = np.array([1e9, 2.5e9])
    checkpoints = []
    # Central-flux sheets need no series correction for a voltage source or line.
    direct = sheet and coupled and kind != "network"
    writer = _Lumped if direct else NetworkGap
    spectrum = terminal_spectrum if direct else NetworkGap.spectrum
    original = writer.write

    def capture(port, h5, times):
        # Compare two convergence intervals, including the second interval's time origin.
        mid = len(times) // 2
        for a, b in ((0, mid), (mid, len(times))):
            checkpoints.append(spectrum(port, frequencies, port.dt, a, b))
        original(port, h5, times)

    with (
        patch.object(writer, "write", capture),
        nullcontext()
        if sheet
        else pytest.warns(
            UserWarning, match=r"regularization uses radius = 0\.0005 m\..*volume feed"
        ),
    ):
        g.run(
            scenes=[scene],
            outputfile=tmp_path / "run",
            hide_progress_bars=True,
            gpu=None if gpu is None else [gpu],
            gpu_precision="double",
        )
    with h5py.File(tmp_path / "run.h5") as f:
        group = f["dgtd"] if coupled else f
        p = group["tls/tl1" if kind == "tl" else "ports/feed"]
        np.testing.assert_allclose(p.attrs["P1"], [x, x, x - 0.001])
        np.testing.assert_allclose(p.attrs["P2"], [x, x, x + 0.001])
        if sheet:
            assert p.attrs["GapSheetGroup"] == "sheet" and not p.attrs["GapVolumeGroup"]
            assert p.attrs["FeedModel"] == "sheet"
            assert p.attrs["FeedSheetArea"] == pytest.approx(4e-6)
            assert p.attrs["FeedFlux"] == ("central" if coupled else "upwind")
            flux = 0.0 if coupled else np.sqrt(mu_0 / epsilon_0) / 2
            assert p.attrs["FeedFluxResistance"] == pytest.approx(flux)
        else:
            assert p.attrs["FeedCompensation"] == "foster"
            assert not p.attrs["FeedRadiusAutomatic"]
            assert p.attrs["FeedRadius"] == 0.0005
            assert p.attrs["FeedSupportRadius"] == pytest.approx(0.0018)
        v = p["Vtotal"][:]
        i = -p["Inetwork"][:] if kind == "network" else p["Itotal"][:]
        drive = (2 if kind == "tl" else 1) * p["Vgenerator"][:]
        assert np.isfinite(i).all() and np.max(abs(i)) > 0.0
        np.testing.assert_allclose(
            drive, v + (0 if kind == "hard" else 50) * i, atol=1e-12
        )
        t = p["time"][:]
        phase = np.exp(-2j * np.pi * frequencies[:, None] * t)
        reference = phase @ np.column_stack((v, -i if kind == "network" else i))
        if "Vgenerator_applied" in p:
            # At a checkpoint, include complete fine intervals only. Reconstruct
            # the terminal law independently of the convergence monitor.
            applied = p["Vgenerator_applied"]
            step = applied.attrs["SampleInterval"]
            midpoints = (np.arange(len(applied)) + 0.5) * step
            fine = np.exp(-2j * np.pi * frequencies[:, None] * midpoints) @ applied[:]
            delta = fine * step / (t[1] - t[0]) - phase @ p["Vgenerator"][:]
            if kind == "network":
                dv, di = p.attrs["GeneratorFeedthrough"]
                reference[:, 0] += dv * delta
                reference[:, 1] -= di * delta
            elif direct:
                reference[:, 1] += (2 if kind == "tl" else 1) * delta / 50
            else:
                reference[:, 0] += (2 if kind == "tl" else 1) * delta
        np.testing.assert_allclose(
            sum(checkpoints) / (t[1] - t[0]), reference, rtol=1e-9, atol=1e-12
        )
        return v, i


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("kind", ["tl", "voltage", "hard", "network"])
def test_line_output_at_physical_terminal(tmp_path, coupled, kind):
    _terminal_run(tmp_path, coupled, kind)


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("sheet", [False, True])
@pytest.mark.parametrize("kind", ["tl", "voltage", "network"])
def test_cuda_terminal_output(tmp_path, coupled, kind, sheet, gpu_device):
    expected = _terminal_run(tmp_path, coupled, kind, sheet=sheet)
    actual = _terminal_run(tmp_path, coupled, kind, gpu=gpu_device, sheet=sheet)
    for x, y in zip(expected, actual):
        np.testing.assert_allclose(x, y, rtol=1e-7, atol=1e-12)


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("kind", ["tl", "voltage", "network"])
def test_sheet_output_at_physical_terminal(tmp_path, coupled, kind):
    _terminal_run(tmp_path, coupled, kind, sheet=True)


@pytest.mark.parametrize("axis,normal,side", permutations(range(3)))
@pytest.mark.parametrize("central", [False, True])
def test_sheet_flux_with_exact_magnetic_jump(axis, normal, side, central):
    from gprMax.dgtd.terminal import terminal_metadata, terminal_rows
    from tests.dgtd.test_dgtd_native_ntff import cube

    op = cube(layer=normal)
    a, b = np.full(3, 0.1), np.full(3, 0.9)
    a[normal] = b[normal] = 0.5
    op.spec.terminal_sheets = {"s": (a, b)}
    op.spec.time_integrator = "lts-verlet" if central else "lts-ab3"
    obj = g.TransmissionLine(
        gap="s", polarisation="xyz"[axis], resistance=50, waveform_id="w"
    )
    cells, length, voltage, lift, beta = terminal_rows(op, obj)
    # Exact traces have n x (H+ - H-) = t I/w, hence no upwind penalty.
    t, n = np.eye(3)[[axis, normal]]
    width = b[side] - a[side]
    current = 1.3
    fields = np.zeros((op.k, op.n, 6))
    fields[:, :, axis] = 2.0
    sign = np.sign(op.xyz[:, :, normal].mean(axis=1) - 0.5)
    fields[:, :, 3:] = (current / (2 * width)) * sign[:, None, None] * np.cross(t, n)
    flux = terminal_metadata(op, obj)["FeedFluxResistance"]
    assert (voltage @ fields.ravel())[0] + flux * current == pytest.approx(-2 * length)
    assert (flux == 0.0) == central
    assert beta > 0 and len(cells) == 4
    # The two magnetic lifts cancel for a constant test function.
    from gprMax.dgtd.geometry import mass_matrices

    source = lift.toarray().reshape(op.k, op.n, 6)[cells]
    mass = mass_matrices(op, cells)
    # With the exact jump the work of the lift must also supply the H-jump
    # dissipation of the unforced upwind operator. Central flux has no loss.
    metric = 1 / np.repeat(op.medium[cells, :2], 3, axis=1)
    work = current * np.einsum("kic,kij,kjc,kc->", fields[cells], mass, source, metric)
    assert work - flux * current**2 == pytest.approx(-2 * length * current)
    integrated = np.einsum("kij,kjc->c", mass, source)
    np.testing.assert_allclose(
        integrated[:3] / op.medium[cells[0], 0], -length * t, atol=2e-13
    )
    np.testing.assert_allclose(integrated[3:] / op.medium[cells[0], 1], 0.0, atol=2e-12)


def test_sheet_network_feedback_matches_admittance():
    load = RationalNetworkModel(
        "test", conductance=0.02, capacitance=1e-12, poles=(-1e10,), residues=(1e9,)
    )
    correction = SheetFlux(170.0)
    model, observation = correction.combine(load)
    freqs = np.geomspace(1e7, 1e11, 40)
    y = load.admittance(freqs)
    np.testing.assert_allclose(
        model.admittance(freqs), y / (1 + correction.resistance * y), rtol=1e-10
    )
    assert observation is None


def test_sheet_rejects_missing_faces_and_out_of_plane_current():
    from gprMax.dgtd.terminal import terminal_rows
    from tests.dgtd.test_dgtd_native_ntff import cube

    op = cube(layer=1)
    op.spec.terminal_sheets = {"s": ((0.1, 0.45, 0.1), (0.9, 0.45, 0.9))}
    for direction, reason in [("y", "in-plane"), ("z", "Remesh")]:
        with pytest.raises(ValueError, match=reason):
            terminal_rows(
                op,
                g.TransmissionLine(
                    gap="s", polarisation=direction, resistance=50, waveform_id="w"
                ),
            )


@pytest.mark.unit
def test_sheet_rejects_a_physical_volume_name_found_at_mesh_import():
    from gprMax.dgtd.terminal import terminal_rows
    from tests.dgtd.test_dgtd_native_ntff import cube

    op = cube(layer=1)
    name = op.volume_names[0]
    op.spec.terminal_sheets = {name: ((0.1, 0.5, 0.1), (0.9, 0.5, 0.9))}
    line = g.TransmissionLine(gap=name, polarisation="z", waveform_id="w", resistance=50)
    with pytest.raises(ValueError, match="conflicts with a volume group"):
        terminal_rows(op, line)


@pytest.mark.unit
def test_gated_hard_sheet_rejected_even_after_passive_branch():
    from gprMax.dgtd.terminal import terminal_rows
    from tests.dgtd.test_dgtd_native_ntff import cube

    op = cube(layer=1)
    op.spec.terminal_sheets = {"s": ((0.1, 0.5, 0.1), (0.9, 0.5, 0.9))}
    op.spec.time_integrator = "lts-ab3"
    args = dict(gap="s", polarisation="z", waveform_id="w")
    terminal_rows(op, g.TransmissionLine(**args, resistance=50))
    with pytest.raises(ValueError, match="gated hard voltage"):
        terminal_rows(op, g.VoltageSource(**args, resistance=0, start=0, stop=1))
