"""Independent field and circuit checks for named volume feeds on the Yee grid."""

import itertools

import h5py
import numpy as np
import pytest
from scipy.constants import epsilon_0

import gprMax as g

pytestmark = pytest.mark.integration
PITCH = np.array([1.0, 1.25, 1.5]) * 1e-3


def _scene(pitch=PITCH):
    scene = g.Scene()
    scene.add(g.Domain(p1=tuple(16 * pitch)))
    scene.add(g.Discretisation(p1=tuple(pitch)))
    scene.add(g.TimeWindow(iterations=140))
    scene.add(g.PMLThickness(thickness=2))
    scene.add(g.OMPThreads(1))
    scene.add(g.Waveform(wave_type="gaussian", amp=1, freq=12e9, id="pulse"))
    return scene


def _drive(scene, kind, pol, **options):
    where = {"gap": "feed", "polarisation": pol, **options}
    if kind == "line":
        scene.add(g.TransmissionLine(resistance=50, waveform_id="pulse", **where))
    elif kind in ("network", "rl"):
        if kind == "rl":
            scene.add(g.RationalNetwork(id="load", poles=(-5e10,), residues=(1e9,)))
        else:
            scene.add(g.RationalNetwork(id="load", conductance=1 / 50))
        scene.add(g.NetworkTerminal(network_id="load", id="drive", **where))
        scene.add(g.NetworkExcitation("drive", "pulse"))
        scene.add(g.NetworkPort("drive", reference_impedance=50))
    else:
        resistance = 0 if kind == "hard" else 50
        scene.add(g.VoltageSource(id="drive", waveform_id="pulse", resistance=resistance, **where))


def _run(tmp_path, kind, pol="z", *, cylinder=False, lossy=False, precision="double", **device):
    pitch = np.full(3, 1e-3) if cylinder else PITCH
    scene = _scene(pitch)
    er, sigma = (3.0, 0.03) if lossy else (1.0, 0.0)
    material = "lossy" if lossy else "free_space"
    if lossy:
        scene.add(g.Material(er=er, se=sigma, mr=1, sm=0, id=material))
        scene.add(g.Box(p1=(0, 0, 0), p2=tuple(16 * pitch), material_id=material))
    axis = "xyz".index(pol)
    transverse = [i for i in range(3) if i != axis]
    # Count adjacent voxels on each edge, independently of the production
    # rasteriser. A two-cell-radius cylinder excludes the four corner voxels.
    if cylinder:
        counts = np.array(
            [[0, 1, 2, 1, 0], [1, 3, 4, 3, 1], [2, 4, 4, 4, 2], [1, 3, 4, 3, 1], [0, 1, 2, 1, 0]]
        )
    else:
        counts = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]])
    cells = counts.sum() // 4
    lo = np.array([5, 6, 7])
    hi = lo + len(counts) - 1
    hi[axis] = lo[axis] + 3
    bounds = np.array([lo, hi]) * pitch
    centres = bounds.copy()
    centres[:, transverse] = bounds.mean(axis=0)[transverse]
    if cylinder:
        scene.add(
            g.Cylinder(
                p1=tuple(centres[0]),
                p2=tuple(centres[1]),
                r=0.002,
                material_id=material,
                tag="feed",
            )
        )
    else:
        scene.add(g.Box(p1=tuple(bounds[0]), p2=tuple(bounds[1]), material_id=material, tag="feed"))
    _drive(scene, kind, pol)
    weights = []
    for layer, (i, j) in itertools.product(range(3), zip(*np.nonzero(counts))):
        edge = lo.copy()
        edge[[axis, *transverse]] += [layer, i, j]
        weights.append(counts[i, j] / (4 * cells))
        scene.add(g.Rx(p1=tuple(edge * pitch), outputs=["E" + pol, "I" + pol]))
    scene.add(g.Rx(p1=tuple(np.array([10, 11, 12]) * pitch), outputs=["E" + pol]))
    weights = np.array(weights)
    options = {"gpu_precision": precision, **device} if device else {"cpu_precision": precision}
    path = tmp_path / f"{kind}_{pol}_{bool(device)}"
    g.run(scenes=[scene], outputfile=path, hide_progress_bars=True, log_level=40, **options)
    area = pitch[transverse].prod()
    tol = 2e-5 if precision == "single" else 2e-10
    with h5py.File(path.with_suffix(".h5")) as h5:
        dt = h5.attrs["dt"]
        port = h5["tls/tl1" if kind == "line" else "ports/drive"]
        assert port.attrs["GapCorrection"] == "none"
        for group in [port] if kind == "line" else [port, h5["srcs/src1"]]:
            attrs = group.attrs
            assert attrs["GapVolumeGroup"] == "feed"
            assert attrs["FeedModel"] == "voxel"
            assert attrs["FeedEdgeCount"] == len(weights)
            assert attrs["FeedArea"] == pytest.approx(area * cells)
            assert attrs["GapLength"] == pytest.approx(3 * pitch[axis])
            np.testing.assert_allclose(attrs["FeedBounds"], bounds)
            np.testing.assert_allclose(attrs["Position"], bounds.mean(axis=0))
            np.testing.assert_allclose(attrs["P1"], centres[0])
            np.testing.assert_allclose(attrs["P2"], centres[1])
        rxs = [h5[f"rxs/rx{i + 1}"] for i in range(len(weights) + 1)]
        electric = np.stack([rx["E" + pol][:] for rx in rxs[:-1]])
        loops = np.stack([rx["I" + pol][:] for rx in rxs[:-1]])
        remote = rxs[-1]["E" + pol][:]
        voltage = port["Vtotal"][:]
        if kind == "line":
            current = port["Itotal"][:]
            incident = port["Vinc"][:]
            wave = port["excitation/samples_whole"][:]
            half_wave = port["excitation/samples_half"][:]
        else:
            generator = h5["srcs/src1/excitation/samples"][:]
            assert port.attrs["BackgroundConductivity"] == pytest.approx(sigma)
            assert port.attrs["GapCapacitance"] == 0
            if kind == "hard":
                current = port["Iloop"][:]
                reaction = port["Iterminal"][:]
            elif kind == "soft":
                current = (generator[: len(voltage)] - voltage) / 50
            else:
                current = -port["Inetwork"][:]
        valid = port["valid_S11"][:].astype(bool)
        assert np.any(valid)
        spectrum = port["S11"][:][valid]
        if kind == "line":
            joint = valid & port["valid_S11_current"][:].astype(bool)
            assert np.any(joint)
            np.testing.assert_allclose(
                port["S11_current"][:][joint], port["S11"][:][joint], rtol=tol, atol=tol
            )
    for trace in (voltage, current, remote, spectrum):
        assert np.isfinite(trace).all() and np.max(abs(trace)) > 0

    # Rx saves E(n) and the transverse circulation of H(n−1/2). The
    # resistive source and network voltages are sampled at n+1/2.
    projected = -pitch[axis] * (weights @ electric)
    if kind in ("hard", "line"):
        np.testing.assert_allclose(voltage[: len(projected)], projected, atol=tol)
        if kind == "hard":
            np.testing.assert_allclose(projected, generator, atol=tol)
            expected = -weights * generator[0] / (pitch[axis] * (weights @ weights))
            np.testing.assert_allclose(electric[:, 0], expected, rtol=tol)
            np.testing.assert_allclose(
                current, weights @ loops / (weights @ weights), atol=tol * 0.02
            )
        else:
            np.testing.assert_allclose(incident[: len(wave)], wave, atol=tol)
            midpoint = 0.5 * (projected[1:] + projected[:-1])
            expected = (2 * half_wave[:-1] - midpoint) / 50
            np.testing.assert_allclose(current[1 : len(projected)], expected, atol=tol * 0.02)
    else:
        midpoint = 0.5 * (projected[1:] + projected[:-1])
        np.testing.assert_allclose(voltage[: len(midpoint)], midpoint, atol=tol)
        if kind == "network":
            np.testing.assert_allclose(current, (generator - voltage) / 50, atol=tol * 0.02)

    # Ampere's law on *each* dual face recovers the impressed current.
    # Even hard constraints must deposit a single current pattern, leaving
    # orthogonal field components free to evolve.
    deposited = loops[:, 1:] - epsilon_0 * er * area * np.diff(electric) / dt
    deposited -= sigma * area * (electric[:, :-1] + electric[:, 1:]) / 2
    if kind == "hard":
        drive = reaction[1 : len(projected)]
    elif kind == "line":
        drive = current[1 : len(projected)]
    else:
        drive = current[: deposited.shape[1]]
    np.testing.assert_allclose(deposited, weights[:, None] * drive, atol=tol * np.max(abs(drive)))
    return electric, remote, voltage, current, spectrum


@pytest.mark.parametrize("pol", "xyz")
def test_volume_resistor_matches_rational_network(tmp_path, pol):
    soft = _run(tmp_path, "soft", pol)
    network = _run(tmp_path, "network", pol)
    for a, b in zip(soft[:4], network[:4]):
        # Network output includes one final half-step beyond the Rx histories.
        np.testing.assert_allclose(a, b[..., : a.shape[-1]], atol=2e-11)


@pytest.mark.parametrize("kind", ["hard", "rl"])
def test_volume_projection_and_current_deposition(tmp_path, kind):
    _run(tmp_path, kind, "y")


@pytest.mark.parametrize("kind", ["hard", "soft", "line", "network"])
def test_volume_current_in_lossy_dielectric(tmp_path, kind):
    _run(tmp_path, kind, "x", lossy=True)


def test_volume_line_matches_twice_the_thevenin_drive(tmp_path):
    line = _run(tmp_path, "line", "y")
    soft = _run(tmp_path, "soft", "y")
    for a, b in zip(line[:2], soft[:2]):
        np.testing.assert_allclose(a, 2 * b, atol=2e-11)


@pytest.mark.parametrize("pol", "xz")
def test_cylindrical_feed_uses_voxel_cross_section(tmp_path, pol):
    _run(tmp_path, "soft", pol, cylinder=True)


def test_single_layer_uses_tag_centroid_and_ignores_points(tmp_path):
    scene = _scene()
    # Three cells in an L. The area centroid differs from the bounding-box midpoint.
    for low, high in [([5, 6, 7], [7, 7, 8]), ([5, 7, 7], [6, 8, 8])]:
        scene.add(
            g.Box(
                p1=tuple(PITCH * low), p2=tuple(PITCH * high), material_id="free_space", tag="feed"
            )
        )
    with pytest.warns(UserWarning, match="overrides p1 and p2"):
        _drive(scene, "soft", "z", p1=(-1, -1, -1), p2=(2, 2, 2))
    path = tmp_path / "one_layer"
    g.run(scenes=[scene], outputfile=path, hide_progress_bars=True, log_level=40)
    with h5py.File(path.with_suffix(".h5")) as h5:
        port = h5["ports/drive"]
        assert np.max(np.abs(port["Vtotal"][:])) > 0
        attrs = port.attrs
        assert attrs["FeedEdgeCount"] == 8
        assert attrs["FeedArea"] == pytest.approx(3 * PITCH[0] * PITCH[1])
        assert attrs["GapLength"] == pytest.approx(PITCH[2])
        np.testing.assert_allclose(attrs["Position"], PITCH * [5 + 5 / 6, 6 + 5 / 6, 7.5])
        np.testing.assert_allclose(attrs["FeedBounds"], PITCH * [[5, 6, 7], [7, 8, 8]])


@pytest.mark.gpu
@pytest.mark.parametrize(
    "backend,precision",
    [("cuda", "single"), ("cuda", "double"), ("opencl", "single"), ("metal", "single")],
)
@pytest.mark.parametrize("kind,pol", [("hard", "x"), ("line", "y"), ("soft", "z"), ("rl", "x")])
def test_volume_device_matches_cpu(tmp_path, request, backend, precision, kind, pol):
    if backend == "cuda":
        device = {"gpu": [request.getfixturevalue("gpu_device")]}
    elif backend == "opencl":
        device = {"opencl": [request.getfixturevalue("opencl_device")]}
    else:
        metal = pytest.importorskip("Metal")
        if metal.MTLCreateSystemDefaultDevice() is None:
            pytest.skip("No Apple Metal device")
        device = {"metal": True}
    reference = _run(tmp_path, kind, pol, precision=precision)
    result = _run(tmp_path, kind, pol, precision=precision, **device)
    for expected, actual in zip(reference, result):
        tol = 3e-5 if precision == "single" else 2e-10
        np.testing.assert_allclose(actual, expected, atol=tol * np.max(abs(expected)), rtol=tol)


@pytest.mark.parametrize(
    "case, message",
    [
        ("missing", "feed|tag"),
        ("overwritten", "empty|occupied|feed"),
        ("disconnected", "connected"),
        ("taper", "cross.section"),
        ("axial-hole", "cross.section|contiguous"),
        ("pml", "PML"),
        ("pec", "PEC|active"),
        ("mixed", "material|homogeneous"),
        ("point", "share|overlap"),
        ("volume", "share|overlap"),
        ("dipole", "share|overlap"),
        ("boundary", "transverse|boundary"),
    ],
)
def test_reject_invalid_named_volume(tmp_path, case, message):
    scene = _scene()

    def box(low, high, material="free_space", tag="feed"):
        scene.add(
            g.Box(p1=tuple(PITCH * low), p2=tuple(PITCH * high), material_id=material, tag=tag)
        )

    if case == "boundary":
        box([0, 6, 6], [4, 8, 9])
    elif case == "pml":
        box([1, 6, 6], [4, 8, 9])
    elif case == "pec":
        box([6, 6, 6], [8, 8, 9], "pec")
    elif case != "missing":
        box([6, 6, 6], [8, 8, 9])
        if case == "overwritten":
            box([6, 6, 6], [8, 8, 9], tag=None)
        elif case == "disconnected":
            box([9, 6, 6], [10, 8, 9])
        elif case == "taper":
            box([8, 6, 6], [9, 8, 7])
        elif case == "axial-hole":
            box([6, 6, 10], [8, 8, 11])
        elif case == "mixed":
            scene.add(g.Material(er=3, se=0, mr=1, sm=0, id="dielectric"))
            box([8, 6, 6], [10, 8, 9], "dielectric")
        elif case == "dipole":
            scene.add(g.HertzianDipole(tuple(8 * PITCH), "z", "pulse"))
        elif case == "point":
            # Touch just one outer edge, away from the centre and lower vertex.
            scene.add(
                g.TransmissionLine(
                    p1=tuple(8 * PITCH), polarisation="z", resistance=50, waveform_id="pulse"
                )
            )
        elif case == "volume":
            # Adjacent groups of voxels still share the intervening Yee edges.
            box([8, 6, 6], [10, 8, 9], tag="other")
            _drive(scene, "line", "z", gap="other")
    _drive(scene, "soft", "z")
    with pytest.raises(ValueError, match=message):
        g.run(scenes=[scene], outputfile=tmp_path / case, hide_progress_bars=True, log_level=40)
