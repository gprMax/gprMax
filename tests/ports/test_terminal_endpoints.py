"""Terminal placement on Yee and DGTD meshes and Yee port sampling."""

import warnings
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.hash_cmds_file import get_user_objects
from gprMax.terminal_geometry import validate_terminal_edges, yee_terminal


@pytest.mark.parametrize("kind", ["hard", "soft", "line", "network"])
def test_endpoint_inputs(kind):
    a, b = (1, 2, 3), (1, 2, 4)
    obj = _feed(kind, p1=a, p2=b)
    assert obj.polarisation == "z"
    with pytest.raises(ValueError, match="p1"):
        _feed(kind, p2=b)
    for bad in (1, (1,), (1, 2), (1, np.nan, 3)):
        with pytest.raises(ValueError, match="p1"):
            _feed(kind, p1=bad, polarisation="x")
    for invariant in (-np.inf, np.inf):
        start = (1, 2, invariant)
        assert _feed(kind, p1=start, polarisation="X").polarisation == "x"
        assert _feed(kind, p1=start, p2=(2, 2, invariant)).polarisation == "x"
        with pytest.raises(ValueError, match="axis-aligned"):
            _feed(kind, p1=a, p2=start)
    for bad in (a, (1, 3, 4), (1, np.nan, 3)):
        with pytest.raises(ValueError):
            _feed(kind, p1=a, p2=bad)
    with pytest.raises(ValueError, match="polarisation"):
        _feed(kind, p1=a, p2=b, polarisation="x")
    with pytest.raises(ValueError, match="polarisation"):
        _feed(kind, p1=a, p2=b, gap="chip")
    with pytest.raises(ValueError, match="gap"):
        _feed(kind, gap="", polarisation="x")
    with pytest.raises(ValueError, match="gap"):
        _feed(kind, gap="chip\0a", polarisation="x")
    with pytest.raises(ValueError, match="polarisation"):
        _feed(kind, gap="chip", polarisation="xy")
    named = _feed(kind, gap="chip", polarisation="X")
    assert named.polarisation == named.kwargs["polarisation"] == "x"
    assert named.gap == "chip" and named.point is None and named.p2 is None


def _feed(kind, **where):
    if kind == "network":
        return g.NetworkTerminal(network_id="load", id="feed", **where)
    if kind == "line":
        return g.TransmissionLine(resistance=50, waveform_id="pulse", **where)
    return g.VoltageSource(
        resistance=0 if kind == "hard" else 50, waveform_id="pulse", id="feed", **where
    )


def _feed_scene(*commands):
    scene = g.Scene()
    scene.add(g.TimeWindow(iterations=10))
    scene.add(g.Waveform(wave_type="gaussian", amp=1, freq=1e9, id="pulse"))
    for command in commands:
        scene.add(command)
    return scene


@pytest.mark.parametrize("kind", ["hard", "soft", "line", "network"])
@pytest.mark.parametrize("points", [("p1",), ("p2",), ("p1", "p2")])
def test_named_gap_warns_once_for_overridden_points(kind, points):
    coords = dict.fromkeys(points, (1, 2, 3))
    with pytest.warns(UserWarning, match="gap='feed' overrides " + " and ".join(points)) as caught:
        redundant = _feed(kind, gap="feed", polarisation="x", **coords)
    assert len(caught) == 1
    assert caught[0].filename == __file__
    domain = g.DGTDDomain((1, 1, 1), mesh=g.DGTDMesh(max_frequency=1e9))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        clean = _feed(kind, gap="feed", polarisation="x")
        _feed_scene(domain, clean).validate()
        _feed_scene(domain, redundant).validate()
    assert redundant.kwargs == clean.kwargs
    assert redundant.point is redundant.p2 is None


@pytest.mark.parametrize("kind", ["hard", "soft", "line", "network"])
@pytest.mark.parametrize(
    "placement,reason",
    [({"polarisation": "z"}, "1/10 of the free-space wavelength"), ({"p2": (0.5, 0.5, 0.6)}, "cross section")],
)
def test_only_dgtd_terminals_recommend_volume_feed(kind, placement, reason):
    mesh = g.DGTDMesh(max_frequency=1e9)
    domain = g.DGTDDomain((1, 1, 1), mesh=mesh)
    patch = g.SubGridDGTD((0.2, 0.2, 0.3), (0.8,) * 3, mesh=mesh)
    standalone = _feed_scene(domain, _feed(kind, p1=(0.5,) * 3, **placement))
    # The Yee terminal outside the patch must not produce a second warning.
    host = _feed(kind, p1=(0.5, 0.5, 0.1), p2=(0.5, 0.5, 0.2))
    patch.add(_feed(kind, p1=(0.5,) * 3, **placement))
    coupled = _feed_scene(g.Domain((1,) * 3), g.Discretisation((0.01,) * 3), host, patch)
    for scene in (standalone, coupled):
        with pytest.warns(UserWarning, match="input impedance.*volume feed") as caught:
            scene.validate()
        assert len(caught) == 1 and reason in str(caught[0].message)
        assert "physical feed gap" in str(caught[0].message)
        assert caught[0].filename == __file__


@pytest.mark.parametrize("kind", ["hard", "soft", "line", "network"])
@pytest.mark.parametrize(
    "method,levels,coupled,advice",
    [
        ("rk4", 4, False, "lts-ab3"),
        ("ab3", 4, False, "lts-ab3"),
        ("lts-ab3", 1, False, "lts-ab3"),
        ("lts-ab3", 4, False, None),
        ("verlet", 4, True, "lts-verlet"),
        ("lts-verlet", 1, True, "lts-verlet"),
        ("lts-verlet", 4, True, None),
        ("auto", 4, True, None),
    ],
)
def test_dgtd_feed_step_advice_is_per_region(kind, method, levels, coupled, advice):
    solver = g.DGTDSolver(time_integrator=method, lts_levels=levels)
    mesh = g.DGTDMesh(max_frequency=1e9)
    if coupled:
        region = g.SubGridDGTD((0.2,) * 3, (0.8,) * 3, mesh=mesh, solver=solver)
        scene = _feed_scene(g.Domain((1,) * 3), g.Discretisation((0.01,) * 3), region)
    else:
        region = g.DGTDDomain((1,) * 3, mesh=mesh, solver=solver)
        scene = _feed_scene(region)
    region.add(_feed(kind, gap="first", polarisation="z"))
    region.add(_feed("line", gap="second", polarisation="z"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scene.validate()
    if advice is None:
        assert not caught
        return
    assert len(caught) == 1 and caught[0].filename == __file__
    message = str(caught[0].message)
    assert f"time_integrator='{advice}'" in message
    assert "larger feed area" in message and "polynomial order" in message
    assert ("substeps per Yee step" if coupled else "global time step") in message


@pytest.mark.parametrize("placement", [{"polarisation": "y"}, {"p2": (0.5, 0.6, np.inf)}])
def test_planar_voltage_source_recommends_named_area(placement):
    domain = g.DGTDDomain((1, 1, np.inf), mesh=g.DGTDMesh(max_frequency=1e9))
    domain.add(_feed("soft", p1=(0.5, 0.5, np.inf), **placement))
    scene = _feed_scene(g.DomainMode("TE"), domain)
    with pytest.warns(UserWarning, match="input impedance.*named area"):
        scene.validate()


def test_hash_commands_keep_legacy_suffixes():
    voltage, line, network = sorted(
        get_user_objects(
            [
                "#voltage_source: z 1 2 3 0 drive 0 1e-9 feed nyquist 75 p2 1 2 4",
                "#transmission_line: z 1 2 3 50 drive p2 1 2 4",
                "#network_terminal: z 1 2 3 load terminal p2 1 2 4",
            ],
            checkessential=False,
        ),
        key=lambda obj: type(obj).__name__,
        reverse=True,
    )
    assert voltage.reference_impedance == 75 and voltage.id == "feed"
    assert all(obj.p2 == (1, 2, 4) for obj in (voltage, line, network))


def test_mpi_ownership_uses_edges_and_excludes_upper_vertex():
    grid = SimpleNamespace(
        is_distributed=True,
        local_to_global_coordinate=lambda coord: coord,
        get_rank_from_coordinate=lambda coord: coord[0] // 4,
        within_bounds=lambda coord: coord[0] < 4,
        within_pml=lambda coord: coord[0] == 0,
    )
    uip = SimpleNamespace(
        grid=grid,
        resolve_inf_point=lambda point: point,
        check_src_rx_point=lambda point, cmd: (point[0] < 4, np.rint(point).astype(int)),
        check_point=lambda point, cmd, name: (point[0] < 4, np.rint(point).astype(int)),
    )

    def resolve(x1, x2):
        return yee_terminal(_feed("hard", p1=(x1, 2, 3), p2=(x2, 2, 3)), uip)

    _, owned, coord, span = resolve(4, 1)
    assert owned and span == -3 and tuple(coord) == (1, 2, 3)
    with pytest.raises(ValueError, match="one MPI rank"):
        resolve(1, 5)
    with pytest.raises(ValueError, match="PML"):
        resolve(1, 0)
    grid.within_pml = lambda coord: coord[0] == 2
    with pytest.raises(ValueError, match="PML"):
        resolve(1, 4)
    with pytest.raises(ValueError, match="snapping"):
        resolve(1, 1.2)


def test_check_entire_segment_before_modifying_materials():
    src = SimpleNamespace(coord=np.array([1, 0, 0]), span=-3, polarisation="x")
    grid = SimpleNamespace(
        voltagesources=[src],
        networkterminals=[],
        transmissionlines=[],
        IDlookup={"Ex": 0},
        ID=np.zeros((1, 5, 1, 1), int),
        materials=[SimpleNamespace(ID="air", se=0.0)],
    )
    validate_terminal_edges(grid)
    grid.ID[0, 2] = 1
    with pytest.raises(ValueError, match="same material"):
        validate_terminal_edges(grid)
    grid.ID.fill(0)
    grid.networkterminals.append(SimpleNamespace(coord=np.array([3, 0, 0]), polarisation="x"))
    with pytest.raises(ValueError, match="share an electric edge"):
        validate_terminal_edges(grid)


def _run(tmp_path, kind, span, axis=2, precision="double", **device):
    dl = 0.001
    start, stop = np.full(3, 0.005), np.full(3, 0.005)
    stop[axis] += dl * abs(span)
    if span < 0:
        start, stop = stop, start
    where = dict(p1=tuple(start), polarisation="xyz"[axis])
    if span:
        where["p2"] = tuple(stop)
    scene = g.Scene()
    scene.add(g.Domain(p1=(0.012,) * 3))
    scene.add(g.Discretisation(p1=(dl,) * 3))
    scene.add(g.TimeWindow(iterations=120))
    scene.add(g.PMLThickness(thickness=0))
    scene.add(g.OMPThreads(1))
    scene.add(g.Waveform(wave_type="gaussian", amp=1, freq=2e10, id="pulse"))
    if kind == "network":
        scene.add(g.RationalNetwork(id="load", conductance=1 / 50))
    scene.add(_feed(kind, **where))
    if kind == "network":
        scene.add(g.NetworkExcitation("feed", "pulse"))
        scene.add(g.NetworkPort("feed", reference_impedance=50))
    component = "E" + "xyz"[axis]
    for edge in range(max(1, abs(span))):
        coord = np.minimum(start, stop)
        coord[axis] += dl * edge
        scene.add(g.Rx(p1=tuple(coord), outputs=[component]))
    scene.add(g.Rx(p1=(0.008, 0.008, 0.008), outputs=[component]))
    path = tmp_path / f"{kind}_{axis}_{span}_{bool(device)}"
    options = dict(gpu_precision=precision, **device) if device else dict(cpu_precision=precision)
    g.run(scenes=[scene], outputfile=path, hide_progress_bars=True, log_level=40, **options)
    with h5py.File(path.with_suffix(".h5")) as h5:
        port = h5["tls/tl1" if kind == "line" else "ports/feed"]
        if span:
            for key, value in (("P1", start), ("P2", stop), ("Position", (start + stop) / 2)):
                np.testing.assert_allclose(port.attrs[key], value)
            assert port.attrs["GapLength"] == pytest.approx(dl * abs(span))
        field = np.stack(
            [h5[f"rxs/rx{i + 1}/{component}"][:] for i in range(max(1, abs(span)) + 1)]
        )
        v = port["Vtotal"][:]
        if kind == "soft":
            current = (port["Vgenerator"][:] - v) / 50
        else:
            current = port[{"hard": "Iloop", "network": "Inetwork", "line": "Itotal"}[kind]][:]
        assert np.linalg.norm(v) > 0 and np.linalg.norm(current) > 0
        signed_voltage = -(1 if span >= 0 else -1) * dl * field[:-1].sum(axis=0)
        if kind == "hard" or kind == "line":
            tol = 1e-12 if precision == "double" else 1e-6
            np.testing.assert_allclose(signed_voltage, v[: len(signed_voltage)], atol=tol)
        return field, v, current


@pytest.mark.integration
@pytest.mark.filterwarnings("error:.*volume feed:UserWarning")
@pytest.mark.parametrize("kind", ["hard", "soft", "line", "network"])
def test_one_edge_and_reversal(tmp_path, kind):
    original = _run(tmp_path, kind, 0)
    for a, b in zip(original, _run(tmp_path, kind, 1)):
        np.testing.assert_array_equal(a, b)
    one_reversed = _run(tmp_path, kind, -1)
    np.testing.assert_allclose(original[0], -one_reversed[0], atol=1e-11)
    for a, b in zip(original[1:], one_reversed[1:]):
        np.testing.assert_allclose(a, b, atol=1e-12)
    forward = _run(tmp_path, kind, 3)
    reverse = _run(tmp_path, kind, -3)
    np.testing.assert_allclose(forward[0], -reverse[0], atol=1e-11)
    for a, b in zip(forward[1:], reverse[1:]):
        np.testing.assert_allclose(a, b, atol=1e-12)


@pytest.mark.integration
@pytest.mark.parametrize("axis", range(3))
def test_series_resistance_matches_one_network(tmp_path, axis):
    field, _, _ = _run(tmp_path, "soft", -3, axis)
    reference, _, _ = _run(tmp_path, "network", -3, axis)
    np.testing.assert_allclose(field, reference, atol=1e-11)


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["hard", "soft", "line", "network"])
@pytest.mark.parametrize("backend", ["cuda", "opencl", "metal"])
def test_device_series_terminal_matches_cpu(tmp_path, kind, backend, request):
    if backend == "metal":
        metal = pytest.importorskip("Metal")
        if metal.MTLCreateSystemDefaultDevice() is None:
            pytest.skip("No Apple Metal device")
        options = dict(metal=True)
    elif backend == "cuda":
        options = dict(gpu=[request.getfixturevalue("gpu_device")])
    else:
        options = dict(opencl=[request.getfixturevalue("opencl_device")])
    precision = "double" if backend == "cuda" else "single"
    cpu = _run(tmp_path, kind, -3, precision=precision)
    result = _run(tmp_path, kind, -3, precision=precision, **options)
    for a, b in zip(cpu, result):
        tolerance = 1e-10 if precision == "double" else 2e-5
        np.testing.assert_allclose(a, b, atol=tolerance * np.max(abs(a)), rtol=tolerance)


@pytest.mark.parametrize("suffix,limit", [("nyquist", "nyquist"), ("0 1e-9 12", 12.0)])
def test_line_spectrum_limit_and_endpoints(suffix, limit):
    line, = get_user_objects(
        [f"#transmission_line: z 1 2 3 50 drive {suffix} p2 1 2 4"], checkessential=False
    )
    assert line.spectrum_limit == limit
    assert line.p2 == (1, 2, 4)
    with pytest.raises(ValueError, match="spectrum_limit"):
        _feed("line", p1=(1, 2, 3), p2=(1, 2, 4), spectrum_limit=-1)
