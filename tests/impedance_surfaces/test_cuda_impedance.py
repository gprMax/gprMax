"""CPU, CUDA and Metal parity for driven Yee grids with sparse impedance boundaries."""

from functools import partial
from itertools import product
from unittest.mock import patch

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax import config
from gprMax.solvers import Solver
from testing.validation.impedance_surface.validate_2d import (
    FIELDS,
    normalized_field_error,
    run_2d,
    scene_2d,
)
from testing.validation.impedance_surface.virtual_waveguide import guide_scene

pytestmark = [
    pytest.mark.integration,
    pytest.mark.gpu,
    pytest.mark.usefixtures("suppress_sibc_fit_plots"),
]


@pytest.fixture
def device(request):
    if request.param == "metal":
        request.getfixturevalue("metal_device")
        return {"metal": True}
    return {"gpu": [request.getfixturevalue("gpu_device")]}


def _device_cases(parameters, cuda_cases):
    """Keep CUDA's precision matrix, plus native Metal on every physical case."""
    cuda = [("cuda", *case) for case in cuda_cases]
    metal = [("metal", *case) for case in cuda_cases]
    metal.extend(("metal", *case[:-1], "single") for case in cuda_cases)
    return pytest.mark.parametrize(
        "device," + parameters, list(dict.fromkeys(cuda + metal)), indirect=["device"]
    )


def _solve(path, scene, precision, device=None, *, repeat=False, peaks=None, side_trace=None):
    snapshots = []
    solve = Solver._solve
    options = device or {}
    backend = "metal" if "metal" in options else "cuda" if "gpu" in options else "cpu"

    def record_histories(solver, iterator):
        main = solver.updates.grid
        if backend == "metal" and precision == "double":
            assert config.sim_config.general["metal_fp64"]
            assert main.metal64.wall is not None
        else:
            assert config.sim_config.general["solver"] == backend
        grids = [main, *(guide.aux_grid for guide in main.virtual_waveguides)]
        histories = {}
        for index, grid in enumerate(grids):
            system = grid.impedance_surfaces
            # Static walls reserve one dummy y entry for the CPU kernel.
            if np.any(system.model_info[:, 0]):
                histories[index, "surface"] = system.state_y
            if system.state_p.size:
                histories[index, "bulk"] = system.state_p
            split = getattr(system, "split", None)
            if split is not None:
                if split.extra_e.size:
                    histories[index, "extra_e"] = split.extra_e
                if split.extra_h.size:
                    histories[index, "extra_h"] = split.extra_h
        if peaks is None and (side_trace is None or snapshots):
            solve(solver, iterator)
        else:
            # The CPU completes the auxiliary aperture before the main edge solve.
            # Capture the independent reference peak of each history. In the
            # two cancellation-sensitive cases, also check the full split E
            # trace once. The repeat runs without intervening synchronisation.
            update = solver.updates.update_impedance_surfaces

            def track_peak():
                update()
                if peaks is not None:
                    for key, values in histories.items():
                        peaks[key] = max(peaks.get(key, 0.0), np.max(abs(values)))
                if side_trace is not None:
                    if backend == "metal":
                        solver.updates.cmdqueue.synchronise()
                        solver.updates.impedance.download()
                    side_trace.append(histories[0, "extra_e"].copy())

            with patch.object(solver.updates, "update_impedance_surfaces", track_peak):
                solve(solver, iterator)
        snapshots.append({key: values.copy() for key, values in histories.items()})

    with patch.object(Solver, "_solve", record_histories):
        g.run(
            scenes=[scene],
            outputfile=path,
            cpu_precision=precision,
            gpu_precision=precision,
            n=2 if repeat else 1,
            geometry_fixed=repeat,
            hide_progress_bars=True,
            log_level=40,
            **options,
        )
    runs = []
    for suffix in ("1", "2") if repeat else ("",):
        with h5py.File(path.with_name(f"{path.name}{suffix}.h5")) as output:
            walls = output["surface_impedance_models"]
            orders = sorted(
                int(model.attrs.get("FitPoleCount", 0))
                for model in walls.values()
                if model.attrs["UsedByCompiledBoundary"]
            )
            assert orders
            fields = np.array([[rx[name][:] for name in FIELDS] for rx in output["rxs"].values()])
            assert np.isfinite(fields).all()
            assert np.all(np.max(np.abs(fields), axis=(1, 2)) > 0)
            modes = {}
            for port, group in output.get("eigenmode_ports", {}).items():
                for name in ("incident", "outgoing", "S"):
                    if name == "S" and name not in group:
                        continue
                    modes[f"{port}/{name}"] = group[name][:]
            runs.append((output.attrs["dt"], orders, fields, modes, snapshots[len(runs)]))
    return runs


def _compare(
    tmp_path, factory, device, precision, *, repeat=False, modal=None, ringdown=False,
    split_fields=(), split_decay=False,
):
    """Compare every stored time sample, including symmetry-null components."""
    backend = "metal" if "metal" in device else "cuda"
    # Split fields can decay by four orders of magnitude. Compare their
    # float32 residual to a double reference to avoid measuring cancellation
    # between two different float32 roundoff errors.
    ringdown = ringdown or split_decay
    side_trace = [] if split_decay else None
    device_trace = [] if split_decay else None
    split_ringdown = split_fields and ringdown and precision == "single"
    peaks = {} if ringdown and precision == "single" and (backend == "metal" or split_fields) else None
    reference_precision = "double" if split_ringdown else precision
    dt, orders, fields, modes, states = _solve(
        tmp_path / "cpu", factory(), reference_precision, peaks=peaks, side_trace=side_trace
    )[0]
    assert bool(modes) == bool(modal)
    for name in split_fields:
        assert (0, name) in states
    if modal:
        assert ("port1/S" in modes) == (modal == "active")
        wave = max(np.max(np.abs(modes[f"port1/{name}"])) for name in ("incident", "outgoing"))
        assert wave > 0
    tolerance = 2e-4 if precision == "single" else 1e-8
    # Use separate electric and magnetic scales at each probe, so a null
    # component is bounded without dividing by its own roundoff noise.
    scale = np.abs(fields).reshape(len(fields), 2, 3, -1).max(axis=(2, 3))
    runs = _solve(
        tmp_path / backend, factory(), precision, device, repeat=repeat, side_trace=device_trace
    )
    if split_decay:
        # At a diagonal contact the dark side is several orders weaker
        # than a driven wall. Bound its whole pulse independently too.
        contact = "extra_h" not in split_fields
        peak = peaks[0, "extra_e"]
        np.testing.assert_allclose(
            device_trace, side_trace, rtol=0, atol=(4e-4 if contact else 2e-5) * peak
        )
        for key, state in runs[0][-1].items():
            np.testing.assert_array_equal(state, runs[1][-1][key])
    for gpu_dt, gpu_orders, actual, gpu_modes, gpu_states in runs:
        assert gpu_dt == dt
        assert gpu_orders == orders
        assert actual.dtype == (np.float32 if precision == "single" else np.float64)
        assert fields.dtype == (np.float32 if reference_precision == "single" else np.float64)
        error = np.abs(actual - fields).reshape(len(fields), 2, 3, -1).max(axis=(2, 3))
        np.testing.assert_array_less(error, tolerance * np.maximum(scale, 1e-20))
        assert gpu_states.keys() == states.keys()
        for name, state in states.items():
            gpu_state = gpu_states[name]
            assert np.any(state) and np.isfinite(gpu_state).all()
            final = np.max(abs(state))
            atol = tolerance * final
            if split_decay:
                # CPU float32 itself loses over 10% in the final diagonal
                # side-field norm. Test this residual against CPU float64
                # in both transient and final-state units.
                if name[1] == "extra_e":
                    atol = (2e-4 if contact else 5e-6) * peaks[name]
                    limit = 0.15 if contact else 0.05
                else:
                    if not contact:
                        atol = 1e-6 * peaks[name]
                    limit = 0.002
                assert np.linalg.norm(gpu_state - state) < limit * np.linalg.norm(state), name
            elif peaks is not None:
                # A broadband pulse can leave less than 0.001% of its peak.
                # Bound float32 roundoff against the transient as well as
                # checking the relative error of the surviving signal.
                peak = peaks[name]
                atol = max(atol, 1e-5 * peak)
                limit = 0.02 if peak > 1000 * final else 0.002
                assert np.linalg.norm(gpu_state - state) < limit * np.linalg.norm(state), name
            np.testing.assert_allclose(
                gpu_state,
                state,
                rtol=tolerance,
                atol=atol,
                err_msg=str(name),
            )
        assert gpu_modes.keys() == modes.keys()
        for key, reference in modes.items():
            assert np.isfinite(gpu_modes[key]).all()
            # A matched guide can have an arbitrarily small outgoing wave.
            # Bound subtraction noise in modal wave units (unity for S).
            amplitude = 1.0 if key.endswith("/S") else wave
            np.testing.assert_allclose(
                gpu_modes[key],
                reference,
                rtol=tolerance,
                atol=20 * np.finfo(fields.dtype).eps * amplitude,
                err_msg=key,
            )
    return orders


def _mixed_walls():
    """Place eight separately illuminated cubes around one off-axis dipole."""
    scene = g.Scene()
    scene.add(g.Domain(p1=(0.034,) * 3))
    scene.add(g.Discretisation(p1=(0.001,) * 3))
    scene.add(g.OMPThreads(n=1))
    scene.add(g.TimeWindow(iterations=160))
    scene.add(g.PMLThickness(thickness=4))
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=15e9, id="pulse"))
    scene.add(g.HertzianDipole(p1=(0.016, 0.017, 0.017), polarisation="z", waveform_id="pulse"))
    for index, (corner, order) in enumerate(
        zip(product((8, 21), repeat=3), (1, 4, 8, 16, 32, 64, 0, 0))
    ):
        name = f"wall{index}"
        if order:
            wall = g.SurfaceImpedance(
                id=name, conductivity=1e4, fit_frequency_range=(1e9, 200e9), fit_order=order
            )
        else:
            wall = g.SurfaceImpedance(id=name, resistance=np.inf if index == 7 else 20)
        scene.add(wall)
        lo = np.asarray(corner) * 0.001
        scene.add(g.Box(p1=tuple(lo), p2=tuple(lo + 0.005), material_id=name))
        probe = tuple(0.014 if x == 8 else 0.020 for x in corner)
        scene.add(g.Rx(p1=probe, id=f"probe{index}"))
    return scene


@_device_cases("precision", [("single",), ("double",)])
def test_mixed_orders_and_geometry_reset(tmp_path, device, precision):
    orders = _compare(tmp_path, _mixed_walls, device, precision, repeat=True)
    assert orders == [0, 0, 1, 4, 8, 16, 32, 64]


def _split_wall(mode, diagonal):
    scene = g.Scene()
    depth = 0.026 if mode == "3D" else np.inf
    z = 0.012 if mode == "3D" else np.inf
    if mode != "3D":
        scene.add(g.DomainMode(mode=mode))
    scene.add(g.Domain(p1=(0.030, 0.028, depth)))
    scene.add(g.Discretisation(p1=(0.001,) * 3))
    scene.add(g.OMPThreads(1))
    scene.add(g.PMLThickness(thickness=4))
    scene.add(g.TimeWindow(iterations=160))
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=15e9, id="pulse"))
    scene.add(g.SurfaceImpedance(id="wall", conductivity=1e4, fit_frequency_range=(1e9, 200e9), fit_order=4))
    if diagonal:
        for lo, hi in ((0.010, 0.015), (0.015, 0.020)):
            scene.add(g.Box(p1=(lo, lo, 0.008), p2=(hi, hi, 0.018), material_id="wall"))
    else:
        lo, hi = (0.008, 0.018) if mode == "3D" else (0, np.inf)
        scene.add(g.Plate(p1=(0.015, 0.008, lo), p2=(0.015, 0.020, hi), material_id="wall"))
    source = g.MagneticDipole if mode == "TE" else g.HertzianDipole
    scene.add(source(p1=(0.008, 0.016, z), polarisation="z", waveform_id="pulse"))
    for x, y in ((0.011, 0.017), (0.019, 0.013)):
        scene.add(g.Rx(p1=(x, y, z)))
    return scene


@_device_cases(
    "mode,diagonal,precision",
    [
        ("3D", True, "double"),
        ("3D", False, "single"),
        ("TM", False, "double"),
        ("TE", False, "single"),
        ("TE", False, "double"),
    ],
)
def test_split_impedance_fields_and_reset(tmp_path, device, mode, diagonal, precision):
    expected = ("extra_e",) if diagonal or mode == "TE" else ("extra_e", "extra_h")
    _compare(
        tmp_path, partial(_split_wall, mode, diagonal), device, precision,
        repeat=True, split_fields=expected, ringdown=mode == "TE" and precision == "single",
        split_decay="metal" in device and precision == "single" and (diagonal or mode == "TM"),
    )


@_device_cases(
    "mode,invariant,normal,law,host,precision",
    [
        ("TM", 0, 1, np.inf, None, "double"),
        ("TM", 1, 2, "foster", "debye", "single"),
        ("TM", 2, 0, 5.0, "lorentz", "double"),
        ("TE", 0, 2, "foster", "drude", "double"),
        ("TE", 1, 0, 5.0, "lossy", "single"),
        ("TE", 2, 1, "foster", None, "single"),
    ],
)
def test_rotated_wall_and_pml(tmp_path, device, mode, invariant, normal, law, host, precision):
    factory = partial(
        scene_2d,
        polarization=mode,
        invariant=invariant,
        normal=normal,
        resistance=law,
        host_kind=host,
        formulation="MRIPML" if invariant == 1 else "HORIPML",
        steps=220,
    )
    _compare(tmp_path, factory, device, precision, repeat=host == "debye")


@_device_cases(
    "host,axis,precision",
    [("debye", 0, "double"), ("lorentz", 1, "single"), ("drude", 2, "double")],
)
def test_dispersive_contact_and_pml(tmp_path, device, host, axis, precision):
    factory = partial(
        guide_scene,
        virtual=False,
        normal_axis=axis,
        resistance="copper",
        steps=260,
        layered=True,
        host_kind=host,
        formulation="MRIPML" if axis == 1 else "HORIPML",
    )
    _compare(tmp_path, factory, device, precision, ringdown=host == "debye")


@pytest.mark.parametrize("virtual", [False, True, "matched"])
@_device_cases(
    "mode,direction,precision",
    [
        ("TM", "+", "double"),
        ("TE", "-", "single"),
        ("3D", "-", "double"),
    ],
)
def test_impedance_modal_launch(tmp_path, device, mode, direction, precision, virtual):
    common = dict(active=True, direction=direction, virtual=bool(virtual), steps=240)
    if mode == "3D":
        factory = partial(guide_scene, normal_axis=1, resistance="copper", **common)
    else:
        factory = partial(
            scene_2d,
            polarization=mode,
            invariant=0 if mode == "TM" else 1,
            normal=2,
            resistance="foster",
            **common,
        )

    def make_scene():
        scene = factory()
        if virtual == "matched":
            objects = scene.grid_objects
            guide = next(o for o in objects if isinstance(o, g.VirtualWaveguide))
            objects.remove(guide)
            settings = {k: v for k, v in guide.kwargs.items() if k != "port"}
            port = next(o for o in objects if isinstance(o, g.EigenmodePort))
            objects[objects.index(port)] = g.EigenmodePort(**port.kwargs, matched=settings)
        return scene

    _compare(tmp_path, make_scene, device, precision, modal="active")


@_device_cases("mode,virtual,precision", [("TM", False, "double"), ("TE", True, "double")])
def test_broadband_surface_launch(tmp_path, device, mode, virtual, precision):
    """Drive both quadratures using the automatically refined modal basis."""
    factory = partial(
        scene_2d,
        polarization=mode,
        resistance="foster",
        steps=900,
        active=True,
        virtual=virtual,
        broadband=True,
    )
    _compare(tmp_path, factory, device, precision, modal="active", ringdown=True)
    backend = "metal" if "metal" in device else "cuda"
    with h5py.File(tmp_path / "cpu.h5") as cpu, h5py.File(tmp_path / f"{backend}.h5") as gpu:
        reference = cpu["eigenmode_ports/port1"]
        port = gpu["eigenmode_ports/port1"]
        tracking = port["mode_tracking"]
        assert tracking.attrs["Tracking"] == "auto"
        assert tracking.attrs["MidpointRefinementEnabled"]
        # TM requires extra solves in this guide. Refinement must change only
        # the interpolation basis, leaving the five requested DFT bins intact.
        if mode == "TM":
            assert tracking["adaptive_frequencies"].size > 0
        np.testing.assert_array_equal(
            port.attrs["AnchorFrequencies"], reference.attrs["AnchorFrequencies"]
        )
        np.testing.assert_allclose(port["frequency"][:], np.linspace(20e9, 24e9, 5))


@_device_cases("mode,direction,precision", [("TM", "+", "double"), ("TE", "-", "double")])
def test_pmc_virtual_guide(tmp_path, device, mode, direction, precision):
    """An infinite-resistance guide has no surface histories to allocate."""
    factory = partial(
        scene_2d,
        polarization=mode,
        direction=direction,
        resistance=np.inf,
        steps=300,
        active=True,
        virtual=True,
    )
    _compare(tmp_path, factory, device, precision, modal="active")


@_device_cases(
    "mode,host,active,precision",
    [
        ("TM", "lorentz", True, "double"),
        ("TE", "debye", False, "double"),
        ("3D", "lorentz", False, "double"),
    ],
)
def test_dispersive_virtual_aperture(tmp_path, device, mode, host, active, precision):
    common = dict(virtual=True, active=active, host_kind=host, steps=300)
    if mode == "3D":
        factory = partial(guide_scene, normal_axis=0, layered=True, resistance="copper", **common)
    else:
        factory = partial(
            scene_2d,
            polarization=mode,
            invariant=0,
            normal=1,
            resistance="foster",
            direction="+" if active else "-",
            **common,
        )
    _compare(
        tmp_path,
        factory,
        device,
        precision,
        modal="active" if active else "passive",
        ringdown=host == "debye" and not active,
    )


@pytest.mark.parametrize("mode,host", [("TE", "debye"), ("TM", "lorentz")])
def test_metal_dispersive_aperture_without_surface(tmp_path, metal_device, mode, host):
    """A dispersive guide can require aperture corrections without any SIBC rows."""
    from gprMax.grid.metal_grid import MetalGrid

    options = dict(
        polarization=mode,
        host_kind=host,
        resistance="pec",
        virtual=True,
        active=True,
        steps=300,
        precision="single",
    )
    expected, _ = run_2d(tmp_path / "cpu", **options)
    actual, grid = run_2d(tmp_path / "metal", metal=True, **options)
    assert isinstance(grid, MetalGrid)
    assert grid.impedance_surfaces is None
    assert grid.virtual_waveguides[0]._dispersive_aperture
    assert np.any(expected)
    assert normalized_field_error(expected, actual) < 2e-4
