"""CPU/CUDA parity for driven Yee grids with sparse impedance boundaries."""

from functools import partial
from itertools import product
from unittest.mock import patch

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.solvers import Solver
from testing.validation.impedance_surface.validate_2d import FIELDS, scene_2d
from testing.validation.impedance_surface.virtual_waveguide import guide_scene

pytestmark = [
    pytest.mark.integration,
    pytest.mark.gpu,
    pytest.mark.usefixtures("suppress_sibc_fit_plots"),
]


def _solve(path, scene, precision, gpu=None, *, repeat=False):
    snapshots = []
    solve = Solver._solve

    def record_histories(solver, iterator):
        solve(solver, iterator)
        main = solver.updates.grid
        grids = [main, *(guide.aux_grid for guide in main.virtual_waveguides)]
        histories = {}
        for index, grid in enumerate(grids):
            system = grid.impedance_surfaces
            # Static walls reserve one dummy y entry for the CPU kernel.
            if np.any(system.model_info[:, 0]):
                histories[index, "surface"] = system.state_y.copy()
            if system.state_p.size:
                histories[index, "bulk"] = system.state_p.copy()
        snapshots.append(histories)

    with patch.object(Solver, "_solve", record_histories):
        g.run(
            scenes=[scene],
            outputfile=path,
            cpu_precision=precision,
            gpu_precision=precision,
            gpu=None if gpu is None else [gpu],
            n=2 if repeat else 1,
            geometry_fixed=repeat,
            hide_progress_bars=True,
            log_level=40,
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


def _compare(tmp_path, factory, device, precision, *, repeat=False, modal=None):
    """Compare every stored time sample, including symmetry-null components."""
    dt, orders, fields, modes, states = _solve(tmp_path / "cpu", factory(), precision)[0]
    assert bool(modes) == bool(modal)
    if modal:
        assert ("port1/S" in modes) == (modal == "active")
        wave = max(np.max(np.abs(modes[f"port1/{name}"])) for name in ("incident", "outgoing"))
        assert wave > 0
    tolerance = 2e-4 if precision == "single" else 1e-8
    # Use separate electric and magnetic scales at each probe, so a null
    # component is bounded without dividing by its own roundoff noise.
    scale = np.abs(fields).reshape(len(fields), 2, 3, -1).max(axis=(2, 3))
    for gpu_dt, gpu_orders, actual, gpu_modes, gpu_states in _solve(
        tmp_path / "cuda", factory(), precision, device, repeat=repeat
    ):
        assert gpu_dt == dt
        assert gpu_orders == orders
        assert actual.dtype == fields.dtype
        error = np.abs(actual - fields).reshape(len(fields), 2, 3, -1).max(axis=(2, 3))
        np.testing.assert_array_less(error, tolerance * np.maximum(scale, 1e-20))
        assert gpu_states.keys() == states.keys()
        for name, state in states.items():
            gpu_state = gpu_states[name]
            assert np.any(state) and np.isfinite(gpu_state).all()
            np.testing.assert_allclose(
                gpu_state,
                state,
                rtol=tolerance,
                atol=tolerance * np.max(abs(state)),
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


@pytest.mark.parametrize("precision", ["single", "double"])
def test_cuda_mixed_orders_and_geometry_reset(tmp_path, gpu_device, precision):
    orders = _compare(tmp_path, _mixed_walls, gpu_device, precision, repeat=True)
    assert orders == [0, 0, 1, 4, 8, 16, 32, 64]


@pytest.mark.parametrize(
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
def test_cuda_rotated_wall_and_pml(
    tmp_path, gpu_device, mode, invariant, normal, law, host, precision
):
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
    _compare(tmp_path, factory, gpu_device, precision, repeat=host == "debye")


@pytest.mark.parametrize(
    "host,axis,precision",
    [("debye", 0, "double"), ("lorentz", 1, "single"), ("drude", 2, "double")],
)
def test_cuda_dispersive_contact_and_pml(tmp_path, gpu_device, host, axis, precision):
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
    _compare(tmp_path, factory, gpu_device, precision)


@pytest.mark.parametrize("virtual", [False, True])
@pytest.mark.parametrize(
    "mode,direction,precision",
    [
        ("TM", "+", "double"),
        ("TE", "-", "single"),
        ("3D", "-", "double"),
    ],
)
def test_cuda_impedance_modal_launch(tmp_path, gpu_device, mode, direction, precision, virtual):
    common = dict(active=True, direction=direction, virtual=virtual, steps=240)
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
    _compare(tmp_path, factory, gpu_device, precision, modal="active")


@pytest.mark.parametrize("mode,virtual", [("TM", False), ("TE", True)])
def test_cuda_broadband_surface_launch(tmp_path, gpu_device, mode, virtual):
    """Sum both quadratures at three anchors on each driven surface edge."""
    factory = partial(
        scene_2d,
        polarization=mode,
        resistance="foster",
        steps=900,
        active=True,
        virtual=virtual,
        broadband=True,
    )
    _compare(tmp_path, factory, gpu_device, "double", modal="active")


@pytest.mark.parametrize("mode,direction", [("TM", "+"), ("TE", "-")])
def test_cuda_pmc_virtual_guide(tmp_path, gpu_device, mode, direction):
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
    _compare(tmp_path, factory, gpu_device, "double", modal="active")


@pytest.mark.parametrize(
    "mode,host,active",
    [
        ("TM", "lorentz", True),
        ("TE", "debye", False),
        ("3D", "lorentz", False),
    ],
)
def test_cuda_dispersive_virtual_aperture(tmp_path, gpu_device, mode, host, active):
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
    _compare(tmp_path, factory, gpu_device, "double", modal="active" if active else "passive")
