"""Measure complete DGTD update schedules with private state on the selected device."""

import json
import logging
import os
import platform
from copy import copy, deepcopy
from math import ceil, isfinite
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from time import perf_counter

from gprMax import __version__, config
from gprMax.study_identity import _operator, fingerprint

logger = logging.getLogger(__name__)


class _Timer:
    """Measure steady updates in batches long enough to amortise device fences."""

    minimum = 10

    def __init__(self, backend, samples=minimum):
        self.backend = backend
        self.samples = min(max(self.minimum, samples), 6 + 5 * 24)
        self.next_mark = 3  # Skip RK startup and graph capture.
        self.batch = 2
        self.batches = 3
        self.times = []

    def mark(self, index):
        """Fence at batch boundaries. Return true after the last timed interval."""
        if index != self.next_mark:
            return False
        backend = self.backend
        if hasattr(backend, "sync"):
            backend.sync()
        elif hasattr(backend, "gpuarray"):
            from pycuda import driver

            driver.Context.synchronize()
        elif hasattr(backend, "submit"):
            backend.submit()
            backend.queue.synchronise()
        self.times.append(perf_counter())
        if index == 5:
            # The first pair estimates the steady update cost. For fast
            # clocks, remeasure over five batches of about 15 ms each.
            # Respect the available drives and bound extra calibration work.
            elapsed = self.times[-1] - self.times[0]
            available = (self.samples - 1 - index) // 5
            batch = min(available, ceil(0.030 / max(elapsed, 1e-12)))
            if batch > 2:
                self.batch, self.batches = batch, 5
                self.times = self.times[-1:]
        self.next_mark += self.batch
        return len(self.times) == self.batches + 1

    def run(self, step):
        for i in range(self.samples):
            if self.mark(i):
                break
            step()

    def seconds(self):
        return median(
            (end - start) / self.batch for start, end in zip(self.times, self.times[1:])
        )


def _objects(plan, host):
    if host is None:
        return plan.objects
    children = getattr(host, "dgtd_case_children", None)
    return host.dgtd_region.runtime_children if children is None else children


def _coupled(backend, grid, geometry, children, timer):
    """Time the local Verlet work. Keep the Yee arrays and adjacent regions untouched."""
    from .runtime import DGTDRuntime
    from .subgrid2d import DGTDRuntime2D

    if config.sim_config.general.get("metal_fp64"):
        from .metal_coupled64 import CoupledMetal

        backend = CoupledMetal(backend.metal, backend.threads)
    grid.dgtd_geometry = geometry
    grid.dgtd = geometry.op.spec
    grid.dgtd_case_children = children
    grid.dgtd_pilot_targets = {}
    geometry.metadata = geometry.metadata.copy()
    geometry.prepare_shot(grid)
    # The local half steps only need the trace buffers. Mapping the host
    # would require a live Yee device context and could publish scratch data.
    backend.fields = lambda *args, **kwargs: lambda: None
    if grid.dgtd.mode is None:
        runtime = DGTDRuntime(grid, backend)
    else:
        runtime = DGTDRuntime2D(grid, None, backend=backend)

    def step():
        runtime._half_step()
        runtime._half_step()

    try:
        timer.run(step)
    finally:
        if hasattr(runtime.graph, "close"):
            runtime.graph.close()


def measure(plan, host):
    """Bind fresh fields, drives and histories without writing any production outputs."""
    from gprMax.user_objects import cmds_multiuse as multi

    from . import standalone, standalone2d
    from .refinement import pilot_objects
    from .study import case_objects

    trial = copy(plan)
    op = trial.op = copy(plan.op)
    if getattr(op, "hp", None) is not None:
        op.hp = copy(op.hp)
    if plan.strides is not None:
        trial.strides = plan.strides.copy()
    children = deepcopy(pilot_objects(_objects(plan, host), fit_ports=False))
    medium = copy(plan.medium if host is None else host)
    if host is None:
        medium.convergence = None
        trial.medium = medium
        if op.spec.mode is None:
            medium.waveforms = []
            for obj in children:
                if isinstance(obj, (multi.Waveform, multi.ExcitationFile)):
                    obj.build(medium)
            if medium.ab is not None:
                medium.ab = copy(medium.ab)
                medium.ab.strides = trial.strides
            op.wall_coeff = op.wall_coeff.copy()
            op.prepare_walls(trial.dt, standalone.RK_C)
            trial.pml = copy(plan.pml)
        children = case_objects(
            children, medium, op.spec.mode, config.sim_config.current_model
        )
        if op.spec.mode is not None:
            if hasattr(plan, "hp_system"):
                # Reuse the immutable sparse matrices, while private
                # terminal and incident rows bind to the scratch operator.
                system = trial.hp_system = copy(plan.hp_system)
                system.op = op
                if system.space is not None:
                    system.space = copy(system.space)
                    system.space.op = op
            standalone2d._bind(trial, children)

    def advance(backend, op, medium, children, trial, h5):
        nonlocal seconds
        timer = _Timer(backend, medium.iterations)
        if host is not None:
            _coupled(backend, medium, trial, children, timer)
        elif op.spec.mode is None:
            standalone._advance(
                backend, op, medium, children, trial.pml, h5, timing=timer
            )
        else:
            standalone2d._advance(
                backend, op, medium, children, trial, h5, timing=timer
            )
        seconds = timer.seconds()

    seconds = None
    standalone._solve(
        op,
        medium,
        children,
        trial,
        None,
        config.get_model_config(),
        config.sim_config.general["solver"],
        advance=advance,
    )
    return seconds


def _identity(plan, host):
    from .hp_cache import _inputs
    from .point_sources import coupled_objects

    op = plan.op
    pml = getattr(plan, "pml", None)
    medium = plan.medium if host is None else host
    # A scan can pin a different set of cells without changing the mesh
    # or its base strides. The timing run applies these offsets in prepare_shot.
    objects = plan.objects if host is None else coupled_objects(host, op.spec.mode)
    return (
        _operator(op),
        op.geometry_order,
        op.spec.interface_matching,
        op.medium,
        getattr(getattr(op, "hp", None), "storage", None),
        plan.dt,
        medium.dt,
        plan.strides,
        getattr(plan, "steps", None),
        getattr(plan, "ticks", None),
        getattr(plan, "widths", None),
        getattr(pml, "thickness", None),
        _inputs(objects, medium),
    )


def _key(plans, host):
    sim = config.sim_config
    model = config.get_model_config()
    device = getattr(model, "device", None) or {}
    name = getattr(device.get("dev"), "name", None)
    return fingerprint(
        "dgtd-step-v2",
        __version__,
        platform.node(),
        platform.machine(),
        platform.processor(),
        sim.general["solver"],
        sim.general.get("metal_fp64"),
        str(sim.dtypes["float_or_double"]),
        model.ompthreads,
        name() if callable(name) else name,
        device.get("deviceID"),
        host is not None,
        sim.study.cases[sim.current_model] if sim.study is not None else None,
        [_identity(plan, host) for plan in plans],
    )


def _valid(times, count):
    return (
        isinstance(times, list)
        and len(times) == count
        and all(isinstance(t, float) and isfinite(t) and t > 0 for t in times)
    )


def _timings(plans, host, mode):
    try:
        key = _key(plans, host)
        root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        path = root / "gprMax" / "dgtd" / f"{key}.json"
    except (TypeError, ValueError, OSError, RuntimeError):
        # A callable excitation may have no stable fingerprint.
        path = None
    if path is not None and mode == "auto":
        try:
            times = json.loads(path.read_text())
            if _valid(times, len(plans)):
                return "cached", times
        except (ValueError, OSError):
            pass
    times = [measure(plan, host) for plan in plans]
    if not _valid(times, len(plans)):
        raise ValueError("invalid hp calibration sample")
    if path is not None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                staged = Path(tmp.name)
            try:
                staged.write_text(json.dumps(times))
                staged.replace(path)
            finally:
                staged.unlink(missing_ok=True)
        except OSError:
            logger.debug("DGTD calibration cache unavailable", exc_info=True)
    return "measured", times


def choose(reference, candidates, mode, host, report):
    """Compare every feasible schedule while retaining only the two winners."""
    steps = getattr(
        host if host is not None else getattr(reference, "medium", None),
        "iterations",
        0,
    )
    enabled = mode != "off" and steps >= (_Timer.minimum if mode == "refresh" else 257)
    source = "cached" if enabled else ("off" if mode == "off" else "short")
    estimate = measured = None
    baseline = None
    elapsed = 0.0
    for entry in candidates:
        if estimate is None or entry[:2] < estimate[:2]:
            estimate = entry
        if not enabled:
            continue
        _, order, plan = entry
        prefix = f"hp_p{order}"
        start = perf_counter()
        try:
            if baseline is None:
                source, (baseline,) = _timings([reference], host, mode)
                report["hp_reference_step_seconds"] = baseline
                report["hp_reference_element_seconds"] = baseline / reference.op.k
            origin, (seconds,) = _timings([plan], host, mode)
            if origin == "measured":
                source = origin
        except (
            ValueError,
            RuntimeError,
            ImportError,
            OSError,
            FloatingPointError,
            MemoryError,
        ) as exc:
            # Never mix a work estimate with a measured score.
            logger.warning("DGTD hp timing unavailable, using work estimates: %s", exc)
            source = "unavailable"
            enabled = False
            measured = None
        else:
            # Mean cost includes actual stride tiers, mixed faces and any
            # expanded storage. Replace enough cells to pay for that cost.
            unit = seconds / plan.op.k
            required = unit / report["hp_reference_element_seconds"]
            report[prefix + "_element_seconds"] = unit
            report[prefix + "_break_even_ratio"] = required
            report[prefix + "_step_seconds"] = seconds
            report[prefix + "_time_ratio"] = seconds / baseline
            if measured is None or seconds < measured[0]:
                measured = seconds, entry
        finally:
            elapsed += perf_counter() - start

    if estimate is None:
        return None
    report.update(
        hp_calibration_mode=mode, hp_calibration=source, hp_calibration_seconds=elapsed
    )
    if measured is not None:
        seconds, winner = measured
        ratio = seconds / baseline
        if ratio <= 0.97:
            report["hp_time_ratio"] = ratio
            return winner
        report["hp_reason"] = "no clear measured saving"
    elif estimate[0] < 1:
        return estimate
    else:
        report["hp_reason"] = "no predicted saving"
    return None
