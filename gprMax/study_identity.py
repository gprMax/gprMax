"""Identify the linear experiment behind a restartable multiport aggregate."""

import json
import marshal
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import BuiltinFunctionType, FunctionType, ModuleType
from uuid import uuid4

import h5py
import numpy as np


def _value(item):
    """Canonicalise numeric data without building Python lists of grid coefficients."""
    if isinstance(item, np.ndarray):
        if item.dtype.hasobject:
            return _value(item.tolist())
        return [item.dtype.str, item.shape, sha256(np.ascontiguousarray(item)).hexdigest()]
    if isinstance(item, np.generic):
        return _value(item.item())
    if isinstance(item, (list, tuple)):
        return [_value(value) for value in item]
    if isinstance(item, Mapping):
        return {str(k): _value(v) for k, v in item.items()}
    if isinstance(item, Path):
        return str(item)
    if isinstance(item, complex):
        return [item.real, item.imag]
    if hasattr(item, "model_hash"):
        return item.model_hash
    if is_dataclass(item):
        return {f.name: _value(getattr(item, f.name)) for f in fields(item)}
    return item


def fingerprint(*data):
    """Hash solver inputs deterministically for study restarts and pilot caches."""
    canonical = json.dumps(_value(data), sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode()).hexdigest()


def declarations(cases, objects):
    """Capture ordered terminals, reference planes, observations and every scheduled drive."""
    schedule = [
        (case.id, [(state.object, state.parameters) for state in case.states]) for case in cases
    ]
    settings = []
    for obj in objects:
        if not hasattr(obj, "kwargs"):
            continue
        # Keep interpolation parameters, even when the tabulated input agrees
        # exactly on the model clock. A fine stage may still lie between nodes.
        params = {k: v for k, v in obj.kwargs.items() if k != "user_func"}
        settings.append((type(obj).__name__, params, getattr(obj, "matched", None)))
    return fingerprint(schedule, settings)


def _callable_signature(func):
    """Half-step samples alone miss gated, shifted and subcycled evaluations."""
    seen = {}

    def describe(value):
        if isinstance(value, ModuleType):
            return ("module", value.__name__)
        if isinstance(value, BuiltinFunctionType) and isinstance(value.__self__, ModuleType):
            return ("builtin", value.__module__, value.__qualname__)
        if isinstance(value, np.ufunc) and getattr(np, value.__name__, None) is value:
            return ("numpy", value.__name__)
        if not isinstance(value, FunctionType):
            return value
        # Number functions in traversal order so recursive helpers terminate.
        if value in seen:
            return ("ref", seen[value])
        seen[value] = len(seen)
        names = {
            key: describe(value.__globals__[key])
            for key in value.__code__.co_names if key in value.__globals__
        }
        defaults = [describe(arg) for arg in value.__defaults__ or ()]
        keywords = {k: describe(v) for k, v in (value.__kwdefaults__ or {}).items()}
        closure = [describe(cell.cell_contents) for cell in value.__closure__ or ()]
        return ("python", sha256(marshal.dumps(value.__code__)).hexdigest(),
                names, defaults, keywords, closure)

    try:
        return fingerprint(describe(func))
    except (TypeError, ValueError, RecursionError):
        pass
    # Opaque callables may depend on state that cannot be compared across runs.
    # Allow a fresh study but do not reuse its columns in another invocation.
    return uuid4().hex


def _waveforms(grid):
    from scipy.interpolate import interp1d

    # User functions and imported samples must be compared by value, independently
    # of Python object identity or a path whose contents might have changed.
    waves = []
    for wave in grid.waveforms:
        samples = None
        if wave.type == "user":
            if isinstance(wave.userfunc, interp1d):
                table = wave.userfunc
                samples = (table.x, table.y, table._kind, table.fill_value,
                           getattr(getattr(table, "_spline", None), "k", None))
            else:
                samples = np.fromiter(
                    (wave.calculate_value(i * grid.dt / 2, grid.dt)
                     for i in range(2 * grid.iterations - 1)),
                    dtype=float,
                )
                samples = (_callable_signature(wave.userfunc), samples)
        waves.append((wave.ID, wave.type, wave.amp, wave.freq, samples))
    return waves


def _operator(op):
    spec = op.spec
    return (
        op.mesh_hash if hasattr(op, "mesh_hash") else op.mesh.mesh_hash,
        spec.order, spec.time_integrator, spec.boundaries, spec.mode, spec.precision,
        getattr(spec, "terminal_sheets", None), getattr(spec, "terminal_columns", ()),
        spec.receiver_trace, spec.virtual_lines, spec.origin, spec.bounds,
        op.bulk.groups, op.bulk.inverse_by_group, op.bulk.verlet_blocks,
        getattr(getattr(op, "hp", None), "orders", None),
        getattr(op, "wall_models", None), getattr(op, "wall", None),
        getattr(op, "wall_coeff", None), getattr(op, "dynamic_laws", None),
    )


def bind_dgtd(plan):
    """Compare the realised mesh, hp degrees and local clock tiers as well as inputs."""
    grid = plan.medium
    study = grid.study
    if study is None or study.type not in ("port", "eigenmode") or study._identity is not None:
        return
    study._identity = fingerprint(
        "dgtd", study._declarations, _operator(plan.op), grid.dt, plan.dt, grid.iterations,
        grid.convergence, _waveforms(grid), getattr(plan, "strides", None), getattr(plan, "widths", None),
        getattr(getattr(plan, "pml", None), "thickness", None),
    )


def yee_volumes(grid):
    """Material coefficients alone cannot distinguish tag locations in uniform media."""
    return [
        (family, source.polarisation, source.volume)
        for family in ("voltagesources", "transmissionlines", "networkterminals")
        for source in getattr(grid, family, ())
        if getattr(source, "volume", None) is not None
    ]


def bind_fdtd(study, model):
    """Include the discrete Yee update and the child operators of coupled models."""
    if study._identity is not None:
        return
    grids = []
    for grid in [model.G, *model.subgrids]:
        geometry = getattr(grid, "dgtd_geometry", None)
        op = getattr(geometry, "op", None)
        signature = (
            grid.dl, grid.dt, grid.iterations, grid.ID, grid.updatecoeffsE, grid.updatecoeffsH,
            getattr(grid, "updatecoeffsdispersive", None), grid.pmls["thickness"],
            grid.pmls["formulation"], grid.symmetry_boundaries, _waveforms(grid),
            _operator(op) if op is not None else None,
            getattr(geometry, "dt", None), getattr(geometry, "strides", None),
        )
        for owner in getattr(grid, "dgtd_extra", ()):
            child = owner.dgtd_geometry
            signature += ((owner.dgtd_region.id, _operator(child.op), child.dt, child.strides),)
        volumes = yee_volumes(grid)
        grids.append((*signature, volumes) if volumes else signature)
    study._identity = fingerprint("fdtd", study._declarations, grids)


def require_match(output, identity):
    """Reject legacy or stale matrices before reading any of their stored columns."""
    if identity is None or output.attrs.get("StudyIdentity") != f"v1:{identity}":
        raise ValueError(
            f"Existing study output '{output.filename}' is not compatible with this restart. "
            "Its study identity is missing or differs. Rerun from case 1 or choose a new output base."
        )


@contextmanager
def aggregate(path, identity):
    """Keep the prior aggregate intact until all new matrices and patterns are closed."""
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        with h5py.File(staged, "w") as output:
            if identity is not None:
                output.attrs["StudyIdentity"] = f"v1:{identity}"
            yield output
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
