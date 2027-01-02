"""CUDA context and kernel lifetime for shift-invert aperture modes."""

from contextlib import contextmanager
from contextvars import ContextVar

from .port_modes import (
    DIRECT_LIMIT,
    _refined_ritz,
    _TransverseOperator,
    mode_capacity,
    port_context,
    solve_transverse,
)

# Preserve existing CUDA import paths for callers of the shared projection code.
__all__ = [
    "DIRECT_LIMIT", "_refined_ritz", "_TransverseOperator", "mode_capacity", "port_context",
    "aperture_module", "solve_port_modes",
]

_modules = ContextVar("cuda_port_modules", default=None)


def aperture_module(source, *, no_extern_c=False):
    """Keep compiled modules only for the lifetime of the current solve bank."""
    from pycuda import driver
    from pycuda.compiler import SourceModule

    session = _modules.get()
    if session is None or driver.Context.get_current() != session[0]:
        return SourceModule(source, no_extern_c=no_extern_c)
    cache = session[1]
    key = source, no_extern_c
    if key not in cache:
        cache[key] = SourceModule(source, no_extern_c=no_extern_c)
    return cache[key]


@contextmanager
def _runtime_context():
    """Reuse a matching PyCUDA context or scope one to this aperture solve."""
    import gprMax.config as config

    try:
        import pycuda.driver as driver
    except ImportError as exc:
        raise ImportError("CUDA port modes require the gprMax cuda extra and CUDA toolkit") from exc

    driver.init()
    active = driver.Context.get_current()
    device = None
    if config.sim_config is not None and config.sim_config.general["solver"] == "cuda":
        device = driver.Device(config.get_model_config().device["deviceID"])
    borrowed = active is not None and (device is None or driver.Context.get_device() == device)
    session = _modules.get()
    if borrowed and session is not None and session[0] == active:
        yield
        return
    context = active if borrowed else (device if device is not None else driver.Device(0)).make_context()
    token = _modules.set((context, {}))
    try:
        yield
    finally:
        _modules.reset(token)
        if not borrowed:
            context.pop()
            context.detach()


@contextmanager
def _basis(rows, shifted):
    from .cuda_port_basis import ArnoldiBasis
    from .cuda_port_sparse import ShiftedSolve

    with ShiftedSolve(shifted) as factor:
        yield ArnoldiBasis(rows, factor)


@_runtime_context()
def solve_port_modes(lhs, rhs, transverse, target, count, tolerance, half_loss=0, *, nearest=False):
    """Solve a mixed port pencil on CUDA with a context-local cuSPARSE factor."""
    return solve_transverse(
        _basis, lhs, rhs, transverse, target, count, tolerance, half_loss, nearest=nearest
    )
