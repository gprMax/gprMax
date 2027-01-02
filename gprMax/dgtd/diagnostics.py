"""Terminal reporting for DGTD runs. No field reads or device synchronisation."""

import logging
import sys
from contextlib import contextmanager, nullcontext

import numpy as np
from tqdm import tqdm

from gprMax import config
from gprMax.convergence import convergence_progress, energy_level_db
from gprMax.utilities.utilities import get_terminal_width

logger = logging.getLogger(__name__)


@contextmanager
def progress(steps, *, pilot=None, stopping=None):
    """Count completed samples on the output clock, including t=0."""
    if pilot is not None:
        yield None
        return
    show = getattr(config.sim_config, "general", {}).get("progressbars", False)
    context = tqdm(
        total=steps,
        desc="|---> DGTD",
        unit="sample",
        file=sys.stdout,
        ncols=get_terminal_width() - 1,
    ) if show else nullcontext()
    with context as bar, convergence_progress(stopping, bar, "DGTD") as advance:
        yield advance


def start(spec, medium, cached, ranks):
    sim = config.sim_config
    number = sim.current_model
    label = f"Model {number + 1}/{sim.model_end}"
    if medium.study is not None:
        label += f", {medium.study.type} study case {medium.study.cases[number].id}"
    if medium.title:
        label += f", {medium.title}"
    mode = spec.mode.mode if spec.mode else "3D"
    task = "geometry preview" if sim.geometry_only else "transient"
    logger.basic("\n%s\nStandalone DGTD %s %s", label, mode, task)
    logger.info(
        "DGTD %s the %s mesh and assembling operators%s",
        "reusing" if cached else "preparing",
        "triangular" if spec.mode else "tetrahedral",
        f" for {ranks} MPI ranks" if ranks > 1 else "",
    )


def _histogram(values, prefix):
    labels, counts = np.unique(values, return_counts=True)
    return ", ".join(f"{prefix}{value}={count}" for value, count in zip(labels, counts))


def backend(name, op, model_config):
    if not logger.isEnabledFor(logging.BASIC):
        return
    from .backends import field_precision
    from .precision import mixed_mode

    precision = "mixed (FP32 fields, FP64 operators)" if mixed_mode(op) else field_precision(name)
    if config.sim_config.general.get("metal_fp64") or (name == "Metal" and mixed_mode(op)):
        name = "Metal+OpenMP"
    if name in ("CUDA", "Metal", "Metal+OpenMP"):
        device = model_config.device
        description = " ".join(device["dev"].name().split())
        name += f" device {device['deviceID']} ({description})"
    elif config.sim_config.mpi:
        name = "MPI+OpenMP"
    logger.basic("DGTD solving on %s with %s precision", name, precision)


def mesh(op, *, label="DGTD"):
    if not logger.isEnabledFor(logging.INFO):
        return
    planar = op.spec.mode is not None
    hp = getattr(op, "hp", None)
    nodes = op.k * op.n if hp is None else int(hp.offsets[-1])
    geometry = getattr(op, "geometry_order", 1)
    bounds = op.spec.bounds
    if bounds is None:
        # A standalone Gmsh volume can supply its own coordinates. Leave
        # auxiliary guides out of the reported physical model.
        xyz = op.xyz[: op.physical_count]
        bounds = xyz.min(axis=(0, 1)), xyz.max(axis=(0, 1))
    limits = ", ".join(
        f"{axis}=[{lo:g}, {hi:g}]" if np.isfinite(hi) else f"{axis} invariant"
        for axis, lo, hi in zip("xyz", *bounds)
    )
    logger.info("%s bounds in metres, %s", label, limits)
    logger.info(
        "%s mesh, %d %s, geometry order %d, %d field degrees of freedom",
        label, op.k, "triangles" if planar else "tetrahedra", geometry, nodes * (3 if planar else 6),
    )
    if op.k > op.physical_count:
        logger.info(
            "%s elements, %d physical and %d in auxiliary guides",
            label, op.physical_count, op.k - op.physical_count,
        )
    if hp is None:
        logger.info("%s field order P%d", label, op.spec.order)
    else:
        logger.info(
            "%s elements by field order, %s (%s storage)", label, _histogram(hp.orders, "P"), hp.storage
        )


def clocks(plan, pml_widths):
    """Report the realised sampling clock after the time window is fitted."""
    medium = plan.medium
    mesh(plan.op)
    logger.info(
        "DGTD integrator %s, Courant factor %g, integration step %.9g s",
        plan.op.spec.time_integrator, plan.op.spec.courant, plan.dt,
    )
    logger.info(
        "DGTD output, %d samples every %.9g s from 0 to %.9g s",
        medium.iterations, medium.dt, (medium.iterations - 1) * medium.dt,
    )
    stride = round(medium.dt / plan.dt)
    if stride > 1:
        logger.info(
            "DGTD local stepping, %d fine steps per output interval, up to %d fine steps",
            stride, stride * (medium.iterations - 1),
        )
    if np.any(pml_widths):
        lower, upper = np.asarray(pml_widths).reshape(2, 3)
        logger.info(
            "DGTD PML depths in metres (x, y, z), lower (%g, %g, %g), upper (%g, %g, %g)",
            *lower, *upper,
        )
    else:
        logger.info("DGTD PML disabled")


def coupled(grid):
    """The parent Yee loop provides one progress bar for all DGTD subgrids."""
    if not logger.isEnabledFor(logging.INFO) or hasattr(grid, "dgtd_pilot_targets"):
        return
    geometry = grid.dgtd_geometry
    label = f"DGTD region {grid.dgtd_region.id}"
    mesh(geometry.op, label=label)
    if geometry.link.requested_profile in ("auto", "auto-scan"):
        logger.info(
            "%s automatic interface matching selected %s (%s)",
            label, geometry.link.profile, geometry.link.selection_reason,
        )
    logger.info(
        "%s uses %s, %d substeps of %.9g s per Yee half step, interface matching %s",
        label, geometry.integrator, geometry.steps, geometry.dt, geometry.link.profile,
    )
    rows = geometry.link.halo
    logger.info(
        "%s coupling, %d exterior Yee %s, host step %.9g s, element limit %.9g s, edge limit %.9g s",
        label, rows, "row" if rows == 1 else "rows", grid.dt,
        geometry.op.dt_limit, geometry.metadata["edge_dt_limit"],
    )
    if geometry.strides is not None:
        logger.info("%s elements by time stride, %s", label, _histogram(geometry.strides, "x"))


def observations(monitors, stopping, strides, *, dipoles, waves, ports, terminals, surfaces):
    if not logger.isEnabledFor(logging.INFO):
        return
    logger.info(
        "DGTD sources and ports, dipoles=%d, plane waves=%d, eigenmode ports=%d, terminals=%d",
        dipoles, waves, ports, terminals,
    )
    logger.info(
        "DGTD outputs, receivers=%d, snapshots=%d, near-to-far transforms=%d",
        len(monitors.receivers), sum(map(len, monitors.snapshots.values())), surfaces,
    )
    if strides is not None:
        logger.info("DGTD elements by time stride, %s", _histogram(strides, "x"))
    if stopping is not None:
        dft = stopping.spec.dft_tolerance
        extra = "" if dft is None else f" and relative complex DFT change <= {dft:g}"
        logger.info(
            "DGTD convergence, %d frequencies, energy <= %g dB%s "
            "for %d consecutive checks every %d samples, eligible after %.9g s",
            len(stopping.frequencies), stopping.spec.energy_db, extra,
            stopping.spec.consecutive, stopping.stride, stopping.eligible,
        )


def finished(group, samples, elapsed):
    """Use completed observations, including the last sample after early stopping."""
    if not logger.isEnabledFor(logging.INFO):
        return
    logger.info(
        "DGTD completed %d samples through %.9g s, time loop took %.4f s",
        samples, (samples - 1) * group.attrs["dt"], elapsed,
    )
    if "convergence" in group:
        report = group["convergence"]
        reason = "converged" if report.attrs["reason"] == "converged" else "time window reached"
        if report["time_s"].size:
            extra = ""
            if "relative_dft_change" in report:
                extra = f", relative DFT change {report['relative_dft_change'][-1]:.6g}"
            logger.info(
                "DGTD %s at %d/%d samples, final energy %.1f dB%s",
                reason, samples, report.attrs["requested_samples"],
                energy_level_db(report["relative_energy"][-1]), extra,
            )
        else:
            logger.info("DGTD %s before the first scheduled convergence check", reason)
