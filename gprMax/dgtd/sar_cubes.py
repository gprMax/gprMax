"""Resample DG fields onto Cartesian cells for the shared cubical SAR calculation."""

import logging
import math
from dataclasses import dataclass

import numpy as np

from gprMax.sar import SARSpatialAverageResult, average_tagged_cells
from gprMax.sar_averaging import build_spatial_average_plan

from .field_monitors import FieldLocator

logger = logging.getLogger(__name__)
# Peak working set includes the FDTD plan, its prefix integrals and the
# frequency-by-cell outputs. Keep the last measured result if the next
# full refinement would exceed this temporary storage budget.
_WORK_BYTES = 512 << 20
_RELATIVE_TOLERANCE = 0.01


@dataclass(frozen=True)
class CubicalSAR(SARSpatialAverageResult):
    """Spatial results live on the final Cartesian grid for this target mass."""

    cell_indices: np.ndarray
    origin: np.ndarray
    spacing: np.ndarray
    grid_shape: np.ndarray
    peak_position: np.ndarray
    peak_history: np.ndarray
    relative_change: np.ndarray
    mass_relative_error: float
    power_relative_error: np.ndarray
    converged: np.ndarray


def _sample(monitor, locator, electric, scale, lo, spacing, size):
    """Evaluate the complex E polynomial before forming electric loss at each centre."""
    owner = np.full(monitor.op.physical_count, -1, dtype=np.intp)
    owner[monitor.elements] = np.arange(len(monitor.elements))
    density = np.full(tuple(size), np.nan)
    # Bound the nodal interpolation workspace independently of sweep width.
    locations, samples = [], []
    # Only query the tissue bounds. The surrounding cells are known
    # background, but must participate in the shared FDTD cube search.
    n = math.prod(map(int, size))
    for start in range(0, n, 4096):
        flat = np.arange(start, min(start + 4096, n))
        cells = np.column_stack(np.unravel_index(flat, size))
        ids, bary = locator.coordinates(lo + (cells + 0.5) * spacing)
        selected = ids >= 0
        if not selected.any():
            continue
        # Take the lowest selected physical element on coincident traces.
        # Its field and material stay paired even at a density jump.
        where = cells[selected]
        element = owner[ids[selected]]
        rho = monitor.density[element]
        density[tuple(where.T)] = rho
        basis = monitor.op.ref.basis(bary[selected])
        local = np.empty((len(electric), len(where)))
        for i in range(len(electric)):
            field = np.einsum("ij,ijc->ic", basis, electric[i, element])
            loss = np.sum(monitor.sigma[i, element] * abs(field) ** 2, axis=1)
            local[i] = 0.5 * loss * abs(scale[i]) ** 2 / rho
        locations.append(where)
        samples.append(local)
    if not locations:
        return None
    return density, np.concatenate(locations), np.concatenate(samples, axis=1)


def _empty(target, count):
    return SARSpatialAverageResult(
        target, np.empty((count, 0)), np.empty((count, 0), np.uint8),
        np.empty((count, 0)), np.empty((count, 0)), np.empty((count, 0), np.int8),
        np.full(count, np.nan), np.full((count, 3), -1, np.int32),
    )


def _relative_error(measured, reference):
    difference = abs(measured - reference)
    result = np.full_like(difference, np.inf)
    np.divide(difference, abs(reference), out=result, where=reference != 0)
    result[difference == 0] = 0.0
    return result


def _average(monitor, locator, electric, scale, valid, target, power, budget):
    count = len(valid)
    result = _empty(target, count)
    selected = np.empty((0, 3), dtype=np.int32)
    change = np.full(count, np.nan)
    converged = np.zeros(count, dtype=bool)
    peaks = []
    mass_error = np.nan
    power_error = np.full(count, np.nan)
    lo = locator.lower[monitor.elements].min(axis=0)
    hi = locator.upper[monitor.elements].max(axis=0)
    # Cover all selected tissue, including separate local maxima. Align the
    # outer cell faces with its bounds. Each subdivision halves all spacings.
    step = 0.5 * np.cbrt(target / monitor.density.max())
    base = np.maximum(1, np.ceil((hi - lo) / step).astype(np.int64))
    origin, spacing, shape = lo, (hi - lo) / base, base
    mass = monitor.measure @ monitor.density
    # A boundary cube may extend beyond the selected material. No face-
    # centred cube needs to grow past twice the longest tissue extent:
    # by then all tissue in its forward half-space is already enclosed.
    margin = 2 * (hi - lo).max()
    below = np.minimum(margin, lo - locator.lower.min(axis=0))
    above = np.minimum(margin, locator.upper.max(axis=0) - hi)
    if mass >= target * (1 - 1e-12) and np.any(valid):
        while True:
            size = base * (2 ** len(peaks))
            step = (hi - lo) / size
            pad = np.floor(below / step + 1e-10).astype(int)
            upper_pad = np.floor(above / step + 1e-10).astype(int)
            grid = size + pad + upper_pad
            # Prefix integrals are constant through surrounding air. Keep
            # it in the physical bounds, outside the allocated arrays.
            dense_bytes = math.prod(map(int, size)) * 112
            staging_bytes = math.prod(map(int, size)) * (48 + 16 * count)
            fits = dense_bytes + staging_bytes <= budget
            if fits:
                sampled = _sample(monitor, locator, electric, scale, lo, step, size)
                if sampled is not None:
                    fits = dense_bytes + len(sampled[1]) * (144 + 48 * count) <= budget
            if not fits:
                logger.warning(
                    "DGTD SAR %g g Cartesian refinement reached the workspace limit. "
                    "Check converged and relative_change before using the peak.", 1000 * target,
                )
                break
            shape, spacing, origin = grid, step, lo - step * pad
            if sampled is not None:
                rho, selected, sar = sampled
                sample_mass = rho[tuple(selected.T)] * np.prod(spacing)
                mass_error = abs(sample_mass.sum() - mass) / mass
                power_error = _relative_error(sar @ sample_mass, power)
                plan = build_spatial_average_plan(
                    rho, spacing, target, background_cells=(pad, upper_pad)
                )
                result = average_tagged_cells(plan, rho, selected, sar, valid)
                # Keep public cell indices on the physical grid, including
                # its background. Preserve the invalid (-1, -1, -1) sentinel.
                selected += pad
                result.peak_cell[result.peak_cell[:, 0] >= 0] += pad
                del plan, sampled, rho, sar
            else:
                mass_error = 1.0
                power_error[:] = np.nan
                result = _empty(target, count)
                selected = np.empty((0, 3), dtype=np.int32)
            peaks.append(result.peak_sar)
            if len(peaks) > 1:
                previous, current = peaks[-2:]
                change = _relative_error(current, previous)
                # Two equally coarse samples can both miss a thin lossy
                # layer. Cross-check against independent DG mass integrals.
                converged = (
                    (change < _RELATIVE_TOLERANCE)
                    & (mass_error < _RELATIVE_TOLERANCE)
                    & (power_error < _RELATIVE_TOLERANCE)
                    & valid
                )
                if converged[valid].all():
                    break
    position = origin + (result.peak_cell + 0.5) * spacing
    position[result.peak_cell[:, 0] < 0] = np.nan
    return CubicalSAR(
        **vars(result), cell_indices=selected, origin=origin, spacing=spacing, grid_shape=shape,
        peak_position=position, peak_history=np.asarray(peaks).reshape(-1, count),
        relative_change=change, mass_relative_error=mass_error,
        power_relative_error=power_error, converged=converged,
    )


def cubical_averages(monitor, electric, scale, valid, power):
    """Use the same FDTD cube plans for standalone DG and coupled DG regions."""
    if not monitor.averaging_masses:
        return ()
    locator = FieldLocator(monitor.op, monitor.elements)
    results, remaining = [], _WORK_BYTES
    for target in monitor.averaging_masses:
        result = _average(monitor, locator, electric, scale, valid, target, power, remaining)
        results.append(result)
        remaining -= sum(a.nbytes for a in vars(result).values() if isinstance(a, np.ndarray))
    return tuple(results)
