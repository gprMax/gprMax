"""Reuse only the integrated P2 pilot energies between DGTD solves.

The pilot operator is rebuilt to check geometry, material laws, boundary
conditions and sampling clock. A hit skips time stepping. Mesh marks,
order selection and the production field are always computed afresh.
"""

import hashlib
import json
import logging
import os
from dataclasses import fields, is_dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import BadZipFile

import numpy as np


logger = logging.getLogger(__name__)

# Bump when the sensor, sample schedule or pilot evolution semantics change.
_FORMAT = "dgtd-hp-pilot-v1"


def _encode(value):
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return value.tolist()
        digest = hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()
        return {"shape": value.shape, "dtype": value.dtype.str, "sha256": digest}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "model_hash"):
        return value.model_hash
    if is_dataclass(value):
        return {f.name: getattr(value, f.name) for f in fields(value)}
    raise TypeError(f"uncacheable {type(value).__name__}")


def _digest(data):
    return hashlib.sha256(json.dumps(data, default=_encode, sort_keys=True).encode()).hexdigest()


def _inputs(objects, medium):
    """Separate impressed drives from loads that affect the passive operator."""
    from gprMax.user_objects import cmds_multiuse as multi
    from gprMax.user_objects import cmds_singleuse as single
    from gprMax.user_objects.user_objects import OutputUserObject
    from .plane_wave import PLANE_WAVES

    drives, passive = [], []
    sources = (
        *PLANE_WAVES,
        multi.HertzianDipole,
        multi.MagneticDipole,
        multi.EigenmodeExcitation,
        multi.NetworkExcitation,
        multi.Waveform,
        multi.ExcitationFile,
        single.SrcSteps,
    )
    for obj in objects:
        if isinstance(
            obj,
            (
                OutputUserObject,
                multi.Rx,
                multi.RxArray,
                single.RxSteps,
                single.Title,
                single.OutputDir,
                single.OMPThreads,
            ),
        ):
            continue
        kind = type(obj).__name__
        params = obj.kwargs.copy()
        if isinstance(obj, multi.EigenmodePort) and obj.matched:
            params["matched"] = obj.matched
        # Linear scan stepping overrides point without changing kwargs.
        if hasattr(obj, "point"):
            params["p1"] = obj.point
        if isinstance(obj, multi.DiscretePlaneWaveVector) and hasattr(obj, "_dgtd_reference_spacing"):
            params["reference_spacing_m"] = obj._dgtd_reference_spacing
        if isinstance(obj, sources):
            drives.append((kind, params, getattr(obj, "_dgtd_scale", 1.0)))
        else:
            if "waveform_id" in params:
                drive = {k: params.pop(k) for k in ("waveform_id", "start", "stop") if k in params}
                drives.append((kind, len(passive), drive, getattr(obj, "_dgtd_scale", 1.0)))
            passive.append((kind, params))

    for wave in medium.waveforms:
        # ExcitationFile can change without its file name changing.
        if wave.type == "user":
            if not hasattr(wave.userfunc, "x") or not hasattr(wave.userfunc, "y"):
                raise TypeError("callable waveform has no stable sample table")
            drives.append((wave.ID, wave.amp, wave.userfunc.x, wave.userfunc.y))
    return passive, drives


def _keys(pilot, medium, objects, steps, host):
    import gprMax.config as config

    sim = config.sim_config
    op, spec = pilot.op, pilot.op.spec
    passive, drives = _inputs(objects, medium)
    if hasattr(op, "perimeter"):
        mesh = op.mesh.mesh_hash
        walls = op.wall_models
        if host:
            # Old planar pilots sampled line currents only at shear midpoints,
            # even when their stride map matches the current schedule.
            passive.append("integrated_verlet_line_sources")
    else:
        mesh = op.mesh_hash
        walls = (op.wall, op.wall_coeff, tuple(op.dynamic_laws.items()))
    if host:
        if sim.get_scene().subgrid_objects:
            # The parent coefficient arrays omit the independently evolving
            # Yee subgrids and their local sources.
            raise TypeError("additional Yee subgrids have independent source histories")
        passive.append(
            (
                medium.dl,
                medium.ID,
                medium.updatecoeffsE,
                medium.updatecoeffsH,
                getattr(medium, "updatecoeffsdispersive", None),
                medium.pmls["thickness"],
                medium.pmls["formulation"],
                medium.dgtd_geometry.dt,
                medium.dgtd_geometry.strides,
            )
        )
        if np.any(medium.srcsteps):
            drives.append(medium.srcsteps * config.get_model_config().model_num)
        if sim.study is not None:
            drives.append(sim.study.cases[sim.current_model])
    excitation = _digest(drives)
    group = pilot.hp.pilot_group
    key = _digest(
        (
            _FORMAT,
            sim.general["solver"],
            str(sim.dtypes["float_or_double"]),
            spec.precision,
            spec.mode,
            spec.order,
            op.geometry_order,
            spec.boundaries,
            spec.time_integrator,
            spec.interface_matching,
            mesh,
            op.plus,
            walls,
            op.bulk.groups,
            op.bulk.inverse_by_group,
            # One block per lossy or dispersive axis. Include conductivity,
            # anisotropy corrections and the complete electric pole matrices.
            op.bulk.verlet_blocks,
            pilot.sensor.ids,
            medium.dt,
            steps,
            host,
            passive,
            ("representative", group) if group is not None else ("exact", excitation),
        )
    )
    return key, excitation


def _read(path, key, pilot):
    try:
        with np.load(path, allow_pickle=False) as entry:
            if str(entry["key"]) != key:
                raise ValueError("pilot key mismatch")
            values = entry["energies"]
            count = int(entry["samples"])
            seconds = float(entry["seconds"])
            source = str(entry["excitation"])
            if (
                values.shape != (3, len(pilot.sensor.ids))
                or values.dtype != np.float64
                or not np.isfinite(values).all()
                or count != len(pilot.indices)
                or not np.isfinite(seconds)
                or seconds < 0
            ):
                raise ValueError("invalid pilot samples")
    except FileNotFoundError:
        return None
    except (BadZipFile, EOFError, ValueError, TypeError, KeyError) as exc:
        logger.warning("Discarding unreadable DGTD hp pilot %s (%s)", path, exc)
        return None
    sensor = pilot.sensor
    sensor.total[sensor.ids], sensor.tail[sensor.ids], sensor.jump[sensor.ids] = values
    pilot.count = count
    return source, seconds


def _store(path, key, pilot, excitation, seconds):
    sensor = pilot.sensor
    energies = np.stack([v[sensor.ids] for v in (sensor.total, sensor.tail, sensor.jump)])
    if pilot.count != len(pilot.indices) or not np.isfinite(energies).all():
        return
    # Only publish a complete archive, including when several shots run concurrently.
    output = NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(output.name)
    try:
        with output:
            np.savez(
                output,
                key=key,
                excitation=excitation,
                samples=pilot.count,
                seconds=seconds,
                energies=energies,
            )
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def evolve_pilot(pilot, medium, objects, steps, advance, *, host=False):
    """Skip evolution on a compatible hit and record the representative excitation."""
    if pilot.hp is None or pilot.hp.pilot_cache is None:
        advance()
        return pilot

    start = perf_counter()
    try:
        key, excitation = _keys(pilot, medium, objects, steps, host)
    except TypeError as exc:
        # A Python callable can capture mutable state. Never infer compatibility
        # from its name or memory address.
        logger.warning("Skipping DGTD hp pilot cache (%s)", exc)
        pilot.cache_report = dict(pilot_cache_hit=False, pilot_cache_bypass=str(exc))
        advance()
        return pilot
    folder = Path(pilot.hp.pilot_cache)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"hp-{key}.npz"
    entry = _read(path, key, pilot)
    elapsed = 0.0
    if entry is None:
        before_solve = perf_counter()
        advance()
        elapsed = perf_counter() - before_solve
        _store(path, key, pilot, excitation, elapsed)
        source, saved = excitation, 0.0
    else:
        source, saved = entry
    pilot.cache_report = dict(
        pilot_cache_hit=entry is not None,
        pilot_cache_key=key,
        pilot_cache_group=pilot.hp.pilot_group or "",
        pilot_cache_same_excitation=source == excitation,
        pilot_cache_seconds=perf_counter() - start - elapsed,
        pilot_advance_seconds=elapsed,
        pilot_saved_seconds=saved,
    )
    return pilot
