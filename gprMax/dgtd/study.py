"""Bind a reusable study to physical DGTD sources and probes on one fixed mesh."""

from copy import copy
from types import SimpleNamespace

import numpy as np


def bind_case(study, scene, objects, model_config, index):
    """Validate the schedule before meshing, with one namespace for scene and region."""
    from gprMax.studies import EigenmodeStudy

    if isinstance(study, EigenmodeStudy):
        return study.dgtd_children(scene, objects, model_config, index)
    # The regular study validators assign deterministic IDs and resolve references.
    # Expose the same logical main grid regardless of the declaration location.
    study.bind_scene(SimpleNamespace(grid_objects=objects, output_objects=(), subgrid_objects=()))
    return objects


def scaled_waveform(obj, waveform):
    """Give each case drive its own gain even for shared or sampled waveforms."""
    scale = getattr(obj, "_dgtd_scale", 1.0)
    if scale == 1:
        return waveform
    wave = copy(waveform)
    wave.amp *= scale
    return wave


def _position(baseline, parameters, mode, key):
    position = np.array(parameters.get("position", baseline.point), dtype=float, copy=True)
    if position.shape != (3,):
        raise ValueError(f"Study object {key!r} needs three physical coordinates in metres")
    if mode is not None:
        axis = mode.invariant_axis
        if np.isposinf(position[axis]):
            position[axis] = 0.0
        if "position" in parameters:
            original = baseline.point[axis]
            if position[axis] != (0.0 if np.isposinf(original) else original):
                raise ValueError(f"Study object {key!r} cannot move along the invariant axis")
    if not np.isfinite(position).all():
        raise ValueError(f"Study object {key!r} needs finite physical coordinates")
    return tuple(map(float, position))


def _drive(obj, parameters, active, medium, key, *, source_scale):
    """Resolve the original waveform ID and interval on the actual mesh clock."""
    scale = float(parameters.get("scale", 1.0))
    if not np.isfinite(scale):
        raise ValueError(f"Study object {key!r} requires a finite scale")
    scale = scale if active else 0.0
    waveform_id = str(parameters.get("waveform_id", obj.kwargs["waveform_id"]))
    if not any(wave.ID == waveform_id for wave in medium.waveforms):
        raise ValueError(f"Study object {key!r} references unknown waveform {waveform_id!r}")
    start = parameters.get("start", obj.kwargs.get("start"))
    stop = parameters.get("stop", obj.kwargs.get("stop"))
    start = 0.0 if start is None else float(start)
    stop = medium.timewindow if stop is None else float(stop)
    if not 0 <= start < stop <= medium.timewindow:
        raise ValueError(f"Study object {key!r} requires 0 <= start < stop <= the model time window")
    obj._dgtd_scale = source_scale * scale
    obj.waveform_id = waveform_id
    # Leave an unwindowed source unwindowed. In particular the plane-wave
    # quadrature needs the final interpolation sample past the last output.
    if any(name in parameters or obj.kwargs.get(name) is not None for name in ("start", "stop")):
        obj.start, obj.stop = start, stop
        obj.kwargs.update(start=start, stop=stop)
    obj.kwargs["waveform_id"] = waveform_id
    return dict(active=scale != 0, waveform_id=waveform_id, start=start, stop=stop, scale=scale)


def case_objects(objects, medium, mode, index):
    """Make private case declarations after resolving dt, including for refinement pilots."""
    study = getattr(medium, "study", None)
    if study is None or study.type == "eigenmode":
        return objects
    from gprMax.studies import _jsonable
    from gprMax.user_objects.cmds_multiuse import Rx

    from .plane_wave import PLANE_WAVES, wave_axes

    case = study.cases[index]
    states = {s.object: s.parameters for s in case.states}
    resolved = {}
    children = []
    for item in objects:
        key = getattr(item, "_study_id", None)
        if key not in study.registry:
            children.append(item)
            continue
        # Always start afresh. Study positions take precedence over linear
        # stepping, just as for absolute cases on the Yee grid.
        baseline = study.registry[key]
        obj = copy(baseline)
        obj.kwargs = baseline.kwargs.copy()
        if hasattr(item, "_dgtd_reference_spacing"):
            obj._dgtd_reference_spacing = item._dgtd_reference_spacing
        children.append(obj)
        parameters = states.get(key, {})
        record = resolved[key] = dict(type=type(obj).__name__)
        if getattr(obj, "gap", None) is not None:
            record["gap"] = obj.gap
        elif hasattr(obj, "point"):
            obj.point = _position(baseline, parameters, mode, key)
            obj.kwargs["p1"] = record["position"] = obj.point
            if getattr(obj, "p2", None) is not None:
                record["p2"] = obj.p2
        if isinstance(obj, Rx):
            obj._dgtd_record = record["record"] = parameters.get("record", True)
            continue
        active = parameters.get("active", key in states)
        # A Yee dipole's unit conversion lives on the private build object.
        # Keep the user-specified case gain separate in the study metadata.
        source_scale = getattr(item, "_dgtd_scale", 1.0)
        record.update(_drive(obj, parameters, active, medium, key, source_scale=source_scale))
        if hasattr(obj, "terminal_id"):
            record["terminal_id"] = obj.terminal_id
        if isinstance(obj, PLANE_WAVES):
            for name in ("theta", "phi", "psi", "axis", "m_vec"):
                if name in parameters:
                    obj.kwargs[name] = parameters[name]
                if name in obj.kwargs:
                    record[name] = obj.kwargs[name]
            direction, electric = wave_axes(obj)
            record.update(direction=direction, electric_polarisation=electric)
            # Match Yee's theta, phi ordering and signed vector azimuth.
            record["actual_angles"] = np.rad2deg([
                np.arctan2(np.hypot(*direction[:2]), direction[2]),
                np.arctan2(direction[1], direction[0]),
            ])
    study._current_resolved_case = {"case_id": case.id, "objects": _jsonable(resolved)}
    return children


def write_case(study, objects, h5, index, embedded):
    """Collect native spectra before publishing the same study schema as Yee."""
    if study.type == "eigenmode":
        study.collect_dgtd(h5, index, embedded)
    elif study.type == "port":
        from gprMax.user_objects.cmds_multiuse import VoltageSource

        sources = [obj for obj in objects if isinstance(obj, VoltageSource)]
        study.collect_dgtd(sources, index)
    study.write_hdf5(h5)
