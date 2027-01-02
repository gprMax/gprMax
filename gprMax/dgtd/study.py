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


def scaled_waveform(obj, waveform, *, input_units=False):
    """Give each case drive its own gain even for shared or sampled waveforms."""
    scale = getattr(obj, "_dgtd_scale", 1.0)
    if input_units:
        scale /= getattr(obj, "_dgtd_moment_factor", 1.0)
    if scale == 1:
        return waveform
    wave = copy(waveform)
    wave.amp *= scale
    return wave


def _position(baseline, parameters, mode, key, plane=0.0):
    position = np.array(parameters.get("position", baseline.point), dtype=float, copy=True)
    if position.shape != (3,):
        raise ValueError(f"Study object {key!r} needs three physical coordinates in metres")
    if mode is not None:
        from .monitors2d import planar_point

        position = planar_point(position, mode.invariant_axis, plane)
    if not np.isfinite(position).all():
        raise ValueError(f"Study object {key!r} needs finite physical coordinates")
    return tuple(map(float, position))


def plan_objects(objects, medium, spec, index):
    """Bind physical locations before allocating degrees and local time tiers.

    The solver uses one fixed hp space for all cases. Include the union of
    source sites and recorded receiver sites in that allocation, while each
    actual field solve keeps only its own objects.
    """
    from gprMax.user_objects.cmds_multiuse import HertzianDipole, MagneticDipole, Rx

    study = medium.study
    if study is None or study.type not in ("gpr", "port"):
        return objects
    plane = medium.study_plane = spec.bounds[0][spec.mode.invariant_axis] if spec.mode else 0.0
    states = {s.object: s.parameters for s in study.cases[index].states}
    result = []
    for item in objects:
        key = getattr(item, "_study_id", None)
        if key not in study.registry or not isinstance(item, (Rx, HertzianDipole, MagneticDipole)):
            result.append(item)
            continue
        obj = copy(item)
        baseline = study.registry[key]
        obj.point = _position(baseline, states.get(key, {}), spec.mode, key, plane)
        obj.kwargs = dict(item.kwargs, p1=obj.point)
        # Joint refinement collects sites on the nominal mesh, before a
        # candidate operator has a degree policy of its own.
        if spec.hp_reference or spec.hp_refinement is not None:
            if key not in study._planned_points:
                points = set()
                for case in study.cases:
                    parameters = next((s.parameters for s in case.states if s.object == key), {})
                    if isinstance(obj, Rx) and not parameters.get("record", True):
                        continue
                    point = _position(baseline, parameters, spec.mode, key, plane)
                    points.add(point)
                study._planned_points[key] = tuple(sorted(points))
            obj._dgtd_hp_points = study._planned_points[key]
        result.append(obj)
    return result


def hp_objects(objects):
    """Expand only the geometry seen by the hp work and observation models."""
    for obj in objects:
        points = getattr(obj, "_dgtd_hp_points", None)
        if points is None:
            yield obj
        else:
            for point in points:
                item = copy(obj)
                item.point = point
                yield item


def pilot_case(objects, medium, mode):
    """Use the same representative excitation even when resuming at a later case."""
    study = medium.study
    if study is None:
        return objects
    if study.type == "eigenmode":
        from gprMax.user_objects.cmds_multiuse import EigenmodeExcitation

        port, channel = min(study._case_channels)
        result = []
        for obj in objects:
            if isinstance(obj, EigenmodeExcitation):
                obj = EigenmodeExcitation(**dict(obj.kwargs, port=port, mode=channel))
                obj._reusable_study = True
            result.append(obj)
        return result

    # Prefer a nonzero scheduled drive and use the case ID to break ties.
    def priority(i):
        case = study.cases[i]
        active = any(
            "waveform_id" in study.registry[s.object].kwargs
            and s.parameters.get("active", True) and s.parameters.get("scale", 1.0)
            for s in case.states
        )
        return not active, case.id

    case = min(range(len(study.cases)), key=priority)
    return case_objects(objects, medium, mode, case)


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
        if hasattr(item, "_dgtd_moment_factor"):
            obj._dgtd_moment_factor = item._dgtd_moment_factor
        children.append(obj)
        parameters = states.get(key, {})
        record = resolved[key] = dict(type=type(obj).__name__)
        if getattr(obj, "gap", None) is not None:
            record["gap"] = obj.gap
        elif hasattr(obj, "point"):
            obj.point = _position(baseline, parameters, mode, key, getattr(medium, "study_plane", 0.0))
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
