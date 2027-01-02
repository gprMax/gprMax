"""Resolve Python scene controls without changing the caller's declarations."""

import logging
import warnings
from collections import Counter
from copy import copy
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .convergence import Convergence
from .dgtd import _default_courant
from .dgtd.user_objects import DGTDMesh, DGTDSolver, GmshGeometry, _frequency
from .user_objects import cmds_multiuse as multi
from .user_objects import cmds_singleuse as single
from .utilities.utilities import round_int

logger = logging.getLogger(__name__)


class SceneSettingsWarning(UserWarning):
    """An inactive setting or an automatically selected numerical command."""


@dataclass
class SceneReport:
    """Resolved commands, including the defaults and explicitly inactive settings."""

    domain: str
    settings: dict = field(default_factory=dict)
    defaults: dict = field(default_factory=dict)
    ignored: list = field(default_factory=list)
    feed_warnings: list[str] = field(default_factory=list)

    def record(self, name, value, *, automatic=False):
        self.settings[name] = value
        if automatic:
            self.defaults[name] = value

    def ignore(self, text):
        if text not in self.ignored:
            self.ignored.append(text)

    def warn_feeds(self, *, stacklevel):
        for message in self.feed_warnings:
            warnings.warn(message, UserWarning, stacklevel=stacklevel)

    def __str__(self):
        lines = [f"{self.domain} settings"]
        lines.extend(
            f"  {key} = {value}" + (" (automatic)" if key in self.defaults else "")
            for key, value in self.settings.items()
        )
        lines.extend(f"  Ignored {item}" for item in self.ignored)
        return "\n".join(lines)

    def notify(self):
        if self.ignored or self.defaults:
            # Python warnings remain visible even for a quiet run(log_level=40).
            message = str(self)
            if self.defaults:
                message += "\n  Automatically applied " + ", ".join(self.defaults)
            warnings.warn(message, SceneSettingsWarning, stacklevel=5)
        else:
            logger.info("%s", self)


def _find(items, cls):
    return next((o for o in items if isinstance(o, cls)), None)


def _default_formulation(scene, report, dg):
    """Only simple scene-level formulation choices can fall back to a native default."""
    # The deprecated combined declaration must behave like its two commands.
    # In particular, retain the physical thickness when changing formulation.
    combined = [obj for obj in scene.single_use_objects if isinstance(obj, single.PMLProps)]
    if len(combined) > 1:
        raise ValueError("Duplicate PMLProps on the scene")
    if combined:
        props = combined[0]
        scene = copy(scene)
        scene.single_use_objects = [o for o in scene.single_use_objects if o is not props]
        if props.pml_thickness is not None:
            if _find(scene.single_use_objects, single.PMLThickness) is not None:
                raise ValueError("Specify only one PML thickness on the scene")
            scene.single_use_objects.append(props.pml_thickness)
        if props.pml_formulation is not None:
            scene.grid_objects = [*scene.grid_objects, props.pml_formulation]
    extra = scene.dgtd_domain.children if dg else ()
    objects = (*scene.grid_objects, *extra)
    choices = [o for o in objects if isinstance(o, single.PMLFormulation) and o.id is None]
    if len(choices) > 1:
        raise ValueError("Only one unnamed PML formulation can be specified.")
    if not choices:
        return scene
    command = choices[0]
    inactive = ("HORIPML", "MRIPML") if dg else ("UPML",)
    if command.formulation not in inactive or command in extra:
        return scene
    if any(isinstance(o, multi.PMLCFS) and o.kwargs.get("profile_id") is None for o in objects):
        raise ValueError("Cannot translate a custom PML profile. Choose a compatible formulation.")
    report.ignore(f"PMLFormulation({command.formulation!r})")
    prepared = copy(scene)
    prepared.grid_objects = [o for o in scene.grid_objects if o is not command]
    return prepared


def _feed_warning(obj, prefix, *, planar, radius=None):
    owner = f"DGTD subgrid {prefix.removesuffix('.')!r}" if prefix else "standalone DGTD"
    if not planar:
        reason = (
            "a one-point feed centred at p1 with length 1/10 of the free-space wavelength "
            "at the design frequency"
            if obj.p2 is None else "a two-point feed"
        )
        return (
            f"In {owner}, {type(obj).__name__} at p1={obj.point} uses {reason} "
            f"with a circular cross section. Line-port regularization uses radius = {radius:.9g} m"
            f"{' (automatic)' if obj.radius == 'auto' else ''}. "
            "The input impedance depends on the radius. For more accurate results, "
            "consider a volume feed matching the physical feed gap using gap and polarisation."
        )
    reason = (
        "a one-point feed whose size depends on the containing triangle"
        if obj.p2 is None else "a two-point feed (p1, p2) with no fixed width"
    )
    return (
        f"In {owner}, {type(obj).__name__} at p1={obj.point} uses {reason}. "
        "Mesh refinement can change the input impedance. "
        "To keep the dimensions fixed, use a named area with "
        f"gap='<physical group name>' and polarisation={obj.polarisation!r}."
    )


def _feed_step_warning(region, prefix):
    """Recommend the local integrator available to this DGTD region."""
    integrator = region._time_integrator()
    local = "lts-verlet" if prefix else "lts-ab3"
    if integrator == local and region.solver.lts_levels > 1:
        return ""
    owner = f"DGTD subgrid {region.id!r}" if prefix else "standalone DGTD"
    impact = (
        "require many DGTD substeps per Yee step"
        if prefix else "significantly reduce the global time step"
    )
    setting = f"time_integrator='{local}' with lts_levels=4"
    return (
        f"In {owner}, resolving a small feed may require very fine elements "
        f"and a high local polynomial order. With {integrator} this can {impact}. "
        f"Use {setting} or a larger feed area if it matches the physical contact."
    )


def _has_lines(objects):
    return any(isinstance(o, (multi.VoltageSource, multi.TransmissionLine, multi.NetworkTerminal))
               and o.gap is None for o in objects)


def _note_options(report, objects, region, spacing=None, prefix="", *, axis=None, dt=None, spec=None):
    dg = region is not None
    arrays = 0
    lines = iter(spec.terminal_columns if spec is not None else ())
    terminals = (multi.VoltageSource, multi.TransmissionLine, multi.NetworkTerminal)
    step_warning = _feed_step_warning(region, prefix) if dg and axis is None else ""
    for obj in objects:
        opts = getattr(obj, "kwargs", {})
        if isinstance(obj, multi.Waveform) and "user_values" in opts and "user_time" not in opts:
            report.record(
                f"{prefix}Waveform[{opts.get('id')}].user_time",
                "simulation time step. Supply user_time in seconds to preserve pulse timing across solvers",
                automatic=True,
            )
        if isinstance(obj, multi.RxArray):
            from .receiver_preview import note_array

            arrays += 1
            note_array(report, obj, dg=dg, spacing=spacing, axis=axis, key=f"{prefix}RxArray[{arrays}]")
        if isinstance(obj, (single.SrcSteps, single.RxSteps)):
            step = single._validate_step_size(obj, obj.step_size)
            if axis is not None and step[axis] != 0:
                raise ValueError(f"{type(obj).__name__} cannot step along the invariant axis")
            applied = step if dg else tuple(round_int(x / h) * h for x, h in zip(step, spacing))
            rounded = not np.allclose(step, applied, rtol=1e-9, atol=0)
            description = f"{applied} m" + (f" rounded from {step} m" if rounded else "")
            report.record(prefix + type(obj).__name__, description, automatic=rounded)
        if isinstance(obj, multi.EigenmodePort):
            name = f"{prefix}EigenmodePort[{opts.get('port')}]"
            manual = opts.get("degenerate") is not None
            tracking = str(opts.get("tracking", "legacy" if manual and not dg else "auto")).lower()
            report.record(name + ".tracking", tracking, automatic="tracking" not in opts)
            if tracking == "auto":
                from .eigenmode_config import EigenmodeTrackingConfig

                if manual and not dg:
                    report.ignore(name + ".degenerate (automatic tracking selects groups)")
                raw = opts.get("tracking_config")
                config = EigenmodeTrackingConfig.from_value(raw)
                for key in ("tracking_overlap", "midpoint_tolerance", "midpoint_refinement"):
                    report.record(
                        name + "." + key, getattr(config, key),
                        automatic=raw is None or (hasattr(raw, "items") and key not in raw),
                    )
            if obj.matched:
                guide = obj.matched
                requested = opts.get("matched")
                report.record(
                    name + ".matched",
                    f"length_cells={guide.length_cells}, pml_cells={guide.pml_cells}, "
                    f"source_clearance_cells={guide.source_clearance_cells}, pml_profile={guide.profile_id!r}",
                    automatic=requested is True or not set(multi._GUIDE_DEFAULTS).issubset(requested),
                )
            if dg and opts.get("tracking_config") is not None:
                _note_tracking(report, opts, prefix, axis)
        if isinstance(obj, multi.DiscretePlaneWaveVector) and "m_vec" in opts:
            direction = np.array(opts["m_vec"], dtype=float)
            if direction.shape == (3,) and np.linalg.norm(direction) > 0:
                if spacing is not None:
                    direction /= spacing
                vector = tuple((direction / np.linalg.norm(direction)).tolist())
                report.record(
                    prefix + ("PlaneWave" if dg else "DiscretePlaneWaveVector"),
                    f"normal={vector} from " + ("m_vec / spacing" if spacing else "native m_vec"),
                )
        if isinstance(obj, single.TimeWindow):
            duration, count = obj._resolve(dt)
            if obj.time is not None:
                requested = f"{duration:g} s"
            else:
                requested = "1 sample" if count == 1 else f"{count} samples"
            report.record("TimeWindow", requested)
            if dt is not None:
                report.record("Yee samples", count)
                report.record("Last Yee sample (s)", (count - 1) * dt)
            if obj.time is not None and obj.iterations is not None:
                report.ignore(f"TimeWindow.iterations={obj.iterations} (using time={obj.time} s)")
        if isinstance(obj, multi.EigenmodeExcitation):
            for field_name in ("frequency", "frequencies"):
                if field_name in opts:
                    report.ignore(
                        f"{prefix}EigenmodeExcitation.{field_name} "
                        "(use EigenmodePort.anchors or EigenmodeBand.frequencies)"
                    )
        if isinstance(obj, multi.Rx):
            if not dg and obj.current_loop is not None:
                raise ValueError(
                    "Rx current_loop is only available on DGTD meshes. To share a Yee current "
                    "probe with standalone DGTD, omit current_loop and specify Discretisation."
                )
            if dg:
                from .dgtd.current_loop import loop_size

                fields = obj.outputs if obj.outputs is not None else ()
                lengths = loop_size(obj, fields, reference_spacing=spacing)
                if lengths is not None and obj.current_loop is None:
                    report.record(prefix + "Rx.current_loop", f"{spacing} m, Yee edge centred", automatic=True)
        if isinstance(obj, terminals) and obj.radius != "auto" and (not dg or axis is not None):
            raise ValueError("An explicit terminal radius is only supported by 3D DGTD.")
        if not dg:
            continue
        if isinstance(obj, terminals):
            messages = []
            if obj.gap is None:
                radius = next(lines)[2] if axis is None else None
                messages.append(_feed_warning(obj, prefix, planar=axis is not None, radius=radius))
            if step_warning:
                messages.append(step_warning)
                step_warning = ""  # Once per region, even in a multiport network.
            if messages:
                report.feed_warnings.append(" ".join(messages))
        if isinstance(obj, multi.DiscretePlaneWaveAngles) and "max_angle_diff" in opts:
            report.ignore(f"{prefix}PlaneWave.max_angle_diff (exact incidence on DGTD)")
        if isinstance(obj, (multi.HertzianDipole, multi.MagneticDipole)):
            report.record(
                prefix + "Dipole units",
                "Yee inputs converted to DG moments, per unit length in 2D"
                if spacing else "native integrated moments, per unit length in 2D",
            )


def _note_tracking(report, opts, prefix, axis):
    """Report controls unused by line-mode tracking and unrequested verification."""
    from .eigenmode_config import EigenmodeTrackingConfig

    config = EigenmodeTrackingConfig.from_value(opts["tracking_config"])
    defaults = EigenmodeTrackingConfig()
    unused = []
    if axis is not None:
        unused.extend(("cluster_gap", "subspace_margin"))
    if opts.get("verification", "fast") != "full" and not opts.get("open_aperture"):
        unused.extend(("verification_overlap", "edge_fraction_max", "beta_drift_tolerance"))
    for key in unused:
        if getattr(config, key) != getattr(defaults, key):
            report.ignore(f"{prefix}EigenmodePort[{opts.get('port')}].tracking_config.{key}")


def _note_mesh(report, region, objects, *, explicit_mesh, prefix="", device=None):
    solver = region.solver
    mesh = region.mesh
    integrator = region._time_integrator()
    courant = solver.courant if solver.courant is not None else _default_courant(integrator)
    name = prefix + "DGTDSolver"
    summary = f"field_order={solver.field_order} (P{solver.field_order}), time_integrator={integrator}, courant={courant:g}"
    if integrator.startswith("lts-"):
        summary += f", lts_levels={solver.lts_levels}"
    elif solver.lts_levels != DGTDSolver.lts_levels:
        report.ignore(f"{name}.lts_levels={solver.lts_levels} ({integrator} uses uniform stepping)")
    if solver.precision == "mixed":
        precision = "mixed (FP32 fields, FP64 operators)"
    elif device is None:
        precision = "native"
    else:
        precision = "FP32" if device == "metal" else "FP64"
    summary += f", precision={precision}"
    if solver.mesh_refinement:
        summary += ", mesh_refinement=enabled"
        if solver.mesh_refinement is True:
            from .dgtd.user_objects import DGTDMeshRefinement

            report.record(prefix + "DGTDMeshRefinement", DGTDMeshRefinement(), automatic=True)
    if getattr(solver.mesh_refinement, "hp_refinement", False):
        summary += ", hp_refinement=enabled"
    elif getattr(solver, "hp_refinement", None) is not None:
        summary += f", hp_refinement={solver.hp_refinement.selector}"
    if solver.convergence is not None:
        summary += ", convergence=enabled"
    report.record(name, summary, automatic="solver" not in region._declarations)
    if "solver" in region._declarations:
        if solver.time_integrator == "auto":
            report.record(name + ".time_integrator", integrator, automatic=True)
        if solver.courant is None:
            report.record(name + ".courant", courant, automatic=True)
    if prefix:
        profile = region.interface_matching
        automatic = profile in ("auto", "auto-scan")
        report.record(
            prefix + "interface_matching",
            f"{profile} (profile selected after meshing)" if automatic else profile,
            automatic=automatic,
        )

    imported = isinstance(region.geometry, GmshGeometry) and Path(region.geometry.path).suffix.lower() == ".msh"
    if imported:
        report.record(prefix + "DGTDMesh", "fixed connectivity from .msh")
        return
    if mesh.preset is None:
        report.record(prefix + "DGTDMesh", "CAD sizing")
        return
    inferred = None
    if mesh.max_frequency is None or not explicit_mesh:
        inferred = _frequency((*objects, *region.children), solver.convergence)
    frequency = mesh.max_frequency if mesh.max_frequency is not None else inferred
    sizing = mesh.sizing(frequency)
    order = min(solver.field_order, 3) if mesh.geometry_order == "auto" else mesh.geometry_order
    description = (
        f"preset={mesh.preset}, max_frequency={sizing.max_frequency:g} Hz, "
        f"elements_per_wavelength={sizing.elements_per_wavelength:g}, geometry_order={order}"
    )
    if not explicit_mesh and inferred is None:
        description += ", nominal free-space frequency from Discretisation"
    if prefix:
        description += f", match_yee={mesh.match_yee}"
    if mesh.elements_per_attenuation_length is not None:
        description += f", elements_per_attenuation_length={mesh.elements_per_attenuation_length:g}"
    for key in ("min_size", "max_size", "boundary_size"):
        length = getattr(mesh, key)
        if length is not None:
            description += f", {key}={length:g} m"
    report.record(prefix + "DGTDMesh", description, automatic=not explicit_mesh)
    if explicit_mesh and mesh.max_frequency is None:
        report.record(prefix + "DGTDMesh.max_frequency", f"{frequency:g} Hz", automatic=True)


def _note_boundaries(report, objects, dg, axis, default_thickness, spacing, *, grid_counts=None):
    props = _find(objects, single.PMLProps)
    formulation = next(
        (o for o in objects if isinstance(o, single.PMLFormulation) and o.id is None), None
    )
    if props and props.pml_formulation:
        formulation = props.pml_formulation
    thicknesses = [o for o in objects if isinstance(o, single.PMLThickness)]
    if props and props.pml_thickness:
        thicknesses.append(props.pml_thickness)
    if len(thicknesses) > 1:
        raise ValueError("Specify only one PML thickness across the scene and domain")
    thickness = thicknesses[0] if thicknesses else single.PMLThickness(0 if dg and spacing is None else 10)
    symmetry = (o.kwargs.get("face") for o in objects if isinstance(o, multi.SymmetryBoundary))
    disabled = thickness.disabled_indices(axis, symmetry)
    if dg and thickness.thickness_m is not None:
        widths = list(thickness.thickness_m)
        units = "m"
    else:
        values = thickness.validated_counts(spacing, disabled=disabled)
        widths = list(np.broadcast_to(values, (6,)))
        units = "median mesh edges" if dg else "cells"
    for i in disabled:
        widths[i] = 0
    if dg and spacing is None and thickness.thickness_m is None and any(widths):
        report.record(
            "PML depth per count",
            "median edge length after meshing. Use thickness_m in metres or provide "
            "Discretisation to fix the physical depth before meshing",
            automatic=True,
        )
    if grid_counts is not None and any(
        widths[i] + widths[i + 3] >= count for i, count in enumerate(grid_counts)
    ):
        raise ValueError("PML has too many cells for the domain size")
    report.record(
        "PMLThickness", "(" + ", ".join(f"{x:g}" for x in widths) + ") " + units,
        automatic=default_thickness,
    )
    if not dg:
        depths = np.array(widths) * np.tile(spacing, 2)
        report.record("PML depths", "(" + ", ".join(f"{x:g}" for x in depths) + ") m")
    if any(widths) or formulation or any(
        isinstance(o, multi.PMLSlab) or (isinstance(o, multi.EigenmodePort) and o.matched)
        for o in objects
    ):
        report.record(
            "PMLFormulation",
            formulation.formulation if formulation else ("UPML" if dg else "HORIPML"),
            automatic=formulation is None,
        )


def _note_geometry(report, solids, prefix=""):
    for kind, params in solids:
        if "averaging" in params:
            report.ignore(f"{prefix}{kind}.averaging={params['averaging']!r} (Yee smoothing)")


def _implicit_thickness(objects):
    return not any(
        isinstance(o, single.PMLThickness) or (isinstance(o, single.PMLProps) and o.pml_thickness)
        for o in objects
    )


def _shared_convergence(scene, report, *, yee_axis=None, study=None):
    """Resolve the same policy for a scene and for a standalone DG solver."""
    from .user_objects import cmds_output as output

    dg = scene.dgtd_domain
    policies = [obj for obj in scene.domain_settings if isinstance(obj, Convergence)]
    if len(policies) > 1:
        raise ValueError("Duplicate Convergence on the scene")
    nested = []
    if dg:
        nested = [
            obj for obj in (dg.solver, *scene.domain_settings)
            if isinstance(obj, DGTDSolver) and obj.convergence is not None
        ]
    if not policies and not nested:
        return scene
    if len(nested) + len(policies) > 1:
        raise ValueError("Duplicate convergence policy on the scene and DGTDSolver")
    owner = nested[0] if nested else None
    spec = owner.convergence if owner else policies[0]
    objects = [*scene.grid_objects, *scene.output_objects]
    if dg:
        objects.extend(dg.children)
    else:
        if scene.dgtd_regions or scene.subgrid_objects:
            raise ValueError("FDTD Convergence requires a standalone Yee grid without subgrids")
        unsupported = (
            multi.TransmissionLine, multi.MagneticFrillSource,
            output.SAR, output.Radiometry, output.KSIRTimeRx, output.NTFFTimeFarField,
            output.NTFFLayeredTimeTransform, output.NTFFLayeredTimeFarField,
        )
        for obj in objects:
            if isinstance(obj, unsupported):
                raise ValueError(f"FDTD Convergence does not support {type(obj).__name__}")
            if isinstance(obj, multi.RationalNetwork) and obj.allow_active and any(
                isinstance(o, multi.NetworkTerminal) and o.network_id == obj.ID for o in objects
            ):
                raise ValueError("FDTD Convergence requires passive network terminals")
            if isinstance(obj, output.KSIRFrequencyTransform) and obj.window.lower() != "rectangular":
                raise ValueError("FDTD Convergence requires rectangular frequency transform windows")
    trace_types = (multi.Rx, multi.RxArray, output.NetworkPort)
    if dg or yee_axis is None:
        trace_types += (multi.VoltageSource,)
    if dg:
        trace_types += (multi.TransmissionLine, multi.MagneticFrillSource)
    has_traces = any(isinstance(o, trace_types) for o in objects)
    has_spectrum = any(isinstance(o, (multi.EigenmodePort, output.KSIRFrequencyTransform))
                       for o in objects)
    spectral = spec.dft_tolerance is not None
    if (
        spectral and yee_axis is not None
        and not has_traces
        and (spec.frequencies or not has_spectrum)
        and _find(objects, multi.VoltageSource) is not None
    ):
        raise ValueError(
            "2D FDTD VoltageSource has no automatic terminal monitor. Add an Rx for Convergence "
            "or omit explicit frequencies and use an eigenmode port or frequency transform."
        )
    if spectral and not has_traces and not has_spectrum:
        raise ValueError("Convergence requires a receiver, recorded terminal or frequency monitor")
    if spectral and spec.frequencies and not has_traces:
        raise ValueError("Explicit Convergence frequencies require a receiver or recorded terminal")
    if not spec.frequencies and not has_spectrum and (spectral or spec.interval is None):
        drives = {getattr(o, "kwargs", {}).get("waveform_id") for o in objects}
        available = {
            o.kwargs.get("id"): float(o.kwargs["freq"])
            for o in objects if isinstance(o, multi.Waveform)
            and o.kwargs.get("wave_type", "").lower() not in ("user", "impulse")
            and o.kwargs.get("freq") and o.kwargs.get("amp") != 0
        }
        if study is not None:
            # Keep the same automatic observation band for every case, including
            # waveform IDs activated only by the study.
            overrides = {
                state.parameters["waveform_id"]
                for case in study.cases for state in case.states
                if "waveform_id" in state.parameters and state.parameters.get("active", True)
                and state.parameters.get("scale", 1.0)
            }
            if overrides - available.keys():
                raise ValueError("Specify Convergence(frequencies=...) for sampled or impulse study sources")
            drives.update(overrides)
        frequencies = sorted({available[key] for key in drives & available.keys()})
        if not frequencies:
            raise ValueError("Specify Convergence(frequencies=...) for sampled or impulse sources")
        spec = replace(spec, frequencies=tuple(frequencies))
        scene = copy(scene)
        if owner is not None and owner is dg.solver:
            scene.dgtd_domain = copy(dg)
            scene.dgtd_domain.solver = replace(owner, convergence=spec)
        else:
            original = owner or policies[0]
            updated = replace(owner, convergence=spec) if owner else spec
            scene.domain_settings = [
                updated if obj is original else obj for obj in scene.domain_settings
            ]
        report.record("Convergence.frequencies", f"{tuple(frequencies)} Hz", automatic=True)
    report.record("Convergence", spec)
    if spec.interval is None:
        interval = "one period of the lowest positive monitored frequency"
        if spec.frequencies and not has_spectrum:
            interval = f"{1 / min(spec.frequencies):g} s (rounded up to a sample)"
        report.record("Convergence.interval", interval, automatic=True)
    return scene


def _resolve_dg(scene, report, device, preview):
    from .dgtd.portable import prepare_scene
    from .dgtd.standalone import _objects
    from .dgtd.user_objects import resolve_dg_mode

    initial = scene.dgtd_domain
    explicit_mesh = "mesh" in initial._declarations or _find(scene.domain_settings, DGTDMesh) is not None
    implicit_pml = _implicit_thickness((*scene.single_use_objects, *initial.children))
    for obj in scene.single_use_objects:
        if isinstance(obj, (single.MagneticAveraging, single.DispersiveAveraging)):
            report.ignore(f"{type(obj).__name__} (Yee smoothing)")
    factor = _find(scene.single_use_objects, single.TimeStepStabilityFactor)
    scene, spacing = prepare_scene(scene, preview=preview)
    region = scene.dgtd_domain
    objects = _objects(scene)
    if _find(objects, single.TimeWindow) is None:
        raise ValueError("Standalone DGTD requires a TimeWindow")
    mode = _find(objects, single.DomainMode)
    requested = mode.requested_mode if mode else None
    plane = resolve_dg_mode(requested, None if region.p1 is None else (region.p1, region.p2))
    axis = plane.invariant_axis if plane else None
    report.record("DomainMode", plane.mode if plane else "3D", automatic=mode is None)
    if factor is not None:
        report.record("TimeStepStabilityFactor", factor.stability_factor)
    if spacing is not None:
        # This is a private copy produced by prepare_scene. Its single-use
        # spacing and time-step controls have already been consumed.
        scene._dgtd_reference_spacing = spacing
        report.record("Discretisation", f"{spacing} m (reference spacing)")
        if explicit_mesh or (
            isinstance(region.geometry, GmshGeometry) and Path(region.geometry.path).suffix.lower() == ".msh"
        ):
            report.ignore("Discretisation for mesh sizing only (retained for physical conversions)")
    _note_geometry(report, ((type(o).__name__, o.kwargs) for o in scene.geometry_objects))
    _note_geometry(report, region.solids)
    spec = None
    if preview or (axis is None and _has_lines(objects)):
        spec = region.make_spec(
            (*scene.grid_objects, *scene.output_objects),
            scene_geometry=scene.geometry_objects,
            mode=requested,
        )
    _note_options(report, objects, region, spacing, axis=axis, spec=spec)
    _note_boundaries(report, objects, True, axis, implicit_pml, spacing)
    _note_mesh(report, region, (*scene.grid_objects, *scene.output_objects),
               explicit_mesh=explicit_mesh, device=device)
    return scene


def _resolve_yee(scene, report, device, preview):
    from scipy.constants import c

    from .dgtd.patches import region_inputs
    from .grid.fdtd_grid import yee_cfl_step
    from .impedance_surfaces import MAX_SIBC_TIMESTEP_FACTOR
    from .user_objects.cmds_output import DGTDVolumeDFT

    if _find(scene.output_objects, DGTDVolumeDFT) is not None:
        raise ValueError("DGTDVolumeDFT requires a 3D DGTDDomain or SubGridDGTD")
    for obj in scene.domain_settings:
        if not isinstance(obj, Convergence):
            report.ignore(f"{type(obj).__name__} (standalone DGTD only)")
    domain = _find(scene.single_use_objects, single.Domain)
    if domain is None or not _find(scene.single_use_objects, single.TimeWindow):
        message = "Your input is missing essential commands. Specify Domain and TimeWindow."
        logger.error(message)
        raise ValueError(message)
    command = _find(scene.single_use_objects, single.Discretisation)
    if command is None:
        from .auto_discretisation import infer_spacing

        command = single.Discretisation(infer_spacing(scene))
        scene = copy(scene)
        scene.single_use_objects = [*scene.single_use_objects, command]
        automatic = True
    else:
        automatic = False
    spacing = command.validated_spacing()
    report.record("Discretisation", f"{spacing} m", automatic=automatic)
    mode = _find(scene.single_use_objects, single.DomainMode)
    extent = single._validate_real_triple(domain, domain.domain_size, "domain sizes")
    requested = mode.requested_mode if mode else None
    if requested is None and any(np.isinf(extent)):
        requested = "TM"
    if requested not in (None, "3D", "TM", "TE"):
        raise ValueError(f"{mode} requires the mode to be 'TM', 'TE' or '3D'")
    size, axis = domain._resolve_inf_axis(requested, spacing)
    counts = tuple(round_int(length / step) for length, step in zip(size, spacing))
    if min(counts) < 1:
        raise ValueError(f"{domain} requires at least one cell in every dimension")
    invariant_axes = {i for i, n in enumerate(counts) if n == 1}
    if axis is not None:
        invariant_axes.add(axis)  # A TE plane uses two layers on its invariant axis.
    if len(invariant_axes) > 1:
        raise ValueError(
            f"{domain} has more than one invariant axis. A 2D model requires at least two "
            "cells on each active axis."
        )
    implicit_plane = axis is None and 1 in counts
    if implicit_plane:
        axis = counts.index(1)
        if requested == "3D":
            report.ignore(f"DomainMode('3D') (only one cell on the {'xyz'[axis]} axis)")
        requested = "TM"
    effective = "3D" if axis is None else f"2D {requested or 'TM'}{'xyz'[axis]}"
    report.record("DomainMode", effective, automatic=mode is None or implicit_plane)
    if any(domain.p1):
        report.record("Yee grid origin", f"{domain.p1} m")
    report.record("Grid cells", counts)
    actual = tuple(n * step for n, step in zip(counts, spacing))
    rounded = not np.allclose(actual, size, rtol=1e-9, atol=0)
    description = f"{actual} m" + (f" rounded from {tuple(size)} m" if rounded else "")
    report.record("Yee grid size", description, automatic=rounded)
    scene = _shared_convergence(scene, report, yee_axis=axis)
    commands = scene.single_use_objects
    factor = _find(commands, single.TimeStepStabilityFactor)
    if factor:
        factor.validate()
    value = factor.stability_factor if factor else 1.0
    if value > MAX_SIBC_TIMESTEP_FACTOR and scene._has_surface_impedance():
        if factor:
            report.ignore(f"TimeStepStabilityFactor={value:g} above surface impedance limit")
        value = MAX_SIBC_TIMESTEP_FACTOR
    report.record("TimeStepStabilityFactor", value, automatic=factor is None or value != factor.stability_factor)
    dt = yee_cfl_step(np.asarray(spacing, dtype=float), axis, c) * value
    report.record("Time step (s)", dt)
    policy = _find(scene.domain_settings, Convergence)
    if policy and policy.frequencies and max(policy.frequencies) >= 0.5 / dt:
        raise ValueError("FDTD convergence frequencies must be below Nyquist")
    magnetic = _find(commands, single.MagneticAveraging)
    dispersive = _find(commands, single.DispersiveAveraging)
    report.record("MagneticAveraging", magnetic.mode if magnetic else "harmonic", automatic=magnetic is None)
    report.record("DispersiveAveraging", dispersive.enabled if dispersive else False, automatic=dispersive is None)
    _note_boundaries(
        report, (*commands, *scene.grid_objects), False, axis, _implicit_thickness(commands),
        spacing, grid_counts=counts,
    )
    _note_options(report, (*commands, *scene.grid_objects), None, spacing, axis=axis, dt=dt)
    for region, objects in region_inputs(scene):
        prefix = f"{region.id}."
        _note_geometry(report, region.solids, prefix)
        spec = None
        if preview or (axis is None and _has_lines(region.children)):
            spec = region.make_spec(objects, host_mode=effective, host_origin=domain.p1)
        _note_options(report, region.children, region, prefix=prefix, axis=axis, spec=spec)
        _note_mesh(report, region, objects, explicit_mesh="mesh" in region._declarations,
                   prefix=prefix, device=device)
    return scene


def resolve_scene(scene, *, strict=False, device=None, precision=None, explicit_precision=None, preview=True, study=None):
    """Prepare one Python scene. Preserve shared object identity for study binding."""
    if not isinstance(strict, bool):
        raise TypeError("strict must be True or False")
    dg = scene.dgtd_domain is not None
    report = SceneReport("DGTD" if dg else "FDTD")
    if device is not None:
        report.record("Device", device)
        selected = "cpu_precision" if device == "cpu" else "gpu_precision"
        explicit = explicit_precision or {}
        for key, value in explicit.items():
            if dg and not (device in ("metal", "Metal+OpenMP") and key == "gpu_precision"
                           and scene.dgtd_domain.solver.precision == "native"):
                report.ignore(f"{key}={value!r} (standalone DGTD uses DGTDSolver.precision)")
            elif key != selected or value != precision:
                report.ignore(f"{key}={value!r} (active {device} precision={precision})")
        if not dg:
            report.record("Yee field precision", precision, automatic=explicit.get(selected) != precision)
    if not dg:
        counts = Counter(type(o) for o in scene.single_use_objects)
        duplicates = sorted(cls.__name__ for cls, count in counts.items() if count > 1)
        if duplicates:
            raise ValueError("Duplicate single-use commands exist in the input: " + ", ".join(duplicates) + ".")
    else:
        scene = _shared_convergence(scene, report, study=study)
    scene = _default_formulation(scene, report, dg)
    resolve = _resolve_dg if dg else _resolve_yee
    prepared = resolve(scene, report, device, preview)
    if strict and report.ignored:
        raise ValueError(f"{report.domain} strict=True rejects ignored settings\n{report}")
    if preview:
        report.warn_feeds(stacklevel=4)
    return prepared, report


def prepare_run(sim):
    """Validate the active scene list once, including repeated shots and study cases."""
    from .scene import Scene

    strict = sim.args.strict
    count = 1 if sim.geometry_fixed else sim.args.n
    active = sim.scenes[:count]
    resolved = {}
    reports = []
    for scene in active:
        if not isinstance(scene, Scene) or id(scene) in resolved:
            continue
        if scene.dgtd_domain is not None or scene.dgtd_regions:
            from .dgtd import require_gmsh

            require_gmsh()
        if scene.dgtd_domain is None and _find(scene.domain_settings, Convergence):
            if sim.mpi is not None or sim.study is not None:
                raise ValueError("FDTD Convergence requires independent runs without MPI decomposition or Study")
        prepared, report = resolve_scene(
            scene, strict=strict, device="Metal+OpenMP" if sim.general.get("metal_fp64") else sim.general["solver"],
            precision=sim.general["precision"], explicit_precision=getattr(sim.args, "_explicit_precision", None),
            preview=False, study=sim.study,
        )
        resolved[id(scene)] = prepared
        reports.append(report)
    if any(resolved.get(id(s), s) is not s for s in active):
        sim.scenes = [resolved.get(id(s), s) for s in sim.scenes]
    if sim.mpi is not None or sim.taskfarm:
        from .mpi_support import require_mpi

        if require_mpi("Scene validation").COMM_WORLD.rank != 0:
            return
    for report in reports:
        # Warn once per scene on the reporting rank, including runs with refinement pilots.
        report.warn_feeds(stacklevel=5)
        report.notify()
