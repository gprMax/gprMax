"""Build a standalone 3D DGTD transmission experiment from an evaluated CST model."""

import warnings

import numpy as np
from scipy.constants import c

import gprMax as g
from gprMax.eigenmode_config import EigenmodeBandpassWaveform

from .archive import evaluate
from .project import AXES, FACES, _scalar, source_channels
from .terminals import add_terminals, volume_feeds


def _bounds(project, pml, feeds):
    bg = project.settings["background"]
    bc = project.settings["boundary"]

    def value(settings, key, default):
        return evaluate(_scalar(settings, key, default), project.parameters)

    if (
        _scalar(bg, "type").lower() != "normal"
        or value(bg, "epsilon", "1") != 1
        or value(bg, "mue", "1") != 1
    ):
        raise ValueError("Expected a vacuum background")
    if set(project.boundaries.values()) != {"expanded open"}:
        raise ValueError("The CST adapter currently requires expanded open exterior boundaries")
    if pml <= 0:
        raise ValueError("Specify a positive UPML thickness in metres")
    lo = np.min([b.lo for b in project.solids.values()], axis=0)
    hi = np.max([b.hi for b in project.solids.values()], axis=0)
    for port in project.ports.values():
        lo = np.minimum(lo, port.lo)
        hi = np.maximum(hi, port.hi)
    for feed in feeds.values():
        lower, upper = feed.bounds
        lo = np.minimum(lo, lower)
        hi = np.maximum(hi, upper)
    freq = sum(project.band) / 2
    if (
        _scalar(bc, "minimumdistancetype", "fraction").lower() != "fraction"
        or _scalar(bc, "minimumdistancereferencefrequencytype", "center").lower() != "center"
        or _scalar(bc, "minimumdistanceatcenterfrequency", "true").lower() != "true"
    ):
        raise ValueError("Only band-centre automatic boundary spacing is supported")
    denominator = value(bc, "minimumdistanceperwavelength", "4")
    if denominator <= 0:
        raise ValueError("Invalid CST clearance")
    automatic = c / freq / denominator
    # CST's expanded open boundary uses the larger of the two spacings.
    # Background distances are expressions in the same units as the solids.
    spaces = [project.length_scale * value(bg, face + "space", "0") for face in FACES]
    manual = spaces[0]
    tolerance = 8 * np.finfo(float).eps
    if any(spaces) and (
        not np.allclose(spaces, manual, rtol=tolerance, atol=0)
        or manual < automatic * (1 - tolerance)
    ):
        raise ValueError(
            "Manual CST background spacing must be uniform on all six faces "
            "and at least the automatic clearance"
        )
    clearance = max(automatic, manual)
    planes = {}
    for i, a in enumerate(AXES):
        kind = project.symmetry[a]
        if kind != "none":
            if kind not in ("magnetic", "electric"):
                raise ValueError(f"Unknown CST symmetry {kind}")
            planes[i] = (lo[i] + hi[i]) / 2
    # Extra air must not coarsen the default mesh around the device.
    return lo, hi, clearance, planes, automatic / 3


def _reference_pulse(low, high, duration=np.inf):
    """Estimate the automatic drive before the mesh time step is available."""
    span = min(duration, 16 / min(low, high - low))
    samples = max(32768, int(np.ceil(32 * high * span)))
    if samples > 2**20:
        raise ValueError("Very narrow or low bands need an explicit --duration-ns limit")
    dt = span / samples
    return EigenmodeBandpassWaveform(
        band_id="cst",
        fmin=low,
        fmax=high,
        amplitude=1,
        dt=dt,
        sample_count=samples,
        spectral_threshold=1e-3,
    )


def _modal_anchors(project, points, anchors, duration):
    """Keep the display frequency without requesting a constant launch profile."""
    low, high = project.band
    extra = np.unique((*anchors, project.mode_frequency))
    if not np.all((low <= extra) & (extra <= high)):
        raise ValueError("CST modal anchors must lie in the project band")
    sweep = np.linspace(low, high, points)
    if all(np.isclose(sweep, f, rtol=8 * np.finfo(float).eps, atol=0).any() for f in extra):
        return "auto"
    # Explicit anchors must span the drive, including its Gaussian shoulders.
    pulse = _reference_pulse(low, high, duration)
    return (pulse.lower_stop, *extra, pulse.upper_stop)


def transient_settings(project, duration=None, *, energy_db=-40, dft_tolerance=1e-3, consecutive=3):
    """Choose DGTD time controls independently of any saved CST transient settings."""
    low, high = project.band
    if duration is None:
        pulse = _reference_pulse(low, high)
        duration = 20 * (2 * pulse.chi + pulse.dt)
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("DGTD simulation time limit must be positive and finite")
    if energy_db is None:
        return duration, None
    if not np.isfinite(energy_db) or energy_db >= 0:
        raise ValueError("Energy threshold must be negative dB")
    return duration, g.Convergence(
        energy_tolerance=10.0 ** (energy_db / 10.0),
        interval=0.5 / low,
        dft_tolerance=dft_tolerance,
        consecutive=consecutive,
    )


def _plane_wave(domain, project, lo, hi, margin):
    """Convert the CST propagation and E vectors to the DGTD angular convention."""
    k, e = np.asarray(project.plane_wave, float)
    if k.shape != (3,) or e.shape != (3,) or not np.linalg.norm(k) or not np.linalg.norm(e):
        raise ValueError("PlaneWave requires nonzero 3D Normal and EVector")
    k = k / np.linalg.norm(k)
    amplitude = np.linalg.norm(e)
    e = e / amplitude
    if abs(k @ e) > 1e-8:
        raise ValueError("CST EVector must be perpendicular to PlaneWave.Normal")
    phi = np.arctan2(k[1], k[0])
    theta = np.arctan2(np.hypot(*k[:2]), k[2])
    ephi = np.array([-np.sin(phi), np.cos(phi), 0])
    etheta = np.cross(ephi, k)
    psi = np.arctan2(-e @ etheta, -e @ ephi)
    domain.add(
        g.Waveform(wave_type="ricker", amp=amplitude, freq=sum(project.band) / 2, id="incident")
    )
    domain.add(
        g.DiscretePlaneWaveAngles(
            p1=tuple(lo - margin / 4),
            p2=tuple(hi + margin / 4),
            theta=np.degrees(theta),
            phi=np.degrees(phi) % 360,
            psi=np.degrees(psi) % 360,
            waveform_id="incident",
        )
    )


def build_scene(
    project,
    *,
    duration=None,
    refinements=0,
    order=2,
    pml=0.020,
    points=None,
    max_size=None,
    curvature_points=None,
    anchors=(),
    energy_db=-40,
    dft_tolerance=1e-3,
    consecutive=3,
    drives=None,
    feed_widths=None,
    feed_radii=None,
    feed_cylinder_radii=None,
    load_cylinder_radii=None,
    face_thicknesses=None,
    load_radii=None,
    load_widths=None,
    feed_refinement=True,
    angular_step=5,
    source=None,
    precision="native",
):
    """Map the saved band, PEC/dielectric solids, symmetry walls, ports and monitors.

    Lengths and times are SI. The source is a one-based (port, mode) pair.
    Duration caps the automatic stopping check. Refinements selects up to
    two local mesh adaptation pilots before the final transient.
    Additional modal anchors (Hz) change the launch basis, never the field DFT bins.
    Discrete line ports and lumped loads default to finite-radius lines sized
    from the upper band edge. Set a line radius in feed_radii or load_radii.
    For a tagged volume give a square width or a cylinder radius instead.
    Rectangular face ports use a fitted zero-thickness sheet by default.
    Set face_thicknesses in metres to extrude selected faces symmetrically.
    Set feed_refinement=False to skip the local sizing trial around feeds.
    """
    if (
        isinstance(refinements, bool)
        or not isinstance(refinements, (int, np.integer))
        or not 0 <= refinements <= 2
    ):
        raise ValueError("Specify 0, 1 or 2 mesh refinements")
    duration, stopping = transient_settings(
        project,
        duration,
        energy_db=energy_db,
        dft_tolerance=dft_tolerance,
        consecutive=consecutive,
    )
    points = project.sweep_points if points is None else points
    scattering = project.plane_wave is not None
    if not project.solids or not (project.ports or project.discrete or scattering):
        raise ValueError("Expected solids and a port or plane wave")
    if scattering:
        if project.ports or project.discrete or drives is not None or source is not None:
            raise ValueError("Use a separate port-free plane-wave model for RCS")
        if any(kind != "none" for kind in project.symmetry.values()):
            raise ValueError("DGTD RCS requires a full model without symmetry planes")
    elif drives is None:
        if source is None:
            selected = source_channels(project)
            if len(selected) != 1:
                raise ValueError("Select one source or use run_project for an automatic sweep")
            source = selected[0]
        drives = {tuple(source): (1, 0, 0)}
    elif source is not None or not drives:
        raise ValueError("Specify either a source or a nonempty array of drives")
    for (port, mode), (amplitude, phase, delay) in (drives or {}).items():
        if (
            not np.isfinite([amplitude, phase, delay]).all()
            or amplitude <= 0
            or not 0 <= delay < duration
        ):
            raise ValueError(f"Invalid CST drive at port {port}, mode {mode}")
    feeds = volume_feeds(
        project,
        feed_widths=feed_widths,
        feed_radii=feed_radii,
        feed_cylinder_radii=feed_cylinder_radii,
        load_cylinder_radii=load_cylinder_radii,
        face_thicknesses=face_thicknesses,
        load_radii=load_radii,
        load_widths=load_widths,
    )
    lines = ", ".join(gap.description for gap in feeds.values() if gap.face_axis is None)
    faces = ", ".join(gap.description for gap in feeds.values() if gap.thickness is not None)
    if lines:
        warnings.warn(
            f"DGTD uses finite-radius lines or explicitly sized volume feeds ({lines}). "
            "The cross section affects impedance and stays fixed during mesh refinement. "
            "Known dimensions can override the automatic size using feed_widths, feed_radii, "
            "load_widths or load_radii. The CST project retains its original terminals.",
            UserWarning,
            stacklevel=2,
        )
    sheets = ", ".join(gap.description for gap in feeds.values() if gap.sheet)
    if sheets:
        warnings.warn(
            f"DGTD uses fitted zero-thickness sheets for CST face ports ({sheets}). "
            "The current is uniform across the picked width. Check convergence at the sheet edges.",
            UserWarning,
            stacklevel=2,
        )
    if faces:
        warnings.warn(
            f"DGTD approximates CST discrete face ports with vacuum volume feeds ({faces}). "
            "The extrusion preserves the face width. Impedance depends on the total thickness "
            "normal to the face, set with face_thicknesses or --face-thickness-mm. "
            "The CST project retains the original face ports.",
            UserWarning,
            stacklevel=2,
        )
    lo, hi, margin, planes, default_size = _bounds(project, pml, feeds)

    def clip(x):
        return tuple(max(v, planes.get(i, -np.inf)) for i, v in enumerate(x))

    domain = g.DGTDDomain(p1=clip(lo - margin - pml), p2=tuple(hi + margin + pml))
    domain.add(g.PMLThickness(thickness_m=pml))
    for i in planes:
        axis = AXES[i]
        wall = "pmc" if project.symmetry[axis] == "magnetic" else "pec"
        domain.add(g.SymmetryBoundary(face=axis + "0", type=wall))
    refinement = g.DGTDMeshRefinement(max_passes=refinements) if refinements else False
    domain.add(
        g.DGTDSolver(
            field_order=order,
            precision=precision,
            convergence=stopping,
            mesh_refinement=refinement,
        )
    )
    domain.add(
        g.DGTDMesh(
            preset="coarse",
            max_frequency=project.band[1],
            geometry_order=1,
            feed_refinement=feed_refinement,
            curvature_points=curvature_points,
            max_size=default_size if max_size is None else max_size,
        )
    )
    far = project.frequencies("farfield")
    near = project.frequencies("efield", "hfield")
    if far:
        inner = clip(lo - margin / 2), tuple(hi + margin / 2)
        # DGTD fits the Huygens faces. Keep both adjacent cells clear of the PML.
        guard = 0.9 * margin
        domain.add(g.Box(p1=clip(lo - guard), p2=tuple(hi + guard), material_id="free_space"))
    for name, params in project.materials.items():
        if "conductivity" in params:
            domain.add(g.SurfaceImpedance(id=name, **params, fit_frequency_range=project.band))
        else:
            domain.add(g.Material(id=name, **params))
    for box in project.solids.values():
        lower = clip(box.lo)
        if np.any(np.asarray(box.hi) <= lower):
            continue
        name = {"vacuum": "free_space", "pec": "pec"}.get(box.material.lower(), box.material)
        if name not in ("free_space", "pec") and name not in project.materials:
            raise ValueError(f"Unresolved material {name} on {box.name}")
        if box.kind == "brick":
            domain.add(g.Box(p1=lower, p2=box.hi, material_id=name))
        elif lower != box.lo:
            raise ValueError("Use a full model for round solids cut by symmetry planes")
        elif box.kind == "sphere":
            domain.add(g.Sphere(p1=box.centre, r=box.radius, material_id=name))
        else:
            a, b = list(box.centre), list(box.centre)
            a[box.axis], b[box.axis] = box.lo[box.axis], box.hi[box.axis]
            domain.add(g.Cylinder(p1=tuple(a), p2=tuple(b), r=box.radius, material_id=name))

    low, high = project.band
    if points < 2 or any(not low <= f <= high for f in near + far + [project.mode_frequency]):
        raise ValueError("Check the modal sweep and the monitor frequencies against the band")
    add_terminals(domain, project, drives, feeds)
    if scattering:
        _plane_wave(domain, project, lo, hi, margin)
    elif project.ports:
        _add_ports(domain, project, clip, points, anchors, duration, drives)
    if near:
        # The selection includes the entire physical mesh. The CST viewer reads
        # element-local polynomials, so only the minimum Cartesian grid is needed.
        domain.add(
            g.DGTDVolumeDFT(clip(lo - margin), hi + margin, (2, 2, 2), near, save_tetrahedra=True)
        )
    if far:
        if angular_step <= 0 or angular_step >= 180 or 180 % angular_step:
            raise ValueError("Angular step must be a proper divisor of 180 degrees")
        theta = np.arange(0, 181, angular_step)
        phi = np.arange(0, 360, angular_step)
        domain.add(g.NTFFSurface(*inner, "box", origin=(0, 0, 0)))
        # CST recomputes the angular pattern from the complex Huygens surface.
        domain.add(g.NTFFFrequencyTransform("box", "radiation", far, save_surface_dft=True))
        domain.add(
            g.NTFFFarField(
                theta=np.tile(theta, len(phi)),
                phi=np.repeat(phi, len(theta)),
                id="pattern",
                transform_id="radiation",
                outputs=("Etheta", "Ephi", "rcs" if scattering else "directivity_dbi"),
            )
        )
    scene = g.Scene()
    scene.add(g.OMPThreads(n=4))
    scene.add(g.TimeWindow(time=duration))
    scene.add(domain)
    return scene


def _add_ports(domain, project, clip, points, anchors, duration, drives):
    low, high = project.band
    domain.add(g.EigenmodeBand(id="cst", fmin=low, fmax=high, points=points))
    # Keep CST's display frequency in the basis even for an even-length sweep.
    modal_anchors = _modal_anchors(project, points, anchors, duration)
    for port in project.ports.values():
        domain.add(
            g.EigenmodePort(
                port=port.number,
                modes=port.modes,
                p1=clip(port.lo),
                p2=port.hi,
                direction="-" if port.orientation.endswith("max") else "+",
                matched=True,
                anchors=modal_anchors,
                tracking="auto",
                tracking_config={
                    "midpoint_refinement": True,
                    "max_solves": max(400, 8 * (points + len(anchors) + 1)),
                },
            )
        )
    domain.add(g.EigenmodeFieldOutput(filename="cst", ports=tuple(project.ports)))
    for (number, mode), (amplitude, phase, delay) in drives.items():
        if number not in project.ports or not 1 <= mode <= project.ports[number].modes:
            raise ValueError("Invalid CST excitation channel")
        domain.add(
            g.EigenmodeExcitation(
                port=number,
                mode=mode,
                waveform="auto",
                amplitude=amplitude,
                phase_deg=phase,
                delay_s=delay,
            )
        )
