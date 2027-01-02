"""Build a standalone 3D DGTD transmission experiment from an evaluated CST model."""

import warnings

import numpy as np
from scipy.constants import c, epsilon_0

import gprMax as g
from gprMax.convergence import DEFAULT_DFT_TOLERANCE, DEFAULT_ENERGY_DB
from gprMax.eigenmode_config import EigenmodeBandpassWaveform

from .archive import evaluate
from .farfield import antenna_ports
from .materials import add_materials
from .priority import background_material
from .project import AXES, FACES, _scalar, excitation_plan
from .terminals import add_terminals, resolve_feeds

_ROUND_TRIPS = 10
DEFAULT_PML_DB = -120
DEFAULT_MESH = "coarse"


def _pml_settings(project, reflection_db):
    """Vacuum UPML with cubic grading and a specified normal-incidence return."""
    if not np.isfinite(reflection_db) or reflection_db >= 0:
        raise ValueError("PML reflection target must be finite and negative in dB")
    width = c / (4 * project.band[1])
    # R = exp(-2 * integral(sigma / (epsilon_0 * c), dx)) for a round trip.
    log_r = reflection_db * np.log(10) / 20
    return width, -2 * epsilon_0 * c * log_r / width


def _bounds(project, feeds):
    bg = project.settings["background"]
    bc = project.settings["boundary"]

    def value(settings, key, default):
        return evaluate(_scalar(settings, key, default), project.parameters)

    if background_material(project) != "Vacuum":
        raise ValueError("Expected a vacuum background")
    if set(project.boundaries.values()) != {"expanded open"}:
        raise ValueError("The CST adapter currently requires expanded open exterior boundaries")
    active = [b for b in project.solids.values() if b.active]
    if not active:
        raise ValueError("Expected at least one solid to determine the CST domain")
    lo = np.min([b.lo for b in active], axis=0)
    hi = np.max([b.hi for b in active], axis=0)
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


def _travel_index(project):
    """Estimate a slow bulk speed from the materials assigned to solids."""
    index = 1.0
    for name in {solid.material for solid in project.solids.values() if solid.active}:
        material = project.materials.get(name, {})
        axes = material.get("axes", [material])
        # PEC and impedance boundaries have no bulk propagation distance.
        if "er" not in axes[0]:
            continue
        # Use the static dielectric contribution of Debye and Lorentz poles.
        # A Drude term has no finite static permittivity.
        er = max(a["er"] + sum(a.get("dispersion", {}).get("er_delta", ())) for a in axes)
        mr = max(a["mr"] for a in axes)
        index = max(index, np.sqrt(er * mr))
    return float(index)


def _automatic_limits(project, bounds):
    """Estimate travel across the full physical box before symmetry cuts or PML."""
    lo, hi, margin, _, _ = bounds
    diagonal = float(np.linalg.norm(hi - lo + 2 * margin))
    index = _travel_index(project)
    transit = 2 * diagonal * index / c
    pulse = _reference_pulse(*project.band)
    return dict(
        pulse_limit_s=20 * (2 * pulse.chi + pulse.dt),
        domain_limit_s=_ROUND_TRIPS * transit,
        diagonal_m=diagonal,
        travel_index=index,
        round_trip_s=transit,
        round_trips=_ROUND_TRIPS,
    )


def _resolve_transient(
    project,
    duration,
    *,
    energy_db,
    dft_tolerance,
    consecutive=3,
    bounds=None,
):
    limits = None
    if duration is None:
        if bounds is None:
            bounds = _bounds(project, resolve_feeds(project))
        limits = _automatic_limits(project, bounds)
        duration = max(limits["pulse_limit_s"], limits["domain_limit_s"])
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("DGTD simulation time limit must be positive and finite")
    if energy_db is None:
        return duration, None, limits
    stopping = g.Convergence(
        energy_db=energy_db,
        interval=0.5 / project.band[0],
        dft_tolerance=dft_tolerance,
        consecutive=consecutive,
    )
    return duration, stopping, limits


def transient_settings(
    project,
    duration=None,
    *,
    energy_db=DEFAULT_ENERGY_DB,
    dft_tolerance=DEFAULT_DFT_TOLERANCE,
    consecutive=3,
):
    """Return the time limit in seconds and the DGTD convergence policy.

    The automatic limit is the larger of 20 reference pulse widths and
    ten round trips along the physical domain diagonal.
    An explicit duration overrides both estimates. Energy decay controls
    early stopping by default. Set dft_tolerance to add a spectral check
    or energy_db=None to use the full window.
    """
    limit, policy, _ = _resolve_transient(
        project,
        duration,
        energy_db=energy_db,
        dft_tolerance=dft_tolerance,
        consecutive=consecutive,
    )
    return limit, policy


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
        g.PlaneWave(
            p1=tuple(lo - margin / 4),
            p2=tuple(hi + margin / 4),
            theta=np.degrees(theta),
            phi=np.degrees(phi) % 360,
            psi=np.degrees(psi) % 360,
            waveform_id="incident",
        )
    )


def combination_drives(case):
    return {(p, m): (amp, phase, 0) for p, m, amp, phase in case["drives"]}


def build_scene(
    project,
    *,
    duration=None,
    refinements=0,
    order=2,
    mesh=DEFAULT_MESH,
    pml_db=DEFAULT_PML_DB,
    points=None,
    energy_db=DEFAULT_ENERGY_DB,
    dft_tolerance=DEFAULT_DFT_TOLERANCE,
    consecutive=3,
    drives=None,
    source=None,
    precision="native",
):
    """Map the saved band, PEC/dielectric solids, symmetry walls, ports and monitors.

    Duration is in seconds. The mesh preset controls the tetrahedral sizing.
    Line radii follow the upper band edge and available space. Rectangular
    face ports retain their picked width as fitted sheets. Use run_project
    to solve all selected channels or saved combinations.
    """
    if (
        isinstance(refinements, bool)
        or not isinstance(refinements, (int, np.integer))
        or not 0 <= refinements <= 2
    ):
        raise ValueError("Specify 0, 1 or 2 mesh refinements")
    pml, sigma = _pml_settings(project, pml_db)
    points = project.sweep_points if points is None else points
    scattering = project.plane_wave is not None
    if not project.solids or not (project.ports or project.discrete or scattering):
        raise ValueError("Expected solids and a port or plane wave")
    if scattering:
        if project.ports or project.discrete or drives is not None or source is not None:
            raise ValueError("Use a separate port-free plane-wave model for RCS")
        if any(kind != "none" for kind in project.symmetry.values()):
            raise ValueError("DGTD RCS requires a full model without symmetry planes")
    elif drives is None and source is None:
        cases = excitation_plan(project)
        case = cases[0]
        if len(cases) != 1 or len(case.get("channels", [])) > 1:
            raise ValueError("Use run_project to solve multiple CST excitations")
        if case["kind"] == "combination":
            drives = combination_drives(case)
        else:
            source = case["channels"][0]
    if source is not None and drives is None:
        drives = {tuple(source): (1, 0, 0)}
    elif not scattering and (source is not None or not drives):
        raise ValueError("Specify either a source or a nonempty array of drives")
    feeds = resolve_feeds(project)
    sheet_volumes = [
        s.name for s in project.solids.values()
        if s.active and s.dimension == 3 and project.material_types.get(s.material) == "ohmic sheet"
    ]
    if sheet_volumes:
        warnings.warn(
            "DGTD approximates finite volumes assigned an Ohmic Sheet material by resistive walls "
            f"on their exterior ({', '.join(sheet_volumes)}). Check the intended thickness and material.",
            UserWarning,
            stacklevel=2,
        )
    lines = ", ".join(gap.description for gap in feeds.values() if gap.line)
    if lines:
        warnings.warn(
            f"DGTD uses finite-radius lines ({lines}). The inferred radius affects "
            "impedance and stays fixed during mesh refinement.",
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
    bounds = _bounds(project, feeds)
    duration, stopping, _ = _resolve_transient(
        project,
        duration,
        bounds=bounds,
        energy_db=energy_db,
        dft_tolerance=dft_tolerance,
        consecutive=consecutive,
    )
    for (port, mode), (amplitude, phase, delay) in (drives or {}).items():
        if (
            not np.isfinite([amplitude, phase, delay]).all()
            or amplitude <= 0
            or not 0 <= delay < duration
        ):
            raise ValueError(f"Invalid CST drive at port {port}, mode {mode}")
    lo, hi, margin, planes, default_size = bounds

    def clip(x):
        return tuple(max(v, planes.get(i, -np.inf)) for i, v in enumerate(x))

    domain = g.DGTDDomain(p1=clip(lo - margin - pml), p2=tuple(hi + margin + pml))
    domain.add(g.PMLThickness(thickness_m=pml))
    domain.add(g.PMLCFS(sigmascalingprofile="cubic", sigmamax=sigma))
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
    # Scale the clearance cap with the preset (four edges per wavelength on coarse).
    resolution = g.DGTDMesh(mesh).sizing(project.band[1]).elements_per_wavelength
    domain.add(
        g.DGTDMesh(
            preset=mesh,
            max_frequency=project.band[1],
            geometry_order=1,
            feed_refinement=True,
            max_size=default_size * 4 / resolution,
        )
    )
    far = project.frequencies("farfield")
    near = project.frequencies("efield", "hfield")
    if far:
        inner = clip(lo - margin / 2), tuple(hi + margin / 2)
        # DGTD fits the Huygens faces. Keep both adjacent cells clear of the PML.
        guard = 0.9 * margin
        domain.add(g.CADGeometry.box(p1=clip(lo - guard), p2=tuple(hi + guard), material_id="free_space"))
    wall_band = project.band
    if project.ports and any("conductivity" in m for m in project.materials.values()):
        # The tracked bank includes the pulse shoulders. Allow a guard for
        # sampled edges and the bilinear frequency map of the wall realization.
        pulse = _reference_pulse(*project.band, duration)
        wall_band = (0.95 * pulse.lower_stop, 1.05 * pulse.upper_stop)
    assignments = add_materials(domain, project, wall_band=wall_band)
    for solid in project.ordered_solids():
        if any(solid.hi[i] <= plane and solid.lo[i] < plane for i, plane in planes.items()):
            continue
        name = {"vacuum": "free_space", "pec": "pec", "pmc": "pmc"}.get(solid.material.lower(), solid.material)
        if name in ("free_space", "pec", "pmc"):
            material = dict(material_id=name)
        elif name in assignments:
            material = assignments[name]
        else:
            raise ValueError(f"Unresolved material {name} on {solid.name}")
        domain.add(solid.cad().assigned(**material))

    low, high = project.band
    if points < 2 or any(not low <= f <= high for f in near + far + [project.mode_frequency]):
        raise ValueError("Check the modal sweep and the monitor frequencies against the band")
    add_terminals(domain, project, drives, feeds)
    if scattering:
        _plane_wave(domain, project, lo, hi, margin)
    elif project.ports:
        _add_ports(domain, project, clip, points, drives)
    if near:
        # The selection includes the entire physical mesh. The CST viewer reads
        # element-local polynomials, so only the minimum Cartesian grid is needed.
        domain.add(
            g.DGTDVolumeDFT(clip(lo - margin), hi + margin, (2, 2, 2), near, save_tetrahedra=True)
        )
    if far:
        # DGTD samples the pattern for its own output. CST computes new
        # directions from the surface currents stored in the .ffm file.
        theta = np.arange(0, 181, 5)
        phi = np.arange(0, 360, 5)
        domain.add(g.NTFFSurface(*inner, "box", origin=(0, 0, 0)))
        domain.add(g.NTFFFrequencyTransform("box", "radiation", far, save_surface_dft=True))
        outputs = ("Etheta", "Ephi", "rcs" if scattering else "directivity_dbi")
        # Passive lumped loads are internal to the antenna. In that case
        # the CST exporter normalizes using only the external terminals.
        if not scattering and not project.loads:
            domain.add(antenna_ports(project))
            outputs += ("gain_dbi", "realized_gain_dbi", "radiation_efficiency", "total_efficiency")
        domain.add(
            g.NTFFFarField(
                theta=np.tile(theta, len(phi)),
                phi=np.repeat(phi, len(theta)),
                id="pattern",
                transform_id="radiation",
                outputs=outputs,
            )
        )
    scene = g.Scene()
    scene.add(g.OMPThreads(n=4))
    scene.add(g.TimeWindow(time=duration))
    scene.add(domain)
    return scene


def _add_ports(domain, project, clip, points, drives):
    low, high = project.band
    # Power normalization needs modal waves at the exact far-field frequencies.
    # Avoid a second bin when unit conversion differs by a few ulps.
    sweep = np.linspace(low, high, points)
    extra = tuple(
        hz
        for hz in project.frequencies("farfield")
        if not np.isclose(sweep, hz, rtol=8 * np.finfo(float).eps, atol=0).any()
    )
    domain.add(g.EigenmodeBand(id="cst", fmin=low, fmax=high, points=points, frequencies=extra))
    # Matched guide lengths come from their own axial mesh. Keep automatic
    # damping there instead of applying the outer vacuum layer's conductivity.
    domain.add(g.PMLCFS(profile_id="cst_guide", sigmascalingprofile="cubic"))
    for port in project.ports.values():
        domain.add(
            g.EigenmodePort(
                port=port.number,
                modes=port.modes,
                p1=clip(port.lo),
                p2=port.hi,
                direction="-" if port.orientation.endswith("max") else "+",
                matched={"pml_profile": "cst_guide"},
                anchors="auto",
                tracking="auto",
                tracking_config={"midpoint_refinement": True},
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
