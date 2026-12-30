"""Build a standalone 3D DGTD transmission experiment from an evaluated CST model."""

import numpy as np
from scipy.constants import c

import gprMax as g
from gprMax.eigenmode_config import EigenmodeBandpassWaveform

from .archive import evaluate
from .project import AXES, FACES, _scalar


def _bounds(project, pml):
    bg = project.settings["background"]
    bc = project.settings["boundary"]

    def value(settings, key, default):
        return evaluate(_scalar(settings, key, default), project.parameters)

    if (
        _scalar(bg, "type").lower() != "normal"
        or value(bg, "epsilon", "1") != 1
        or value(bg, "mue", "1") != 1
        or any(value(bg, f + "space", "0") for f in FACES)
    ):
        raise ValueError("Expected vacuum background and no extra manual padding")
    if set(project.boundaries.values()) != {"expanded open"}:
        raise ValueError("The CST adapter currently requires expanded open exterior boundaries")
    if pml <= 0:
        raise ValueError("Specify a positive UPML thickness in metres")
    lo = np.min([b.lo for b in project.solids.values()], axis=0)
    hi = np.max([b.hi for b in project.solids.values()], axis=0)
    for port in project.ports.values():
        lo = np.minimum(lo, port.lo)
        hi = np.maximum(hi, port.hi)
    freq = sum(project.band) / 2
    if _scalar(bc, "minimumdistanceatcenterfrequency", "true").lower() != "true":
        raise ValueError("Only band-centre automatic boundary spacing is supported")
    denominator = value(bc, "minimumdistanceperwavelength", "4")
    if denominator <= 0:
        raise ValueError("Invalid CST clearance")
    clearance = c / freq / denominator
    planes = {}
    for i, a in enumerate(AXES):
        kind = project.symmetry[a]
        if kind != "none":
            if kind not in ("magnetic", "electric"):
                raise ValueError(f"Unknown CST symmetry {kind}")
            planes[i] = (lo[i] + hi[i]) / 2
    return lo, hi, clearance, planes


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


def transient_settings(project, duration=None):
    """Use CST's energy ratio and pulse-count limit with the actual DGTD source.

    The time integrator's step is not available until after meshing. Estimate
    the full support of the automatic Gaussian-edged drive on a separate
    reference grid and round it up. The stop check uses the solver's own time
    samples, including the effect of the modal launch and delayed sources.
    """
    low, high = project.band
    if duration is None:
        pulse = _reference_pulse(low, high)
        duration = project.pulse_widths * (2 * pulse.chi + pulse.dt)
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("CST simulation time limit must be positive and finite")
    stopping = None
    if project.steady_state_db is not None:
        # SteadyStateLimit is a power ratio, not a field amplitude ratio.
        energy = min(10.0 ** (project.steady_state_db / 10.0), np.nextafter(1.0, 0.0))
        stopping = g.Convergence(energy_tolerance=energy, interval=0.5 / low)
    return duration, stopping


def build_scene(
    project,
    *,
    duration=None,
    refinements=0,
    order=2,
    pml=0.020,
    points=51,
    anchors=(),
    volume_shape=(65, 65, 33),
    angular_step=5,
    source=None,
    precision="native",
):
    """Map the saved band, PEC/dielectric solids, symmetry walls, ports and monitors.

    Lengths and times are SI. The source is a one-based (port, mode) pair.
    Duration caps the automatic stopping check. Refinements selects up to
    two local mesh adaptation pilots before the final transient.
    Additional modal anchors (Hz) change the launch basis, never the field DFT bins.
    """
    if (
        isinstance(refinements, bool)
        or not isinstance(refinements, (int, np.integer))
        or not 0 <= refinements <= 2
    ):
        raise ValueError("Specify 0, 1 or 2 mesh refinements")
    duration, stopping = transient_settings(project, duration)
    if not project.solids or not project.ports:
        raise ValueError("Expected solids and at least one waveguide port")
    if source is None:
        if len(project.ports) > 1 or next(iter(project.ports.values())).modes > 1:
            raise ValueError("Select a single source=(port, mode) for this run")
        source = next(iter(project.ports)), 1
    if source[0] not in project.ports or not 1 <= source[1] <= project.ports[source[0]].modes:
        raise ValueError("Invalid CST excitation channel")
    lo, hi, margin, planes = _bounds(project, pml)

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
            preset="coarse", max_frequency=project.band[1], geometry_order=1, max_size=margin / 3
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
        domain.add(g.Box(p1=lower, p2=box.hi, material_id=name))

    low, high = project.band
    if points < 2 or any(not low <= f <= high for f in near + far + [project.mode_frequency]):
        raise ValueError("Check the modal sweep and the monitor frequencies against the band")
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
    domain.add(g.EigenmodeExcitation(port=source[0], mode=source[1], waveform="auto"))
    if near:
        # The Cartesian viewer requires a grid inside the Huygens box. The
        # tetrahedral viewer needs the surrounding air up to the PML as well.
        domain.add(g.DGTDVolumeDFT(clip(lo - margin / 3), hi + margin / 3, volume_shape, near))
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
                outputs=("Etheta", "Ephi", "directivity_dbi"),
            )
        )
    scene = g.Scene()
    scene.add(g.OMPThreads(n=4))
    scene.add(g.TimeWindow(time=duration))
    scene.add(domain)
    return scene
