"""Travelling-wave measurement and launch on finite-element line apertures."""

from copy import copy
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse

from gprMax.eigenmode_config import EigenmodeTrackingConfig

from .geometry import quadrature
from .line_modes import LineApertureFEM, rim_keys
from .modal_drives import launch_samples, drive_signals, group_drives, plot_drives, study_band, study_bank
from .modal_refinement import ModalBank, reciprocal_inverse
from .modal_results import write_modal_results
from .native_ports import _band, _row, mode_indices
from .radiation_sources import has_nonmodal_drive
from .port_verification import (
    VerificationMesh,
    padded_windows,
    refine_line,
    verify_frame,
    write_verification,
)
from .traces2d import LineDFT, LineTrace, port_line
from .vector_modes import port_order
from .vector_port import _factor_rows
from .voltage2d import VoltageTerminals


def _rims(trace, opened=False):
    """Recover the two physical end conditions from the actual wall edges."""
    op = trace.op
    if trace.guide is not None:
        return tuple(op.wall_models.get(tag, tag) for tag in trace.guide.rims)
    walls = []
    tol = 1e-9 * np.ptp(trace.geometry[..., trace.transverse])
    ends = trace.geometry[(0, -1), (0, -1)]
    for end in ends:
        tags = set()
        for (k, f), tag in op.walls.items():
            if k >= op.physical_count:
                continue
            edge = np.delete(op.xyz[k], f, axis=0)
            if np.min(np.linalg.norm(edge - end, axis=1)) < tol:
                tags.add(tag)
        if opened:
            if tags:
                raise ValueError(
                    "An open line port needs interior endpoints and room for wider windows"
                )
            walls.append("pec")
            continue
        if len(tags) != 1 or not tags <= {"pec", "pmc", *op.wall_models}:
            raise ValueError(
                "Line aperture endpoints need unambiguous PEC, PMC or impedance walls. "
                "A PML edge cannot serve as a rim. For an open guide use open_aperture=True "
                "with full verification and leave space for wider windows outside both endpoints."
            )
        tag = tags.pop()
        walls.append(op.wall_models.get(tag, tag))
    return tuple(walls)


def _line_fem(trace, options):
    op = trace.op
    order = port_order(options.get("element_order", "auto"), trace.p)
    if options.get("mode_polarizations") is not None:
        raise ValueError("2D DGTD line modes have no 2D irrep and cannot use mode_polarizations")
    if options.get("degenerate") is not None:
        raise ValueError("A scalar line aperture has no degenerate modal groups")
    if options.get("tracking", "auto") != "auto" or options.get("verification", "fast") not in (
        "fast",
        "full",
    ):
        raise ValueError(
            "2D DGTD line ports require automatic tracking and fast or full verification"
        )
    axes = [op.axes[trace.axis], op.axes[trace.transverse], op.axes[2]]

    def tensors(frequency):
        eps, mu = op.bulk.frequency_tensors(trace.cells[0], frequency)
        return eps[:, axes], mu[:, axes]

    return LineApertureFEM(
        trace.geometry[..., trace.transverse],
        tensors,
        op.mode,
        order,
        walls=_rims(trace, options.get("open_aperture", False)),
        symmetry=options.get("symmetry", "auto"),
    )


def _launch_map(fem, trace, launch):
    t = trace.transverse
    x = launch.uv[..., t]
    left = launch.geometry[:, 0, t]
    right = launch.geometry[:, -1, t]
    # The launch and reference cuts may use different partitions. Select the
    # material on the interior of each edge at the two discontinuous ends.
    interior = x.copy()
    interior[:, 0] += 1e-8 * (right - left)
    interior[:, -1] -= 1e-8 * (right - left)
    owners = np.minimum(np.searchsorted(fem.edges[:, -1], interior), len(fem.edges) - 1)
    laws = trace.op.bulk.law_ids
    if np.any(laws[trace.cells[0]][owners] != laws[launch.cells[0]][:, None]):
        raise ValueError("The 2D port launch and reference material profiles differ")
    return fem.interpolation(x, owners)


def _profiles(trace, e, h):
    """Tangential electric and magnetic profiles in the DG state ordering."""
    if trace.op.tm:
        return np.concatenate([e[..., None], h[..., None] * trace.tangent], axis=-1)
    return np.concatenate([e[..., None] * trace.tangent, h[..., None]], axis=-1)


def _reciprocal_rows(trace, frame, transfer, mass, selection):
    """Project E and H separately using unconjugated reciprocal pairings."""
    e, h = frame.electric, frame.magnetic
    cross = transfer.T @ (trace.weights[..., None] * trace.basis)
    gram = np.einsum("meq,eqr,ner->mn", e, mass, h)
    inverse = reciprocal_inverse(gram, frame.beta == 0)
    # Rows map observed DG trace nodes, with fields in their native units.
    v = np.einsum("mn,neq,eqr->mer", inverse.T[selection], h, cross)
    i = np.einsum("mn,neq,eqr->mer", inverse[selection], e, cross)
    empty = np.zeros_like(v)
    return np.stack((_profiles(trace, v, empty), _profiles(trace, empty, i)), axis=1)


def _solve_band(fem, options, band, selection, checks):
    config = EigenmodeTrackingConfig.from_value(options.get("tracking_config"))
    mode_solver = options.get("mode_solver", "cpu")
    ntrack = selection[-1] + 1
    count = min(ntrack + config.extra_candidates, len(fem.free))
    if mode_solver in ("cuda", "metal"):
        from .port_modes import mode_capacity

        count = min(count, mode_capacity(len(fem.free)))
    if count < ntrack:
        raise ValueError("Refine the line aperture to resolve the requested mode count")

    def align(frame, previous):
        if previous is None:
            return frame
        return fem.track(previous, frame, mode_solver=mode_solver, config=config)

    return ModalBank(fem, options, band, selection, count, align, checks)


class LinePort:
    """One axis-normal modal feed, with the reference direction into the device."""

    mode_name = "line_FEM"
    line_impedance = np.nan

    def __init__(self, op, obj, drives, band, waveforms, dt, steps, *, fields_only, export_fields=False):
        p = obj.kwargs
        self.number, self.direction = int(p["port"]), p["direction"]
        self.corners = np.asarray([p["p1"], p["p2"]], float)
        self.indices = mode_indices(p["modes"])
        self.selection = selection = np.array(self.indices) - 1
        self.launch_offset = float(p.get("launch_offset", 0))
        if not np.isfinite(self.launch_offset) or self.launch_offset < 0:
            raise ValueError("2D DGTD port launch_offset must be finite and nonnegative")
        self.pml_thickness = 0.0
        self.band = band = copy(band)
        self.dt = dt
        self.virtual_guide = guide = op.virtual_guides.get(self.number)
        a, b, sign = port_line(obj, op.mode)
        self.trace = trace = LineTrace(op, a, b, sign, guide=guide)
        self.normal = "xyz"[op.axes[trace.axis]]
        if guide is not None:
            self.launch_offset = guide.spacing * (guide.length - guide.pml - guide.clearance)
            self.pml_thickness = guide.spacing * guide.pml
        launch = trace
        if self.launch_offset:
            shift = trace.normal * self.launch_offset
            launch = LineTrace(op, a - shift, b - shift, sign, guide=guide)
        for cut in (trace, launch):
            if op.pml_nodes[cut.cells].any():
                raise ValueError("Line port reference and launch traces must be outside the PML")
            if np.any(np.diff(op.bulk.law_ids[cut.cells], axis=0)):
                raise ValueError("Line port cuts need matching material on the two traces")
        self.fem = fem = _line_fem(trace, p)
        self.mode_solver = p.get("mode_solver", "cpu")
        self.verification = p.get("verification", "fast")
        self.open_aperture = p.get("open_aperture", False)
        if launch is not trace and rim_keys(_rims(launch, self.open_aperture)) != rim_keys(
            fem.walls
        ):
            raise ValueError("2D launch and reference aperture rims must match")
        self.element_order, self.geometry_order = fem.order, trace.q
        self.frequencies = np.asarray(band.dft_frequencies)
        checks, edge = [], None
        if self.verification == "full":
            checks.append(refine_line(fem, op.mode))
        if self.open_aperture:
            edge = (fem.mass, [0, -1])
            a, b, sign = port_line(obj, op.mode)
            for name, lower, upper in padded_windows(a, b):
                trial = LineTrace(op, lower, upper, sign)
                if op.pml_nodes[trial.cells].any() or np.any(
                    np.diff(op.bulk.law_ids[trial.cells], axis=0)
                ):
                    raise ValueError("Wider port windows must match across the cut and avoid PML")
                crop = np.flatnonzero(np.isin(trial.cells[0], trace.cells[0]))
                if not np.array_equal(trial.cells[0, crop], trace.cells[0]):
                    raise ValueError("Open DG aperture verification requires nested conformal cuts")
                checks.append(VerificationMesh(name, _line_fem(trial, p), crop=crop, edge=[0, -1]))
        samples = launch_samples(drives, band, dt, steps, waveforms, fields_only=fields_only)
        self.bank = study_bank(
            band, op, self.number, self.element_order, lambda: _solve_band(fem, p, band, selection, len(checks))
        )
        if samples is not None:
            self.bank.check_drives(drives, band)
        solved = self.bank.frames
        if fields_only:
            self.frequencies = self.bank.frequencies
        self.checks = []
        if checks:
            config = EigenmodeTrackingConfig.from_value(p.get("tracking_config"))
            for frequency, frame in solved.items():
                info = verify_frame(checks, frame, config, selection, self.mode_solver, edge)
                if export_fields or fields_only or frequency in self.frequencies:
                    self.checks.append(info)
                frame.power_valid[selection] &= info["passed"]
        # In TE the signed tangent reverses with the port normal. Choose
        # consistent global electric polarity at opposite ends of a guide.
        if not op.tm and trace.tangent[trace.transverse] < 0:
            for frame in solved.values():
                frame.electric *= -1
                frame.magnetic *= -1
                frame.normal *= -1
        self.tracking_frequencies = self.bank.frequencies
        if export_fields and not fields_only:
            self.field_port = copy(self)
            self.field_port._select(solved, self.tracking_frequencies)
            if checks:
                measured = np.searchsorted(self.tracking_frequencies, self.frequencies)
                self.checks = [self.checks[i] for i in measured]
        self._select(solved, self.frequencies)
        self.propagating = np.array([frame.propagating[selection] for frame in self.frames]).T
        sign = -1 if fem.tm else 1
        self.cross_power = np.asarray([
            0.5 * sign * np.einsum(
                "meq,eqr,ner->nm", frame.electric[selection], fem.mass,
                frame.magnetic[selection].conj(),
            )
            for frame in self.frames
        ])
        self.drives = drives
        self.drive_signals = None
        self._forward_only = bool(drives) and self.launch_offset == 0
        if samples is not None:
            if any(d.plot_waveform for d in drives):
                self.plot_samples = samples
            if not fields_only:
                self._drive(launch, samples)
        solved.clear()
        # Sample just the reference edge nodes. Stream their DFT so that
        # storage does not grow with the total number of time steps.
        self.dft = LineDFT(trace.ids[1:] if self._forward_only else trace.ids, len(self.frames))
        bary, _ = quadrature(1, 2 * trace.p + 4 * trace.q + 5)
        transfer = fem.ref.basis(bary)
        self.projection = np.asarray(
            [_reciprocal_rows(trace, frame, transfer, fem.mass, selection) for frame in self.frames]
        )

    def _select(self, solved, frequencies):
        self.frequencies = frequencies
        self.frames = [solved[f] for f in frequencies]
        self.beta, self.impedance, self.overlap, self.power_valid = (
            np.array([getattr(frame, key)[self.selection] for frame in self.frames]).T
            for key in ("beta", "impedance", "overlap", "power_valid")
        )

    def _drive(self, launch, samples):
        owners, weights = _launch_map(self.fem, self.trace, launch)
        dofs, matrix = launch.lift(sign=-1)
        rows = []
        for frame, profiles in self.bank.launch(self.fem, samples, self.dt, self.drives):
            for drive in self.drives:
                m = drive.mode - 1
                if profiles is not None:
                    pair = profiles[m]
                else:
                    pair = (frame.electric[m], frame.magnetic[m])
                e, h = ((field[owners] * weights).sum(-1) for field in pair)
                values = matrix @ _profiles(launch, e, h).ravel()
                if frame is not None and frame.beta[m] == 0:
                    values.fill(0)
                rows.append(_row(np.arange(len(dofs)), values, len(dofs)))
        basis, coeff, self.drive_factor = _factor_rows(rows)
        self.dofs = dofs
        self.drive_basis = sparse.vstack(basis).toarray()
        if len(self.drives) > 1:
            self.drive_profiles = samples, coeff
        self.drive_signals = np.stack(
            list(drive_signals(samples, self.dt, self.bank.drive_frequencies, coeff, self.drives))
        )

    def add(self, rhs, time):
        if self.drive_signals is None:
            return
        phase = time / self.dt
        i = int(np.floor(phase))
        if 0 <= i < self.drive_signals.shape[1]:
            a = self.drive_signals[:, i]
            b = self.drive_signals[:, min(i + 1, self.drive_signals.shape[1] - 1)]
            rhs.reshape(-1)[self.dofs] += (a + (phase - i) * (b - a)) @ self.drive_basis

    def sample(self, state, iteration):
        phase = np.exp(-2j * np.pi * self.frequencies * (iteration * self.dt))
        self.dft.sample(state, self.dt * phase)

    def spectra(self, dt, count):
        v, i = np.einsum("fmveqc,feqc->vmf", self.projection, self.dft.spectrum())
        valid = np.isfinite(v) & np.isfinite(i) & (self.beta != 0)
        return v, i, (v + i) / 2, (v - i) / 2, valid, self.impedance

    def write_termination(self, group):
        group.attrs["Termination"] = "Domain boundary"
        if self.virtual_guide is not None:
            guide = self.virtual_guide
            group.attrs.update(
                Termination="Matched",
                AxialSpacing_m=guide.spacing,
                LengthCells=guide.length,
                PMLCells=guide.pml,
                SourceClearanceCells=guide.clearance,
            )
        group.attrs["PMLThickness_m"] = self.pml_thickness
        profiles = getattr(self.trace.op, "pml_profiles", None)
        if self.pml_thickness and profiles is not None:
            profiles.port(self.number).write(group.create_group("pml"))

    def write_diagnostics(self, group):
        write_verification(group, self)
        self.bank.write(group)
        unknowns = len(self.fem.free)
        algorithm = "dense"
        if self.mode_solver in ("cuda", "metal"):
            from .port_modes import DIRECT_LIMIT

            algorithm = (
                "transverse-direct"
                if unknowns <= DIRECT_LIMIT
                else "transverse-refined-arnoldi"
            )
        group.attrs.update(
            CrossSectionModeSolver=self.mode_solver,
            CrossSectionModeAlgorithm=algorithm,
            CrossSectionUnknowns=unknowns,
            CrossSectionTransverseUnknowns=unknowns,
            CrossSectionFEMOrder=self.element_order,
            CrossSectionGeometryOrder=self.geometry_order,
            CrossSectionElement=f"P{self.element_order} line",
            PowerUnits="W/m",
            Mode2D=self.trace.op.mode.mode,
        )
        diagnostic = group.create_group("modal_basis")
        for key, name in (
            ("native_beta_rad_per_m", "beta"),
            ("native_residual", "residual"),
            ("channel_residual", "residual"),
            ("individual_overlap", "overlap"),
            ("span_overlap", "overlap"),
            ("mirror_parity", "mirror_parity"),
        ):
            diagnostic[key] = np.asarray([getattr(f, name) for f in self.frames])
        for family in ("aperture", "mesh"):
            attr = "symmetry" if family == "aperture" else "mesh_symmetry"
            diagnostic[family + "_symmetry_group"] = [
                getattr(f, attr).encode() for f in self.frames
            ]
            diagnostic[family + "_symmetry_order"] = [
                int(getattr(f, attr) != "none") for f in self.frames
            ]


class Ports2D:
    """Native scalar FEM feeds and monitors on a triangular DG region."""

    def __init__(self, op, objects, waveforms, dt, steps, *, fields_only=False):
        self.dt, self.modal, self.frequencies = dt, [], ()
        self.output_prefix = None
        self.fields_only = fields_only
        self.terminals = VoltageTerminals(op, objects, waveforms, dt, steps)
        ports, bands = {}, []
        excitations = [o for o in objects if type(o).__name__ == "EigenmodeExcitation"]
        drives = group_drives(excitations)
        self.requests, self.plots = [], []
        for obj in objects:
            kind = type(obj).__name__
            if kind == "EigenmodeBand":
                bands.append(obj)
            if kind == "EigenmodeFieldOutput":
                self.requests.append(obj)
            if kind == "EigenmodePort":
                key = int(obj.kwargs["port"])
                if key <= 0 or key in ports or key != obj.kwargs["port"]:
                    raise ValueError("2D DGTD ports and drives need unique positive port numbers")
                ports[key] = obj
                if obj.kwargs.get("plot_fields"):
                    self.plots.append(key)
        if drives.keys() - ports.keys():
            raise ValueError("Unknown 2D DGTD eigenmode excitation port")
        if ports and len(bands) != 1:
            raise ValueError("2D DGTD eigenmode ports require one EigenmodeBand")
        self.additional_drive = has_nonmodal_drive(objects, waveforms)
        if ports:
            band = _band(bands[0], dt)
            study_band(band, excitations, drives, dt, steps, waveforms)
            self.frequencies = np.asarray(band.dft_frequencies)
            from .port_modes import port_context

            with port_context(ports.values()):
                for key, obj in ports.items():
                    channels = drives.get(key, ())
                    if any(d.mode not in mode_indices(obj.kwargs["modes"]) for d in channels):
                        raise ValueError(
                            "A 2D eigenmode excitation must select a mode included at its port"
                        )
                    self.modal.append(
                        LinePort(
                            op, obj, channels, band, waveforms, dt, steps, fields_only=fields_only,
                            export_fields=key in self.plots or any(
                                not request.ports or key in request.ports for request in self.requests
                            ),
                        )
                    )

    def bind_device(self, state):
        return all(port.dft.bind_device(state) for port in self.modal)

    def sample(self, state, iteration):
        self.terminals.sample(iteration)
        for port in self.modal:
            port.sample(state, iteration)

    def add(self, rhs, time):
        for port in self.modal:
            port.add(rhs, time)

    def add_interval(self, rhs, time, step):
        for port in self.modal:
            port.add(rhs, time)

    def spectra(self, count):
        return [
            np.asarray(port.spectra(self.dt, count)[2:4]).transpose(2, 0, 1) for port in self.modal
        ]

    def write(self, h5, count):
        self.terminals.write(h5, count)
        write_modal_results(
            h5, self.modal, self.dt, count, self.additional_drive, self.output_prefix
        )

    def export(self, prefix, *, region_id=None):
        """Export requested FEM fields and optional modal-field plots."""
        ports = {port.number: getattr(port, "field_port", port) for port in self.modal}
        prefix = Path(prefix)
        self.output_prefix = (
            prefix if region_id is None else prefix.with_name(f"{prefix.name}_{region_id}")
        )
        if self.fields_only:
            drive_count = sum(len(p.drives) for p in self.modal)
            for p in self.modal:
                if any(d.plot_waveform for d in p.drives):
                    plot_drives(
                        self.output_prefix,
                        p.number,
                        p.drives,
                        p.band,
                        p.plot_samples,
                        self.dt,
                        drive_count,
                    )
        if len({o.filename for o in self.requests}) != len(self.requests):
            raise ValueError("Duplicate 2D DGTD eigenmode field output filename")
        for request in self.requests:
            selected = request.ports or sorted(ports)
            if not selected or not set(selected) <= ports.keys():
                raise ValueError("EigenmodeFieldOutput requested an unknown line port")
            with h5py.File(prefix.parent / (request.filename + ".modes.h5"), "w") as h5:
                h5.attrs.update(
                    schema="gprmax-eigenmode-fields",
                    schema_version=3,
                    discretization="line_fem",
                    coordinate_units="m",
                    normalization="1 W/m",
                )
                for key in selected:
                    _export(h5.create_group(f"ports/{key}"), ports[key])
        for key in self.plots:
            _plot(self.output_prefix, ports[key])


def _xyz(trace, values):
    xyz = np.zeros((*values.shape[:-1], 3), dtype=values.dtype)
    xyz[..., list(trace.op.axes[:2])] = values
    return xyz


def _fields(port, frame):
    """Orient transverse and longitudinal components in global coordinates."""
    trace = port.trace
    selection = port.selection
    e, h = frame.electric[selection], frame.magnetic[selection]
    n, t = _xyz(trace, trace.normal), _xyz(trace, trace.tangent)
    w = np.eye(3)[trace.op.axes[2]]
    tm = trace.op.tm
    normal = trace.tangent[trace.transverse] * frame.normal[selection]
    if tm:
        return e[..., None] * w, h[..., None] * t + normal[..., None] * n
    return e[..., None] * t - normal[..., None] * n, h[..., None] * w


def _export(group, port):
    from scipy.constants import c

    port.write_diagnostics(group)
    trace, fem = port.trace, port.fem
    group.attrs.update(
        normal_axis=trace.op.axes[trace.axis],
        transverse_axis=trace.op.axes[trace.transverse],
        direction=port.direction,
        plane_m=trace.uv[0, 0, trace.axis],
        port_id=f"port{port.number}",
        tracking="auto",
        verification=port.verification,
    )
    group["mode_indices"], group["frequencies"] = port.indices, port.frequencies
    group["frequencies"].attrs["Units"] = "Hz"
    group["beta_rad_per_m"] = port.beta.T
    group["neff"] = port.beta.T * c / (2 * np.pi * port.frequencies[:, None])
    group["tracking_overlap"], group["power_wave_valid"] = port.overlap.T, port.power_valid.T
    geometry = _xyz(trace, trace.geometry)
    group["geometry_nodes"], group["geometry_barycentric"] = geometry, fem.geometry.nodes
    group["barycentric"] = fem.ref.nodes
    group["sample_coordinates"] = fem.geometry.basis(fem.ref.nodes) @ geometry
    fields = np.asarray([_fields(port, frame) for frame in port.frames])
    for j, family in enumerate("EH"):
        for i, axis in enumerate("xyz"):
            values = group.create_dataset(
                f"fields/{family}{axis}/values",
                data=fields[:, j, ..., i],
                compression="gzip",
                shuffle=True,
            )
            values.attrs.update(
                AxisOrder="anchor,mode,edge,node", Units="V/m" if family == "E" else "A/m"
            )


def _plot(prefix, port):
    from matplotlib import pyplot as plt

    trace = port.trace
    x = port.fem.edges @ port.fem.geometry.basis(port.fem.ref.nodes).T
    frame = port.frames[len(port.frames) // 2]
    e, h = _fields(port, frame)
    for i, mode in enumerate(port.indices):
        fig, panels = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
        for panel, name, field in zip(panels, ("E", "H"), (e, h)):
            for j, axis in enumerate("xyz"):
                if np.any(field[i, ..., j]):
                    panel.plot(x.ravel(), field[i, ..., j].real.ravel(), label=name + axis)
            panel.legend()
            panel.set(
                xlabel="xyz"[trace.op.axes[trace.transverse]] + " (m)",
                ylabel="V/m" if name == "E" else "A/m",
            )
        fig.suptitle(f"Port {port.number}, mode {mode}, {frame.frequency / 1e9:g} GHz")
        fig.savefig(prefix.with_name(f"{prefix.name}_Port{port.number}_Mode{mode}.png"), dpi=150)
        plt.close(fig)
