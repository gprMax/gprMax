"""Element-integrated electric loss on tetrahedral and triangular DG meshes."""

from dataclasses import fields
from types import SimpleNamespace

import numpy as np

from gprMax.grid.coordinates import domain_origin, world_position

from gprMax.ntff.conventions import FORWARD_TRANSFORM_KERNEL, PHASOR_TIME_DEPENDENCE
from gprMax.ntff.frequency_domain import _window
from gprMax.ntff.interface import validate_identifier
from gprMax.sar import (
    SOURCE_NORMALISATION_METADATA,
    AbsorptionReference,
    RadiometryResult,
    SARResult,
    SARSpec,
    _material_loss_conductivity,
    _warn_magnetic_absorption,
    mass_group_label,
)
from gprMax.user_objects import cmds_multiuse as multi
from gprMax.user_objects.cmds_output import NetworkPort, SAR, Radiometry

from .geometry import map_points, mass_matrices
from .plane_wave import PLANE_WAVES
from .point_sources import interval_currents
from .sar_cubes import cubical_averages
from .selected_dft import SelectedDFT
from .study import scaled_waveform


def bind_absorption(op, objects, medium, waves, integration_dt, *, pml_nodes=(), host=None, ab_startup=None):
    """Build independent requests on the same clock as native field receivers."""
    requests = SimpleNamespace(sar_specs=[], radiometry_specs=[])
    for obj in objects:
        if isinstance(obj, (SAR, Radiometry)):
            obj.build(None, requests)
    return [
        ElementAbsorption(op, spec, objects, medium, waves, integration_dt, pml_nodes, host, ab_startup)
        for spec in (*requests.sar_specs, *requests.radiometry_specs)
    ]


class ElementAbsorption(AbsorptionReference):
    """Accumulate electric phasors only for selected physical elements."""

    real_dtype = np.float64
    complex_dtype = np.complex128

    def __init__(self, op, spec, objects, medium, waves, integration_dt, pml_nodes, host, ab_startup=None):
        self.planar = hasattr(op, "components")
        self.is_sar = isinstance(spec, SARSpec)
        self.kind = "sar" if self.is_sar else "radiometry"
        self.op, self.grid_dt = op, medium.dt
        waveforms = {w.ID: w for w in medium.waveforms}
        self._configure_reference(
            **{k: v for k, v in vars(spec).items() if k != "owner"},
            dt=medium.dt,
            iterations=medium.iterations,
            waveform_ids=waveforms,
            planar=self.planar,
        )
        if self.planar and self.averaging_masses:
            raise ValueError("SAR spatial mass averaging requires a 3D model")
        self.cells_per_wavelength, self.limiting_material = op.bulk.wavelength_resolution(
            op, self.frequencies, return_limiting=True
        )
        self.mesh_valid = self.cells_per_wavelength >= self.minimum_wavelength_cells
        if self.spectrum_limit != "nyquist" and not self.mesh_valid.all():
            i = np.flatnonzero(~self.mesh_valid)[0]
            raise ValueError(
                f"DGTD {self.kind} frequency {self.frequencies[i]:g} Hz has only "
                f"{self.cells_per_wavelength[i]:g} polynomial intervals per shortest "
                f"wavelength in {self.limiting_material[i]!r}, requires "
                f"{self.minimum_wavelength_cells:g}. Refine or use spectrum_limit='nyquist' "
                "to retain invalid frequencies with NaN results."
            )
        self._select_elements(op, pml_nodes)
        if self.averaging_masses and host is not None:
            # The subgrid boundary is internal. Only the selected DG tissue
            # contributes, but a cube can extend into untagged host space.
            self.cube_domain = (domain_origin(host), world_position(host, host.size))
        self._bind_reference(objects, waveforms, waves, integration_dt, host, ab_startup)
        self.dft = SelectedDFT(self.indices, self.frequencies, self.grid_dt)
        self.result = None
        self.output = SimpleNamespace(result=None)
        spec.owner._monitor = self.output

    def _select_elements(self, op, pml_nodes):
        if self.planar:
            names = op.mesh.physical_groups
            if names is None:
                names = op.mesh.tri_group
            names = names[: op.physical_count]
            excluded = op.pml_nodes[: op.physical_count].any(axis=1)
            electric = [c for c in op.components if c.startswith("E")]
            axes = ["xyz".index(c[1]) for c in electric]
            stride = 3
        else:
            names = op.volume_names[: op.physical_count]
            excluded = np.isin(np.arange(len(names)), np.asarray(pml_nodes, dtype=int) // op.n)
            axes = [0, 1, 2]
            stride = 6
        registry = np.zeros(len(names), dtype=np.int32)
        for i, tag in enumerate(self.tag_names, 1):
            validate_identifier("DGTD absorption tag", tag)
            selected = names == tag
            if not selected.any():
                raise ValueError(f"Unknown DGTD absorption tag or physical group {tag!r}")
            registry[selected] = i
        self.excluded = int(np.count_nonzero((registry > 0) & excluded))
        self.elements = ids = np.flatnonzero((registry > 0) & ~excluded)
        if not ids.size:
            raise ValueError("DGTD absorption tags contain no physical elements outside PML")
        self.tag_id = registry[ids]
        groups = op.bulk.groups[ids]
        materials = op.bulk.materials
        self.material_id = np.asarray([m.numID for m in materials], dtype=int)[groups]
        if self.is_sar:
            self.density = np.asarray([m.mass_density for m in materials], dtype=float)[groups]
            if not (np.isfinite(self.density) & (self.density > 0)).all():
                raise ValueError(
                    "DGTD SAR requires positive mass density for all selected materials. "
                    "Assign MaterialDensity to each constituent of a directional material."
                )
        _warn_magnetic_absorption(op.bulk, self.material_id, output_kind=self.kind, output_id=self.output_id)
        loss = _material_loss_conductivity(op.bulk, self.material_id, self.frequencies)
        self.sigma = loss[..., None] if loss.ndim == 2 else np.moveaxis(loss[axes], 0, -1)
        # Both planar polarisations store the active electric components first.
        self.ncomponents = len(axes)
        nodes = ids[:, None] * op.n + np.arange(op.n)
        indices = nodes[..., None] * stride + np.arange(self.ncomponents)
        if indices.max() > np.iinfo(np.int32).max:
            raise ValueError("DGTD absorption exceeds the device index range")
        self.indices = indices.ravel().astype(np.int32)

    def _bind_reference(self, objects, waveforms, waves, integration_dt, host, ab_startup):
        if self.port_id is not None:
            validate_identifier("DGTD absorption port", self.port_id)
            return
        self.grid, self.model = host, None
        drives = [
            obj
            for obj in objects
            if isinstance(
                obj,
                (
                    *PLANE_WAVES,
                    multi.HertzianDipole,
                    multi.MagneticDipole,
                    multi.VoltageSource,
                    multi.TransmissionLine,
                    multi.MagneticFrillSource,
                    multi.NetworkExcitation,
                    multi.EigenmodeExcitation,
                ),
            )
            and obj.kwargs.get("waveform_id", obj.kwargs.get("waveform")) == self.waveform_id
            and getattr(obj, "_dgtd_scale", 1.0) != 0
        ]
        if host is not None:
            from .radiation_sources import has_patch_drive

            if has_patch_drive(
                host, waveforms, exclude=getattr(host, "dgtd_region", None),
                waveform_id=self.waveform_id,
            ):
                raise ValueError(
                    f"DGTD {self.kind} waveform {self.waveform_id!r} must identify exactly one "
                    "active source on the monitored region or host, not a sibling DGTD subgrid"
                )
        if not drives and host is not None:
            self._prepare_yee_reference()
            if self._source_time_offset:
                self._source_ticks = 1
            return
        if len(drives) != 1 or (
            host is not None and any(getattr(s, "study_scale", 1.0) != 0 for s, _ in self._yee_bindings())
        ):
            raise ValueError(f"DGTD {self.kind} waveform {self.waveform_id!r} must identify exactly one active source")
        obj = drives[0]
        times = self.grid_dt * np.arange(len(self.window))
        self._source_type = type(obj).__name__
        source_kind = {
            "NetworkExcitation": "RationalNetworkTerminal",
            "EigenmodeExcitation": "EigenmodeSource",
        }.get(self._source_type, self._source_type)
        if isinstance(obj, PLANE_WAVES):
            source_kind = "DiscretePlaneWave"
        self._source_quantity, self._source_units = SOURCE_NORMALISATION_METADATA.get(
            source_kind, ("source_waveform_amplitude", "source-defined")
        )
        # A shared Discretisation converts a Yee input to a DG load. The
        # waveform reference must keep the input units and any study gain.
        if not hasattr(obj, "_dgtd_moment_factor"):
            if isinstance(obj, multi.HertzianDipole):
                self._source_quantity, self._source_units = (
                    ("electric_line_current", "A") if self.planar else ("electric_current_moment", "A m")
                )
            elif self.planar and isinstance(obj, multi.MagneticDipole):
                self._source_quantity, self._source_units = "magnetic_line_current", "V"
        if self.normalisation == "current_moment":
            if not isinstance(obj, multi.HertzianDipole):
                raise ValueError("DGTD current_moment requires a 3D Hertzian dipole")
            self._source_length = getattr(obj, "_dgtd_moment_factor", 1.0)
        if isinstance(obj, PLANE_WAVES):
            plane = [x for x in objects if isinstance(x, PLANE_WAVES)].index(obj)
            if self.normalisation == "incident_flux":
                if getattr(waves[plane], "profile", None) is not None:
                    raise ValueError("DGTD incident_flux requires a homogeneous lossless incident medium")
                self.admittance = 1 / waves[plane].impedance
            self._source_samples = waves[plane].amplitude(times)
            return
        if self.normalisation == "incident_flux":
            raise ValueError("DGTD incident_flux requires a plane-wave source")
        wave = scaled_waveform(obj, waveforms[self.waveform_id], input_units=True)
        if isinstance(obj, multi.EigenmodeExcitation):
            from .modal_drives import drive_signals, group_drives

            drives = group_drives([obj])[int(obj.kwargs["port"])]
            samples = [wave.calculate_value(t, self.grid_dt) for t in times]
            self._source_samples = next(drive_signals(samples, self.grid_dt, [0], np.ones((1, 1)), drives))
            return
        start = obj.kwargs.get("start") or 0.0
        stop = obj.kwargs.get("stop") or np.inf
        # Preserve the usual sample-time waveform for ungated RK sources.
        # A partial gate has support between samples and needs the applied
        # stage integral even during the first RK step.
        gated = obj.kwargs.get("start") is not None or obj.kwargs.get("stop") is not None
        if (gated or integration_dt < self.grid_dt or self.planar) and (
            isinstance(obj, (multi.TransmissionLine, multi.MagneticFrillSource))
            or (isinstance(obj, multi.VoltageSource) and obj.resistance > 0)
            or (isinstance(obj, multi.NetworkExcitation) and any(
                isinstance(port, NetworkPort) and port.terminal_id == obj.terminal_id for port in objects
            ))
        ):
            # The live terminal records the voltage actually applied at every
            # integration step. Its output is available before absorption.write().
            self._applied_group = {
                "VoltageSource": "ports",
                "NetworkExcitation": "ports",
                "TransmissionLine": "tls",
                "MagneticFrillSource": "frills",
            }[self._source_type]
            return
        if (host is not None or ab_startup is not None or gated) and isinstance(
            obj, (multi.HertzianDipole, multi.MagneticDipole)
        ):
            # Each magnetic Verlet kick lasts half the duration of an
            # electric drift. Both evaluate the impulse on the fine clock.
            magnetic_kick = host is not None and isinstance(obj, multi.MagneticDipole)
            step = integration_dt / 2 if magnetic_kick else integration_dt
            startup = len(self.window) if host is None and ab_startup is None else ab_startup or 0
            self._interval_reference(wave, start, stop, integration_dt, step, startup)
            return
        self._source_samples = np.array(
            [wave.calculate_value(t - start, integration_dt) if start <= t <= stop else 0.0 for t in times]
        )

    def _interval_reference(self, wave, start, stop, dt, step, startup):
        """Transform applied currents between the first and last field samples."""
        self._source_dt = step
        self._source_ticks = round(self.grid_dt / step)
        intervals = (len(self.window) - 1) * self._source_ticks
        # A mean belongs at the interval midpoint. Sampling a doubled grid
        # here preserves the physical endpoints of both Hann tapers.
        self._source_time_offset = step / 2
        self._source_window = _window(self.window_name, 2 * intervals + 1, self.real_dtype)[1::2]
        self._source_samples = interval_currents(
            wave, start, stop, dt, intervals, startup, step=step
        )
        if not self._source_samples.any():
            raise ValueError(
                f"DGTD {self.kind} cannot normalise to {self.waveform_id!r}: no nonzero "
                "applied current in the time window. Check the waveform, gate and integration step."
            )

    def _incident_admittance(self):
        if hasattr(self, "admittance"):
            return self.admittance
        return super()._incident_admittance()

    def _port_spectrum(self):
        return self.port_spectrum

    def sample(self, state, index):
        self.dft.sample(state, index, self.window[index])

    def _integrate(self):
        values = self.dft.read()
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite DGTD electric spectrum in absorption output")
        op, ids = self.op, self.elements
        E = values.reshape(len(self.frequencies), len(ids), op.n, self.ncomponents)
        measure = np.empty(len(ids))
        power = np.empty(E.shape[:2])
        # Bound the dense mass-matrix work array even for a large high-order tag.
        chunk = max(1, (1 << 20) // (op.n * op.n))
        for first in range(0, len(ids), chunk):
            block = slice(first, first + chunk)
            cells = ids[block]
            mass = op.mass[cells] if self.planar else mass_matrices(op, cells)
            measure[block] = mass.sum(axis=(1, 2))
            field = E[:, block]
            norm = np.einsum("fkic,fkic->fkc", field.conj(), mass @ field).real
            power[:, block] = 0.5 * (norm * self.sigma[:, block]).sum(axis=-1)
        if self.planar:
            centers = np.zeros((len(ids), 3))
            axis = op.axes[2]
            centers[:, axis] = op.spec.bounds[0][axis]
            centers[:, self.op.axes[:2]] = op.map(np.full((1, 3), 1 / 3))[0][ids, 0]
        else:
            centers = map_points(op, ids, np.full((1, 4), 0.25))[:, 0]
        self.measure, self.centers = measure, centers
        return power / measure, E

    def write(self, root, count):
        if self.port_id is not None:
            from .antenna_power import port_metrics

            self.port_spectrum = port_metrics(
                root,
                SimpleNamespace(port_ids=[self.port_id]),
                self.frequencies,
                floor_db=self.source_floor_db, op=self.op,
            ).port_spectra[0]
        else:
            if hasattr(self, "_applied_group"):
                traces = [
                    port["Vgenerator_applied"]
                    for port in root[self._applied_group].values()
                    if "Vgenerator_applied" in port
                    and port["Vgenerator_applied"].attrs["WaveformID"] == self.waveform_id
                    and port["Vgenerator_applied"].attrs["InputScale"] != 0
                ]
                if len(traces) != 1:
                    raise ValueError(
                        f"DGTD {self.kind} waveform {self.waveform_id!r} requires one applied voltage history"
                    )
                trace = traces[0]
                self._source_dt = trace.attrs["SampleInterval"]
                self._source_time_offset = trace.attrs["TimeSampleOffset"]
                self._source_ticks = round(self.grid_dt / self._source_dt)
                # The field window was fixed before stepping. Preserve its end
                # time even if convergence truncated the recorded interval.
                intervals = (len(self.window) - 1) * self._source_ticks
                self._source_window = _window(self.window_name, 2 * intervals + 1, self.real_dtype)[1::2]
                self._source_samples = trace[:]
            if hasattr(self, "_source_ticks"):
                intervals = (count - 1) * self._source_ticks
                self._source_samples = self._source_samples[:intervals]
                self._source_window = self._source_window[:intervals]
            else:
                self._source_samples = self._source_samples[:count]
                if hasattr(self, "_source_window"):
                    self._source_window = self._source_window[:count]
            self.window = self.window[:count]
        source, db, source_valid, valid, scale, normalising, incident, flux = self._normalisation_data()
        absorbed, electric = self._integrate()
        absorbed *= np.abs(scale[:, None]) ** 2
        absorbed[~valid] = np.nan
        common = dict(
            frequency=self.frequencies,
            cell_indices=self.elements,
            tag_id=self.tag_id,
            material_id=self.material_id,
            source_spectrum=source,
            source_relative_db=db,
            source_valid=source_valid,
            incident_power=incident,
            incident_flux=flux,
            mesh_valid=self.mesh_valid,
            valid=valid,
            cells_per_wavelength=self.cells_per_wavelength,
            limiting_material=self.limiting_material,
            absorbed_power_density=absorbed,
            normalisation_scale=scale,
            normalising_power=normalising,
        )
        if self.is_sar:
            sar = absorbed / self.density
            averages = ()
            if self.averaging_masses:
                averages = cubical_averages(self, electric, scale, valid, absorbed * self.measure)
            self.result = SARResult(**common, density=self.density, sar=sar, spatial_averages=averages)
        else:
            reference = self.target_power or self.target_flux or self.target_amplitude**2
            self.result = RadiometryResult(**common, normalised_absorption_density=absorbed / reference)
        self._write_hdf5(root)
        self.output.result = self.result
        self.dft = None

    def _write_hdf5(self, root):
        result = self.result
        group = root.create_group(f"{self.kind}/{self.output_id}")
        group.attrs.update(
            Discretisation="DGTD",
            Dimensionality=2 if self.planar else 3,
            IntegrationMeasure="per_unit_invariant_length" if self.planar else "volume",
            AbsorbedPowerDensityUnits="W/m3",
            Normalisation=self.normalisation,
            WaveformID=self.waveform_id or "",
            PortID=self.port_id or "",
            Window=self.window_name,
            TargetAmplitude=self.target_amplitude,
            SourceFloorDB=self.source_floor_db,
            CollectionBackend=self.dft.backend,
            PMLCellPolicy="excluded",
            ExcludedPMLCellCount=self.excluded,
            FieldCollocation="DG nodal polynomial integrated with physical mass matrix",
            CellIndexFrame="zero-based triangle index" if self.planar else "zero-based tetrahedron index",
            PhasorAmplitude="peak",
            PhasorTimeDependence=PHASOR_TIME_DEPENDENCE,
            ForwardTransformKernel=FORWARD_TRANSFORM_KERNEL,
            SpectrumLimitMode=self.spectrum_limit_mode,
            MinimumWavelengthCells=self.minimum_wavelength_cells,
            TagNames=np.asarray(self.tag_names, dtype=object),
        )
        self._write_normalisation(group, planar=self.planar, radiometry=not self.is_sar)
        if self.planar:
            group.attrs["InvariantAxis"] = self.op.mode.invariant_axis_name
            group.attrs["Polarisation"] = self.op.mode.polarisation
        if self.is_sar:
            group.attrs.update(Units="W/kg", DensityUnits="kg/m3")
        group["element_center"] = self.centers
        group["element_area" if self.planar else "element_volume"] = self.measure
        for item in fields(result):
            if item.name != "spatial_averages":
                value = getattr(result, item.name)
                group[item.name] = value.astype(object) if value.dtype.kind == "U" else value
        group["element_indices"] = group["cell_indices"]
        catalogue = {int(m.numID): m.ID for m in self.op.bulk.materials}
        group["materials/id"] = np.asarray(list(catalogue), dtype=np.uint32)
        group["materials/name"] = np.asarray(list(catalogue.values()), dtype=object)
        group["material_id"].attrs["Catalogue"] = "materials"
        if self.averaging_masses:
            spatial = group.create_group("spatial_average")
            spatial.attrs.update(
                Algorithm="Two-step cubical averaging by tetrahedron-cube intersection",
                DensityModel="material of each intersected tetrahedron",
                BackgroundPolicy="Only selected tissue contributes mass and power",
                Status="0 invalid, 1 boundary, 2 covered, 3 valid centred cube",
                Orientation="0 no own cube, 1..6 starting face -x,+x,-y,+y,-z,+z, 7 centred",
            )
            for avg in result.spatial_averages:
                item = spatial.create_group(mass_group_label(avg.target_mass))
                item.attrs.update(TargetMass=avg.target_mass, TargetMassUnits="kg")
                for field in fields(avg):
                    if field.name != "target_mass":
                        item[field.name] = getattr(avg, field.name)
                for name in ("position", "peak_position"):
                    item[name].attrs["Units"] = "m"
                item["peak_cell"].attrs["IndexFrame"] = "zero-based row in position"
                item["sar"].attrs["AxisOrder"] = "frequency,position"
        tags = group.create_group("tags")
        for i, name in enumerate(self.tag_names, 1):
            selected = self.tag_id == i
            tag = tags.create_group(name)
            tag.attrs.update(TagID=i, CellCount=int(selected.sum()))
            measure = self.measure[selected]
            power = result.absorbed_power_density[:, selected] @ measure
            power[~result.valid] = np.nan
            tag["absorbed_power_per_length" if self.planar else "absorbed_power"] = power
            if self.planar:
                tag.attrs["AbsorbedPowerPerLengthUnits"] = "W/m"
            else:
                tag.attrs["AbsorbedPowerUnits"] = "W"
            if self.is_sar:
                mass = float(self.density[selected] @ measure)
                if self.planar:
                    tag.attrs.update(MassPerLength=mass, MassPerLengthUnits="kg/m")
                else:
                    tag.attrs.update(Mass=mass, MassUnits="kg")
                tag["mass_average_sar"] = power / mass if mass else np.full_like(power, np.nan)
            else:
                weight = result.normalised_absorption_density[:, selected] @ measure
                weight[~result.valid] = np.nan
                tag["normalised_absorption"] = weight
                tag.attrs["NormalisedAbsorptionUnits"] = group.attrs["IntegratedNormalisedAbsorptionUnits"]
