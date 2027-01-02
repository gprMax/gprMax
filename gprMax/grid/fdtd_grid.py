# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# gprMax is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with gprMax. If not, see <https://www.gnu.org/licenses/>.

import decimal
import itertools
import logging
import sys
from collections import Counter, OrderedDict
from numbers import Integral
from types import SimpleNamespace
from typing import Any, Iterable, List, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
from terminaltables import AsciiTable
from tqdm import tqdm

from gprMax import config
from gprMax.cython.geometry_primitives import (
    build_edge_x,
    build_edge_y,
    build_edge_z,
    build_magnetic_edge_x,
    build_magnetic_edge_y,
    build_magnetic_edge_z,
)
from gprMax.cython.pml_build import pml_average_er_mr
from gprMax.cython.yee_cell_build import build_electric_components, build_magnetic_components
from gprMax.dispersion import spatial_resolution
from gprMax.fractals.fractal_surface import FractalSurface
from gprMax.fractals.fractal_volume import FractalVolume
from gprMax.materials import (
    CrimMixture,
    ListMaterial,
    Material,
    PeplinskiSoil,
    RangeMaterial,
    process_materials,
)
from gprMax.pml import CFS, PML, InternalPMLSpec, print_pml_info
from gprMax.receivers import Rx
from gprMax.sources import (
    DiscretePlaneWave,
    EigenmodeReceiver,
    EigenmodeSource,
    HertzianDipole,
    MagneticDipole,
    MagneticFrillSource,
    Source,
    TransmissionLine,
    VoltageSource,
)
from gprMax.symmetry_boundaries import (
    build_symmetry_boundary_edges,
    build_symmetry_boundary_edges_dispersive,
    build_symmetry_boundary_edges_dispersive_b,
)
from gprMax.utilities.utilities import fft_power, get_terminal_width, round_value
from gprMax.waveforms import Waveform

logger = logging.getLogger(__name__)


def yee_cfl_step(spacing, invariant_axis, speed):
    """Compute the Yee CFL step using the same rounding during preview and solve."""
    inverse_square = sum(1 / h**2 for i, h in enumerate(spacing) if i != invariant_axis)
    dt = 1 / (speed * np.sqrt(inverse_square))
    # Retain the legacy downward rounding so binary conversion cannot raise
    # the time step above the CFL bound.
    places = decimal.getcontext().prec - 1
    quantum = decimal.Decimal("1." + "0" * places)
    return float(decimal.Decimal(dt).quantize(quantum, rounding=decimal.ROUND_FLOOR))


class FDTDGrid:
    """Holds attributes associated with entire grid. A convenient way for
    accessing regularly used parameters.
    """

    IDlookup = {"Ex": 0, "Ey": 1, "Ez": 2, "Hx": 3, "Hy": 4, "Hz": 5}
    is_distributed = False
    pml_type = PML

    def __init__(self):
        self.name = "main_grid"
        self.mem_use = 0

        self.domain_origin = np.zeros(3, dtype=np.float64)
        self.size = np.zeros(3, dtype=np.int64)
        self.dl = np.ones(3, dtype=np.float64)
        self.dt = 0.0

        self.iterations = 0  # Total number of iterations
        self.timewindow = 0.0

        self.srcsteps = np.zeros(3, dtype=np.int32)
        self.rxsteps = np.zeros(3, dtype=np.int32)

        # Field Arrays
        self.Ex: npt.NDArray[np.float32]
        self.Ey: npt.NDArray[np.float32]
        self.Ez: npt.NDArray[np.float32]
        self.Hx: npt.NDArray[np.float32]
        self.Hy: npt.NDArray[np.float32]
        self.Hz: npt.NDArray[np.float32]

        # Dispersive Arrays
        self.Tx: npt.NDArray[np.float32]
        self.Ty: npt.NDArray[np.float32]
        self.Tz: npt.NDArray[np.float32]

        # Dispersion requirements are local to this grid. ModelConfig retains
        # a model-wide summary for reporting/backwards compatibility, but
        # allocation and update dispatch must use these values so a
        # dispersive subgrid does not force dense pole state onto an otherwise
        # non-dispersive main grid.
        self.maxpoles = 0
        self.dispersivedtype = None
        self.dispersiveCdtype = None
        self.drudelorentz = False
        self.crealfunc = None

        # Geometry Arrays
        self.solid: npt.NDArray[np.uint32]
        self.rigidE: npt.NDArray[np.int8]
        self.rigidH: npt.NDArray[np.int8]
        self.ID: npt.NDArray[np.uint32]
        # Optional cell-centred semantic metadata. It is independent of
        # material IDs and deliberately remains on the host.
        self.geometry_tag_registry = None
        self.geometry_tag_map = None

        # Update Coefficient Arrays
        self.updatecoeffsE: npt.NDArray[np.float32]
        self.updatecoeffsH: npt.NDArray[np.float32]
        self.updatecoeffsdispersive: npt.NDArray[np.float32]

        # PML parameters - set some defaults to use if not user provided
        self.pmls = {}
        self.pmls["formulation"] = "HORIPML"
        self.pmls["global_formulation_set"] = False
        self.pmls["cfs"] = []
        self.pmls["profiles"] = OrderedDict()
        self.pmls["slabs"] = []
        self.pmls["internal_specs"] = []
        self.pmls["internal_registry"] = OrderedDict()
        # Ordered dictionary required so *updating* the PMLs always follows the
        # same order (the order for *building* PMLs does not matter). The order
        # itself does not matter, however, if must be the same from model to
        # model otherwise the numerical precision from adding the PML
        # corrections will be different.
        self.pmls["thickness"] = OrderedDict()
        self.set_pml_thickness(10)

        # PEC/PMC symmetry boundaries, keyed by domain face. Edge dispatch
        # is resolved once after geometry and material IDs are finalised.
        self.symmetry_boundaries: dict = {}
        # Faces with a declared #symmetry_boundary, recorded by Scene before
        # the single-use commands are built: SymmetryBoundary disables the
        # PML on its face, but it is a grid object built after the single-use
        # phase, so #pml_cells validation must see the declaration here.
        self.requested_symmetry_boundaries: dict = {}
        self.symmetry_boundary_edges: list = []
        self.symmetry_boundary_edges_dispersive: list = []
        self.symmetry_boundary_edges_dispersive_b: list = []

        # Materials used by this grid
        self.materials: List[Material] = []
        self.mixingmodels: List[Union[PeplinskiSoil, RangeMaterial, ListMaterial, CrimMixture]] = []
        self.fractalvolumes: List[FractalVolume] = []
        # Thin-wire geometry is registered while parsing the scene, then
        # applied after normal Yee-component averaging has resolved the
        # actual background material of every affected H component.
        self.thinwires: list = []

        # Sources and receivers contained inside this grid
        self.waveforms: List[Waveform] = []
        self.voltagesources: List[VoltageSource] = []
        self.hertziandipoles: List[HertzianDipole] = []
        self.magneticdipoles: List[MagneticDipole] = []
        self.transmissionlines: List[TransmissionLine] = []
        self.magneticfrillsources: List[MagneticFrillSource] = []
        self.magneticfrill_specs = []
        # Rational lumped networks are sparse terminal devices rather than
        # sources or mesh materials. Definitions are reusable; each terminal
        # owns only the states associated with its selected electric edge.
        self.rationalnetworkmodels = {}
        self.networkterminals = []
        # Surface impedances are sparse boundary devices. Geometry objects
        # write private marker material IDs into ``solid``; the final grid
        # build compiles those markers into boundary E edges and void volume
        # components after all ordinary geometry has been resolved.
        self.surface_impedance_models = {}
        self.impedance_marker_models = {}
        self.impedance_sheets = {}
        self.impedance_surfaces = None
        self.split_outputs = None
        self.split_output_host_bytes = 0
        self.split_output_device_bytes = 0
        # MPI ranks parse the same scene but instantiate a point terminal only
        # on its owning rank. These replicated definitions let later
        # excitation/output commands validate and bind by terminal ID on every
        # rank without duplicating the active edge device.
        self.networkterminal_specs = {}
        self.networkexcitation_specs = {}
        self.discreteplanewaves: List[DiscretePlaneWave] = []
        self.eigenmodeband = None
        self.eigenmodeportdefs = {}
        # User-level modal drives. A physical port is still represented by one
        # runtime owner/monitor even when several modes or ports are driven.
        self.eigenmodeexcitations = []
        # Retained as the single-excitation alias used by EigenmodeStudy.
        self.eigenmodeexcitation = None
        self.eigenmodesources: List[EigenmodeSource] = []
        self.eigenmodereceivers: List[EigenmodeReceiver] = []
        self.eigenmodeports = []
        self.virtual_waveguide_specs = {}
        self.virtual_waveguides = []
        self._matched_apertures = set()
        self.rxs: List[Rx] = []
        # Replicated on all MPI ranks, including declarations owned elsewhere.
        # Separate from runtime pages and private, source-owned port samplers.
        self.receiver_definitions = []
        self.port_monitors = []  # Source-bound S-parameter/impedance outputs
        self.sar_specs = []  # Deferred tagged-cell SAR output definitions
        self.radiometry_specs = []  # Deferred density-independent absorption outputs
        # Shared sparse absorbed-power monitors for SAR and radiometry. They
        # stay on the host except for the requested field DFT accumulators.
        self.sar_monitors = []
        # Every MPI rank parses the same output commands, so this replicated
        # registry allocates globally consistent automatic port IDs before a
        # point object is reduced to its single owning rank.
        self.mpi_port_output_ids = []
        self.mpi_port_output_owners = {}
        self.snapshots = []  # List[Snapshot]
        self.ntff_monitors = []  # Time- and frequency-domain NTFF monitors
        # Reusable NTFF surface definitions are registered by user objects,
        # then compiled for the requested formulations after Yee material IDs
        # have been constructed.
        self.ntff_surface_specs = {}
        self.ntff_layered_background_specs = {}
        self.ksir_transform_specs = {}
        self.ntff_transform_specs = {}
        self.ntff_layered_transform_specs = {}
        self.ntff_layered_time_transform_specs = {}
        self.ksir_time_requests = []
        self.ksir_frequency_requests = []
        self.ksir_far_field_requests = []
        self.ntff_far_field_requests = []
        self.ntff_time_far_field_requests = []
        self.ksir_antenna_port_specs = {}
        self.ntff_antenna_port_specs = {}
        self.ksir_request_owners = {}
        self.ksir_transform_owners = {}
        self.ntff_request_owners = {}
        self.ntff_transform_owners = {}
        self.ntff_layered_transform_owners = {}
        self.ntff_layered_time_transform_owners = {}
        self.ntff_output_writers = []

        self.averagevolumeobjects = True

    @property
    def nx(self) -> int:
        return self.size[0]

    @nx.setter
    def nx(self, value: int):
        self.size[0] = value

    @property
    def ny(self) -> int:
        return self.size[1]

    @ny.setter
    def ny(self, value: int):
        self.size[1] = value

    @property
    def nz(self) -> int:
        return self.size[2]

    @nz.setter
    def nz(self, value: int):
        self.size[2] = value

    @property
    def dx(self) -> float:
        return self.dl[0]

    @dx.setter
    def dx(self, value: float):
        self.dl[0] = value

    @property
    def dy(self) -> float:
        return self.dl[1]

    @dy.setter
    def dy(self, value: float):
        self.dl[1] = value

    @property
    def dz(self) -> float:
        return self.dl[2]

    @dz.setter
    def dz(self, value: float):
        self.dl[2] = value

    def set_pml_thickness(self, thickness: Union[int, Tuple[int, int, int, int, int, int]]):
        if isinstance(thickness, (bool, str, bytes)):
            raise ValueError("PML thickness requires integer cell counts")
        if isinstance(thickness, Integral):
            thickness_values = (int(thickness),)
        else:
            try:
                thickness_values = tuple(thickness)
            except TypeError as exc:
                raise ValueError(
                    "PML thickness requires either one or six integer cell counts"
                ) from exc

        if len(thickness_values) not in (1, 6):
            raise ValueError("PML thickness requires either one or six parameter(s)")
        if any(isinstance(t, bool) or not isinstance(t, Integral) for t in thickness_values):
            raise ValueError("PML thickness requires integer cell counts")
        thickness_values = tuple(int(t) for t in thickness_values)

        # A negative thickness is not rejected without this check -
        # _build_pmls() only constructs a slab when `thickness > 0`, so a
        # negative value would silently behave like 0 (no PML on that face)
        # instead of raising an error for a nonsensical request.
        if any(t < 0 for t in thickness_values):
            raise ValueError("PML thickness requires the thickness to be zero or greater")

        if len(thickness_values) == 1:
            for key in PML.boundaryIDs:
                self.pmls["thickness"][key] = thickness_values[0]
        else:
            self.pmls["thickness"]["x0"] = thickness_values[0]
            self.pmls["thickness"]["y0"] = thickness_values[1]
            self.pmls["thickness"]["z0"] = thickness_values[2]
            self.pmls["thickness"]["xmax"] = thickness_values[3]
            self.pmls["thickness"]["ymax"] = thickness_values[4]
            self.pmls["thickness"]["zmax"] = thickness_values[5]

    def add_fractal_volume(
        self,
        xs: int,
        xf: int,
        ys: int,
        yf: int,
        zs: int,
        zf: int,
        frac_dim: float,
        seed: Optional[int],
    ) -> FractalVolume:
        volume = FractalVolume(xs, xf, ys, yf, zs, zf, frac_dim, seed)
        self.fractalvolumes.append(volume)
        return volume

    def create_fractal_surface(
        self,
        xs: int,
        xf: int,
        ys: int,
        yf: int,
        zs: int,
        zf: int,
        frac_dim: float,
        seed: Optional[int],
    ) -> FractalSurface:
        return FractalSurface(xs, xf, ys, yf, zs, zf, frac_dim, seed)

    def add_source(self, source: Source):
        if isinstance(source, VoltageSource):
            self.voltagesources.append(source)
        elif isinstance(source, HertzianDipole):
            self.hertziandipoles.append(source)
        elif isinstance(source, MagneticDipole):
            self.magneticdipoles.append(source)
        elif isinstance(source, TransmissionLine):
            self.transmissionlines.append(source)
        elif isinstance(source, MagneticFrillSource):
            self.magneticfrillsources.append(source)
        elif isinstance(source, DiscretePlaneWave):
            self.discreteplanewaves.append(source)
        elif isinstance(source, EigenmodeSource):
            self.eigenmodesources.append(source)
        else:
            raise TypeError(f"Source of type '{type(source)}' is unknown to gprMax")

    def register_receiver(self, name, outputs, study_id=None):
        """Allocate a per-grid public ordinal BEFORE ownership filtering.

        Positions deliberately do not participate: a declared receiver may
        move between scan runs. Names remain labels, not ordering keys.
        """
        index = len(self.receiver_definitions)
        self.receiver_definitions.append((name, sorted(outputs), study_id))
        return index

    def add_receiver(self, receiver: Rx):
        # Also used by MPI migration: never allocate/reassign an ordinal here.
        self.rxs.append(receiver)

    def build(self) -> None:
        """Build the grid."""

        # Set default CFS parameter for PMLs if not user provided
        if not self.pmls["cfs"]:
            self.pmls["cfs"] = [CFS()]
        logger.info(print_pml_info(self))
        if not all(value == 0 for value in self.pmls["thickness"].values()):
            self._validate_pml_thickness()
        if self.pmls["internal_specs"] or not all(
            value == 0 for value in self.pmls["thickness"].values()
        ):
            self._build_pmls()
        for snapshot in self.snapshots:  # TODO: Remove if implement parallel build
            snapshot.initialise_snapfields()
        if self.averagevolumeobjects:
            self._build_components()
        if any(spec.matched for spec in self.virtual_waveguide_specs.values()):
            from gprMax.matched_aperture import prepare_matched_apertures

            self._resolve_eigenmode_planes()
            prepare_matched_apertures(self, electric=not getattr(self, "_matched_electric_built", False))
        self._build_thin_wires()
        self._warn_legacy_pmc_geometry()
        self._2d_mode_grid_update()
        self._terminate_pmls_with_pec()
        self._validate_internal_pmls()
        self._build_symmetry_boundaries()
        from gprMax.terminal_geometry import validate_terminal_edges

        validate_terminal_edges(self)
        self._create_voltage_source_materials()
        self._build_impedance_surfaces()
        self.initialise_field_arrays()
        self.initialise_std_update_coeff_arrays()
        if self.maxpoles > 0:
            self.initialise_dispersive_arrays()
            self.initialise_dispersive_update_coeff_array()

        self._build_materials()
        self._apply_thin_wire_update_coefficients()
        self._DPW__source_grid_init()
        self._eigenmode_port_grid_init()

    def _warn_legacy_pmc_geometry(self) -> None:
        """Report user PMC geometry before synthetic TE constraints are installed."""
        if getattr(self, "_legacy_pmc_checked", False):
            return
        self._legacy_pmc_checked = True
        candidates = [m for m in self.materials if m.is_pmc]
        if not candidates:
            return

        def used(numid):
            # Bound temporary storage to one plane; sorting the complete ID
            # volume just to report a warning can be expensive on large grids.
            return any(np.any(plane == numid) for plane in self.solid) or any(
                np.any(plane == numid) for component in self.ID for plane in component
            )

        names = sorted(m.ID for m in candidates if used(m.numID))
        if names:
            logger.warning(
                f"Legacy PMC volume geometry in grid {self.name}: {', '.join(names)}. "
                "Its magnetic-field constraints can displace a flat wall's effective "
                "reflection plane by half a cell. For exact PMC at the voxel face, use "
                "SurfaceImpedance(id='wall', resistance=float('inf')) and assign 'wall' "
                "to the volume, or #surface_impedance: wall resistance inf. "
                "SIBC solver and geometry restrictions apply."
            )

    def _build_impedance_surfaces(self) -> None:
        """Compile private impedance-volume markers into sparse Yee records."""

        if not self.impedance_marker_models:
            return
        from gprMax.impedance_surfaces import compile_impedance_surfaces

        compile_impedance_surfaces(self)

    def _validate_pml_thickness(self) -> None:
        """Check that opposing PML slabs do not overlap.

        ``PMLThickness.build()`` performs this check when the user supplies
        ``#pml_cells`` explicitly. Grids otherwise retain their default
        10-cell PML on every side, so small domains previously reached grid
        construction without an equivalent check. Running it here covers
        both explicit and default thicknesses.
        """
        thickness = self.pmls["thickness"]
        if (
            thickness["x0"] + thickness["xmax"] >= self.nx
            or thickness["y0"] + thickness["ymax"] >= self.ny
            or thickness["z0"] + thickness["zmax"] >= self.nz
        ):
            raise ValueError("PML has too many cells for the domain size")

    def _build_pmls(self) -> None:
        """Construct and calculate material properties of the PMLs."""

        pbar = tqdm(
            total=(
                sum(1 for value in self.pmls["thickness"].values() if value > 0)
                + len(self.pmls["internal_specs"])
            ),
            desc=f"Building PML boundaries [{self.name}]",
            ncols=get_terminal_width() - 1,
            file=sys.stdout,
            disable=not config.sim_config.general["progressbars"],
        )
        for pml_id, thickness in self.pmls["thickness"].items():
            if thickness > 0:
                pml = self._construct_pml(pml_id, thickness)
                averageer, averagemr = self._calculate_average_pml_material_properties(pml)
                logger.debug(
                    f"PML {pml.ID}: Average permittivity = {averageer}, Average permeability ="
                    f" {averagemr}"
                )
                pml.calculate_update_coeffs(averageer, averagemr)
                self.pmls["slabs"].append(pml)
                pbar.update()

        for spec in self.pmls["internal_specs"]:
            pml = self._construct_internal_pml(spec)
            averageer, averagemr = self._calculate_average_pml_material_properties(pml)
            logger.debug(
                f"Internal PML {pml.ID}: Average permittivity = {averageer}, "
                f"Average permeability = {averagemr}"
            )
            pml.calculate_update_coeffs(averageer, averagemr)
            self.pmls["slabs"].append(pml)
            pbar.update()
        pbar.close()

    def _new_pml(self, **kwargs) -> PML:
        """Construct a backend-specific PML and perform backend setup."""
        return self._prepare_pml(self.pml_type(self, **kwargs))

    def _prepare_pml(self, pml: PML) -> PML:
        """Backend hook called after a PML instance has been constructed."""
        return pml

    def _construct_pml(self, pml_ID: str, thickness: int) -> PML:
        """Build PML instance of the specified ID, thickness and type.

        Constructs a PML of the specified type and thickness. Properties
        of the PML are set based on the provided identifier.

        Args:
            pml_ID: Identifier of PML slab.
            thickness: Thickness of PML slab in cells.
            pml_type: PML class to construct.
        """
        if pml_ID == "x0":
            pml = self._new_pml(
                ID=pml_ID,
                direction="xminus",
                xs=0,
                xf=thickness,
                ys=0,
                yf=self.ny,
                zs=0,
                zf=self.nz,
            )
        elif pml_ID == "xmax":
            pml = self._new_pml(
                ID=pml_ID,
                direction="xplus",
                xs=self.nx - thickness,
                xf=self.nx,
                ys=0,
                yf=self.ny,
                zs=0,
                zf=self.nz,
            )
        elif pml_ID == "y0":
            pml = self._new_pml(
                ID=pml_ID,
                direction="yminus",
                xs=0,
                xf=self.nx,
                ys=0,
                yf=thickness,
                zs=0,
                zf=self.nz,
            )
        elif pml_ID == "ymax":
            pml = self._new_pml(
                ID=pml_ID,
                direction="yplus",
                xs=0,
                xf=self.nx,
                ys=self.ny - thickness,
                yf=self.ny,
                zs=0,
                zf=self.nz,
            )
        elif pml_ID == "z0":
            pml = self._new_pml(
                ID=pml_ID,
                direction="zminus",
                xs=0,
                xf=self.nx,
                ys=0,
                yf=self.ny,
                zs=0,
                zf=thickness,
            )
        elif pml_ID == "zmax":
            pml = self._new_pml(
                ID=pml_ID,
                direction="zplus",
                xs=0,
                xf=self.nx,
                ys=0,
                yf=self.ny,
                zs=self.nz - thickness,
                zf=self.nz,
            )
        else:
            raise ValueError(f"Unknown PML ID '{pml_ID}'")

        return pml

    def _construct_internal_pml(self, spec: InternalPMLSpec) -> PML:
        """Construct a user-positioned one-axis PML slab."""
        formulation, cfs = self._resolve_internal_pml_profile(spec)
        return self._new_pml(
            ID=spec.ID,
            direction=spec.direction,
            xs=spec.xs,
            xf=spec.xf,
            ys=spec.ys,
            yf=spec.yf,
            zs=spec.zs,
            zf=spec.zf,
            internal=True,
            maximum_face=spec.maximum_face,
            formulation=formulation,
            cfs=cfs,
            profile_id=spec.profile_id,
        )

    def _resolve_internal_pml_profile(self, spec: InternalPMLSpec):
        """Resolve a slab's reusable recipe without mutating global settings."""
        if spec.profile_id is None:
            return self.pmls["formulation"], self.pmls["cfs"]
        try:
            profile = self.pmls["profiles"][spec.profile_id]
        except KeyError as exc:
            raise ValueError(
                f"Internal PML slab '{spec.ID}' refers to unknown profile '{spec.profile_id}'."
            ) from exc
        if profile["formulation"] is None:
            raise ValueError(
                f"PML profile '{spec.profile_id}' has CFS parameters but no formulation."
            )
        return profile["formulation"], profile["cfs"] or [CFS()]

    def _calculate_average_pml_material_properties(self, pml: PML) -> Tuple[float, float]:
        """Calculate average material properties for the provided PML.

        Args:
            pml: PML to calculate the properties of.

        Returns:
            averageer, averagemr: Average permittivity and permeability
                in the PML slab.
        """
        # Arrays to hold values of permittivity and permeability (avoids accessing
        # Material class in Cython.)
        ers = np.zeros(len(self.materials))
        mrs = np.zeros(len(self.materials))

        for i, m in enumerate(self.materials):
            ers[i] = m.er
            mrs[i] = m.mr

        if pml.internal:
            # Sample the zero-loss entrance plane, not the high-stretch end.
            # A portable slab is required to be a longitudinal extrusion, so
            # this plane represents the material cross-section throughout it.
            if pml.direction == "xminus":
                solid = self.solid[pml.xf - 1, pml.ys : pml.yf, pml.zs : pml.zf]
            elif pml.direction == "xplus":
                solid = self.solid[pml.xs, pml.ys : pml.yf, pml.zs : pml.zf]
            elif pml.direction == "yminus":
                solid = self.solid[pml.xs : pml.xf, pml.yf - 1, pml.zs : pml.zf]
            elif pml.direction == "yplus":
                solid = self.solid[pml.xs : pml.xf, pml.ys, pml.zs : pml.zf]
            elif pml.direction == "zminus":
                solid = self.solid[pml.xs : pml.xf, pml.ys : pml.yf, pml.zf - 1]
            elif pml.direction == "zplus":
                solid = self.solid[pml.xs : pml.xf, pml.ys : pml.yf, pml.zs]
            else:
                raise ValueError(f"Unknown PML direction '{pml.direction}'")
            n1, n2 = solid.shape
        elif pml.ID[0] == "x":
            n1 = self.ny
            n2 = self.nz
            # Sample the zero-loss entrance plane, not the high-stretch end.
            solid = self.solid[pml.xs, :, :]
            if pml.direction == "xminus":
                solid = self.solid[pml.xf - 1, :, :]
        elif pml.ID[0] == "y":
            n1 = self.nx
            n2 = self.nz
            # Sample the zero-loss entrance plane, not the high-stretch end.
            solid = self.solid[:, pml.ys, :]
            if pml.direction == "yminus":
                solid = self.solid[:, pml.yf - 1, :]
        elif pml.ID[0] == "z":
            n1 = self.nx
            n2 = self.ny
            # Sample the zero-loss entrance plane, not the high-stretch end.
            solid = self.solid[:, :, pml.zs]
            if pml.direction == "zminus":
                solid = self.solid[:, :, pml.zf - 1]
        else:
            raise ValueError(f"Unknown PML ID '{pml.ID}'")

        return pml_average_er_mr(n1, n2, config.get_model_config().ompthreads, solid, ers, mrs)

    def _build_components(self) -> None:
        """Build electric and magnetic components of the grid.

        Set the material properties (stored in the ID array) for every
        edge of every Yee cell.
        """
        pbar = tqdm(
            total=2,
            desc=f"Building Yee cells [{self.name}]",
            ncols=get_terminal_width() - 1,
            file=sys.stdout,
            disable=not config.sim_config.general["progressbars"],
        )
        if not getattr(self, "_electric_components_built", False):
            build_electric_components(self.solid, self.rigidE, self.ID, self)
            self._electric_components_built = True
        pbar.update()
        harmonic = config.get_model_config().magnetic_averaging_mode == "harmonic"
        build_magnetic_components(self.solid, self.rigidH, self.ID, self, harmonic)
        pbar.update()
        pbar.close()

    def prepare_electric_components(self) -> None:
        """Resolve electric material IDs before dispersive memory checks.

        Debye interface averaging may produce a compound with more poles than
        any individual material. The dense dispersive state arrays use the
        model-wide maximum pole count, so these compounds must be known before
        memory requirements are estimated. The normal grid build recognises
        the flag and does not repeat this work.
        """

        if self.averagevolumeobjects and not getattr(self, "_electric_components_built", False):
            build_electric_components(self.solid, self.rigidE, self.ID, self)
            self._electric_components_built = True
            if any(spec.matched for spec in self.virtual_waveguide_specs.values()):
                from gprMax.matched_aperture import prepare_matched_apertures

                self._resolve_eigenmode_planes()
                prepare_matched_apertures(self, magnetic=False)
                self._matched_electric_built = True

    def _thin_wire_material(
        self,
        wire,
        background: Material,
        *,
        role: str,
        radial_axis: Optional[str] = None,
    ) -> Material:
        """Return a reusable wire material for one Yee-component role.

        ``se = inf`` makes the material a PEC when assigned to the wire's E
        edge. A separate material row is used for each of the two surrounding
        H-component orientations because the Mäkinen projection factor is
        orientation dependent on a rectangular mesh. Magnetic properties are
        copied from the already-resolved H background.
        """

        if getattr(background, "thin_wire_axis", None) is not None:
            same_wire = (
                background.thin_wire_axis == wire.wire_axis
                and background.thin_wire_radius == wire.radius
                and background.thin_wire_role == role
                and background.thin_wire_radial_axis == radial_axis
            )
            if same_wire:
                return background
            raise ValueError(
                "Thin-wire magnetic stencils overlap with different axes or radii; "
                "sub-cell wire junctions are not yet supported."
            )

        cache = getattr(self, "_thin_wire_material_cache", None)
        if cache is None:
            cache = {}
            self._thin_wire_material_cache = cache

        key = (
            wire.wire_axis,
            float(wire.radius),
            role,
            radial_axis,
            int(background.numID),
        )
        material = cache.get(key)
        if material is not None:
            return material

        material_id = (
            f"thin_wire_{wire.wire_axis}_{wire.radius:.12g}_{role}_bg" f"{background.numID}"
        )
        material = Material(len(self.materials), material_id)
        material.type = "thin-wire"
        material.averagable = False
        material.er = background.er
        material.se = float("inf")
        material.mr = background.mr
        material.sm = background.sm
        material.thin_wire_axis = wire.wire_axis
        material.thin_wire_radius = float(wire.radius)
        material.thin_wire_role = role
        material.thin_wire_radial_axis = radial_axis
        material.thin_wire_background_numID = int(background.numID)
        material.thin_wire_background_ID = background.ID
        self.materials.append(material)
        cache[key] = material
        return material

    @staticmethod
    def _thin_wire_h_radial_axis(wire_axis: str, component_h: str) -> str:
        """Return the radial derivative direction represented by an H edge."""

        h_axis = component_h[1].lower()
        return next(axis for axis in "xyz" if axis not in (wire_axis, h_axis))

    def _thin_wire_h_targets(self, axis: str, i: int, j: int, k: int):
        """Yield active H components surrounding one thin-wire E edge."""

        targets = {
            "x": (
                ("Hy", i, j, k - 1),
                ("Hy", i, j, k),
                ("Hz", i, j - 1, k),
                ("Hz", i, j, k),
            ),
            "y": (
                ("Hx", i, j, k - 1),
                ("Hx", i, j, k),
                ("Hz", i - 1, j, k),
                ("Hz", i, j, k),
            ),
            "z": (
                ("Hy", i - 1, j, k),
                ("Hy", i, j, k),
                ("Hx", i, j - 1, k),
                ("Hx", i, j, k),
            ),
        }[axis]
        active_ranges = {
            "Hx": ((0, self.nx + 1), (0, self.ny), (0, self.nz)),
            "Hy": ((0, self.nx), (0, self.ny + 1), (0, self.nz)),
            "Hz": ((0, self.nx), (0, self.ny), (0, self.nz + 1)),
        }

        for component, x, y, z in targets:
            ranges = active_ranges[component]
            if all(low <= value < high for value, (low, high) in zip((x, y, z), ranges)):
                yield component, x, y, z

    def _validate_thin_wire_transverse_boundaries(self, wire) -> None:
        """Require PMC symmetry when a wire lies on a transverse wall."""

        axis_index = "xyz".index(wire.wire_axis)
        for index, axis in enumerate("xyz"):
            if index == axis_index:
                continue
            coordinate = int(wire.start[index])
            if coordinate == 0:
                face = f"{axis}0"
            elif coordinate == int(self.size[index]):
                face = f"{axis}max"
            else:
                continue
            if self.symmetry_boundaries.get(face) != "pmc":
                raise ValueError(
                    f"{wire} lies on transverse domain face {face}; a thin wire "
                    "can lie on a transverse wall only when that face is declared "
                    "as a PMC symmetry boundary."
                )

    def _build_thin_wires(self) -> None:
        """Apply registered thin wires after ordinary component averaging."""

        if not self.thinwires:
            return
        if hasattr(self, "comm"):
            self._build_thin_wires_mpi()
            return

        electric_builders = {"x": build_edge_x, "y": build_edge_y, "z": build_edge_z}
        magnetic_builders = {
            "Hx": build_magnetic_edge_x,
            "Hy": build_magnetic_edge_y,
            "Hz": build_magnetic_edge_z,
        }
        electric_components = {"x": "Ex", "y": "Ey", "z": "Ez"}
        occupied_e = {}
        occupied_h = {}

        for wire in self.thinwires:
            self._validate_thin_wire_transverse_boundaries(wire)
            component_e = electric_components[wire.wire_axis]
            component_e_index = self.IDlookup[component_e]

            for i, j, k in wire.cells():
                if self.within_pml(np.array((i, j, k), dtype=np.int32)):
                    raise ValueError(
                        f"{wire} enters a PML at grid position {(i, j, k)}; "
                        "thin wires inside PML regions are not supported."
                    )

                e_key = (component_e, i, j, k)
                previous_e = occupied_e.get(e_key)
                signature = (wire.wire_axis, wire.radius)
                if previous_e is not None and previous_e != signature:
                    raise ValueError(
                        "Thin-wire electric edges overlap with different axes or radii."
                    )
                occupied_e[e_key] = signature

                h_targets = list(self._thin_wire_h_targets(wire.wire_axis, i, j, k))
                if any(
                    self.within_pml(np.array((x, y, z), dtype=np.int32)) for _, x, y, z in h_targets
                ):
                    raise ValueError(
                        f"{wire} has a surrounding magnetic component inside a PML "
                        f"at grid position {(i, j, k)}; thin-wire stencils cannot "
                        "touch PML regions."
                    )

                background_e = self.materials[int(self.ID[component_e_index, i, j, k])]
                material_e = self._thin_wire_material(wire, background_e, role=component_e)
                electric_builders[wire.wire_axis](
                    i, j, k, material_e.numID, self.rigidE, self.rigidH, self.ID
                )

                for component_h, x, y, z in h_targets:
                    h_key = (component_h, x, y, z)
                    previous_h = occupied_h.get(h_key)
                    if previous_h is not None and previous_h != signature:
                        raise ValueError(
                            "Thin-wire magnetic stencils overlap with different "
                            "axes or radii; sub-cell wire junctions are not yet supported."
                        )
                    occupied_h[h_key] = signature

                    component_h_index = self.IDlookup[component_h]
                    background_h = self.materials[int(self.ID[component_h_index, x, y, z])]
                    if background_h.ID == "pmc" or background_h.sm == float("inf"):
                        raise ValueError(
                            f"{wire} has a PMC magnetic component in its surrounding "
                            f"stencil at {(x, y, z)}."
                        )
                    radial_axis = self._thin_wire_h_radial_axis(wire.wire_axis, component_h)
                    material_h = self._thin_wire_material(
                        wire,
                        background_h,
                        role=component_h,
                        radial_axis=radial_axis,
                    )
                    magnetic_builders[component_h](x, y, z, material_h.numID, self.rigidH, self.ID)

    def _build_thin_wires_mpi(self) -> None:
        """Build globally registered thin-wire components on their owning ranks."""

        electric_builders = {"x": build_edge_x, "y": build_edge_y, "z": build_edge_z}
        magnetic_builders = {
            "Hx": build_magnetic_edge_x,
            "Hy": build_magnetic_edge_y,
            "Hz": build_magnetic_edge_z,
        }
        electric_components = {"x": "Ex", "y": "Ey", "z": "Ez"}
        occupied_e = {}
        occupied_h = {}
        global_size = np.asarray(self.global_size, dtype=np.int32)

        def owned_local(global_coord):
            local = self.global_to_local_coordinate(np.asarray(global_coord, dtype=np.int32))
            return local if self.within_bounds(local) else None

        def global_h_targets(axis, i, j, k):
            targets = {
                "x": (("Hy", i, j, k - 1), ("Hy", i, j, k), ("Hz", i, j - 1, k), ("Hz", i, j, k)),
                "y": (("Hx", i, j, k - 1), ("Hx", i, j, k), ("Hz", i - 1, j, k), ("Hz", i, j, k)),
                "z": (("Hy", i - 1, j, k), ("Hy", i, j, k), ("Hx", i, j - 1, k), ("Hx", i, j, k)),
            }[axis]
            nx, ny, nz = (int(value) for value in global_size)
            active_ranges = {
                "Hx": ((0, nx + 1), (0, ny), (0, nz)),
                "Hy": ((0, nx), (0, ny + 1), (0, nz)),
                "Hz": ((0, nx), (0, ny), (0, nz + 1)),
            }
            for component, x, y, z in targets:
                ranges = active_ranges[component]
                if all(low <= value < high for value, (low, high) in zip((x, y, z), ranges)):
                    yield component, (x, y, z)

        for wire in self.thinwires:
            start = np.asarray(wire.global_start, dtype=np.int32)
            stop = np.asarray(wire.global_stop, dtype=np.int32)
            axis_index = "xyz".index(wire.wire_axis)
            for index, axis in enumerate("xyz"):
                if index == axis_index:
                    continue
                coordinate = int(start[index])
                if coordinate == 0:
                    face = f"{axis}0"
                elif coordinate == int(global_size[index]):
                    face = f"{axis}max"
                else:
                    continue
                if self.symmetry_boundaries.get(face) != "pmc":
                    raise ValueError(
                        f"{wire} lies on transverse global domain face {face}; "
                        "a thin wire can lie on a transverse wall only when "
                        "that face is declared as a PMC symmetry boundary."
                    )

            component_e = electric_components[wire.wire_axis]
            component_e_index = self.IDlookup[component_e]
            signature = (wire.wire_axis, wire.radius)
            for position in range(int(start[axis_index]), int(stop[axis_index])):
                global_e = start.copy()
                global_e[axis_index] = position

                local_e = owned_local(global_e)
                if local_e is not None:
                    i, j, k = (int(value) for value in local_e)
                    if self.within_pml(local_e):
                        raise ValueError(
                            f"{wire} enters a PML at global grid position "
                            f"{tuple(int(value) for value in global_e)}."
                        )
                    e_key = (component_e, i, j, k)
                    previous_e = occupied_e.get(e_key)
                    if previous_e is not None and previous_e != signature:
                        raise ValueError(
                            "Thin-wire electric edges overlap with different axes or radii."
                        )
                    occupied_e[e_key] = signature
                    background_e = self.materials[int(self.ID[component_e_index, i, j, k])]
                    material_e = self._thin_wire_material(wire, background_e, role=component_e)
                    electric_builders[wire.wire_axis](
                        i, j, k, material_e.numID, self.rigidE, self.rigidH, self.ID
                    )

                gi, gj, gk = (int(value) for value in global_e)
                for component_h, global_h in global_h_targets(wire.wire_axis, gi, gj, gk):
                    local_h = owned_local(global_h)
                    if local_h is None:
                        continue
                    x, y, z = (int(value) for value in local_h)
                    if self.within_pml(local_h):
                        raise ValueError(
                            f"{wire} has a surrounding magnetic component inside a PML "
                            f"at global grid position {global_h}."
                        )
                    h_key = (component_h, x, y, z)
                    previous_h = occupied_h.get(h_key)
                    if previous_h is not None and previous_h != signature:
                        raise ValueError(
                            "Thin-wire magnetic stencils overlap with different axes or radii; "
                            "sub-cell wire junctions are not yet supported."
                        )
                    occupied_h[h_key] = signature
                    component_h_index = self.IDlookup[component_h]
                    background_h = self.materials[int(self.ID[component_h_index, x, y, z])]
                    if background_h.ID == "pmc" or background_h.sm == float("inf"):
                        raise ValueError(
                            f"{wire} has a PMC magnetic component in its surrounding stencil "
                            f"at global grid position {global_h}."
                        )
                    radial_axis = self._thin_wire_h_radial_axis(wire.wire_axis, component_h)
                    material_h = self._thin_wire_material(
                        wire,
                        background_h,
                        role=component_h,
                        radial_axis=radial_axis,
                    )
                    magnetic_builders[component_h](x, y, z, material_h.numID, self.rigidH, self.ID)

    def _apply_thin_wire_update_coefficients(self) -> None:
        """Apply the Mäkinen thin-wire projection to magnetic material rows.

        Following equations (8)-(14) of Mäkinen et al. (2002), the stored
        field is the projected Yee-edge average
        ``H_tilde = k_H H``. Multiplying Mäkinen's H update by ``k_H`` and
        using ``k_E = 1 / k_H`` leaves the wire-axis curl coefficient
        unchanged, while the radial coefficient becomes ``F * k_H``. The
        magnetic-source coefficient is also multiplied by ``k_H`` so sources
        such as a co-located magnetic frill deposit the projected field.
        """

        coefficient_columns = {"x": 1, "y": 2, "z": 3}
        for material in self.materials:
            wire_axis = getattr(material, "thin_wire_axis", None)
            radial_axis = getattr(material, "thin_wire_radial_axis", None)
            if wire_axis is None or radial_axis is None:
                continue

            h_axis = material.thin_wire_role[1].lower()
            radial_step = float(self.dl["xyz".index(radial_axis)])
            h_step = float(self.dl["xyz".index(h_axis)])
            factor_f = 2.0 / np.log(radial_step / material.thin_wire_radius)
            factor_kh = (radial_step / h_step) * np.arctan(h_step / radial_step)
            factor_ke = 1.0 / factor_kh
            combined = factor_f * factor_kh

            self.updatecoeffsH[material.numID, coefficient_columns[radial_axis]] *= combined
            self.updatecoeffsH[material.numID, 4] *= factor_kh

            material.thin_wire_h_is_projected = True
            material.thin_wire_factors = {
                "F": float(factor_f),
                "kH": float(factor_kh),
                "kE": float(factor_ke),
                "F_kH": float(combined),
            }

    def _2d_mode_grid_update(self) -> None:
        """Set the invariant-axis boundary materials for a 2D mode."""
        mode = config.get_model_config().mode
        if mode == "2D TMx":
            self.tmx()
        elif mode == "2D TMy":
            self.tmy()
        elif mode == "2D TMz":
            self.tmz()
        elif mode == "2D TEx":
            self.tex()
        elif mode == "2D TEy":
            self.tey()
        elif mode == "2D TEz":
            self.tez()

    def _terminate_pmls_with_pec(self) -> None:
        """Mark the tangential E components at boundary-PML outer faces as PEC.

        The existing field-update bounds already make the outer PML wall a
        PEC termination. Updating the material IDs makes that termination
        explicit for inspection and for edges shared with a PMC symmetry
        face. This must run after geometry and component averaging.
        """
        pml_faces = [face for face, thickness in self.pmls["thickness"].items() if thickness > 0]
        for spec in self.pmls["internal_specs"]:
            axis = "xyz".index(spec.maximum_face[0])
            lower = (spec.xs, spec.ys, spec.zs)[axis]
            upper = (spec.xf, spec.yf, spec.zf)[axis]
            limit = (self.nx, self.ny, self.nz)[axis]
            if (spec.maximum_face.endswith("0") and lower == 0) or (
                spec.maximum_face.endswith("max") and upper == limit
            ):
                pml_faces.append(spec.maximum_face)
        if not pml_faces:
            return

        pec_numid = next(m.numID for m in self.materials if m.ID == "pec")
        for face in pml_faces:
            self._force_pec_tangential_e(face, pec_numid)

    def _validate_internal_pmls(self) -> None:
        """Validate slab geometry against final material and component IDs."""
        specs = self.pmls["internal_specs"]
        if not specs:
            return

        pec_numids = np.asarray([m.numID for m in self.materials if m.is_pec], dtype=np.uint32)
        limits = {"x": self.nx, "y": self.ny, "z": self.nz}

        for index, spec in enumerate(specs):
            axis = spec.maximum_face[0]
            axis_index = "xyz".index(axis)
            bounds = (spec.xs, spec.xf, spec.ys, spec.yf, spec.zs, spec.zf)
            lower = bounds[2 * axis_index]
            upper = bounds[2 * axis_index + 1]

            for other in specs[:index]:
                if other.maximum_face[0] == axis and self._pml_boxes_overlap(spec, other):
                    raise ValueError(
                        f"Internal PML slabs '{spec.ID}' and '{other.ID}' overlap along "
                        f"their common {axis}-axis absorption direction."
                    )

            for face in (f"{axis}0", f"{axis}max"):
                thickness = self.pmls["thickness"][face]
                if not thickness:
                    continue
                native_lower = 0 if face.endswith("0") else limits[axis] - thickness
                native_upper = thickness if face.endswith("0") else limits[axis]
                if lower < native_upper and upper > native_lower:
                    raise ValueError(
                        f"Internal PML slab '{spec.ID}' overlaps the native {face} PML. "
                        f"Set that boundary's #pml_cells value to zero or move the slab."
                    )

            self._validate_internal_pml_material_extrusion(spec)

            lateral_faces = {
                "x": (("y", spec.ys), ("y", spec.yf), ("z", spec.zs), ("z", spec.zf)),
                "y": (("x", spec.xs), ("x", spec.xf), ("z", spec.zs), ("z", spec.zf)),
                "z": (("x", spec.xs), ("x", spec.xf), ("y", spec.ys), ("y", spec.yf)),
            }[axis]
            enclosure_warnings = []
            for normal, coordinate in lateral_faces:
                if coordinate in (0, limits[normal]):
                    continue
                if not self._pml_surface_is_pec(spec, normal, coordinate, pec_numids):
                    message = (
                        f"Internal PML slab '{spec.ID}' has an exposed transverse {normal}="
                        f"{coordinate} face. Enclose it with a continuous Yee-aligned PEC wall "
                        "or extend that face to the model boundary; exposed transverse "
                        "truncation can be numerically unstable."
                    )
                    enclosure_warnings.append(message)
                    logger.warning(message)

            maximum_coordinate = lower if spec.maximum_face.endswith("0") else upper
            maximum_on_boundary = maximum_coordinate in (0, limits[axis])
            if not maximum_on_boundary and not self._pml_surface_is_pec(
                spec, axis, maximum_coordinate, pec_numids
            ):
                message = (
                    f"Internal PML slab '{spec.ID}' must have a PEC backing on its "
                    f"maximum-stretch face ({spec.maximum_face}) or end at the model boundary; "
                    "open maximum-stretch terminations can be numerically unstable."
                )
                enclosure_warnings.append(message)
                logger.warning(message)

            transverse_full = {
                "x": spec.ys == 0 and spec.yf == self.ny and spec.zs == 0 and spec.zf == self.nz,
                "y": spec.xs == 0 and spec.xf == self.nx and spec.zs == 0 and spec.zf == self.nz,
                "z": spec.xs == 0 and spec.xf == self.nx and spec.ys == 0 and spec.yf == self.ny,
            }[axis]
            classification = (
                "boundary-replacement"
                if maximum_on_boundary and transverse_full
                else "internal-absorber"
            )
            record = self.pmls["internal_registry"][spec.ID]
            pml = next(pml for pml in self.pmls["slabs"] if pml.ID == spec.ID)
            record.update(
                classification=classification,
                formulation=pml.formulation,
                order=len(pml.CFS),
                enclosure_complete=not enclosure_warnings,
                enclosure_warnings=tuple(enclosure_warnings),
            )
            logger.info(
                f"Internal PML slab '{spec.ID}' validated as {classification} "
                f"({record['formulation']}, order {record['order']})."
            )

    @staticmethod
    def _pml_boxes_overlap(first: InternalPMLSpec, second: InternalPMLSpec) -> bool:
        return (
            first.xs < second.xf
            and first.xf > second.xs
            and first.ys < second.yf
            and first.yf > second.ys
            and first.zs < second.zf
            and first.zf > second.zs
        )

    def _validate_internal_pml_material_extrusion(self, spec: InternalPMLSpec) -> None:
        """Require the material cross-section to be invariant along absorption."""
        volume = self.solid[spec.xs : spec.xf, spec.ys : spec.yf, spec.zs : spec.zf]
        axis = "xyz".index(spec.maximum_face[0])
        entrance_index = -1 if spec.maximum_face.endswith("0") else 0
        entrance = np.take(volume, entrance_index, axis=axis)
        if not np.all(volume == np.expand_dims(entrance, axis=axis)):
            raise ValueError(
                f"Internal PML slab '{spec.ID}' requires a material cross-section that is "
                "constant along its absorption direction."
            )

    def _pml_surface_is_pec(
        self, spec: InternalPMLSpec, normal: str, coordinate: int, pec_numids: np.ndarray
    ) -> bool:
        """Return whether all tangential electric Yee edges on a slab face are PEC."""
        if normal == "x":
            first = self.ID[1, coordinate, spec.ys : spec.yf, spec.zs : spec.zf + 1]
            second = self.ID[2, coordinate, spec.ys : spec.yf + 1, spec.zs : spec.zf]
        elif normal == "y":
            first = self.ID[0, spec.xs : spec.xf, coordinate, spec.zs : spec.zf + 1]
            second = self.ID[2, spec.xs : spec.xf + 1, coordinate, spec.zs : spec.zf]
        else:
            first = self.ID[0, spec.xs : spec.xf, spec.ys : spec.yf + 1, coordinate]
            second = self.ID[1, spec.xs : spec.xf + 1, spec.ys : spec.yf, coordinate]
        return bool(np.all(np.isin(first, pec_numids)) and np.all(np.isin(second, pec_numids)))

    def _build_symmetry_boundaries(self) -> None:
        """Apply PEC faces and resolve the per-iteration PMC edge dispatch."""
        local_boundaries = self.get_local_symmetry_boundaries()
        if not local_boundaries:
            return

        pec_numid = next(m.numID for m in self.materials if m.ID == "pec")
        for face, boundary_type in local_boundaries.items():
            if boundary_type == "pec":
                self._force_pec_tangential_e(face, pec_numid)

        self.symmetry_boundary_edges = build_symmetry_boundary_edges(self)
        self.symmetry_boundary_edges_dispersive = build_symmetry_boundary_edges_dispersive(self)
        self.symmetry_boundary_edges_dispersive_b = build_symmetry_boundary_edges_dispersive_b(self)

    def get_local_symmetry_boundaries(self) -> dict:
        """Return symmetry faces that belong to this grid.

        A serial grid owns every global domain face. ``MPIGrid`` overrides
        this method so an internal rank boundary is never mistaken for a
        physical PEC/PMC symmetry plane.
        """

        return self.symmetry_boundaries

    def touches_global_face(self, face: str) -> bool:
        """Return whether this grid touches a named global domain face."""

        return True

    def _force_pec_tangential_e(self, face: str, pec_numid: int) -> None:
        """Force the two tangential E-component IDs on a domain face to PEC."""
        idx_ex, idx_ey, idx_ez = 0, 1, 2

        if face == "x0":
            self.ID[idx_ey, 0, 0 : self.ny, 0 : self.nz + 1] = pec_numid
            self.ID[idx_ez, 0, 0 : self.ny + 1, 0 : self.nz] = pec_numid
        elif face == "xmax":
            self.ID[idx_ey, self.nx, 0 : self.ny, 0 : self.nz + 1] = pec_numid
            self.ID[idx_ez, self.nx, 0 : self.ny + 1, 0 : self.nz] = pec_numid
        elif face == "y0":
            self.ID[idx_ex, 0 : self.nx, 0, 0 : self.nz + 1] = pec_numid
            self.ID[idx_ez, 0 : self.nx + 1, 0, 0 : self.nz] = pec_numid
        elif face == "ymax":
            self.ID[idx_ex, 0 : self.nx, self.ny, 0 : self.nz + 1] = pec_numid
            self.ID[idx_ez, 0 : self.nx + 1, self.ny, 0 : self.nz] = pec_numid
        elif face == "z0":
            self.ID[idx_ex, 0 : self.nx, 0 : self.ny + 1, 0] = pec_numid
            self.ID[idx_ey, 0 : self.nx + 1, 0 : self.ny, 0] = pec_numid
        elif face == "zmax":
            self.ID[idx_ex, 0 : self.nx, 0 : self.ny + 1, self.nz] = pec_numid
            self.ID[idx_ey, 0 : self.nx + 1, 0 : self.ny, self.nz] = pec_numid
        else:
            raise ValueError(f"Unknown symmetry boundary face '{face}'")

    def _create_voltage_source_materials(self):
        """Create materials for voltage sources.

        Process any voltage sources (that have resistance) to create a
        new material at the source location.
        """
        # Process any voltage sources (that have resistance) to create a new
        # material at the source location
        for voltagesource in self.voltagesources:
            voltagesource.create_material(self)

    def _DPW__source_grid_init(self):
        """Create IDs and materials for some discrete plane wave sources.

        Process any DPW sources that need grid information not available during initialization of a DPW
        This is used when axial propagation is used and the DPW needs the grid ID components to have been build first
        """
        # Process any Discrete plane wave sources that are need extra information

        for dpw in self.discreteplanewaves:
            dpw.grid_init(self)

    def _resolve_eigenmode_planes(self):
        """Resolve physical apertures once, before any one-sided material stencils."""
        if self.eigenmodesources or self.eigenmodereceivers:
            return
        if self.eigenmodeportdefs and self.eigenmodeband is None:
            raise ValueError("Eigenmode ports require exactly one EigenmodeBand.")
        if self.eigenmodeportdefs and not self.eigenmodeexcitations:
            if not getattr(config.sim_config, "geometry_only", False) and set(
                self.eigenmodeportdefs
            ) != set(self.virtual_waveguide_specs):
                raise ValueError(
                    "Eigenmode ports require at least one EigenmodeExcitation, unless "
                    "every port is matched (matched=True) or the run is geometry-only."
                )
            from gprMax.user_objects.cmds_multiuse import build_passive_eigenmode_ports

            build_passive_eigenmode_ports(self)
        elif self.eigenmodeportdefs:
            from gprMax.user_objects.cmds_multiuse import build_eigenmode_runtime_ports

            build_eigenmode_runtime_ports(self)
        if self.virtual_waveguide_specs:
            from gprMax.matched_aperture import validate_guide_windows

            validate_guide_windows(self)

    def _eigenmode_port_grid_init(self):
        """Process eigenmode sources and receivers after Yee IDs have been built."""
        self._resolve_eigenmode_planes()
        source_count = len(self.eigenmodesources)
        expected_sources = len({excitation.port_index for excitation in self.eigenmodeexcitations})
        if (source_count or self.eigenmodereceivers) and source_count != expected_sources:
            raise ValueError(
                f"Eigenmode ports require {expected_sources} eigenmode source(s) on "
                f"{self.name}; found {source_count}."
            )
        ports = [*self.eigenmodesources, *self.eigenmodereceivers]
        port_indices = [int(port.port_index) for port in ports]
        if any(port_index < 1 for port_index in port_indices):
            raise ValueError("Eigenmode port indices must be one or greater.")
        if len(set(port_indices)) != len(port_indices):
            raise ValueError(
                "Eigenmode source and receiver port indices must be unique; "
                f"got {port_indices} on {self.name}."
            )
        from gprMax.sources import initialise_eigenmode_ports

        initialise_eigenmode_ports(self)
        from gprMax.virtual_waveguide import initialise_virtual_waveguides

        initialise_virtual_waveguides(self)

    def _build_materials(self) -> None:
        """Calculate properties of materials in the grid.

        Log a summary of the material properties.
        """
        materialsdata = process_materials(self)
        # materialstable = SingleTable(materialsdata)
        materialstable = AsciiTable(materialsdata)
        materialstable.outer_border = False
        materialstable.justify_columns[0] = "right"

        logger.info("")
        logger.info(f"Materials [{self.name}]:\n{materialstable.table}\n")

    def update_sources_and_recievers(self):
        """Update position of sources and receivers."""

        # Adjust position of simple sources and receivers if required
        model_num = config.sim_config.current_model
        if any(self.srcsteps != 0):
            self.update_simple_source_positions(model_num)
        if any(self.rxsteps != 0):
            self.update_receiver_positions(model_num)

    def _update_positions(
        self,
        items: Iterable[Union[Source, Rx]],
        step_size: npt.NDArray[np.int32],
        step_number: int,
    ) -> None:
        """Update the grid positions of the provided items.

        Args:
            items: Sources and receivers to update.
            step_size: Number of grid cells to move the items each step.
            step_number: Number of steps to move the items by.

        Raises:
            ValueError: Raised if any of the items would be stepped
                outside of the grid.
        """
        # `!= 0` (not `> 0`) - a negative step is a valid request to move
        # backward each model; the old `> 0` check silently skipped both
        # the bounds check and the actual repositioning below whenever
        # every component of step_size was <= 0 (e.g. an all-negative
        # step), even though SrcSteps/RxSteps accepted and logged it.
        if any(step_size != 0):
            study = getattr(config.sim_config, "study", None)
            registry = getattr(study, "registry", {})
            for item in items:
                # Absolute study states, including omitted objects restored to
                # their origins, supersede linear stepping and its bounds check.
                if getattr(item, "study_id", None) in registry:
                    continue
                # The one-time "won't be stepped outside the grid" check
                # must run on the first model actually processed in this
                # run - step_number == config.sim_config.model_start, not
                # a literal 0. step_number is the ABSOLUTE model index, so
                # with a restart (-i/i=) the first model processed has
                # step_number == model_start (never 0), and a literal-0
                # check would never fire at all on any restarted run.
                # Degrades to the exact original check when there's no
                # restart (model_start defaults to 0).
                if step_number == config.sim_config.model_start:
                    # The last model actually run has index model_end - 1
                    # (models run over range(model_start, model_end)), not
                    # model_end itself - checking one step further than
                    # any real run would reject some valid scans that fit
                    # exactly within the domain boundary.
                    end_coord = item.coord + step_size * (config.sim_config.model_end - 1)
                    self.within_bounds(end_coord)
                    self.validate_point_source_position(item, end_coord)
                # Always reposition (not just on step_number !=
                # model_start): step_number is the absolute model index,
                # so this is correct regardless of restart - for the
                # first model processed (step_number == model_start),
                # this must still run alongside the bounds check above,
                # not instead of it, since a restarted run's first model
                # (model_start != 0) genuinely needs real repositioning,
                # unlike a non-restarted run's model 0 (model_start == 0),
                # where this is a harmless no-op (coordorigin + 0*step).
                coord = item.coordorigin + step_number * step_size
                self.validate_point_source_position(item, coord)
                item.coord = coord

    def update_simple_source_positions(self, step: int = 0) -> None:
        """Update the positions of sources in the grid.

        Move hertzian dipole and magnetic dipole sources. Transmission
        line sources and voltage sources will not be moved.

        Args:
            step: Number of steps to move the sources by.

        Raises:
            ValueError: Raised if any of the sources would be stepped
                outside of the grid.
        """
        try:
            self._update_positions(
                itertools.chain(self.hertziandipoles, self.magneticdipoles),
                self.srcsteps,
                step,
            )
        except ValueError as e:
            message = "Source(s) will be stepped to a position outside the domain."
            logger.error(message)
            raise ValueError(message) from e

    def update_receiver_positions(self, step: int = 0) -> None:
        """Update the positions of receivers in the grid.

        Args:
            step: Number of steps to move the receivers by.

        Raises:
            ValueError: Raised if any of the receivers would be stepped
                outside of the grid.
        """
        try:
            # Internal port receivers must remain on their fixed voltage
            # source; #rx_steps applies only to public receiver commands.
            public_receivers = (rx for rx in self.rxs if not getattr(rx, "source_bound", False))
            self._update_positions(public_receivers, self.rxsteps, step)
        except ValueError as e:
            message = "Receiver(s) will be stepped to a position outside the domain."
            logger.error(message)
            raise ValueError(message) from e

    def refresh_stepped_labels(self) -> None:
        """Rename auto-named stepped sources and receivers to match their position.

        Generated names such as ``Rx(12,10,10)`` use global grid indices, so
        under MPI the rank offset is added to the local coordinate. Names given
        by the user are kept. Call this once positions are final for the run,
        i.e. after stepping and MPI migration.
        """

        items = []
        if any(self.srcsteps != 0):
            items += self.hertziandipoles + self.magneticdipoles
        if any(self.rxsteps != 0):
            items += [rx for rx in self.rxs if not getattr(rx, "source_bound", False)]

        for item in items:
            # Sources have no name_kind as they cannot be named by the user
            if getattr(item, "name_kind", "generated") != "generated":
                continue
            coord = item.coord
            if self.is_distributed:
                coord = self.local_to_global_coordinate(coord)
            item.ID = f"{type(item).__name__}({coord[0]},{coord[1]},{coord[2]})"

    def validate_point_source_position(self, source, point) -> None:
        """Reject conventional point sources outside their physical Yee component.

        ``point`` is a grid-local integer index, including the rank offset in
        MPI and the boundary-region offset in a subgrid. Array padding is not
        a physical source location: E is half a cell along its own axis, H
        along its two transverse axes. Integer-aligned terminal components
        remain valid; their boundary condition is enforced separately.

        This is not an MPI ownership check. A moving source may temporarily
        lie outside this rank before migration, so only global physical bounds
        apply. Receivers and extended sources retain their own validation.
        """
        if isinstance(source, MagneticDipole):
            kind = "H"
        elif isinstance(source, (HertzianDipole, VoltageSource, TransmissionLine)):
            kind = "E"
        else:
            return

        component = kind + source.polarisation
        axis = "xyz".index(source.polarisation)
        coord = np.asarray(point)
        size = self.size
        if self.is_distributed:
            coord = self.local_to_global_coordinate(coord)
            size = self.global_size

        half_offset = np.arange(3) == axis
        if kind == "H":
            half_offset = ~half_offset
        upper = size - half_offset
        for direction in range(3):
            if coord[direction] < 0 or coord[direction] > upper[direction]:
                raise ValueError(
                    f"{type(source).__name__} at {tuple(int(v) for v in coord)}: "
                    f"{component} source index on {'xyz'[direction]} must be between "
                    f"0 and {upper[direction]} (inclusive). The position lies outside "
                    "the physical Yee component, even if it fits in the padded field array."
                )

        # Stepping must preserve the same active layer required at initial
        # construction. An integer-aligned component can fit geometrically
        # on a 2D outer layer that the reduced field solver does not advance.
        mode = config.get_model_config().mode
        if mode.startswith("2D"):
            invariant = "xyz".index(mode[-1])
            required = 0 if "TM" in mode else 1
            if coord[invariant] != required:
                raise ValueError(
                    f"{component} source must remain at index {required} on the "
                    f"invariant axis '{mode[-1]}' in {mode} mode."
                )

    def within_bounds(self, p: npt.NDArray[np.int32]) -> bool:
        """Check a point is within the grid.

        Args:
            p: Point to check.

        Returns:
            within_bounds: True if the point is within the grid bounds.

        Raises:
            ValueError: Raised if the point is outside the grid.
        """
        if p[0] < 0 or p[0] > self.nx:
            raise ValueError("x")
        if p[1] < 0 or p[1] > self.ny:
            raise ValueError("y")
        if p[2] < 0 or p[2] > self.nz:
            raise ValueError("z")

        return True

    def discretise_point(self, p: Tuple[float, float, float]) -> Tuple[int, int, int]:
        """Calculate the nearest grid cell to the given point.

        Args:
            p: Point to discretise.

        Returns:
            x, y, z: Discretised point.
        """
        x = round_value(float(p[0]) / self.dx)
        y = round_value(float(p[1]) / self.dy)
        z = round_value(float(p[2]) / self.dz)
        return (x, y, z)

    def round_to_grid(self, p: Tuple[float, float, float]) -> Tuple[float, float, float]:
        """Round the provided point to the nearest grid cell.

        Args:
            p: Point to round.

        Returns:
            p_r: Rounded point.
        """
        p = self.discretise_point(p)
        p_r = (p[0] * self.dx, p[1] * self.dy, p[2] * self.dz)
        return p_r

    def within_pml(self, p: npt.NDArray[np.int32]) -> bool:
        """Check if the provided point is within a PML.

        Args:
            p: Point to check.

        Returns:
            within_pml: True if the point is within a PML.
        """
        within_boundary_pml = (
            p[0] < self.pmls["thickness"]["x0"]
            or p[0] > self.nx - self.pmls["thickness"]["xmax"]
            or p[1] < self.pmls["thickness"]["y0"]
            or p[1] > self.ny - self.pmls["thickness"]["ymax"]
            or p[2] < self.pmls["thickness"]["z0"]
            or p[2] > self.nz - self.pmls["thickness"]["zmax"]
        )
        if within_boundary_pml:
            return True

        return any(
            spec.xs <= p[0] <= spec.xf and spec.ys <= p[1] <= spec.yf and spec.zs <= p[2] <= spec.zf
            for spec in self.pmls["internal_specs"]
        )

    def get_waveform_by_id(self, waveform_id: str) -> Waveform:
        """Get waveform with the specified ID.

        Args:
            waveform_id: ID of the waveform.

        Returns:
            waveform: Requested waveform
        """
        return next(waveform for waveform in self.waveforms if waveform.ID == waveform_id)

    def initialise_geometry_arrays(self):
        """Initialise arrays to store geometry properties.

        Initialise an array for volumetric material IDs (solid); boolean
        arrays for specifying whether materials can have dielectric
        smoothing (rigid); and an array for cell edge IDs (ID).

        Solid and ID arrays are initialised to free_space; rigid arrays to
        allow dielectric smoothing (zero).
        """
        free_space_numid = next(m.numID for m in self.materials if m.ID == "free_space")
        self.solid = np.full((self.nx, self.ny, self.nz), free_space_numid, dtype=np.uint32)
        self.rigidE = np.zeros((12, self.nx, self.ny, self.nz), dtype=np.int8)
        self.rigidH = np.zeros((6, self.nx, self.ny, self.nz), dtype=np.int8)
        self.ID = np.full(
            (6, self.nx + 1, self.ny + 1, self.nz + 1),
            free_space_numid,
            dtype=np.uint32,
        )
        self._electric_components_built = False
        self._matched_electric_built = False
        self._matched_apertures.clear()

    def initialise_field_arrays(self):
        """Initialise arrays for the electric and magnetic field components."""
        if config.sim_config.general.get("metal_fp64"):
            from gprMax.updates.metal64 import Metal64

            self.metal64 = Metal64.standalone(None, config.get_model_config().device["dev"])
            self.metal64.allocate(self)
            return
        self.Ex = np.zeros(
            (self.nx + 1, self.ny + 1, self.nz + 1),
            dtype=config.sim_config.dtypes["float_or_double"],
        )
        self.Ey = np.zeros(
            (self.nx + 1, self.ny + 1, self.nz + 1),
            dtype=config.sim_config.dtypes["float_or_double"],
        )
        self.Ez = np.zeros(
            (self.nx + 1, self.ny + 1, self.nz + 1),
            dtype=config.sim_config.dtypes["float_or_double"],
        )
        self.Hx = np.zeros(
            (self.nx + 1, self.ny + 1, self.nz + 1),
            dtype=config.sim_config.dtypes["float_or_double"],
        )
        self.Hy = np.zeros(
            (self.nx + 1, self.ny + 1, self.nz + 1),
            dtype=config.sim_config.dtypes["float_or_double"],
        )
        self.Hz = np.zeros(
            (self.nx + 1, self.ny + 1, self.nz + 1),
            dtype=config.sim_config.dtypes["float_or_double"],
        )

    def initialise_std_update_coeff_arrays(self):
        """Initialise arrays for storing update coefficients."""
        self.updatecoeffsE = np.zeros(
            (len(self.materials), 5), dtype=config.sim_config.dtypes["float_or_double"]
        )
        self.updatecoeffsH = np.zeros(
            (len(self.materials), 5), dtype=config.sim_config.dtypes["float_or_double"]
        )

    def initialise_dispersive_arrays(self):
        """Initialise field arrays when there are dispersive materials present."""
        self.Tx = np.zeros(
            (
                self.maxpoles,
                self.nx + 1,
                self.ny + 1,
                self.nz + 1,
            ),
            dtype=self.dispersivedtype,
        )
        self.Ty = np.zeros(
            (
                self.maxpoles,
                self.nx + 1,
                self.ny + 1,
                self.nz + 1,
            ),
            dtype=self.dispersivedtype,
        )
        self.Tz = np.zeros(
            (
                self.maxpoles,
                self.nx + 1,
                self.ny + 1,
                self.nz + 1,
            ),
            dtype=self.dispersivedtype,
        )

    def initialise_dispersive_update_coeff_array(self):
        """Initialise array for storing update coefficients when there are dispersive
        materials present.
        """
        self.updatecoeffsdispersive = np.zeros(
            (len(self.materials), 3 * self.maxpoles),
            dtype=self.dispersivedtype,
        )

    def reset_fields(self):
        """Clear arrays for field components and PMLs."""
        # Clear arrays for field components
        self.initialise_field_arrays()
        if self.maxpoles > 0:
            self.initialise_dispersive_arrays()

        # Clear arrays for fields in PML
        for pml in self.pmls["slabs"]:
            pml.initialise_field_arrays()

        for terminal in self.networkterminals:
            terminal.reset()
        if self.impedance_surfaces is not None:
            self.impedance_surfaces.reset()
        for monitor in self.sar_monitors:
            monitor.reset_run_state()

    def mem_est_basic(self):
        """Estimates the amount of memory (RAM) required for grid arrays.

        Returns:
            mem_use: int of memory (bytes).
        """

        solidarray = self.nx * self.ny * self.nz * np.dtype(np.uint32).itemsize
        tagarray = self.geometry_tag_map.nbytes if self.geometry_tag_map is not None else 0

        # 12 x rigidE array components + 6 x rigidH array components
        rigidarrays = (12 + 6) * self.nx * self.ny * self.nz * np.dtype(np.int8).itemsize

        # 6 x field arrays + 6 x ID arrays
        fieldarrays = (
            (6 + 6)
            * (self.nx + 1)
            * (self.ny + 1)
            * (self.nz + 1)
            * np.dtype(config.sim_config.dtypes["float_or_double"]).itemsize
        )

        # The matched DGTD bulk curl uses its own uint32 lookup. Keep the
        # physical material IDs for sources, PML and output on both backends.
        if getattr(getattr(self, "dgtd", None), "interface_matching", "none") != "none":
            fieldarrays += self.ID.nbytes

        # PML arrays
        pmlarrays = 0
        for k, v in self.pmls["thickness"].items():
            if v > 0:
                if "x" in k:
                    pmlarrays += (v + 1) * self.ny * (self.nz + 1)
                    pmlarrays += (v + 1) * (self.ny + 1) * self.nz
                    pmlarrays += v * self.ny * (self.nz + 1)
                    pmlarrays += v * (self.ny + 1) * self.nz
                elif "y" in k:
                    pmlarrays += self.nx * (v + 1) * (self.nz + 1)
                    pmlarrays += (self.nx + 1) * (v + 1) * self.nz
                    pmlarrays += (self.nx + 1) * v * self.nz
                    pmlarrays += self.nx * v * (self.nz + 1)
                elif "z" in k:
                    pmlarrays += self.nx * (self.ny + 1) * (v + 1)
                    pmlarrays += (self.nx + 1) * self.ny * (v + 1)
                    pmlarrays += (self.nx + 1) * self.ny * v
                    pmlarrays += self.nx * (self.ny + 1) * v

        # Conservative sparse surface-impedance estimate from the final voxel
        # ownership. This naturally includes every material-bearing geometry
        # object and honours normal last-object-wins overwrite semantics.
        impedancearrays = 0
        real_size = np.dtype(config.sim_config.dtypes["float_or_double"]).itemsize
        marker_cell_counts = {}
        if self.impedance_marker_models:
            material_cell_counts = np.bincount(
                self.solid.reshape(-1),
                minlength=len(self.materials),
            )
            marker_cell_counts = {
                marker_numid: int(material_cell_counts[marker_numid])
                for marker_numid in self.impedance_marker_models
                if marker_numid < material_cell_counts.size
            }
        marker_cell_counts = {
            marker_numid: count for marker_numid, count in marker_cell_counts.items() if count
        }
        sheet_counts = Counter(self.impedance_sheets.values())
        if marker_cell_counts or sheet_counts:
            impedancearrays += self.nx * self.ny * self.nz * np.dtype(np.int32).itemsize
            estimated_state_values = 0
            max_boundary_poles = max(
                (getattr(material, "poles", 0) for material in self.materials),
                default=0,
            )
            # A voxel has twelve edges and 24 ports. A sheet face can own
            # four edge samples on each of its two independent sides.
            records = [
                (self.impedance_marker_models[numid], 12 * count, 24 * count)
                for numid, count in marker_cell_counts.items()
            ]
            records.extend((model, 8 * count, 8 * count) for model, count in sheet_counts.items())
            # At a sheet rim one E equation can read both normal H traces.
            terms = 5 if sheet_counts else 4
            quadrants = 4 if sheet_counts else 3
            for model_id, edges, ports in records:
                order = self.surface_impedance_models[model_id].order
                # Per boundary edge: edge_info (8 int32), edge_params,
                # edge_runtime, and edge_fraction (5 real), plus the
                # clipped H records (4 int32 + 1 real each). This is the
                # isolated/rough-voxel upper bound; smooth faces merge several
                # circulation terms.
                impedancearrays += edges * (
                    (8 + 4 * terms) * np.dtype(np.int32).itemsize + (5 + terms) * real_size
                )
                if max_boundary_poles:
                    # Each pole has six real coefficients and two state values;
                    # each edge has two instantaneous corrections and an offset.
                    impedancearrays += edges * (
                        (2 + quadrants * max_boundary_poles * 8) * real_size
                        + np.dtype(np.int32).itemsize
                    )
                # Each port stores its model/state indices, normal, area,
                # geometric weight, and two precomputed Z0 ratios. Foster
                # history has one in-place scalar per port and retained pole;
                # there is no second ADE state buffer.
                impedancearrays += ports * (
                    2 * np.dtype(np.int32).itemsize
                    + 2 * np.dtype(np.int8).itemsize
                    + (4 + order) * real_size
                )
                estimated_state_values += ports * order

            # Per-model packed runtime tables are shared by all ports. Include
            # the diagonal decay/source vectors, one Z0 per model, and the
            # two-int model_info row. Each empty packed pole vector retains a
            # one-real sentinel.
            referenced_ids = {model for model, _, _ in records}
            orders = [self.surface_impedance_models[ID].order for ID in referenced_ids]
            impedancearrays += 2 * len(orders) * np.dtype(np.int32).itemsize
            impedancearrays += (2 * max(1, sum(orders)) + len(orders)) * real_size
            # The per-port term above counts every dynamic state. A purely
            # resistive boundary still has a one-real state_y sentinel so the
            # compiled Cython memoryview remains valid.
            if estimated_state_values == 0:
                impedancearrays += real_size
            if max_boundary_poles:
                impedancearrays += np.dtype(np.int32).itemsize  # final pole offset

            # A diagonal pair of occupied quadrants splits the two retained
            # sectors of an edge. A sheet can cut up to four edges per face.
            faces = len(self.impedance_sheets)
            extra_e = 4 * faces
            if sum(marker_cell_counts.values()) > 1:
                mask = np.zeros(material_cell_counts.size, dtype=bool)
                mask[list(marker_cell_counts)] = True
                volume = mask[self.solid]
                for axis in range(3):
                    cells = np.moveaxis(volume, axis, 0)
                    a, b = cells[:, :-1, :-1], cells[:, :-1, 1:]
                    c, d = cells[:, 1:, :-1], cells[:, 1:, 1:]
                    extra_e += np.count_nonzero((a == d) & (b == c) & (a != b))
            if extra_e:
                # Edge and H trace maps, upper-face coordinates and materials,
                # sector masks and extra E/H fields. Each magnetic plan row
                # stores one target and eight sources with scalar coefficients.
                edges = sum(count for _, count, _ in records)
                impedancearrays += ((1 + terms) * edges + 4 * faces) * np.dtype(np.int32).itemsize
                impedancearrays += faces * np.dtype(np.intp).itemsize
                impedancearrays += 2 * extra_e * np.dtype(np.uint8).itemsize
                impedancearrays += (extra_e + faces) * real_size
                impedancearrays += (4 * extra_e + faces) * 9 * (np.dtype(np.int64).itemsize + real_size)

        mem_use = fieldarrays + solidarray + tagarray + rigidarrays + pmlarrays + impedancearrays

        return mem_use

    def account_split_output_memory(self, plan):
        """Account for the exact requested side fields once their geometry is known.

        The initial model memory estimate precedes impedance compilation and
        receiver stepping. Repeated geometry can therefore change this total.
        Views into batch.values and the existing grid fields share storage.
        """
        from gprMax.utilities.host_info import mem_check_host

        host = device = 0
        solver = config.sim_config.general["solver"]
        if plan is not None:
            for batch in (plan.receivers, *plan.snapshots.values()):
                if batch is None:
                    continue
                shared = batch.sources.nbytes + batch.values.nbytes
                host += shared
                host += sum(cols.nbytes + indices.nbytes for _, cols, indices in batch._parts)
                if solver in ("cuda", "metal"):
                    device += shared
            # Multiple frames of the same window share their geometry.
            metadata = {
                id(meta): meta.nbytes
                for request in (*self.rxs, *self.snapshots)
                for meta, _ in request.impedance_fields.values()
            }
            host += sum(metadata.values())

        # Metal's device buffers also occupy physical system memory.
        previous = self.split_output_host_bytes
        self.split_output_device_bytes = device
        self.split_output_host_bytes = host + (device if solver == "metal" else 0)
        delta = self.split_output_host_bytes - previous
        self.mem_use += delta
        model = config.get_model_config()
        if getattr(self, "_split_output_model", None) == model.model_num:
            model.mem_use += delta
        else:
            model.mem_use += self.split_output_host_bytes
            self._split_output_model = model.model_num
        if plan is not None:
            mem_check_host(model.mem_use)
            logger.info(
                "[%s] Split field output buffers use %d host bytes and %d device bytes.",
                self.name, host, device,
            )

    def mem_est_dispersive(self):
        """Estimates the amount of memory (RAM) required for dispersive grid arrays.

        Returns:
            mem_use: int of memory (bytes).
        """

        if self.maxpoles == 0:
            return 0

        mem_use = (
            3
            * self.maxpoles
            * (self.nx + 1)
            * (self.ny + 1)
            * (self.nz + 1)
            * np.dtype(self.dispersivedtype).itemsize
        )
        return mem_use

    def mem_est_fractals(self):
        """Calculate the memory required to build fractal objects.

        Estimates the amount of memory (RAM) required to build any
        objects which use the FractalVolume/FractalSurface classes.

        Returns:
            mem_use: int of memory (bytes).
        """

        mem_use = 0

        for vol in self.fractalvolumes:
            mem_use += np.prod(vol.size) * vol.dtype.itemsize
            for surface in vol.fractalsurfaces:
                surfacedims = surface.get_surface_dims()
                mem_use += surfacedims[0] * surfacedims[1] * surface.dtype.itemsize

        return mem_use

    def tmx(self):
        """Add PEC boundaries to invariant direction in 2D TMx mode.
        N.B. 2D modes are a single cell slice of 3D grid.
        """
        pec_numid = next(m.numID for m in self.materials if m.ID == "pec")
        # Ey & Ez components
        self.ID[1, 0, :, :] = pec_numid
        self.ID[1, 1, :, :] = pec_numid
        self.ID[2, 0, :, :] = pec_numid
        self.ID[2, 1, :, :] = pec_numid

    def tmy(self):
        """Add PEC boundaries to invariant direction in 2D TMy mode.
        N.B. 2D modes are a single cell slice of 3D grid.
        """
        pec_numid = next(m.numID for m in self.materials if m.ID == "pec")
        # Ex & Ez components
        self.ID[0, :, 0, :] = pec_numid
        self.ID[0, :, 1, :] = pec_numid
        self.ID[2, :, 0, :] = pec_numid
        self.ID[2, :, 1, :] = pec_numid

    def tmz(self):
        """Add PEC boundaries to invariant direction in 2D TMz mode.
        N.B. 2D modes are a single cell slice of 3D grid.
        """
        pec_numid = next(m.numID for m in self.materials if m.ID == "pec")
        # Ex & Ey components
        self.ID[0, :, :, 0] = pec_numid
        self.ID[0, :, :, 1] = pec_numid
        self.ID[1, :, :, 0] = pec_numid
        self.ID[1, :, :, 1] = pec_numid

    def tex(self):
        """Set the invariant-axis boundary materials for 2D TEx mode."""
        pec_numid = next(m.numID for m in self.materials if m.ID == "pec")
        pmc_numid = next(m.numID for m in self.materials if m.ID == "pmc")

        # Ex and the transverse H components are inactive throughout the slice.
        self.ID[0, 0:2, :, :] = pec_numid
        self.ID[4, 0:2, :, :] = pmc_numid
        self.ID[5, 0:2, :, :] = pmc_numid
        # Mark the inactive outer-wall components explicitly.
        self.ID[1:3, (0, 2), :, :] = pec_numid
        self.ID[3, (0, 2), :, :] = pmc_numid

    def tey(self):
        """Set the invariant-axis boundary materials for 2D TEy mode."""
        pec_numid = next(m.numID for m in self.materials if m.ID == "pec")
        pmc_numid = next(m.numID for m in self.materials if m.ID == "pmc")

        self.ID[1, :, 0:2, :] = pec_numid
        self.ID[3, :, 0:2, :] = pmc_numid
        self.ID[5, :, 0:2, :] = pmc_numid
        self.ID[0, :, (0, 2), :] = pec_numid
        self.ID[2, :, (0, 2), :] = pec_numid
        self.ID[4, :, (0, 2), :] = pmc_numid

    def tez(self):
        """Set the invariant-axis boundary materials for 2D TEz mode."""
        pec_numid = next(m.numID for m in self.materials if m.ID == "pec")
        pmc_numid = next(m.numID for m in self.materials if m.ID == "pmc")

        self.ID[2, :, :, 0:2] = pec_numid
        self.ID[3, :, :, 0:2] = pmc_numid
        self.ID[4, :, :, 0:2] = pmc_numid
        self.ID[0, :, :, (0, 2)] = pec_numid
        self.ID[1, :, :, (0, 2)] = pec_numid
        self.ID[5, :, :, (0, 2)] = pmc_numid

    def calculate_dt(self):
        """Calculate time step at the CFL limit."""
        mode = config.get_model_config().mode
        axis = "xyz".index(mode[-1]) if mode.startswith("2D") else None
        self.dt = yee_cfl_step(self.dl, axis, config.sim_config.em_consts["c"])

    def calculate_Ix(self, x: int, y: int, z: int) -> float:
        """Calculates the x-component of current at a grid position.

        Args:
            x: x coordinate of position in grid
            y: y coordinate of position in grid
            z: z coordinate of position in grid
        """

        if y == 0 or z == 0:
            Ix = 0
        else:
            Ix = self.dy * (self.Hy[x, y, z - 1] - self.Hy[x, y, z]) + self.dz * (
                self.Hz[x, y, z] - self.Hz[x, y - 1, z]
            )

        return Ix

    def calculate_Iy(self, x: int, y: int, z: int) -> float:
        """Calculates the y-component of current at a grid position.

        Args:
            x: x coordinate of position in grid
            y: y coordinate of position in grid
            z: z coordinate of position in grid
        """

        if x == 0 or z == 0:
            Iy = 0
        else:
            Iy = self.dx * (self.Hx[x, y, z] - self.Hx[x, y, z - 1]) + self.dz * (
                self.Hz[x - 1, y, z] - self.Hz[x, y, z]
            )

        return Iy

    def calculate_Iz(self, x: int, y: int, z: int) -> float:
        """Calculates the y-component of current at a grid position.

        Args:
            x: x coordinate of position in grid
            y: y coordinate of position in grid
            z: z coordinate of position in grid
        """

        if x == 0 or y == 0:
            Iz = 0
        else:
            Iz = self.dx * (self.Hx[x, y - 1, z] - self.Hx[x, y, z]) + self.dy * (
                self.Hy[x, y, z] - self.Hy[x - 1, y, z]
            )

        return Iz

    def dispersion_analysis(self, iterations: int):
        """Check to see if numerical dispersion might be a problem.

        Raises:
            ValueError: Raised if a problem is encountered.
        """
        failure = None
        try:
            results = self._dispersion_analysis(iterations)
        except (ValueError, FloatingPointError, OverflowError, ZeroDivisionError) as exc:
            results = None
            failure = str(exc)
        comm = getattr(self, "comm", None)
        if comm is not None:
            # Generated material IDs and even the limiting material can differ
            # by rank. Exchange only scalar diagnostics and names, and make the
            # rejection collective before any rank enters the timestep loop.
            if results is not None:
                results = dict(results)
                for key in ("material", "attenuation_material", "phase_error_material"):
                    if results.get(key) is not None:
                        results[key] = SimpleNamespace(ID=results[key].ID)
            gathered = comm.allgather((results, failure))
            failure = next((error for _, error in gathered if error is not None), None)
            reports = [item for item, _ in gathered if item is not None]
            usable = [item for item in reports if item["N"] is not None]
            if usable:
                results = dict(min(usable, key=lambda item: item["N"]))
                losses = [item for item in usable if item.get("attenuation_material") is not None]
                if losses:
                    worst = min(losses, key=lambda item: item["attenuation_cells"])
                    for key in (
                        "attenuation_cells",
                        "attenuation_material",
                        "attenuation_frequency",
                    ):
                        results[key] = worst[key]
                phases = [item for item in usable if item["deltavp"] is not None]
                if phases:
                    worst = max(phases, key=lambda item: abs(item["deltavp"]))
                    for key in (
                        "deltavp",
                        "phase_error_material",
                        "phase_error_frequency",
                        "phase_error_axis",
                    ):
                        results[key] = worst[key]
                results["phase_error_notes"] = sorted(
                    {note for item in reports for note in item.get("phase_error_notes", [])}
                )
                errors = sorted({item["error"] for item in reports if item["error"]})
                results["error"] = "; ".join(errors)
        if failure is not None:
            raise ValueError(f"Spatial-resolution analysis [{self.name}] failed: {failure}")
        if results["error"]:
            if results["N"] is None:
                report = (
                    logger.info
                    if results["error"] == "no non-zero-amplitude waveform detected."
                    else logger.warning
                )
                report(
                    f"Numerical dispersion analysis [{self.name}] not carried out as {results['error']}"
                )
            else:
                logger.warning(
                    f"Numerical dispersion analysis [{self.name}] has an incomplete source-band "
                    f"estimate: {results['error']} Checking the available bandwidth only."
                )
        if results["N"] is None:
            return
        if results["N"] < config.get_model_config().numdispersion["mingridsampling"]:
            allow_underresolved = getattr(config.sim_config, "allow_underresolved", False)
            report = logger.warning if allow_underresolved else logger.error
            report(
                f"\nInsufficient spatial resolution in [{self.name}]. "
                f"Material '{results['material'].ID}' has "
                f"{results.get('sampling_kind', 'phase wavelength')} sampled by {results['N']:.3g} cells, "
                f"below the minimum {config.get_model_config().numdispersion['mingridsampling']} "
                f"at {results.get('sampling_frequency', results['maxfreq']):g} Hz. "
                "Refine the active spatial steps or reduce the excitation bandwidth. "
                "Reducing dt alone does not resolve the material wavelength."
            )
            if not allow_underresolved:
                raise ValueError(
                    f"Insufficient spatial resolution in material {results['material'].ID!r}: "
                    f"{results['N']:.3g} cells per {results.get('sampling_kind', 'phase wavelength')}; "
                    "refine the active spatial steps or reduce the excitation bandwidth. "
                    "For an intentional under-resolved run, use --allow-underresolved "
                    "or allow_underresolved=True in the Python API."
                )
            logger.warning(
                f"[{self.name}] Continuing with an under-resolved mesh because "
                "allow_underresolved=True. Numerical results may be inaccurate; "
                "stability checks and output-validity limits remain enabled."
            )
        logger.info(
            f"Spatial-resolution analysis [{self.name}]: minimum {results['N']:.3g} cells per "
            f"{results.get('sampling_kind', 'phase wavelength')} in '{results['material'].ID}', "
            f"at {results.get('sampling_frequency', results['maxfreq']):g} Hz."
        )
        if results.get("phase_velocity") is not None:
            logger.info(
                f"[{self.name}] continuum phase velocity {results['phase_velocity']:.6g} m/s, "
                f"wavelength {results['wavelength']:.6g} m at that limiting frequency."
            )
        if results.get("attenuation_material") is not None:
            cells = results["attenuation_cells"]
            report = logger.warning if cells < 3 else logger.info
            report(
                f"[{self.name}] minimum 1/e amplitude attenuation length: {cells:.3g} cells "
                f"in '{results['attenuation_material'].ID}' at "
                f"{results['attenuation_frequency']:g} Hz. "
                "Attenuation resolution is separate from phase-wavelength sampling."
            )
        if results["deltavp"] is not None:
            material = results.get("phase_error_material") or results["material"]
            threshold = config.get_model_config().numdispersion["maxnumericaldisp"]
            report = logger.warning if abs(results["deltavp"]) > threshold else logger.info
            report(
                f"Lossless numerical dispersion estimate [{self.name}]: grid-axis "
                f"phase-velocity error {results['deltavp']:.2f}% in '{material.ID}' "
                f"at {results.get('phase_error_frequency', results['maxfreq']):g} Hz. "
                f"Propagation axis: {results.get('phase_error_axis', 'unspecified')}. "
                "This is a homogeneous bulk estimate, not an interface or stability guarantee."
            )
        for note in results.get("phase_error_notes", []):
            logger.warning(f"Numerical dispersion analysis [{self.name}]: {note}.")

    def _dispersion_analysis(self, iterations: int) -> dict[str, Any]:
        """Estimate source bandwidth, then analyse material spatial resolution.

        Physical phase wavelengths and attenuation use the complex material
        laws. Numerical phase error is estimated only for positive, lossless,
        nondispersive isotropic media using the axial Yee dispersion relation.

        Args:
            iterations: Number of iterations the model will run for.

        Returns:
            results: dict of results from dispersion analysis.
        """

        # deltavp: homogeneous lossless axial phase-velocity error (percentage)
        # N: minimum sampled phase-wavelength density (or labelled tensor bound)
        # material: material limiting spatial sampling
        # maxfreq: maximum significant frequency
        # error: error message
        results = {
            "deltavp": None,
            "N": None,
            "material": None,
            "maxfreq": [],
            "error": "",
        }

        # Inspect nonzero waveform definitions, not rank-local source ownership:
        # an MPI rank or subgrid can receive waves launched elsewhere. A zero
        # amplitude waveform can belong to a passive TL/voltage port and must
        # neither extend the excitation band nor make its estimation fail.
        errors = []
        active_waveforms = 0
        if self.waveforms:
            for waveform in self.waveforms:
                if waveform.amp == 0:
                    continue
                active_waveforms += 1
                if waveform.type in ["sine", "contsine"]:
                    results["maxfreq"].append(4 * waveform.freq)

                elif waveform.type == "impulse":
                    errors.append("impulse waveform used.")

                elif waveform.type == "user":
                    errors.append("user waveform detected.")

                else:
                    # Limit each FFT separately to four pulse widths. Mutating
                    # 'iterations' here would truncate later, longer waveforms
                    # purely because a shorter pulse was declared first.
                    # validate() exists only on Waveform.
                    if isinstance(waveform, Waveform):
                        waveform.validate()
                    max_iterations = round_value(4 * waveform.chi / self.dt)
                    sample_count = min(iterations, max_iterations)
                    if sample_count < 2:
                        errors.append(
                            "fewer than two samples are available for a nonzero waveform; "
                            "check the timestep, source frequency and time window."
                        )
                        continue
                    waveformvalues = np.zeros(sample_count)
                    for iteration in range(sample_count):
                        waveformvalues[iteration] = waveform.calculate_value(
                            iteration * self.dt, self.dt
                        )

                    peak = np.max(np.abs(waveformvalues))
                    if not np.isfinite(peak) or peak == 0:
                        errors.append(
                            "nonzero waveform has no finite nonzero sampled peak; "
                            "check its amplitude, frequency and timestep."
                        )
                        continue
                    if np.abs(waveformvalues[-1]) < peak / 100:
                        freqs, power = fft_power(waveformvalues, self.dt)
                        # The second half of fft_power is the negative-frequency
                        # mirror, not additional bandwidth. Include the even-N
                        # Nyquist bin with its positive frequency magnitude.
                        count = sample_count // 2 + 1
                        freqs, power = np.abs(freqs[:count]), power[:count]
                        freqmaxpower = int(np.argmax(power))
                        crossings = np.flatnonzero(
                            power[freqmaxpower:]
                            < -config.get_model_config().numdispersion["highestfreqthres"]
                        )
                        if crossings.size:
                            results["maxfreq"].append(freqs[freqmaxpower + crossings[0]])
                        else:
                            errors.append(
                                "waveform spectrum has not decayed to the bandwidth threshold "
                                "by the highest sampled frequency; reduce the timestep or "
                                "source bandwidth to assess numerical dispersion."
                            )
                    else:
                        errors.append(
                            "waveform does not fit within specified "
                            + "time window and is therefore being truncated."
                        )
            if not active_waveforms:
                errors.append("no non-zero-amplitude waveform detected.")
        else:
            errors.append("no waveform detected.")
        results["error"] = "; ".join(sorted(set(errors)))

        if results["maxfreq"]:
            results["maxfreq"] = max(results["maxfreq"])

            results.update(
                spatial_resolution(self, results["maxfreq"], config.get_model_config().mode)
            )

        return results
