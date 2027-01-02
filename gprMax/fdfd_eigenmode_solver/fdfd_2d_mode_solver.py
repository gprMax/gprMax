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

import math

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.linalg import eig
from scipy.sparse import bmat, coo_matrix, diags
from scipy.sparse.linalg import LinearOperator, eigs, splu

import gprMax.config as config
from gprMax.fdfd_eigenmode_solver.numerical_dispersion import (
    discrete_angular_frequency,
    phase_propagation_constant,
    positive_finite,
    spatially_resolved,
)
from gprMax.fdfd_eigenmode_solver.residuals import eigenpair_residuals, normalized_defect
from gprMax.fdfd_eigenmode_solver.surface_impedance_operator import (
    BoundaryAmpereRow,
    BoundaryMagneticTerm,
    FDFDSurfaceBoundary,
)
from gprMax.modal_window import PMC_WINDOW_EDGES, release_pmc_edges, window_edge_face


class _StaticConstraintOperator(LinearOperator):
    """Apply A - B D^-1 C without forming a dense Schur complement."""

    def __init__(self, A, B, C, D):
        self.A, self.B, self.C, self.D = A, B, C, D
        try:
            self.factor = splu(D.tocsc())
        except RuntimeError as exc:
            raise ValueError("Singular magnetic reconstruction at Yee PEC samples.") from exc
        super().__init__(dtype=np.dtype(np.complex128), shape=A.shape)

    def _matvec(self, values):
        return self.A @ values - self.B @ self.factor.solve(self.C @ values)

    def _matmat(self, values):
        return self._matvec(values)

    def toarray(self):
        # Used only by the small-problem dense eigensolver.
        return self @ np.eye(self.shape[0], dtype=np.complex128)

    def shift_inverse(self, shift):
        # The upper block of this sparse inverse is exactly (Schur-shift I)^-1.
        size = self.shape[0]
        shifted = self.A - diags(np.full(size, shift), format="csr")
        factor = splu(bmat([[shifted, self.B], [self.C, self.D]], format="csc"))

        def apply(values):
            rhs = np.zeros((size + self.D.shape[0], *values.shape[1:]), dtype=np.complex128)
            rhs[:size] = values
            return factor.solve(rhs)[:size]

        return LinearOperator(self.shape, matvec=apply, matmat=apply, dtype=self.dtype)


class FDFD_2D_mode_solver:
    """2D full-vector FDFD mode solver on a local staggered Yee grid.

    The solver works in a local coordinate system:

        u, v: transverse source-plane axes
        w: propagation-normal axis

    Material arrays are sampled directly at the matching Yee component
    locations.  For a transverse cell region with shape ``(Nu, Nv)`` the
    expected component shapes are:

        eps_r_uu, E_u, H_v: (Nu,     Nv + 1)
        eps_r_vv, E_v, H_u: (Nu + 1, Nv)
        eps_r_ww, E_w:      (Nu + 1, Nv + 1)
        mu_r_uu, H_u:       (Nu + 1, Nv)
        mu_r_vv, H_v:       (Nu,     Nv + 1)
        mu_r_ww, H_w:       (Nu,     Nv)

    Electric PEC and magnetic PMC masks constrain the corresponding component
    DOFs. H adjacent to a PEC electric sample is reconstructed from the static
    Faraday constraint, rather than assumed zero. A PMC tangential-H constraint
    still constrains the collocated, surface-normal transverse E component.
    Non-finite electric and magnetic material entries are interpreted as PEC
    and PMC respectively, then replaced by finite placeholders after the masks
    have been built.

    ``surface_boundary`` supplies impedance-volume topology independently of
    PEC/PMC masks. Its retained-component masks remove interior volume DOFs,
    while each integral Ampere row replaces the corresponding standard curl
    row and electric material coefficient.

    ``pmc_edges`` names window edges (``u_min``, ``u_max``, ``v_min``,
    ``v_max``) that lie on a PMC symmetry boundary of the FDTD domain. On
    such an edge the artificial PEC is removed from the tangential E samples
    (except where they also lie on a non-PMC edge), and the Ampere rows of
    those samples use the image-theory ghost value of tangential H (odd about
    the edge), matching the FDTD PMC symmetry update.

    Optional ``fdtd_dt`` (seconds) and ``propagation_spacing`` (metres)
    match the time and normal spatial difference symbols to FDTD.
    ``omega`` and ``k0`` are the physical angular frequency and vacuum
    wavenumber; ``operator_omega`` and ``operator_k0`` are the temporal
    difference symbol and its normalization by c.
    ``operator_neff`` controls field reconstruction; public ``complex_neff``
    is phase beta / k0. Material arrays use the solver's ``operator_omega``
    normalization, including the supplied surface-boundary coefficients.

    ``mode_solver="cuda"`` or ``"metal"`` selects a GPU shift-invert solve.
    The default is ``"cpu"``. Near-full spectra still use dense SciPy.

    After :meth:`solve`, ``raw_powers`` contains the complex Poynting power
    before normalization. ``forward_power_metrics`` is its real part divided
    by a positive, E/H-balanced transverse field norm; ``power_valid`` applies
    the class tolerance to that signed, scale-independent ratio.
    """

    FORWARD_POWER_METRIC_TOLERANCE = 1e-8

    def __init__(
        self,
        frequency,
        du,
        dv,
        mode_index,
        eps_r_uu,
        eps_r_vv,
        eps_r_ww,
        mu_r_uu,
        mu_r_vv,
        mu_r_ww,
        pec_u_mask=None,
        pec_v_mask=None,
        pec_w_mask=None,
        pmc_u_mask=None,
        pmc_v_mask=None,
        pmc_w_mask=None,
        guess=None,
        surface_boundary=None,
        *,
        artificial_pec_masks=None,
        fdtd_dt=None,
        propagation_spacing=None,
        pmc_edges=(),
        mode_solver="cpu",
    ):
        if mode_solver not in ("cpu", "cuda", "metal"):
            raise ValueError("FDFD mode_solver must be 'cpu', 'cuda' or 'metal'")
        self.mode_solver = mode_solver
        self.epsilon0 = config.sim_config.em_consts["e0"]
        self.mu0 = config.sim_config.em_consts["m0"]
        self.c = config.sim_config.em_consts["c"]
        self.eta0 = config.sim_config.em_consts["z0"]
        self.frequency = positive_finite(frequency, "frequency")
        self.fdtd_dt = None if fdtd_dt is None else positive_finite(fdtd_dt, "fdtd_dt")
        self.propagation_spacing = (
            None if propagation_spacing is None else positive_finite(propagation_spacing, "propagation_spacing")
        )
        self.omega = 2 * np.pi * self.frequency
        self.k0 = self.omega / self.c
        self.operator_omega = discrete_angular_frequency(self.frequency, self.fdtd_dt)
        self.operator_k0 = self.operator_omega / self.c

        self.du = positive_finite(du, "du")
        self.dv = positive_finite(dv, "dv")
        self.normalized_du = self.operator_k0 * self.du
        self.normalized_dv = self.operator_k0 * self.dv
        self.mode_index = int(mode_index)
        self.num_modes = self.mode_index + 1

        self.eps_r_uu = self._to_solver_array(eps_r_uu)
        self.eps_r_vv = self._to_solver_array(eps_r_vv)
        self.eps_r_ww = self._to_solver_array(eps_r_ww)
        self.mu_r_uu = self._to_solver_array(mu_r_uu)
        self.mu_r_vv = self._to_solver_array(mu_r_vv)
        self.mu_r_ww = self._to_solver_array(mu_r_ww)

        self.Nu, self.Nv = self.mu_r_ww.shape
        if self.Nu <= 0 or self.Nv <= 0:
            raise ValueError("Local transverse Yee cell shape must be positive.")
        self.shape_cell = (self.Nu, self.Nv)
        self.shape_eu = (self.Nu, self.Nv + 1)
        self.shape_ev = (self.Nu + 1, self.Nv)
        self.shape_ew = (self.Nu + 1, self.Nv + 1)
        self.shape_hu = self.shape_ev
        self.shape_hv = self.shape_eu
        self.shape_hw = self.shape_cell

        self.n_eu = int(np.prod(self.shape_eu))
        self.n_ev = int(np.prod(self.shape_ev))
        self.n_ew = int(np.prod(self.shape_ew))
        self.n_hu = int(np.prod(self.shape_hu))
        self.n_hv = int(np.prod(self.shape_hv))
        self.n_hw = int(np.prod(self.shape_hw))
        self.n_e_transverse = self.n_eu + self.n_ev
        self.n_h_transverse = self.n_hu + self.n_hv

        self._validate_material_shapes()
        self.pec_u_mask = self._component_constraint_mask(self.eps_r_uu, pec_u_mask, self.shape_eu)
        self.pec_v_mask = self._component_constraint_mask(self.eps_r_vv, pec_v_mask, self.shape_ev)
        self.pec_w_mask = self._component_constraint_mask(self.eps_r_ww, pec_w_mask, self.shape_ew)
        self.pmc_u_mask = self._component_constraint_mask(self.mu_r_uu, pmc_u_mask, self.shape_hu)
        self.pmc_v_mask = self._component_constraint_mask(self.mu_r_vv, pmc_v_mask, self.shape_hv)
        self.pmc_w_mask = self._component_constraint_mask(self.mu_r_ww, pmc_w_mask, self.shape_hw)

        # Keep geometry provenance before adding the numerical window rim.
        # The combined masks constrain fields; only physical masks imply walls.
        self.physical_pec_u_mask = self.pec_u_mask.copy()
        self.physical_pec_v_mask = self.pec_v_mask.copy()
        self.physical_pec_w_mask = self.pec_w_mask.copy()
        self.physical_pmc_u_mask = self.pmc_u_mask.copy()
        self.physical_pmc_v_mask = self.pmc_v_mask.copy()
        self.physical_pmc_w_mask = self.pmc_w_mask.copy()
        if artificial_pec_masks is None:
            self.artificial_pec_masks = tuple(
                np.zeros_like(getattr(self, f"pec_{axis}_mask")) for axis in "uvw"
            )
        else:
            self.artificial_pec_masks = tuple(
                np.asarray(mask, dtype=bool).copy() for mask in artificial_pec_masks
            )
        if len(self.artificial_pec_masks) != 3:
            raise ValueError("artificial_pec_masks must contain three component masks.")
        self.pmc_edges = self._validated_pmc_edges(pmc_edges)
        if self.pmc_edges:
            self.artificial_pec_masks = self._release_pmc_edges(self.artificial_pec_masks)
        for axis, rim in zip("uvw", self.artificial_pec_masks):
            mask = getattr(self, f"pec_{axis}_mask")
            if rim.shape != mask.shape:
                raise ValueError("Artificial PEC mask shape must match its Yee component.")
            mask |= rim

        # PEC clamps E only. The corresponding H samples obey Faraday's law,
        # including when object ordering produces non-voxel PEC boundaries.
        self.hu_constraint_mask = self.pmc_u_mask.copy()
        self.hv_constraint_mask = self.pmc_v_mask.copy()

        # By electromagnetic duality, tangential PMC H_v constrains normal E_u,
        # and tangential PMC H_u constrains normal E_v. Tangential E remains free.
        self.eu_constraint_mask = self.pec_u_mask | self.pmc_v_mask
        self.ev_constraint_mask = self.pec_v_mask | self.pmc_u_mask

        self.eps_r_uu[self.pec_u_mask] = 1.0 + 0j
        self.eps_r_vv[self.pec_v_mask] = 1.0 + 0j
        self.eps_r_ww[self.pec_w_mask] = 1.0 + 0j
        self.mu_r_uu[self.pmc_u_mask] = 1.0 + 0j
        self.mu_r_vv[self.pmc_v_mask] = 1.0 + 0j
        self.mu_r_ww[self.pmc_w_mask] = 1.0 + 0j

        # SIBC row coefficients include surface admittance, not just bulk
        # permittivity. Choose the spectral shift before installing them.
        self.guess = guess if guess is not None else self._default_guess()
        self.surface_boundary = surface_boundary
        self._prepare_surface_boundary()

        self.free_eu_mask = self.surface_electric_retained[0].ravel(order="F").copy()
        self.free_ev_mask = self.surface_electric_retained[1].ravel(order="F").copy()
        self.free_ew_mask = self.surface_electric_retained[2].ravel(order="F").copy()
        self.free_hu_mask = self.surface_magnetic_retained[0].ravel(order="F").copy()
        self.free_hv_mask = self.surface_magnetic_retained[1].ravel(order="F").copy()
        self.free_hw_mask = self.surface_magnetic_retained[2].ravel(order="F").copy()
        self.free_eu_mask &= ~self.pec_u_mask.ravel(order="F")
        self.free_ev_mask &= ~self.pec_v_mask.ravel(order="F")
        self.free_ew_mask &= ~self.pec_w_mask.ravel(order="F")
        self.free_hu_mask &= ~self.pmc_u_mask.ravel(order="F")
        self.free_hv_mask &= ~self.pmc_v_mask.ravel(order="F")
        self.free_hw_mask &= ~self.pmc_w_mask.ravel(order="F")
        self.free_eu_mask &= ~self.pmc_v_mask.ravel(order="F")
        self.free_ev_mask &= ~self.pmc_u_mask.ravel(order="F")
        self.free_euv_mask = np.concatenate((self.free_eu_mask, self.free_ev_mask))
        self.free_huv_mask = np.concatenate((self.free_hu_mask, self.free_hv_mask))

        self.eigenvalues = None
        self.eigenvectors = None
        self.operator_neff = None
        self.beta = None
        self.complex_neff = None
        self.real_neff = None
        self.raw_powers = None
        self.forward_power_metrics = None
        self.power_valid = None
        self.powers = None

        self._init_operators()

    @staticmethod
    def _to_solver_array(values):
        return np.asarray(values, dtype=np.complex128).copy()

    def _validate_material_shapes(self):
        expected = {
            "eps_r_uu": self.shape_eu,
            "eps_r_vv": self.shape_ev,
            "eps_r_ww": self.shape_ew,
            "mu_r_uu": self.shape_hu,
            "mu_r_vv": self.shape_hv,
            "mu_r_ww": self.shape_hw,
        }
        for name, shape in expected.items():
            actual = getattr(self, name).shape
            if actual != shape:
                raise ValueError(
                    f"{name} shape {actual} does not match expected local Yee shape {shape}."
                )

    def _component_constraint_mask(self, values, explicit_mask, expected_shape):
        mask = ~np.isfinite(values)
        if explicit_mask is not None:
            explicit_mask = np.asarray(explicit_mask, dtype=bool)
            if explicit_mask.shape != expected_shape:
                raise ValueError(
                    f"Constraint mask shape {explicit_mask.shape} does not match expected shape {expected_shape}."
                )
            mask |= explicit_mask
        return mask

    def _prepare_surface_boundary(self):
        """Validate and install impedance-volume topology and boundary rows."""
        electric_shapes = (self.shape_eu, self.shape_ev, self.shape_ew)
        magnetic_shapes = (self.shape_hu, self.shape_hv, self.shape_hw)
        if self.surface_boundary is None:
            self.surface_electric_retained = tuple(
                np.ones(shape, dtype=bool) for shape in electric_shapes
            )
            self.surface_magnetic_retained = tuple(
                np.ones(shape, dtype=bool) for shape in magnetic_shapes
            )
            self.surface_boundary_rows = ()
            return
        if not isinstance(self.surface_boundary, FDFDSurfaceBoundary):
            raise TypeError("surface_boundary must be an FDFDSurfaceBoundary")

        self.surface_electric_retained = self._validated_retained_masks(
            self.surface_boundary.electric_retained,
            electric_shapes,
            "electric",
        )
        self.surface_magnetic_retained = self._validated_retained_masks(
            self.surface_boundary.magnetic_retained,
            magnetic_shapes,
            "magnetic",
        )

        electric_constraints = (
            self.eu_constraint_mask,
            self.ev_constraint_mask,
            self.pec_w_mask,
        )
        magnetic_constraints = (
            self.hu_constraint_mask,
            self.hv_constraint_mask,
            self.pmc_w_mask,
        )
        allowed_magnetic_axes = ({2}, {2}, {0, 1})
        rows = []
        occupied = set()
        for row in self.surface_boundary.rows:
            if not isinstance(row, BoundaryAmpereRow):
                raise TypeError("surface boundary rows must be BoundaryAmpereRow objects")
            axis = self._validated_axis(row.electric_axis, "electric")
            index = self._validated_component_index(
                row.electric_index,
                electric_shapes[axis],
                f"surface electric axis {axis}",
            )
            key = (axis, index)
            if key in occupied:
                raise ValueError(f"duplicate surface Ampere row for electric component {key}")
            occupied.add(key)
            if not self.surface_electric_retained[axis][index]:
                raise ValueError(f"surface Ampere row {key} is marked as excluded")
            if electric_constraints[axis][index]:
                raise ValueError(f"surface Ampere row {key} conflicts with a PEC/PMC constraint")

            area = float(row.retained_dual_area)
            relative_permittivity = complex(row.relative_permittivity)
            if not np.isfinite(area) or area <= 0:
                raise ValueError(f"surface Ampere row {key} has invalid retained dual area")
            if not np.isfinite(relative_permittivity):
                raise ValueError(f"surface Ampere row {key} has non-finite permittivity")
            if not row.magnetic_terms:
                raise ValueError(f"surface Ampere row {key} has no magnetic circulation terms")

            term_weights = {}
            for term in row.magnetic_terms:
                if not isinstance(term, BoundaryMagneticTerm):
                    raise TypeError(
                        "surface boundary magnetic terms must be BoundaryMagneticTerm objects"
                    )
                magnetic_axis = self._validated_axis(term.axis, "magnetic")
                if magnetic_axis not in allowed_magnetic_axes[axis]:
                    raise ValueError(
                        f"surface electric axis {axis} cannot use magnetic axis {magnetic_axis}"
                    )
                magnetic_index = self._validated_component_index(
                    term.index,
                    magnetic_shapes[magnetic_axis],
                    f"surface magnetic axis {magnetic_axis}",
                )
                line_weight = float(term.line_weight)
                if not np.isfinite(line_weight) or line_weight == 0:
                    raise ValueError(f"surface Ampere row {key} has invalid line weight")
                if not self.surface_magnetic_retained[magnetic_axis][magnetic_index]:
                    raise ValueError(
                        f"surface Ampere row {key} references an excluded magnetic component"
                    )
                if magnetic_constraints[magnetic_axis][magnetic_index]:
                    raise ValueError(
                        f"surface Ampere row {key} references a PEC/PMC-constrained magnetic component"
                    )
                term_key = (magnetic_axis, magnetic_index)
                term_weights[term_key] = term_weights.get(term_key, 0.0) + line_weight

            terms = tuple(
                BoundaryMagneticTerm(axis, index, line_weight)
                for (axis, index), line_weight in sorted(term_weights.items())
                if line_weight != 0
            )
            if not terms:
                raise ValueError(f"surface Ampere row {key} has zero net magnetic circulation")

            canonical_row = BoundaryAmpereRow(
                electric_axis=axis,
                electric_index=index,
                retained_dual_area=area,
                relative_permittivity=relative_permittivity,
                magnetic_terms=terms,
            )
            rows.append(canonical_row)
            (self.eps_r_uu, self.eps_r_vv, self.eps_r_ww)[axis][index] = relative_permittivity
        self.surface_boundary_rows = tuple(rows)

    @staticmethod
    def _validated_retained_masks(masks, expected_shapes, field_kind):
        if len(masks) != 3:
            raise ValueError(f"surface {field_kind} retained masks must contain three components")
        validated = []
        for axis, (mask, shape) in enumerate(zip(masks, expected_shapes)):
            array = np.asarray(mask, dtype=bool)
            if array.shape != shape:
                raise ValueError(
                    f"surface {field_kind} axis {axis} retained mask shape {array.shape} "
                    f"does not match expected shape {shape}"
                )
            validated.append(array.copy())
        return tuple(validated)

    @staticmethod
    def _validated_axis(axis, field_kind):
        if isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer)):
            raise ValueError(f"surface {field_kind} axis must be an integer in [0, 2]")
        axis = int(axis)
        if axis < 0 or axis > 2:
            raise ValueError(f"surface {field_kind} axis must be an integer in [0, 2]")
        return axis

    @staticmethod
    def _validated_component_index(index, shape, label):
        if len(index) != 2:
            raise ValueError(f"{label} index must contain two entries")
        if any(
            isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            for value in index
        ):
            raise ValueError(f"{label} index entries must be integers")
        index = (int(index[0]), int(index[1]))
        if not (0 <= index[0] < shape[0] and 0 <= index[1] < shape[1]):
            raise ValueError(f"{label} index {index} is outside shape {shape}")
        return index

    PMC_EDGES = PMC_WINDOW_EDGES

    @classmethod
    def _validated_pmc_edges(cls, edges):
        edges = tuple(dict.fromkeys(edges or ()))
        unknown = [edge for edge in edges if edge not in cls.PMC_EDGES]
        if unknown:
            raise ValueError(f"Unknown PMC window edge(s) {unknown}; expected {cls.PMC_EDGES}.")
        return edges

    _edge_face = staticmethod(window_edge_face)

    def _release_pmc_edges(self, masks):
        """Free tangential E on PMC edges, keeping corners shared with other edges.

        Only the artificial rim is released; physical PEC lives in the
        component masks and still constrains its samples. The rule is shared
        with the surface-impedance row filter and the virtual-waveguide check.
        """
        return release_pmc_edges(masks, self.pmc_edges)

    def _pmc_ghost_scale(self, out_shape, axis):
        """Row scale imposing odd tangential H beyond PMC edges along ``axis``.

        The H-derivative rows of boundary E samples have a single interior
        term (the H sample outside the window is implicitly zero). Image theory
        for a PMC wall makes that outside sample the negative of the inside
        one, which doubles the single term.
        """
        nu, nv = out_shape
        scale = np.ones((nu, nv))
        for edge in self.pmc_edges:
            edge_axis, position = self._edge_face(edge)
            if edge_axis != axis:
                continue
            face = [slice(None), slice(None)]
            face[axis] = position
            scale[tuple(face)] = 2.0
        return scale.ravel(order="F")

    def _apply_pmc_ghost_rows(self):
        if not self.pmc_edges:
            return
        def scaled(matrix, out_shape, axis):
            return (diags(self._pmc_ghost_scale(out_shape, axis)) @ matrix).tocsr()

        self.DHU_HV_TO_EW = scaled(self.DHU_HV_TO_EW, self.shape_ew, 0)
        self.DHU_HW_TO_HU = scaled(self.DHU_HW_TO_HU, self.shape_ev, 0)
        self.DHV_HU_TO_EW = scaled(self.DHV_HU_TO_EW, self.shape_ew, 1)
        self.DHV_HW_TO_HV = scaled(self.DHV_HW_TO_HV, self.shape_eu, 1)

    @staticmethod
    def _flat_index(i, j, nu):
        return i + j * nu

    def _difference_matrix_u(self, in_shape, out_shape, scale, forward=True):
        rows = []
        cols = []
        data = []
        in_nu, _ = in_shape
        out_nu, out_nv = out_shape
        for j in range(out_nv):
            for i in range(out_nu):
                row = self._flat_index(i, j, out_nu)
                entries = (
                    ((i + 1, j, 1.0), (i, j, -1.0)) if forward else ((i, j, 1.0), (i - 1, j, -1.0))
                )
                for ci, cj, value in entries:
                    if 0 <= ci < in_shape[0] and 0 <= cj < in_shape[1]:
                        rows.append(row)
                        cols.append(self._flat_index(ci, cj, in_nu))
                        data.append(value / scale)
        return coo_matrix(
            (data, (rows, cols)), shape=(out_nu * out_nv, in_shape[0] * in_shape[1])
        ).tocsr()

    def _difference_matrix_v(self, in_shape, out_shape, scale, forward=True):
        rows = []
        cols = []
        data = []
        in_nu, _ = in_shape
        out_nu, out_nv = out_shape
        for j in range(out_nv):
            for i in range(out_nu):
                row = self._flat_index(i, j, out_nu)
                entries = (
                    ((i, j + 1, 1.0), (i, j, -1.0)) if forward else ((i, j, 1.0), (i, j - 1, -1.0))
                )
                for ci, cj, value in entries:
                    if 0 <= ci < in_shape[0] and 0 <= cj < in_shape[1]:
                        rows.append(row)
                        cols.append(self._flat_index(ci, cj, in_nu))
                        data.append(value / scale)
        return coo_matrix(
            (data, (rows, cols)), shape=(out_nu * out_nv, in_shape[0] * in_shape[1])
        ).tocsr()

    def _init_operators(self):
        du = self.normalized_du
        dv = self.normalized_dv

        self.DEU_EW_TO_EU = self._difference_matrix_u(
            self.shape_ew, self.shape_eu, du, forward=True
        )
        self.DEV_EW_TO_EV = self._difference_matrix_v(
            self.shape_ew, self.shape_ev, dv, forward=True
        )
        self.DEU_EV_TO_HW = self._difference_matrix_u(
            self.shape_ev, self.shape_hw, du, forward=True
        )
        self.DEV_EU_TO_HW = self._difference_matrix_v(
            self.shape_eu, self.shape_hw, dv, forward=True
        )

        self.DHU_HV_TO_EW = -self.DEU_EW_TO_EU.conj().T
        self.DHV_HU_TO_EW = -self.DEV_EW_TO_EV.conj().T
        self.DHU_HW_TO_HU = -self.DEU_EV_TO_HW.conj().T
        self.DHV_HW_TO_HV = -self.DEV_EU_TO_HW.conj().T
        self._apply_pmc_ghost_rows()
        self._apply_surface_ampere_rows()

    def _apply_surface_ampere_rows(self):
        """Replace standard rectangular curl rows by clipped integral rows."""
        if not self.surface_boundary_rows:
            return

        replacements = {
            "DHU_HV_TO_EW": {},
            "DHV_HU_TO_EW": {},
            "DHU_HW_TO_HU": {},
            "DHV_HW_TO_HV": {},
        }
        for boundary_row in self.surface_boundary_rows:
            electric_axis = boundary_row.electric_axis
            electric_shape = (self.shape_eu, self.shape_ev, self.shape_ew)[electric_axis]
            row_index = self._flat_index(*boundary_row.electric_index, electric_shape[0])
            denominator = boundary_row.retained_dual_area * self.operator_k0

            # A longitudinal electric row contains both transverse magnetic
            # derivatives; replacing only one would leave part of the old,
            # unclipped rectangular circulation behind.
            if electric_axis == 2:
                replacements["DHU_HV_TO_EW"][row_index] = {}
                replacements["DHV_HU_TO_EW"][row_index] = {}

            for term in boundary_row.magnetic_terms:
                coefficient = term.line_weight / denominator
                if electric_axis == 0:
                    matrix_name = "DHV_HW_TO_HV"
                    column_shape = self.shape_hw
                elif electric_axis == 1:
                    matrix_name = "DHU_HW_TO_HU"
                    column_shape = self.shape_hw
                    coefficient *= -1
                elif term.axis == 0:
                    matrix_name = "DHV_HU_TO_EW"
                    column_shape = self.shape_hu
                    coefficient *= -1
                else:
                    matrix_name = "DHU_HV_TO_EW"
                    column_shape = self.shape_hv
                column = self._flat_index(*term.index, column_shape[0])
                row_values = replacements[matrix_name].setdefault(row_index, {})
                row_values[column] = row_values.get(column, 0.0) + coefficient

        for matrix_name, rows in replacements.items():
            if rows:
                setattr(
                    self,
                    matrix_name,
                    self._replace_sparse_rows(getattr(self, matrix_name), rows),
                )

    @staticmethod
    def _replace_sparse_rows(matrix, replacements):
        editable = matrix.tolil(copy=True)
        for row, values in replacements.items():
            nonzero = sorted((column, value) for column, value in values.items() if value != 0)
            editable.rows[row] = [column for column, _ in nonzero]
            editable.data[row] = [value for _, value in nonzero]
        return editable.tocsr()

    @staticmethod
    def _diag(values):
        return diags(values.ravel(order="F"), format="csr")

    def _inverse_diag_on_free(self, values, free_mask):
        flat = values.ravel(order="F")
        inverse = np.zeros_like(flat, dtype=np.complex128)
        inverse[free_mask] = 1.0 / flat[free_mask]
        return diags(inverse, format="csr")

    def _solve_reduced(self, operator):
        size = operator.shape[0]
        if size <= self.num_modes:
            raise ValueError(
                f"Not enough unconstrained electric DOFs ({size}) to solve {self.num_modes} modes."
            )

        if size <= self.num_modes + 1:
            eigenvalues, eigenvectors = eig(operator.toarray())
            selection = np.argsort(np.abs(eigenvalues - self.guess))[: self.num_modes]
            eigenvalues = eigenvalues[selection]
            eigenvectors = eigenvectors[:, selection]
        elif self.mode_solver in ("cuda", "metal"):
            from .gpu_modes import solve_gpu_modes

            eigenvalues, eigenvectors = solve_gpu_modes(self.mode_solver, operator, self.guess, self.num_modes)
        else:
            # Keep the ARPACK solve independent of process-global random
            # state.  This is important when a geometry-fixed eigenmode
            # study is restarted in a process that has already performed
            # other randomised work.
            # Repeated eigenvalues need enough Arnoldi vectors to retain
            # the complete eigenspace across restarts. The default ~2*k
            # can converge with a missing partner and return a farther mode.
            ncv = min(size, max(4 * self.num_modes + 1, 40))
            v0 = np.random.default_rng(0).standard_normal(size)
            try:
                options = {"OPinv": operator.shift_inverse(self.guess)} if isinstance(
                    operator, _StaticConstraintOperator
                ) else {}
                eigenvalues, eigenvectors = eigs(
                    operator,
                    k=self.num_modes,
                    sigma=self.guess,
                    v0=v0,
                    ncv=ncv,
                    **options,
                )
            except RuntimeError:
                shifted_guess = self.guess * (1.0 + 1e-9) - 1e-12
                options = {"OPinv": operator.shift_inverse(shifted_guess)} if isinstance(
                    operator, _StaticConstraintOperator
                ) else {}
                eigenvalues, eigenvectors = eigs(
                    operator,
                    k=self.num_modes,
                    sigma=shifted_guess,
                    v0=v0,
                    ncv=ncv,
                    **options,
                )

        order = np.argsort(np.real(eigenvalues))
        return eigenvalues[order], eigenvectors[:, order]

    def _reduce_transverse_operators(self, P, Q):
        """Enforce the actual electric clamps without adding magnetic clamps.

        For s = i*operator_neff, s E = P H and s H = Q E hold on live
        update rows. At PEC E rows the second relation is absent, but the
        first still requires P_c H = 0. Partition H into dynamic (a) and
        static (c) samples, giving s H_c = -P_cc^-1 P_ca Q_a E.
        """
        pec_paired_h = np.concatenate((
            self.pec_v_mask.ravel(order="F"), self.pec_u_mask.ravel(order="F")
        ))
        active = self.free_huv_mask & ~pec_paired_h
        passive = np.flatnonzero(self.free_huv_mask & pec_paired_h)
        P_reduced = P[:, self.free_huv_mask]
        Qa = Q[active, :]
        # H_u pairs with E_v; H_v pairs with E_u, with different block sizes.
        rows = np.where(passive < self.n_hu, self.n_eu + passive, passive - self.n_hu)
        forcing = P[rows, :][:, active] @ Qa
        forcing = forcing[:, self.free_euv_mask]
        forcing.eliminate_zeros()
        if not forcing.nnz:
            # Conventional voxel PEC walls have zero static H. Preserve the
            # ordinary sparse eigenproblem and its cost in that common case.
            Q_reduced = diags(active[self.free_huv_mask].astype(float)) @ Q[self.free_huv_mask, :]
            omega = P_reduced @ Q_reduced
            return P_reduced, Q_reduced, omega[self.free_euv_mask, :][:, self.free_euv_mask]

        D = P[rows, :][:, passive]
        A = P[self.free_euv_mask, :][:, active] @ Qa[:, self.free_euv_mask]
        B = P[self.free_euv_mask, :][:, passive]
        omega = _StaticConstraintOperator(A, B, forcing, D)
        active_positions = active[self.free_huv_mask]

        def reconstruct(values):
            result = np.zeros((P_reduced.shape[1], *values.shape[1:]), dtype=np.complex128)
            result[active_positions] = Qa @ values
            result[~active_positions] = -omega.factor.solve(forcing @ values[self.free_euv_mask])
            return result

        Q_reduced = LinearOperator(
            (P_reduced.shape[1], self.n_e_transverse),
            matvec=reconstruct, matmat=reconstruct, dtype=np.complex128,
        )
        return P_reduced, Q_reduced, omega

    def _assemble_mode_operators(self):
        eps_uu_diag = self._diag(self.eps_r_uu)
        eps_vv_diag = self._diag(self.eps_r_vv)
        mu_uu_diag = self._diag(self.mu_r_uu)
        mu_vv_diag = self._diag(self.mu_r_vv)
        eps_ww_inv = self._inverse_diag_on_free(self.eps_r_ww, self.free_ew_mask)
        mu_ww_inv = self._inverse_diag_on_free(self.mu_r_ww, self.free_hw_mask)

        P11 = self.DEU_EW_TO_EU @ eps_ww_inv @ self.DHV_HU_TO_EW
        P12 = -(self.DEU_EW_TO_EU @ eps_ww_inv @ self.DHU_HV_TO_EW + mu_vv_diag)
        P21 = self.DEV_EW_TO_EV @ eps_ww_inv @ self.DHV_HU_TO_EW + mu_uu_diag
        P22 = -self.DEV_EW_TO_EV @ eps_ww_inv @ self.DHU_HV_TO_EW
        P = bmat([[P11, P12], [P21, P22]], format="csr")

        Q11 = self.DHU_HW_TO_HU @ mu_ww_inv @ self.DEV_EU_TO_HW
        Q12 = -(self.DHU_HW_TO_HU @ mu_ww_inv @ self.DEU_EV_TO_HW + eps_vv_diag)
        Q21 = self.DHV_HW_TO_HV @ mu_ww_inv @ self.DEV_EU_TO_HW + eps_uu_diag
        Q22 = -self.DHV_HW_TO_HV @ mu_ww_inv @ self.DEU_EV_TO_HW
        Q = bmat([[Q11, Q12], [Q21, Q22]], format="csr")

        P_reduced, Q_reduced, omega_matrix = self._reduce_transverse_operators(P, Q)
        return (P_reduced, Q_reduced, eps_ww_inv, mu_ww_inv), omega_matrix

    def solve(self):
        field_operators, omega_matrix = self._assemble_mode_operators()
        if getattr(self, "retain_tracking_operator", False):
            self.mode_tracking_operator = omega_matrix
            self.mode_tracking_field_operators = field_operators
        eigenvalues, reduced_eigenvectors = self._solve_reduced(omega_matrix)
        self._reconstruct(field_operators, omega_matrix, eigenvalues, reduced_eigenvectors)

    def _reconstruct(self, field_operators, omega_matrix, eigenvalues, reduced_eigenvectors):
        """Recover the same staggered fields for native and projected solves."""
        P_reduced, Q_reduced, eps_ww_inv, mu_ww_inv = field_operators
        self.num_modes = len(eigenvalues)
        eigenvectors = np.zeros((self.n_e_transverse, self.num_modes), dtype=np.complex128)
        eigenvectors[self.free_euv_mask, :] = reduced_eigenvectors

        self.eigenvalues = eigenvalues
        self.eigenvectors = eigenvectors
        cutoff_h = self._prepare_cutoff_fields(omega_matrix, Q_reduced)
        self.operator_neff = self._passive_positive_neff(-self.eigenvalues)

        self._calculate_fields(Q_reduced, eps_ww_inv, mu_ww_inv, cutoff_h)
        if getattr(self, "calculate_diagnostics", False):
            self.eigenpair_residuals = eigenpair_residuals(
                omega_matrix, self.eigenvectors[self.free_euv_mask], self.eigenvalues
            )
            electric, magnetic = self._transverse_field_columns()
            roots = 1j * self.operator_neff
            # Include the static Faraday equations at PEC E samples, not just
            # the eigenproblem's free electric rows. PMC-paired rows are absent.
            faraday_rows = np.concatenate((
                (self.surface_electric_retained[0] & ~self.pmc_v_mask).ravel(order="F"),
                (self.surface_electric_retained[1] & ~self.pmc_u_mask).ravel(order="F"),
            ))
            reconstructed_e = (P_reduced @ magnetic)[faraday_rows, :]
            field_target = (electric * roots)[faraday_rows, :]
            field_norm = np.linalg.norm(electric, axis=0) + np.linalg.norm(magnetic, axis=0)
            self.field_residuals = normalized_defect(reconstructed_e, field_target, field_norm)
            if cutoff_h is not None:
                cutoff = self.eigenvalues == 0
                ampere_defect = normalized_defect(
                    Q_reduced @ electric[:, cutoff], np.zeros_like(cutoff_h), field_norm[cutoff]
                )
                self.field_residuals[cutoff] = np.maximum(self.field_residuals[cutoff], ampere_defect)

        self._orient_backward_modes_to_forward_power(
            Q_reduced,
            eps_ww_inv,
            mu_ww_inv,
            cutoff_h,
        )
        wavenumber = self.operator_k0 * self.operator_neff
        self.beta = phase_propagation_constant(wavenumber, self.propagation_spacing)
        self.complex_neff = self.beta / self.k0
        self.real_neff = np.real(self.complex_neff)
        self.spatially_resolved = spatially_resolved(wavenumber, self.propagation_spacing)
        self._normalize_modes_to_power()
        self._align_modes_for_real_profile_power()
        self._set_modal_fields()

    def _prepare_cutoff_fields(self, operator, q):
        """Resolve the zero-root span into electric and magnetic cutoff fields."""
        self._cutoff_magnetic_basis = None
        stencil_scale = (self.operator_k0 * min(self.du, self.dv)) ** -2
        roundoff = 128 * np.finfo(float).eps * max(1., abs(self.guess), stencil_scale)
        candidates = np.flatnonzero(abs(self.eigenvalues) <= roundoff)
        if not candidates.size:
            return None
        vectors = self.eigenvectors[:, candidates]
        defect = np.linalg.norm(operator @ vectors[self.free_euv_mask], axis=0)
        norms = np.linalg.norm(vectors, axis=0)
        valid = (norms > 0) & (defect <= 8 * roundoff * norms)
        if np.any(self.eigenvalues[candidates[~valid]] == 0):
            raise ValueError("A zero-eigenvalue candidate fails the reduced cutoff defect check.")
        cutoff = candidates[valid]
        if not cutoff.size:
            return None

        # At zero root, Q E = 0 and P H = 0. Q maps the reduced nullspace
        # of P Q to the magnetic solutions. Its nullspace within that span
        # supplies the electric solutions, even for a mixed TE/TM return.
        vectors, triangular = np.linalg.qr(self.eigenvectors[:, cutoff])
        if np.linalg.matrix_rank(triangular) != cutoff.size:
            raise ValueError("The reduced cutoff eigenvectors do not span the requested modes.")
        image = q @ vectors
        left, singular, right_h = np.linalg.svd(image, full_matrices=image.shape[0] < image.shape[1])
        rank = np.count_nonzero(singular > 8 * roundoff)
        vectors = vectors @ right_h.conj().T
        vectors[:, :rank] /= singular[:rank]
        self.eigenvectors[:, cutoff] = vectors
        self.eigenvalues[cutoff] = 0
        magnetic = np.zeros_like(image)
        magnetic[:, :rank] = left[:, :rank]
        self._cutoff_magnetic_basis = left[:, :rank], vectors[:, :rank]
        return magnetic

    def _calculate_fields(self, Q_reduced, eps_ww_inv, mu_ww_inv, cutoff_h):
        # eigenvalue = -operator_neff^2, so the branch consistent with
        # exp(+j*omega*t - j*beta*w) is sqrt(eigenvalue) = +j*operator_neff.
        # Reuse the selected propagation branch when reconstructing H.
        sqrt_eigenvalues = 1j * self.operator_neff
        cutoff = self.eigenvalues == 0
        if np.any((sqrt_eigenvalues == 0) & ~cutoff):
            raise ValueError("Propagation root vanished for a nonzero eigenvalue.")
        inverse = np.divide(1., sqrt_eigenvalues, out=np.zeros_like(sqrt_eigenvalues), where=~cutoff)
        electric = self.eigenvectors.copy()
        huv_reduced = (Q_reduced @ electric) * inverse
        if cutoff_h is not None:
            magnetic_rank = self._cutoff_magnetic_basis[0].shape[1]
            electric[:, np.flatnonzero(cutoff)[:magnetic_rank]] = 0.
            huv_reduced[:, cutoff] = cutoff_h
        eu_flat = electric[:self.n_eu]
        ev_flat = electric[self.n_eu:]
        huv_flat = np.zeros((self.n_h_transverse, self.num_modes), dtype=np.complex128)
        huv_flat[self.free_huv_mask, :] = huv_reduced
        hu_norm = np.asarray(huv_flat[: self.n_hu, :], dtype=np.complex128)
        hv_norm = np.asarray(huv_flat[self.n_hu :, :], dtype=np.complex128)
        ew_flat = np.asarray(
            eps_ww_inv @ (self.DHU_HV_TO_EW @ hv_norm - self.DHV_HU_TO_EW @ hu_norm),
            dtype=np.complex128,
        )
        hw_norm = np.asarray(
            mu_ww_inv @ (self.DEU_EV_TO_HW @ ev_flat - self.DEV_EU_TO_HW @ eu_flat),
            dtype=np.complex128,
        )

        self.Eu = self._unflatten_modes(eu_flat, self.shape_eu)
        self.Ev = self._unflatten_modes(ev_flat, self.shape_ev)
        self.Ew = self._unflatten_modes(ew_flat, self.shape_ew)
        self.Hu = self._unflatten_modes(1j * hu_norm / self.eta0, self.shape_hu)
        self.Hv = self._unflatten_modes(1j * hv_norm / self.eta0, self.shape_hv)
        self.Hw = self._unflatten_modes(1j * hw_norm / self.eta0, self.shape_hw)
        self._zero_constrained_fields()

    @staticmethod
    def _unflatten_modes(flat_modes, shape):
        return np.asarray(flat_modes, dtype=np.complex128).reshape(
            (*shape, flat_modes.shape[1]), order="F"
        )

    def _zero_constrained_fields(self):
        self.Eu[self.eu_constraint_mask | ~self.surface_electric_retained[0], :] = 0.0
        self.Ev[self.ev_constraint_mask | ~self.surface_electric_retained[1], :] = 0.0
        self.Ew[self.pec_w_mask | ~self.surface_electric_retained[2], :] = 0.0
        self.Hu[self.hu_constraint_mask | ~self.surface_magnetic_retained[0], :] = 0.0
        self.Hv[self.hv_constraint_mask | ~self.surface_magnetic_retained[1], :] = 0.0
        self.Hw[self.pmc_w_mask | ~self.surface_magnetic_retained[2], :] = 0.0

    def tracking_field_residuals(self, indices):
        """Check all reconstructed E/H components after a tracking rotation."""
        indices = np.asarray(indices, dtype=int)
        fields = tuple(getattr(self, name)[..., indices] for name in ("Eu", "Ev", "Ew", "Hu", "Hv", "Hw"))
        return self._field_residuals(fields, self.operator_neff[indices], self.mode_tracking_field_operators)

    def trial_field_residuals(self, fields, operator_neff):
        """Check trial native E/H fields at this frequency without an eigensolve."""
        operators, _ = self._assemble_mode_operators()
        return self._field_residuals(fields, operator_neff, operators)

    def _field_residuals(self, fields, operator_neff, operators):
        p, q, eps_inv, mu_inv = operators
        roots = 1j * np.asarray(operator_neff)
        eu, ev, ew, hu, hv, hw = (field.reshape(-1, roots.size, order="F") for field in fields)
        electric = np.vstack((eu, ev))
        magnetic = -1j * self.eta0 * np.vstack((hu, hv))
        e_rows = np.concatenate((
            (self.surface_electric_retained[0] & ~self.pmc_v_mask).ravel(order="F"),
            (self.surface_electric_retained[1] & ~self.pmc_u_mask).ravel(order="F"),
        ))
        ez = eps_inv @ (self.DHU_HV_TO_EW @ magnetic[self.n_hu:]
                        - self.DHV_HU_TO_EW @ magnetic[:self.n_hu])
        hz = mu_inv @ (self.DEU_EV_TO_HW @ electric[self.n_eu:]
                       - self.DEV_EU_TO_HW @ electric[:self.n_eu])
        ez_rows = (~self.pec_w_mask & self.surface_electric_retained[2]).ravel(order="F")
        hz_rows = (~self.pmc_w_mask & self.surface_magnetic_retained[2]).ravel(order="F")
        pairs = (
            ((p @ magnetic[self.free_huv_mask])[e_rows], (electric * roots)[e_rows]),
            (q @ electric, (magnetic * roots)[self.free_huv_mask]),
            (ez[ez_rows], ew[ez_rows]),
            (hz[hz_rows], (-1j * self.eta0 * hw)[hz_rows]),
        )
        # Use the full E/H scale for longitudinal equations: pure TE/TM
        # fields have a zero longitudinal component, not a singular residual.
        scale = np.linalg.norm(electric, axis=0) + np.linalg.norm(magnetic, axis=0)
        return np.max([np.linalg.norm(a-b, axis=0) / np.maximum(
            np.maximum(np.linalg.norm(a, axis=0) + np.linalg.norm(b, axis=0), scale), 1e-300
        ) for a, b in pairs], axis=0)

    def _transverse_field_columns(self):
        electric = np.vstack((self.Eu.reshape(self.n_eu, -1, order="F"),
                              self.Ev.reshape(self.n_ev, -1, order="F")))
        magnetic = -1j * self.eta0 * np.vstack((self.Hu.reshape(self.n_hu, -1, order="F"),
                                                self.Hv.reshape(self.n_hv, -1, order="F")))
        return electric, magnetic[self.free_huv_mask]

    def tracking_reduced_vectors(self, indices):
        """Map physical fields to reduced vectors, including magnetic cutoff states."""
        electric = np.vstack((self.Eu.reshape(self.n_eu, -1, order="F")[:, indices],
                              self.Ev.reshape(self.n_ev, -1, order="F")[:, indices]))
        if self._cutoff_magnetic_basis is not None:
            cutoff = self.eigenvalues[indices] == 0
            if np.any(cutoff):
                _, magnetic = self._transverse_field_columns()
                basis, preimage = self._cutoff_magnetic_basis
                electric[:, cutoff] += preimage @ (basis.conj().T @ magnetic[:, indices[cutoff]])
        return electric

    def _set_modal_fields(self):
        self.modal_Eu = self.Eu[:, :, self.mode_index]
        self.modal_Ev = self.Ev[:, :, self.mode_index]
        self.modal_Ew = self.Ew[:, :, self.mode_index]
        self.modal_Hu = self.Hu[:, :, self.mode_index]
        self.modal_Hv = self.Hv[:, :, self.mode_index]
        self.modal_Hw = self.Hw[:, :, self.mode_index]
        self.modal_complex_neff = self.complex_neff[self.mode_index]
        self.modal_real_neff = self.real_neff[self.mode_index]
        self.modal_raw_power = self.raw_powers[self.mode_index]
        self.modal_forward_power_metric = self.forward_power_metrics[self.mode_index]
        self.modal_power_valid = self.power_valid[self.mode_index]
        self.modal_power = self.powers[self.mode_index]

    def _field_to_cells(self, field, component):
        if component in ("u", "hv"):
            return 0.5 * (field[:, : self.Nv] + field[:, 1:])
        if component in ("v", "hu"):
            return 0.5 * (field[: self.Nu, :] + field[1:, :])
        if component == "w_e":
            return 0.25 * (
                field[: self.Nu, : self.Nv]
                + field[1:, : self.Nv]
                + field[: self.Nu, 1:]
                + field[1:, 1:]
            )
        if component == "w_h":
            return field
        raise ValueError(f"Unknown component {component!r}.")

    def _mode_transverse_fields_on_cells(self, mode):
        eu = self._field_to_cells(self.Eu[:, :, mode], "u")
        ev = self._field_to_cells(self.Ev[:, :, mode], "v")
        hu = self._field_to_cells(self.Hu[:, :, mode], "hu")
        hv = self._field_to_cells(self.Hv[:, :, mode], "hv")
        return eu, ev, hu, hv

    def _calculate_mode_complex_power(self, mode):
        eu, ev, hu, hv = self._mode_transverse_fields_on_cells(mode)
        poynting_w = eu * np.conj(hv) - ev * np.conj(hu)
        return (
            0.5
            * self.du
            * self.dv
            * complex(
                math.fsum(np.ravel(np.real(poynting_w))),
                math.fsum(np.ravel(np.imag(poynting_w))),
            )
        )

    def _calculate_mode_power(self, mode):
        return float(np.real(self._calculate_mode_complex_power(mode)))

    def _calculate_mode_balanced_power(self, mode):
        """Return a positive E/H-balanced field scale with units of power."""
        eu, ev, hu, hv = self._mode_transverse_fields_on_cells(mode)
        density = (
            np.square(np.abs(eu))
            + np.square(np.abs(ev))
            + self.eta0**2 * (np.square(np.abs(hu)) + np.square(np.abs(hv)))
        ) / (4.0 * self.eta0)
        return math.fsum(np.ravel(density)) * self.du * self.dv

    def _orient_backward_modes_to_forward_power(
        self,
        Q_reduced,
        eps_ww_inv,
        mu_ww_inv,
        cutoff_h,
    ):
        """Select the passive beta branch whose real power points forward.

        A backward-wave mode requires the opposite phase branch, not an
        H-only sign change. Reconstructing the fields after reversing ``neff``
        preserves Maxwell consistency while orienting real energy flow along
        the solver's forward axis.
        """

        reverse = np.zeros(self.num_modes, dtype=bool)
        for mode in range(self.num_modes):
            balanced_power = self._calculate_mode_balanced_power(mode)
            if not np.isfinite(balanced_power) or balanced_power <= 0:
                continue
            metric = np.real(self._calculate_mode_complex_power(mode)) / balanced_power
            candidate = -self.operator_neff[mode]
            tolerance = 1e-12 * max(1.0, abs(candidate))
            reverse[mode] = (
                np.isfinite(metric)
                and metric < -self.FORWARD_POWER_METRIC_TOLERANCE
                and np.imag(candidate) <= tolerance
            )
        if not np.any(reverse):
            return

        self.operator_neff[reverse] *= -1
        self._calculate_fields(Q_reduced, eps_ww_inv, mu_ww_inv, cutoff_h)

    def _real_profile_power_from_fields(self, eu_field, ev_field, hu_field, hv_field):
        eu = self._field_to_cells(np.real(eu_field), "u")
        ev = self._field_to_cells(np.real(ev_field), "v")
        hu = self._field_to_cells(np.real(hu_field), "hu")
        hv = self._field_to_cells(np.real(hv_field), "hv")
        poynting_w = eu * hv - ev * hu
        return math.fsum(np.ravel(np.real(poynting_w))) * self.du * self.dv

    def _calculate_real_profile_power(self, mode):
        return self._real_profile_power_from_fields(
            self.Eu[:, :, mode],
            self.Ev[:, :, mode],
            self.Hu[:, :, mode],
            self.Hv[:, :, mode],
        )

    def _normalize_modes_to_power(self, target_power=1.0):
        """Power-normalize forward modes and safely L2-normalize the rest."""
        self.raw_powers = np.zeros(self.num_modes, dtype=np.complex128)
        self.forward_power_metrics = np.full(self.num_modes, np.nan, dtype=np.float64)
        self.power_valid = np.zeros(self.num_modes, dtype=bool)
        self.powers = np.zeros(self.num_modes, dtype=np.float64)
        for mode in range(self.num_modes):
            raw_power = self._calculate_mode_complex_power(mode)
            balanced_power = self._calculate_mode_balanced_power(mode)
            self.raw_powers[mode] = raw_power
            if np.isfinite(raw_power) and np.isfinite(balanced_power) and balanced_power > 0:
                metric = float(np.real(raw_power) / balanced_power)
                self.forward_power_metrics[mode] = metric
                self.power_valid[mode] = (
                    np.isfinite(metric)
                    and metric > self.FORWARD_POWER_METRIC_TOLERANCE
                    and self.spatially_resolved[mode]
                )
            if not np.isfinite(balanced_power) or balanced_power <= 0:
                raise ValueError(
                    f"Cannot normalize mode {mode}: balanced field power is {balanced_power}."
                )

            normalization_power = (
                float(np.real(raw_power)) if self.power_valid[mode] else balanced_power
            )
            scale = np.sqrt(target_power / normalization_power)
            for field in (self.Eu, self.Ev, self.Ew, self.Hu, self.Hv, self.Hw):
                field[:, :, mode] *= scale
            self.powers[mode] = self._calculate_mode_power(mode)

    def _align_modes_for_real_profile_power(self):
        for mode in range(self.num_modes):
            eu = self.Eu[:, :, mode]
            ev = self.Ev[:, :, mode]
            hu = self.Hu[:, :, mode]
            hv = self.Hv[:, :, mode]
            e_real_h_real = self._real_profile_power_from_fields(
                np.real(eu), np.real(ev), np.real(hu), np.real(hv)
            )
            e_imag_h_imag = self._real_profile_power_from_fields(
                np.imag(eu), np.imag(ev), np.imag(hu), np.imag(hv)
            )
            e_real_h_imag = self._real_profile_power_from_fields(
                np.real(eu), np.real(ev), np.imag(hu), np.imag(hv)
            )
            e_imag_h_real = self._real_profile_power_from_fields(
                np.imag(eu), np.imag(ev), np.real(hu), np.real(hv)
            )
            phase = 0.5 * np.arctan2(
                -0.5 * (e_real_h_imag + e_imag_h_real),
                0.5 * (e_real_h_real - e_imag_h_imag),
            )
            self._rotate_mode(mode, phase)
            if self._calculate_real_profile_power(mode) < 0:
                self._rotate_mode(mode, 0.5 * np.pi)
            self._canonicalize_mode_sign(mode)

    def _canonicalize_mode_sign(self, mode):
        """Fix the remaining plus/minus gauge using tangential electric fields."""
        pivot_vector = np.concatenate((self.Eu[:, :, mode].ravel(), self.Ev[:, :, mode].ravel()))
        pivot = pivot_vector[np.argmax(np.abs(pivot_vector))]
        tolerance = 1e-12 * max(1.0, abs(pivot))
        if np.real(pivot) < -tolerance or (abs(np.real(pivot)) <= tolerance and np.imag(pivot) < 0):
            for field in (self.Eu, self.Ev, self.Ew, self.Hu, self.Hv, self.Hw):
                field[:, :, mode] *= -1

    def _rotate_mode(self, mode, phase):
        phase_factor = np.exp(1j * phase)
        for field in (self.Eu, self.Ev, self.Ew, self.Hu, self.Hv, self.Hw):
            field[:, :, mode] *= phase_factor

    @staticmethod
    def _new_figure(figsize):
        """Build a Figure with its own Agg canvas, bypassing pyplot entirely.

        This keeps plot generation headless-safe without ever touching the
        process-wide matplotlib backend, so importing or using this solver
        cannot override a backend the host application already selected.
        """
        fig = Figure(figsize=figsize, constrained_layout=True)
        FigureCanvasAgg(fig)
        return fig

    def plot_e_fields(self, output_path="fdfd_modes_eu_ev.png"):
        fig = self._new_figure((8, 3 * self.num_modes))
        axes = np.atleast_2d(fig.subplots(self.num_modes, 2))
        for mode in range(self.num_modes):
            for ax, field, component in (
                (axes[mode, 0], np.real(self.Eu[:, :, mode]), "E_u"),
                (axes[mode, 1], np.real(self.Ev[:, :, mode]), "E_v"),
            ):
                image = ax.imshow(field.T, origin="lower", cmap="RdBu_r", aspect="auto")
                ax.set_title(f"Mode {mode + 1} {component}, neff={self.complex_neff[mode]:.6g}")
                ax.set_xlabel("u index")
                ax.set_ylabel("v index")
                fig.colorbar(image, ax=ax)
        fig.savefig(output_path, dpi=200)
        return output_path

    def plot_h_fields(self, output_path="fdfd_modes_hu_hv.png"):
        fig = self._new_figure((8, 3 * self.num_modes))
        axes = np.atleast_2d(fig.subplots(self.num_modes, 2))
        for mode in range(self.num_modes):
            for ax, field, component in (
                (axes[mode, 0], np.real(self.Hu[:, :, mode]), "H_u"),
                (axes[mode, 1], np.real(self.Hv[:, :, mode]), "H_v"),
            ):
                image = ax.imshow(field.T, origin="lower", cmap="RdBu_r", aspect="auto")
                ax.set_title(f"Mode {mode + 1} {component}, neff={self.complex_neff[mode]:.6g}")
                ax.set_xlabel("u index")
                ax.set_ylabel("v index")
                fig.colorbar(image, ax=ax)
        fig.savefig(output_path, dpi=200)
        return output_path

    def plot_pec_component_masks(self, output_path="fdfd_yee_uvw_pec_masks.png"):
        fig = self._new_figure((11, 3))
        axes = fig.subplots(1, 3)
        masks = [
            (self.pec_u_mask.astype(float), "PEC E_u"),
            (self.pec_v_mask.astype(float), "PEC E_v"),
            (self.pec_w_mask.astype(float), "PEC E_w"),
        ]
        for ax, (mask, title) in zip(axes, masks):
            image = ax.imshow(mask.T, origin="lower", cmap="gray_r", aspect="auto")
            ax.set_title(title)
            ax.set_xlabel("u index")
            ax.set_ylabel("v index")
            fig.colorbar(image, ax=ax)
        fig.savefig(output_path, dpi=200)
        return output_path

    @staticmethod
    def _passive_positive_neff(neff_squared):
        root = np.sqrt(neff_squared)
        tolerance = 1e-12 * np.maximum(1.0, np.abs(root))
        flip = (np.real(root) < -tolerance) | (
            (np.abs(np.real(root)) <= tolerance) & (np.imag(root) > tolerance)
        )
        neff = np.where(flip, -root, root)

        real = np.real(neff)
        imag = np.imag(neff)
        real = np.where(np.abs(real) <= tolerance, 0.0, real)
        imag = np.where(np.abs(imag) <= tolerance, 0.0, imag)
        return real + 1j * imag

    def _default_guess(self):
        max_epsilon = max(
            self._max_magnitude(values) for values in (self.eps_r_uu, self.eps_r_vv, self.eps_r_ww)
        )
        max_permeability = max(
            self._max_magnitude(values) for values in (self.mu_r_uu, self.mu_r_vv, self.mu_r_ww)
        )
        return -(max_epsilon * max_permeability)

    @staticmethod
    def _max_magnitude(values):
        finite = np.isfinite(values)
        if not np.any(finite):
            return 1.0
        return float(np.max(np.abs(values[finite])))
