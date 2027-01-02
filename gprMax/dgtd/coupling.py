"""Power-paired tangential traces between a rectangular Yee cavity and tetrahedra."""

from itertools import chain, product

import numpy as np

from gprMax.grid.coordinates import domain_origin, world_position
from numpy.polynomial.legendre import leggauss
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.spatial import cKDTree

from gprMax import config

from .bulk import pole_matrices
from .layers import LayerBoundary, passive_isotropic
from .matching import WHITNEY, matching_candidates, transverse_transform
from .scan import clear_rows, source_label, yee_sources
from .yee_storage import YeeStorage


def _clip(poly, axis, bound, sign):
    """Clip a convex polygon against one edge of a Yee face."""
    out = []
    if len(poly):
        a = poly[-1]
        for b in poly:
            da, db = sign * (a[axis] - bound), sign * (b[axis] - bound)
            if (da < 0) != (db < 0):
                out.append(a + da / (da - db) * (b - a))
            if db >= 0:
                out.append(b)
            a = b
    return out


def _cross_masses(xy, ref, cell_area, quad):
    """Integrate the tangential Yee reconstruction on each triangle/tile intersection."""
    inv = np.linalg.inv((xy[1:] - xy[0]).T)
    bary_quad, weights = quad
    for i, j in product(
        *(range(int(a), int(b)) for a, b in zip(np.floor(xy.min(0)), np.ceil(xy.max(0))))
    ):
        poly = xy
        for axis, lower in enumerate((i, j)):
            poly = _clip(poly, axis, lower, 1)
            poly = _clip(poly, axis, lower + 1, -1)
        cross_mass = np.zeros((ref.count, 4))
        area = 0.0
        for k in range(1, len(poly) - 1):
            tri = np.array([poly[0], poly[k], poly[k + 1]])
            jac = abs(np.linalg.det((tri[1:] - tri[0]).T))
            if jac <= 1e-15:
                continue
            pts = bary_quad @ tri
            rs = (pts - xy[0]) @ inv.T
            basis = ref.basis(np.column_stack((1 - rs.sum(1), rs)))
            u, v = (pts - (i, j)).T
            edges = np.column_stack((1 - v, v, 1 - u, u))
            cross_mass += (basis.T * weights) @ edges * (jac * cell_area)
            area += jac / 2
        if area:
            yield i, j, area, cross_mass


def _quadrature(p):
    x, w = leggauss((p + 4) // 2)
    x, w = (x + 1) / 2, w / 2
    u, v = np.meshgrid(x, x, indexing="ij")
    r, s = u.ravel(), ((1 - u) * v).ravel()
    return np.column_stack((1 - r - s, r, s)), (np.outer(w, w) * (1 - u)).ravel()


class _Triplets:
    def __init__(self):
        self.rows, self.cols, self.values = [], [], []

    def append(self, rows, cols, values):
        if np.isscalar(rows) and np.isscalar(cols) and np.isscalar(values):
            self.rows.append(rows)
            self.cols.append(cols)
            self.values.append(values)
            return
        rows, cols, values = np.broadcast_arrays(rows, cols, values)
        self.rows.extend(rows.ravel())
        self.cols.extend(cols.ravel())
        self.values.extend(values.ravel())

    def csr(self, shape):
        result = coo_matrix((self.values, (self.rows, self.cols)), shape=shape).tocsr()
        result.eliminate_zeros()
        return result


def _field_indices(keys, shape):
    """Component-major indices into three equally shaped gprMax field arrays."""
    if not keys:
        return np.empty(0, dtype=np.int64)
    array = np.array(keys, dtype=np.int64)
    return np.ravel_multi_index(array.T, (3, *shape))


def _sample_owners(op, points):
    """Locate staggered samples in bounded batches, retaining the first DG trace."""
    from .geometry import control_points, reference_points

    tree = cKDTree(points)
    owner = np.full(len(points), -1, np.intp)
    bary = np.empty((len(points), 4))
    # Use each tetrahedron's own Bernstein hull. One large cell must not enlarge
    # the search radius for all the small cells of a graded mesh.
    for first in range(0, op.physical_count, 2048):
        xyz = control_points(op, slice(first, min(first + 2048, op.physical_count)))
        centers = xyz.mean(axis=1)
        radii = np.linalg.norm(xyz - centers[:, None], axis=2).max(axis=1) * (1 + 1e-10)
        counts = tree.query_ball_point(centers, radii, return_length=True)
        end = np.cumsum(counts)
        start = 0
        while start < len(counts):
            limit = (end[start - 1] if start else 0) + 32768
            stop = max(start + 1, end.searchsorted(limit, side="right"))
            near = tree.query_ball_point(centers[start:stop], radii[start:stop], return_sorted=False)
            cells = np.repeat(np.arange(first + start, first + stop), counts[start:stop])
            rows = np.fromiter(chain.from_iterable(near), np.intp, count=len(cells))
            start = stop
            pending = owner[rows] < 0
            rows, cells = rows[pending], cells[pending]
            if not len(rows):
                continue
            coords = reference_points(op, cells, points[rows])
            inside = np.flatnonzero((coords >= -1e-9).all(axis=1))
            # Candidate pairs are in ascending element order, so a point on
            # a shared face has the same owner across query batch boundaries.
            found, first_hit = np.unique(rows[inside], return_index=True)
            hits = inside[first_hit]
            owner[found] = cells[hits]
            bary[found] = coords[hits]
    return owner, bary


class _InterfaceConflict(ValueError):
    """An exterior sample is unavailable to this coupling stencil."""


class _SourceConflict(_InterfaceConflict):
    """A source can move out of the optional stencil between shots."""


def _material_at(grid, tag, coord):
    material = next((m.ID for m in grid.materials if m.numID == tag), str(tag))
    return f"material {material!r} at Yee index {np.asarray(coord).tolist()}"


def _check_staggered(grid, ids, magnetic, expected, requirement):
    fields = grid.ID[3:] if magnetic else grid.ID[:3]
    tags = fields.ravel()[ids]
    conflict = tags != expected
    if conflict.any():
        i = conflict.argmax()
        axis, *coord = np.unravel_index(ids[i], fields.shape)
        field = ("H" if magnetic else "E") + "xyz"[axis]
        raise _InterfaceConflict(
            f"{requirement}. Found {field} {_material_at(grid, tags[i], coord)}"
        )


class YeeCoupling:
    """Power-paired DGTD subgrid traces and adjacent staggered Yee samples."""

    active_axes = (0, 1, 2)

    def _background(self, grid, op):
        """Resolve the material at the lower corner and any crossing plane."""
        corner = self.lo.copy()
        corner[list(self.active_axes)] -= 1
        self.background_id = grid.solid[tuple(corner)]
        medium = next((m for m in grid.materials if m.numID == self.background_id), None)
        if not passive_isotropic(medium):
            raise ValueError(
                "The DGTD subgrid boundary requires a passive isotropic Yee background"
            )
        if getattr(medium, "inclusive_w", None):
            raise ValueError("The DGTD boundary needs a single homogeneous dispersion law")
        self.layer = LayerBoundary.find(grid, op, medium, self.lo, self.hi, self.active_axes)
        self._edge_media = self._h_media = self.background_id
        return medium

    def _electric_storage(self, grid, background, eps0):
        er, se = background.er, background.se
        if self.layer is not None:
            self._edge_media, er, se = self.layer.staggered(grid, self.edge_ids, magnetic=False)
            self.electric_poles = self.layer.edge_poles(grid, self._edge_media)
        eps = eps0 * er
        # The clipped fraction multiplies loss and storage equally.
        self.electric_loss = se / eps
        return eps

    def _magnetic_storage(self, grid, background, mu0):
        mr, sm = background.mr, background.sm
        if self.layer is not None:
            self._h_media, mr, sm = self.layer.staggered(grid, self.h_ids, magnetic=True)
        mu = mu0 * mr
        self.magnetic_loss = sm / mu
        return mu

    def material_metadata(self):
        """Keep scalar homogeneous rates and bound layered attributes to three values."""
        if self.layer is None:
            return dict(
                yee_electric_loss_rate=self.electric_loss,
                yee_magnetic_loss_rate=self.magnetic_loss,
            )
        return dict(
            **self.layer.metadata(),
            yee_electric_loss_rate=np.unique(self.electric_loss),
            yee_magnetic_loss_rate=np.unique(self.magnetic_loss),
        )

    def check_ownership(self, grid, *, include_sources=True):
        """Check the whole shell, deferring source checks only for a scan forecast."""
        halo = self.halo
        # Interior Yee slots hold output samples. The actual material there
        # comes from the tetrahedra, including those that touch a shared face.
        shell = [slice(None)] * 3
        for axis in self.active_axes:
            shell[axis] = slice(self.lo[axis] - halo, self.hi[axis] + halo)
        for axis in self.active_axes:
            for side in (
                slice(self.lo[axis] - halo, self.lo[axis]),
                slice(self.hi[axis], self.hi[axis] + halo),
            ):
                face = shell.copy()
                face[axis] = side
                expected = self.layer.cells(face) if self.layer is not None else self.background_id
                tags = grid.solid[tuple(face)]
                conflict = tags != expected
                if conflict.any():
                    index = np.unravel_index(conflict.argmax(), tags.shape)
                    coord = [i + (span.start or 0) for i, span in zip(index, face)]
                    raise _InterfaceConflict(
                        f"The DGTD subgrid requires a homogeneous outer layer of Yee cells "
                        f"({halo} cells deep) or continuous grid-aligned layer boundaries. "
                        f"Found {_material_at(grid, tags[index], coord)}"
                    )
        shared = (
            "The shared electric edges and adjacent magnetic samples require "
            "a homogeneous Yee medium or consistent layer properties"
        )
        _check_staggered(grid, self.edge_ids, False, self._edge_media, shared)
        _check_staggered(grid, self.h_ids, True, self._h_media, shared)
        if self.storage is not None:
            if getattr(grid, "maxpoles", 0):
                raise _InterfaceConflict("Interface matching requires a nondispersive Yee host")
            matched = "Interface matching requires homogeneous staggered Yee samples"
            _check_staggered(grid, self.storage.required_e, False, self.background_id, matched)
            _check_staggered(grid, self.storage.required_h, True, self.background_id, matched)
            for frill in grid.magneticfrillsources:
                for _, x, y, z, *_ in getattr(frill, "_drive_terms", ()):
                    coord = np.array([x, y, z])
                    if np.all(coord >= self.lo - halo) and np.all(coord <= self.hi + halo):
                        raise _SourceConflict(
                            "A magnetic frill drive intersects the matched Yee stencil "
                            f"at index {coord.tolist()}"
                        )
        if include_sources:
            for obj, index, _, coord in yee_sources(grid):
                rows = clear_rows(self.lo, self.hi, coord)
                if rows < halo:
                    raise _SourceConflict(
                        "Place Yee sources outside the DGTD subgrid and its exterior layer. "
                        f"{source_label(obj, index, coord)} leaves {rows} clear rows"
                    )
        for port in (*grid.eigenmodesources, *grid.eigenmodereceivers):
            first = np.empty(3, dtype=int)
            last = np.empty(3, dtype=int)
            first[port.normal_axis] = last[port.normal_axis] = port.plane_index
            first[list(port.transverse_axes)] = port.transverse_start
            last[list(port.transverse_axes)] = port.transverse_stop
            if np.all(first <= self.hi + halo) and np.all(last >= self.lo - halo):
                raise _InterfaceConflict(
                    "Place Yee modal apertures outside the DGTD subgrid and its exterior layer. "
                    f"Found an aperture from {first.tolist()} to {last.tolist()}"
                )
        surfaces = [
            ("total-field/scattered-field", np.asarray(wave.corners).reshape(2, 3))
            for wave in grid.discreteplanewaves
        ]
        if self.storage is not None:
            surfaces.extend(
                ("NTFF", np.array([s.lower, s.upper]))
                for s in getattr(grid, "ntff_surface_specs", {}).values()
            )
        for label, (start, stop) in surfaces:
            for axis in self.active_axes:
                transverse = [d for d in self.active_axes if d != axis]
                overlaps = np.all(start[transverse] <= self.hi[transverse] + halo) and np.all(
                    stop[transverse] >= self.lo[transverse] - halo
                )
                if overlaps and any(
                    self.lo[axis] - halo <= plane <= self.hi[axis] + halo
                    for plane in (start[axis], stop[axis])
                ):
                    raise _InterfaceConflict(
                        f"A Yee {label} surface intersects the DGTD subgrid or its exterior layer. "
                        f"Surface bounds are {start.tolist()} to {stop.tolist()}"
                    )
        clearance = halo if self.storage is not None else 0
        for monitor in grid.sar_monitors:
            conflict = np.all(
                (monitor.sampling_cells >= self.lo - clearance)
                & (monitor.sampling_cells < self.hi + clearance),
                axis=1,
            )
            if conflict.any():
                raise _InterfaceConflict(
                    "Yee SAR material sampling overlaps DGTD volumes or matched cells "
                    f"at index {monitor.sampling_cells[conflict.argmax()].tolist()}"
                )
        if grid.impedance_surfaces is not None:
            coords = grid.impedance_surfaces.edge_info[:, 1:4]
            conflict = np.all((coords >= self.lo - halo) & (coords <= self.hi + halo), axis=1)
            if conflict.any():
                raise _InterfaceConflict(
                    "Keep Yee impedance surfaces outside the DGTD subgrid and its adjacent Yee cells. "
                    f"Found an impedance edge at index {coords[conflict.argmax()].tolist()}"
                )
        for slab in grid.pmls["internal_specs"]:
            if np.all(np.array([slab.xs, slab.ys, slab.zs]) < self.hi + halo) and np.all(
                np.array([slab.xf, slab.yf, slab.zf]) > self.lo - halo
            ):
                raise _InterfaceConflict(
                    "An internal PML overlaps the DGTD subgrid or its exterior layer. "
                    f"PML bounds are {[slab.xs, slab.ys, slab.zs]} to {[slab.xf, slab.yf, slab.zf]}"
                )
        for lo, hi in getattr(grid, "dgtd_hsg_bounds", ()):
            if np.all(self.lo - halo <= hi) and np.all(self.hi + halo >= lo):
                label = {1: "one-cell", 3: "three-cell", 4: "four-cell"}[halo]
                raise _InterfaceConflict(
                    f"The DGTD subgrid or its {label} exterior layer overlaps a Yee subgrid "
                    f"(SubGridHSG) from {np.asarray(lo).tolist()} to {np.asarray(hi).tolist()}"
                )

    def can_reuse(self, grid):
        """Recheck a moving source before reusing a previously scaled operator."""
        if self.retry_matching:
            return False
        try:
            self.check_ownership(grid)
        except _InterfaceConflict:
            if self.requested_profile == "auto" and self.storage is not None:
                return False
            raise
        return True

    @property
    def profile(self):
        return self.matching.name

    def _same_face_medium(self, op, background):
        """Compare all three axes by constitutive law, independent of ID and pole order."""
        groups = np.unique(op.bulk.groups[np.asarray(op.yee)[:, 0]])
        properties = background.er, background.se, background.mr, background.sm
        poles = sorted(map(tuple, self.electric_poles))
        return all(
            not getattr(m, "inclusive_w", None)
            and (m.er, m.se, m.mr, m.sm) == properties
            and sorted(map(tuple, pole_matrices(m))) == poles
            for group in groups
            for m in op.bulk.axes[group]
        )

    def _resolve_matching(self, grid, op, background, cubic, start, stop):
        """Resolve the entire footprint before transforming either exchange map."""
        if self.layer is not None:
            candidates, reason = self.layer.matching(self.requested_profile)
            self._select_storage(grid, candidates, reason, start, stop, YeeStorage)
            return
        factor = None
        if self.requested_profile != "none":
            factor = grid.dt * config.c * np.sqrt(3) / grid.dl[0]
        candidates, reason = matching_candidates(
            self.requested_profile,
            getattr(grid.dgtd, "time_integrator", "verlet"),
            cubic,
            factor,
            background,
            dx=grid.dl[0],
            widths=self.hi - self.lo,
            order=grid.dgtd.order,
        )
        # The clipped volume multiplies both polarization and storage. Use
        # the same P/(epsilon_0 epsilon_inf) on face and crease edges.
        self.electric_poles = pole_matrices(background)
        conductive_fit = background.se and candidates[0].rows is not None
        if (len(self.electric_poles) or conductive_fit) and not self._same_face_medium(op, background):
            # Requiring identical poles on the boundary also includes their
            # rates in the DG clock bound. Interior targets may have other laws.
            if len(self.electric_poles):
                raise ValueError(
                    "A dispersive Yee background requires the same material properties "
                    "and electric poles on both sides of every DGTD coupling face"
                )
            candidates = (WHITNEY,)
            reason = "DG and Yee materials differ at the interface"
        self._select_storage(grid, candidates, reason, start, stop, YeeStorage)

    def _select_storage(self, grid, candidates, reason, start, stop, storage_type):
        """Check every affected Yee sample before accepting a 2D or 3D profile."""
        scan = getattr(grid, "dgtd_scan", None)
        automatic = self.requested_profile in ("auto", "auto-scan")
        prepared = None
        if scan is not None and not scan.shots:

            def check_fixed(candidate):
                try:
                    self._prepare_storage(grid, candidate, start, stop, storage_type)
                    self.check_ownership(grid, include_sources=False)
                except _InterfaceConflict as exc:
                    return str(exc)

            scan.resolve(grid, self, candidates, reason, check_fixed)
            # The last stencil built is still available for a common run.
            if scan.common is not None:
                prepared = self.matching
        if scan is not None and self.requested_profile == "auto-scan":
            candidates = tuple(p for p in candidates if p.name == scan.common)
            if not candidates:
                raise ValueError(f"Cannot retain DGTD scan profile {scan.common!r}. {reason}")
            reason = scan.reason
            automatic = False
        self.retry_matching = False
        reasons = [reason]
        for candidate in candidates:
            try:
                if candidate is not prepared:
                    prepared = None
                    self._prepare_storage(grid, candidate, start, stop, storage_type)
                self.check_ownership(grid)
            except _InterfaceConflict as exc:
                if candidate.rows is None:
                    raise
                if not automatic:
                    raise _InterfaceConflict(
                        f"DGTD interface_matching={candidate.name!r}: {exc}. "
                        "Use 'auto' to allow fallback."
                    ) from exc
                # A later shot may qualify for a wider stencil even when this
                # shot still fits the compact profile.
                self.retry_matching |= isinstance(exc, _SourceConflict)
                reasons.append(f"{candidate.name} unavailable: {exc}")
                continue
            unit = "cell" if self.halo == 1 else "cells"
            reasons.append(f"{candidate.name} selected ({self.halo} exterior Yee {unit})")
            self.selection_reason = "; ".join(reasons)
            return

    def _prepare_storage(self, grid, candidate, start, stop, storage_type):
        """Build a candidate only after checking its width against the outer PML."""
        self.matching = candidate
        self.halo = candidate.halo
        self.storage = None
        if candidate.rows is None:
            return
        for d in self.active_axes:
            axis = "xyz"[d]
            left, right = self.lo[d] - start[d], stop[d] - self.hi[d]
            for side, gap in (("min", left), ("max", right)):
                if gap < self.halo:
                    width = "three" if self.halo == 3 else "four"
                    raise _InterfaceConflict(
                        f"{width} exterior Yee cells required at {axis}-{side}, "
                        f"only {gap} available before the boundary or PML"
                    )
        self.storage = storage_type(self, grid)

    def __init__(self, op, grid, eps0):
        if not op.yee:
            raise ValueError("An embedded DGTD subgrid needs six exterior sides tagged 'yee'")
        dl = np.asarray(grid.dl)
        self.requested_profile = getattr(grid.dgtd, "interface_matching", "none")
        cubic = np.allclose(dl, dl[0], atol=0, rtol=1e-12)
        if not cubic and self.requested_profile not in ("none", "auto", "auto-scan"):
            raise ValueError(f"DGTD interface_matching={self.requested_profile!r} requires cubic Yee cells")
        local = (op.vertices - domain_origin(grid)) / dl
        near_integer = np.abs(local - np.rint(local)) < 1e-8
        local[near_integer] = np.rint(local[near_integer])
        used = local[np.unique(op.tets[: op.physical_count])]
        bounds = np.array([used.min(0), used.max(0)])
        if not np.allclose(bounds, np.rint(bounds), atol=1e-8, rtol=0):
            raise ValueError("DGTD outer box must lie on Yee grid planes")
        self.lo, self.hi = np.rint(bounds).astype(int)
        start = np.array([grid.pmls["thickness"][a + "0"] for a in "xyz"])
        stop = grid.size - [grid.pmls["thickness"][a + "max"] for a in "xyz"]
        if np.any(self.lo - 1 < start) or np.any(self.hi + 1 > stop):
            raise ValueError(
                "DGTD needs at least one Yee cell between its box and each main-grid boundary or PML"
            )
        background = self._background(grid, op)

        edges, drive, feedback = {}, _Triplets(), _Triplets()
        coverage = {}
        basis_vectors = np.eye(3, dtype=int)
        quad = _quadrature(int(op.ref.powers[0].sum()))
        reference_inverse_mass = np.linalg.inv(op.ref.triangle.mass)
        nodes = np.arange(op.nf)
        for index, (k, f) in enumerate(op.yee):
            normal = op.faces[k, f, :3]
            axis = int(np.argmax(np.abs(normal)))
            side = self.hi[axis] if normal[axis] > 0 else self.lo[axis]
            ids = np.delete(op.tets[k], f)
            if np.any(np.abs(local[ids, axis] - side) > 1e-8):
                raise ValueError(
                    "Every 'yee' triangle must lie on an outward-facing rectangular box side"
                )
            a, b = [d for d in range(3) if d != axis]
            xy = local[ids][:, [a, b]]
            if grid.dgtd.match_yee and (
                np.any(np.ptp(xy, axis=0) > 1 + 1e-8)
                or not np.allclose(xy, np.rint(xy), atol=1e-8, rtol=0)
            ):
                raise ValueError(
                    "match_yee requires each interface triangle to span half of one Yee face"
                )
            area2 = abs(np.linalg.det((xy[1:] - xy[0]).T)) * dl[a] * dl[b]
            inverse_mass = reference_inverse_mass / area2
            tet_nodes = k * op.n + op.ref.faces[f]
            # Match the four columns of the Whitney reconstruction (1-v, v, 1-u, u).
            components = np.array([a, a, b, b])[:, None]
            drive_rows = 3 * (index * op.nf + nodes) + components
            h_axes = 3 - axis - components
            feedback_cols = 6 * tet_nodes + 3 + h_axes
            # -e . (n x H) = (n x e) . H. Only n[axis] enters these two components.
            sign = np.where(components == (axis + 1) % 3, normal[axis], -normal[axis])
            for i, j, area, cross_mass in _cross_masses(xy, op.ref.triangle, dl[a] * dl[b], quad):
                tile = (axis, side, i, j)
                coverage[tile] = coverage.get(tile, 0.0) + area
                base = np.zeros(3, dtype=int)
                base[[axis, a, b]] = side, i, j
                keys = (
                    (a, *base), (a, *(base + basis_vectors[b])),
                    (b, *base), (b, *(base + basis_vectors[a])),
                )
                edge = np.array([edges.setdefault(key, len(edges)) for key in keys])[:, None]
                drive.append(drive_rows, edge, (inverse_mass @ cross_mass).T)
                feedback.append(edge, feedback_cols, sign * cross_mass.T)
        lengths = self.hi - self.lo
        tile_count = 2 * sum(lengths[a] * lengths[(a + 1) % 3] for a in range(3))
        if len(coverage) != tile_count or not np.allclose(
            list(coverage.values()), 1, rtol=0, atol=1e-8
        ):
            raise ValueError(
                "Physical surface 'yee' must cover every tile on all six sides exactly once"
            )

        key_list = list(edges)
        self.edge_ids = _field_indices(key_list, grid.Ex.shape)
        inv_eps = 1 / self._electric_storage(grid, background, eps0)
        self.drive = drive.csr((3 * len(op.yee) * op.nf, len(edges)))
        weights, self.curl, hkeys = self._exterior_curl(key_list, grid, inv_eps)
        inverse_edge_mass = diags(weights / np.prod(dl))
        current = feedback.csr((len(edges), op.size))
        self.trace_type = "whitney"
        self.h_ids = _field_indices(hkeys, grid.Hx.shape)
        mu = self._magnetic_storage(grid, background, config.m0)
        self._resolve_matching(grid, op, background, cubic, start, stop)
        if self.matching.transverse is not None:
            # Transform the unweighted dual current. The inverse mass does
            # not commute with the transpose at box creases.
            self.trace_type = "transverse-whitney"
            transform = transverse_transform(
                edges, coverage, self.lo, self.hi, edge_matching=self.matching.edge_matching,
                weights=self.matching.transverse,
            )
            self.drive = (self.drive @ transform).tocsr()
            current = transform.T @ current
        self.feedback = (inverse_edge_mass @ current).tocsr()
        self.feedback.eliminate_zeros()
        self._split_faraday(key_list, hkeys, grid, mu)
        if self.storage is not None:
            # Premultiply BOTH dual maps by the revised inverse electric mass.
            self._scale_electric(self.storage.e.rate_scale(self.edge_ids))
            magnetic = diags(self.storage.h.rate_scale(self.h_ids))
            self.faraday_shared = (magnetic @ self.faraday_shared).tocsr()
            self.faraday_exterior = (magnetic @ self.faraday_exterior).tocsr()
        self.filter_weight = 0.0
        self.magnetic_lift = None
        self.sample_e = self._samples(op, grid, magnetic=False)
        self.sample_h = self._samples(op, grid, magnetic=True)

    def _scale_electric(self, factors):
        inverse = diags(factors)
        self.curl = (inverse @ self.curl).tocsr()
        self.feedback = (inverse @ self.feedback).tocsr()

    def prepare_exchange(self, op, host_dt):
        """Configure the slow exchange and return the shared-edge angular frequency bound."""
        from .geometry import face_lifts

        # Assemble just the shared-edge contribution to the DG magnetic rate.
        # For a face normal along axis d, the lift acts on -n x E*, using
        # the inverse permeability of the receiving magnetic component.
        tet, face = np.asarray(op.yee).T
        metric = op.faces[tet, face]
        axis = np.argmax(abs(metric[:, :3]), axis=1)
        scale = metric[np.arange(len(tet)), axis]
        physical_lift = face_lifts(op, tet, face)
        inv_mu = op.bulk.inverse_mass(tet)[:, 3:]
        nodes = tet[:, None] * op.n + np.arange(op.n)
        trace = np.arange(len(tet) * op.nf).reshape(-1, op.nf)
        shape = (2, len(tet), op.n, op.nf)
        rows = np.empty(shape, dtype=np.int32)
        cols = np.empty_like(rows)
        values = np.empty(shape)
        for i, sign in enumerate((-1, 1)):
            e, h = (axis - sign) % 3, (axis + sign) % 3
            factor = sign * scale * inv_mu[np.arange(len(tet)), h]
            rows[i] = (6 * nodes + 3 + h[:, None])[:, :, None]
            cols[i] = (3 * trace + e[:, None])[:, None, :]
            values[i] = physical_lift * factor[:, None, None]
        lift = coo_matrix(
            (values.ravel(), (rows.ravel(), cols.ravel())), shape=(op.size, self.drive.shape[0])
        )
        lift = lift.tocsr() @ self.drive
        return self._exchange_filter(lift, host_dt)

    def _exchange_filter(self, lift, host_dt):
        """Bound interface frequencies and filter unresolved slow impulses."""
        # B maps shared E to both magnetic fields. Its reverse map is -B*.
        # The edge mass belongs to the exterior medium, so large DG permittivity
        # can slow the volume waves without reducing these frequencies.
        gram = -(self.curl @ self.faraday_shared + self.feedback @ lift)
        bound = float(abs(gram).sum(axis=1).max())
        if not np.isfinite(bound) or bound <= 0:
            raise ValueError("Invalid DGTD subgrid interface frequency bound")
        self.filter_weight = 0.0
        self.magnetic_lift = None
        ratio = bound * host_dt**2 / np.pi**2
        if ratio > 1:
            # Ramp over the first 25% above the squared Nyquist frequency.
            # Zero endpoint slopes avoid a jump in the response to small
            # changes in the mesh or host time step.
            u = min(1.0, 4 * (ratio - 1))
            ramp = u * u * (3 - 2 * u)
            # I - alpha B B* targets 2*pi/host_dt. Cap alpha so that
            # every eigenvalue of the filter stays in [0, 1].
            self.filter_weight = ramp * min((host_dt / (2 * np.pi)) ** 2, 1 / bound)
            self.magnetic_lift = lift
        return np.sqrt(bound)

    def _split_faraday(self, edges, hkeys, grid, permeability):
        """Split the native Yee Faraday stencil by electric-edge ownership."""
        edge_index = {key: row for row, key in enumerate(edges)}
        outer_edges, outer, inner = {}, _Triplets(), _Triplets()
        unit = np.eye(3, dtype=int)
        permeability = np.broadcast_to(permeability, len(hkeys))
        for row, (c, *coords) in enumerate(hkeys):
            cell = np.array(coords)
            a, b = (c + 1) % 3, (c + 2) % 3
            for axis, e_comp, sign in ((a, b, -1), (b, a, 1)):
                if axis not in self.active_axes:
                    continue
                for offset, direction in ((unit[axis], 1), (0, -1)):
                    key = (e_comp, *(cell + offset))
                    value = direction * sign / (permeability[row] * grid.dl[axis])
                    if key in edge_index:
                        inner.append(row, edge_index[key], value)
                    else:
                        outer.append(row, outer_edges.setdefault(key, len(outer_edges)), value)
        self.faraday_shared = inner.csr((len(hkeys), len(edges)))
        self.faraday_exterior = outer.csr((len(hkeys), len(outer_edges)))
        self.outer_e_ids = _field_indices(list(outer_edges), grid.Ex.shape)

    def _exterior_curl(self, edges, grid, inv_eps):
        """Exterior Faraday-dual contour contributions, including truncated box-edge areas."""
        unit = np.eye(3, dtype=int)

        def outside(cell):
            return int(np.any(cell < self.lo) or np.any(cell >= self.hi))

        hkeys, curl, weights = {}, _Triplets(), []
        inv_eps = np.broadcast_to(inv_eps, len(edges))
        for row, (c, *coords) in enumerate(edges):
            cell = np.array(coords)
            a, b = (c + 1) % 3, (c + 2) % 3
            fraction = (
                sum(
                    outside(cell - u * unit[a] - v * unit[b])
                    for u, v in product(range(2), repeat=2)
                )
                / 4
            )
            weights.append(inv_eps[row] / fraction)
            for axis, h_comp, sign in ((a, b, 1), (b, a, -1)):
                for h_cell, direction in ((cell, 1), (cell - unit[axis], -1)):
                    face_fraction = (outside(h_cell) + outside(h_cell - unit[h_comp])) / 2
                    if face_fraction:
                        key = (h_comp, *h_cell)
                        column = hkeys.setdefault(key, len(hkeys))
                        curl.append(
                            row,
                            column,
                            sign * direction * weights[-1] * face_fraction / grid.dl[axis],
                        )
        return np.asarray(weights), curl.csr((len(edges), len(hkeys))), list(hkeys)

    def _samples(self, op, grid, magnetic):
        """Evaluate DG at interior Yee output locations; samples inside opaque holes are zero."""
        indices, points, fields = [], [], []
        for c in range(3):
            offset = np.eye(3)[c] / 2
            if magnetic:
                offset = 0.5 - offset
            axes = [np.arange(lo + (off == 0), hi) for lo, hi, off in zip(self.lo, self.hi, offset)]
            coords = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
            indices.append(np.ravel_multi_index((c, *coords.T), (3, *grid.Ex.shape)))
            points.append(world_position(grid, coords + offset))
            fields.append(np.full(len(coords), c + 3 * int(magnetic)))
        ids = np.concatenate(indices)
        shape = (len(ids), op.size)
        if not len(ids):
            return ids, csr_matrix(shape)
        cells, bary = _sample_owners(op, np.concatenate(points))
        # One dense local basis per owned row. Build CSR directly and leave
        # unowned rows empty so an opaque hole publishes exactly zero.
        rows = np.flatnonzero(cells >= 0)
        components = np.concatenate(fields)
        offsets = np.r_[0, np.cumsum(cells >= 0) * op.n]
        columns = np.empty((len(rows), op.n), dtype=np.intp)
        weights = np.empty_like(columns, dtype=float)
        for start in range(0, len(rows), 4096):
            block = slice(start, start + 4096)
            r = rows[block]
            columns[block] = 6 * (cells[r, None] * op.n + np.arange(op.n)) + components[r, None]
            weights[block] = op.ref.basis(bary[r])
        matrix = csr_matrix((weights.ravel(), columns.ravel(), offsets), shape=shape)
        matrix.eliminate_zeros()
        return ids, matrix
