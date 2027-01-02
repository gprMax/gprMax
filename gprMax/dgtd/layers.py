"""Parallel grid-aligned material interfaces through a Yee–DGTD coupling box."""

import json
from dataclasses import dataclass

import numpy as np

from gprMax.grid.coordinates import domain_origin

from gprMax.materials import Material

from .bulk import pole_matrices
from .matching import WHITNEY


def _properties(material):
    return material.er, material.se, material.mr, material.sm


def passive_isotropic(material):
    """Check the frequency-independent part of a host medium on either side."""
    return (
        material is not None
        and material.directional_materials is None
        and not material.is_pec
        and not material.is_pmc
        and np.isfinite(_properties(material)).all()
        and min(material.er, material.mr) > 0
        and min(material.se, material.sm) >= 0
    )


@dataclass(frozen=True)
class LayerBoundary:
    """Isotropic slabs ordered along one host axis. Cuts are integer lattice indices."""

    axis: int
    indices: tuple[int, ...]
    media: tuple[Material, ...]

    @classmethod
    def find(cls, grid, op, lower, lo, hi, axes):
        """Infer changes on one rim line and validate the DG trace in every layer."""
        corner = lo.copy()
        corner[list(axes)] -= 1
        table = {m.numID: m for m in grid.materials}
        for axis in axes:
            line = list(corner)
            line[axis] = slice(lo[axis] - 1, hi[axis] + 1)
            profile = grid.solid[tuple(line)]
            changes = np.flatnonzero(profile[1:] != profile[:-1])
            if not len(changes):
                continue
            indices = tuple(map(int, changes + lo[axis]))
            if indices[0] <= lo[axis] or indices[-1] >= hi[axis]:
                raise ValueError(
                    "DGTD needs a homogeneous exterior or continuous grid-aligned layer "
                    "boundaries strictly inside the coupling box"
                )
            media = (lower, *(table.get(i) for i in profile[changes + 1]))
            for m in media:
                if m is None:
                    raise ValueError(
                        "Unknown material ID on DGTD exterior. Use a homogeneous "
                        "background or complete grid-aligned layers."
                    )
                if not passive_isotropic(m) or getattr(m, "inclusive_w", None):
                    raise ValueError("DGTD layers require passive isotropic bulk media")
                if getattr(m, "poles", 0) and not hasattr(m, "tau"):
                    raise ValueError("Missing pole data on a nondispersive layer material")
            layer = cls(axis, indices, media)
            layer._check_traces(op, axes.index(axis), grid.dl[axis], domain_origin(grid)[axis])
            return layer
        return None

    def _check_traces(self, op, axis, spacing, origin):
        """Require every coupling facet to lie entirely within a matched slab."""
        cells, opposite = np.asarray(op.yee).T
        vertices = (op.xyz[cells, :, axis] - origin) / spacing
        mask = np.arange(vertices.shape[1]) != opposite[:, None]
        positions = vertices[mask].reshape(len(cells), -1)
        slab = np.searchsorted(self.indices, positions.min(axis=1) + 1e-8)
        if np.any(slab != np.searchsorted(self.indices, positions.max(axis=1) - 1e-8)):
            raise ValueError("A DGTD coupling facet straddles the Yee layer boundary")
        for i, host in enumerate(self.media):
            groups = np.unique(op.bulk.groups[cells[slab == i]])
            poles = sorted(map(tuple, pole_matrices(host)))
            if not len(groups) or any(
                _properties(m) != _properties(host)
                or getattr(m, "inclusive_w", None)
                or sorted(map(tuple, pole_matrices(m))) != poles
                for group in groups
                for m in op.bulk.axes[group]
            ):
                raise ValueError(
                    f"DGTD boundary material and poles must match Yee layer {host.ID!r} "
                    f"in slab {i} along {'xyz'[self.axis]}"
                )

    def cells(self, face):
        span = face[self.axis]
        indices = np.arange(span.start, span.stop)
        shape = [1, 1, 1]
        shape[self.axis] = len(indices)
        labels = np.array([m.numID for m in self.media])
        return labels[np.searchsorted(self.indices, indices, side="right")].reshape(shape)

    def staggered(self, grid, ids, magnetic):
        """Preserve the host average for every clipped transverse dual cell."""
        fields = grid.ID[3:] if magnetic else grid.ID[:3]
        component, *xyz = np.unravel_index(ids, fields.shape)
        position = xyz[self.axis]
        tags = fields.ravel()[ids]
        media = list(self.media)
        rows = np.searchsorted(self.indices, position, side="right")
        for i, index in enumerate(self.indices):
            mixture = (position == index) & ((component == self.axis) == magnetic)
            if not mixture.any():
                continue
            pair = self.media[i : i + 2]
            name = Material.create_compound_id(*pair)
            names = (name, "Hmag_" + name) if magnetic else (name,)
            avg_ids = np.unique(tags[mixture])
            avg = next((m for m in grid.materials if m.numID == avg_ids[0]), None)
            if len(avg_ids) != 1 or avg is None or avg.ID not in names:
                raise ValueError(
                    "DGTD needs Yee layers to extend through the box with material "
                    "averaging enabled on each layer boundary"
                )
            rows[mixture] = len(media)
            media.append(avg)
        if np.any(tags != np.array([m.numID for m in media])[rows]):
            raise ValueError("A shared staggered sample conflicts with the Yee layers")
        table = np.array([(m.mr, m.sm) if magnetic else (m.er, m.se) for m in media])
        storage, conductivity = table[rows].T
        return tags, storage, conductivity

    def edge_poles(self, grid, tags):
        """Resolve clipped dual polarization laws, including unlike pole families.

        Each transverse edge on a plane sees equal volumes of both neighbours.
        Normalize each electric forcing term by the combined permittivity. The
        recurrence matrix for each oscillator is unchanged.
        """
        if not any(getattr(m, "poles", 0) for m in self.media):
            return np.empty((0, 6))
        laws = {m.numID: pole_matrices(m) for m in self.media}
        for left, right in zip(self.media, self.media[1:]):
            name = Material.create_compound_id(left, right)
            avg = next((m for m in grid.materials if m.ID == name), None)
            if avg is None or avg.numID not in tags:
                continue
            parts = []
            for m in (left, right):
                poles = laws[m.numID].copy()
                poles[:, [0, 3]] *= m.er / (left.er + right.er)
                parts.append(poles)
            laws[avg.numID] = np.vstack(parts)
        return EdgePoles(tags, laws)

    def matching(self, requested):
        if requested not in ("auto", "auto-scan", "none"):
            raise ValueError(
                "Fitted DGTD interface matching requires a homogeneous exterior. "
                "Use 'auto' or 'none' for layered coupling."
            )
        positions = ", ".join(map(str, self.indices))
        return (WHITNEY,), f"layered Yee background at {'xyz'[self.axis]} index {positions}"

    def metadata(self):
        return dict(
            yee_layer_axis="xyz"[self.axis],
            yee_layer_index=self.indices[0] if len(self.indices) == 1 else self.indices,
            yee_layer_materials=json.dumps([m.ID for m in self.media]),
        )


@dataclass(frozen=True)
class EdgePoles:
    """Per-tag oscillator matrices. The output pole count is the maximum in use."""

    tags: np.ndarray
    laws: dict

    def __len__(self):
        return max(len(self.laws[tag]) for tag in np.unique(self.tags))

    def blocks(self, start, gamma):
        for tag in np.unique(self.tags):
            rows = np.flatnonzero(self.tags == tag)
            law = self.laws[tag]
            rate = gamma[rows[0]]
            if rate or len(law):
                yield (start + rows).astype(np.int32), rate, law
