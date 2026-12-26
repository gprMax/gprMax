"""One grid-aligned material interface through a Yee–DGTD coupling box."""

import json
from dataclasses import dataclass

import numpy as np

from gprMax.materials import Material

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
    """Two isotropic media separated at one integer coordinate of the host."""

    axis: int
    index: int
    lower: Material
    upper: Material

    @classmethod
    def find(cls, grid, op, lower, lo, hi, axes):
        """Infer a candidate plane on the exterior rim, then check all DG traces.

        The ownership check separately verifies the entire Yee shell on every
        shot. A box with a homogeneous rim follows the existing single-law path.
        """
        corner = lo.copy()
        corner[list(axes)] -= 1
        for axis in axes:
            last = corner.copy()
            last[axis] = hi[axis]
            other = grid.solid[tuple(last)]
            if other == lower.numID:
                continue
            line = list(corner)
            line[axis] = slice(lo[axis], hi[axis] + 1)
            index = int(lo[axis] + np.flatnonzero(grid.solid[tuple(line)] != lower.numID)[0])
            upper = next((m for m in grid.materials if m.numID == other), None)
            if upper is None or not lo[axis] < index < hi[axis]:
                raise ValueError(
                    "DGTD needs a homogeneous exterior or one grid-aligned layer boundary "
                    "strictly inside the coupling box"
                )
            if not passive_isotropic(upper) or any(
                getattr(m, "poles", 0) or getattr(m, "inclusive_w", None) for m in (lower, upper)
            ):
                raise ValueError("DGTD layers require passive isotropic nondispersive media")
            layer = cls(axis, index, lower, upper)
            layer._check_traces(op, axes.index(axis), grid.dl[axis])
            return layer
        return None

    def _check_traces(self, op, axis, spacing):
        """Check the actual coupling facets, allowing targets inside the box."""
        cells, opposite = np.asarray(op.yee).T
        vertices = op.xyz[cells, :, axis] / spacing
        mask = np.arange(vertices.shape[1]) != opposite[:, None]
        positions = vertices[mask].reshape(len(cells), -1) - self.index
        below = positions.max(axis=1) <= 1e-8
        above = positions.min(axis=1) >= -1e-8
        if np.any(below == above):
            raise ValueError("A DGTD coupling facet straddles the Yee layer boundary")
        for belongs, host in ((below, self.lower), (above, self.upper)):
            groups = np.unique(op.bulk.groups[cells[belongs]])
            if not len(groups) or any(
                _properties(m) != _properties(host)
                or getattr(m, "poles", 0)
                or getattr(m, "inclusive_w", None)
                for group in groups
                for m in op.bulk.axes[group]
            ):
                raise ValueError(
                    f"DGTD boundary material must match Yee layer {host.ID!r} "
                    f"at {'xyz'[self.axis]} index {self.index}"
                )

    def cells(self, face):
        """Broadcast the expected material IDs along a slice of the exterior."""
        span = face[self.axis]
        indices = np.arange(span.start, span.stop)
        shape = [1, 1, 1]
        shape[self.axis] = len(indices)
        return np.where(indices < self.index, self.lower.numID, self.upper.numID).reshape(shape)

    def staggered(self, grid, ids, magnetic):
        """Recover the host's local storage and conductivity on clipped samples.

        For a plane strictly inside the box, clipping any dual cell that
        straddles the plane removes the same fraction from both layers.
        Thus its effective coefficient is the ordinary staggered Yee average.
        Only tangential E and normal H can have integer coordinates on the
        plane. Use the host's selected magnetic mixing rule there.
        """
        fields = grid.ID[3:] if magnetic else grid.ID[:3]
        component, *xyz = np.unravel_index(ids, fields.shape)
        position = xyz[self.axis]
        mixture = (position == self.index) & ((component == self.axis) == magnetic)
        tags = fields.ravel()[ids]
        expected = np.where(position < self.index, self.lower.numID, self.upper.numID)
        media = [self.lower, self.upper]
        if mixture.any():
            names = {Material.create_compound_id(*media)}
            if magnetic:
                names.add("Hmag_" + Material.create_compound_id(*media))
            avg_ids = np.unique(tags[mixture])
            avg = next((m for m in grid.materials if m.numID == avg_ids[0]), None)
            if len(avg_ids) != 1 or avg is None or avg.ID not in names:
                raise ValueError(
                    "DGTD needs the two Yee layers to extend through the box with "
                    "material averaging enabled on the layer boundary"
                )
            expected[mixture] = avg.numID
            media.append(avg)
        if np.any(tags != expected):
            raise ValueError("A shared staggered sample conflicts with the Yee layers")
        rows = np.where(mixture, 2, position >= self.index)
        table = np.array([(m.mr, m.sm) if magnetic else (m.er, m.se) for m in media])
        storage, conductivity = table[rows].T
        return tags, storage, conductivity

    def matching(self, requested):
        if requested not in ("auto", "auto-scan", "none"):
            raise ValueError(
                "Fitted DGTD interface matching requires a homogeneous exterior. "
                "Use 'auto' or 'none' for layered coupling."
            )
        return (WHITNEY,), f"layered Yee background at {'xyz'[self.axis]} index {self.index}"

    def metadata(self):
        return dict(
            yee_layer_axis="xyz"[self.axis],
            yee_layer_index=self.index,
            yee_layer_materials=json.dumps([self.lower.ID, self.upper.ID]),
        )
