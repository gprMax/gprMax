"""Metal coupling of modal ports, virtual waveguides, and impedance surfaces."""

from pathlib import Path

import numpy as np

from .metal_impedance import library, pipeline, upload
from .modal_geometry import aperture_copies, dispersive_rows

_TERM_DTYPE = np.dtype([("offset", np.int32), ("envelope", np.float32)])
_MAX_TERMS = 4096 // _TERM_DTYPE.itemsize  # Metal's setBytes limit.


def _modal_library(updates):
    """Share the grid's bulk arithmetic and choose the aperture table layout."""
    if not hasattr(updates, "_modal_library"):
        grid = updates.grid
        # The virtual guide's auxiliary volume is limited to signed 32-bit
        # indices. Offsets into the main volume can exceed even uint32.
        wide = grid.Ex.size > np.iinfo(np.uint32).max
        header = updates.knl_common + f"\n#define POLES {grid.maxpoles}\n"
        header += f"using ApertureIndex = {'ulong' if wide else 'uint'};\n"
        if grid.maxpoles:
            header += f"using Pole = {grid.dispersiveCdtype};\n"
        source = Path(__file__).with_suffix(".metal").read_text(encoding="utf-8")
        updates._modal_library = library(updates, header + source), np.uint64 if wide else np.uint32
    return updates._modal_library


class ModalCorrections:
    """Project a source's active H bases onto the compact set of driven edges."""

    def __init__(self, updates, projections):
        lib, _ = _modal_library(updates)
        self.kernel = pipeline(updates, lib, "modal_delta")
        self.delta = updates.impedance.delta_e
        slots = np.empty(updates.grid.impedance_surfaces.edge_count, dtype=np.int32)
        driven = updates.impedance.delta_rows
        slots[driven] = np.arange(len(driven), dtype=np.int32)
        self.sources = {}
        for source, (rows, scale) in projections.items():
            rows[:, 0] = slots[rows[:, 0]]
            self.sources[source] = len(rows), upload(updates, rows), upload(updates, scale)

    def add(self, updates, source, terms):
        """Accumulate the source's magnetic jump without modifying the held E."""
        count, rows, scale = self.sources[source]
        buffers = (rows, scale, source.device_magnetic_profiles, self.delta)
        # Each source has unique rows. Queue order preserves the increments
        # when multiple broadband blocks or modes drive the same edge.
        terms = np.asarray(terms, dtype=_TERM_DTYPE)
        for start in range(0, len(terms), _MAX_TERMS):
            block = terms[start : start + _MAX_TERMS]
            updates._dispatch_1d(self.kernel, (np.int32(len(block)), block), buffers, count)


class ImpedanceApertures:
    """Exchange sparse interface samples on the parent and child grids' shared queue."""

    def __init__(self, updates):
        lib, dtype = _modal_library(updates)
        self.kernel = pipeline(updates, lib, "aperture_copy")
        self.guides = {
            guide: tuple(
                (len(rows), upload(updates, rows)) if len(rows) else None
                for rows in aperture_copies(guide, dtype)
            )
            for guide in updates.grid.virtual_waveguides
            if guide._impedance_edges
        }

    def _copy(self, updates, table, source, target):
        if table is not None:
            count, rows = table
            updates._dispatch_1d(self.kernel, (), (rows, *source, *target), count)

    def update(self, updates, guide, main_fields, aux_fields):
        """Gather missing H, solve the auxiliary edges, then publish aperture E."""
        magnetic, electric = self.guides[guide]
        self._copy(updates, magnetic, main_fields[3:], aux_fields[3:])
        guide.aux_updates.update_impedance_surfaces()
        self._copy(updates, electric, aux_fields[:3], main_fields[:3])


class DispersiveApertures:
    """Complete the auxiliary bulk ADE on the tangential edges of a split guide."""

    def __init__(self, updates):
        lib, dtype = _modal_library(updates)
        self.save_kernel = pipeline(updates, lib, "save_aperture")
        self.update_kernel = pipeline(updates, lib, "update_aperture")
        self.guides = {}
        for guide in updates.grid.virtual_waveguides:
            if guide._dispersive_aperture:
                rows = dispersive_rows(guide, dtype)
                old = upload(updates, np.zeros(len(rows), dtype=np.float32))
                self.guides[guide] = len(rows), upload(updates, rows), old

    def save(self, updates, guide, aux_fields):
        """Preserve the old E samples required by the polarization recurrence."""
        count, rows, old = self.guides[guide]
        updates._dispatch_1d(self.save_kernel, (), (rows, *aux_fields[:3], old), count)

    def update(self, updates, guide, main_fields, aux_fields):
        """Apply bulk polarization to both copies of the updated aperture E."""
        aux = guide.aux_grid
        count, rows, old = self.guides[guide]
        buffers = (
            rows,
            old,
            aux.updatecoeffsE_dev,
            aux.updatecoeffsdispersive_dev,
            aux.Tx_dev,
            aux.Ty_dev,
            aux.Tz_dev,
            *aux_fields[:3],
            *main_fields[:3],
        )
        updates._dispatch_1d(self.update_kernel, (np.uint64(aux.Ex.size),), buffers, count)
