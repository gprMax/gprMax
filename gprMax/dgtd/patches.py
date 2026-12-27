"""Independent DG regions sharing the fields and clock of one Yee grid."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace


def attach_regions(grid, regions, backend, objects, host_mode):
    """Keep the original single-region grid API for the first region."""
    grid.dgtd_extra = []
    # The current region changes as each runtime is bound. Keep all declarations visible.
    grid.dgtd_regions = tuple(regions)
    for index, region in enumerate(grid.dgtd_regions):
        owner = grid if index == 0 else SimpleNamespace()
        region.attach(owner, backend, objects, host_mode=host_mode)
        if index:
            grid.dgtd_extra.append(owner)


def owners(grid):
    return (grid, *getattr(grid, "dgtd_extra", ()))


@contextmanager
def _activate(grid, owner):
    """Bind setup code to one region without copying any host field arrays.

    Runtimes retain the resolved operators and array handles. No context
    switching takes place in the time loop.
    """
    names = ("dgtd", "dgtd_region", "dgtd_geometry", "dgtd_scan", "dgtd_backend")
    saved = {key: getattr(grid, key) for key in names if hasattr(grid, key)}
    for key in names:
        setattr(grid, key, getattr(owner, key, None))
    try:
        yield
    finally:
        for key in names:
            setattr(owner, key, getattr(grid, key))
            if key in saved:
                setattr(grid, key, saved[key])
            else:
                delattr(grid, key)


def contexts(grid):
    yield nullcontext()
    for owner in getattr(grid, "dgtd_extra", ()):
        yield _activate(grid, owner)


def suffix(grid):
    return "." + grid.dgtd_region.id if getattr(grid, "dgtd_extra", ()) else ""


def validate_clearance(grid):
    """Each Yee sample must have at most one owner, including matching rows."""
    patches = owners(grid)
    for i, first in enumerate(patches):
        a = first.dgtd_geometry.link
        for second in patches[i + 1 :]:
            b = second.dgtd_geometry.link
            gap = a.halo + b.halo
            if not any(a.hi[d] + gap < b.lo[d] or b.hi[d] + gap < a.lo[d] for d in a.active_axes):
                raise ValueError(
                    f"DGTD subgrids {first.dgtd_region.id!r} and {second.dgtd_region.id!r} "
                    f"overlap including their exterior Yee layers ({a.halo} and {b.halo} cells). "
                    "Increase their separation or choose narrower matching profiles."
                )


class PatchRuntimes:
    """Apply every local exchange once per corresponding host half-step."""

    def __init__(self, grid, build):
        self.regions = []
        for context in contexts(grid):
            with context:
                self.regions.append(build())

    def magnetic(self):
        for region in self.regions:
            region.magnetic()

    def electric(self):
        for region in self.regions:
            region.electric()

    def validate_final_fields(self):
        for region in self.regions:
            region.validate_final_fields()
