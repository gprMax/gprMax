"""Independent DG regions sharing the fields and clock of one Yee grid."""

from contextlib import contextmanager
from types import SimpleNamespace


def region_inputs(scene):
    """Supply the same host declarations for a settings preview and mesh assembly."""
    if scene.dgtd_region is None:
        return

    from gprMax.user_objects.cmds_multiuse import Waveform

    from .user_objects import _frequency

    regions = scene.resolve_dgtd_regions()
    host = (*scene.grid_objects, *scene.output_objects)
    # A waveform added to a DGTD subgrid is built on the host. Use it to size a
    # sibling only if the sibling has no design band of its own.
    waves = ()
    if len(regions) > 1:
        waves = tuple(
            obj for region in regions for obj in region.children if isinstance(obj, Waveform)
        )
    for region in regions:
        if (
            waves
            and region.mesh.max_frequency is None
            and _frequency((*host, *region.children), region.solver.convergence) is None
        ):
            yield region, (*host, *waves)
        else:
            yield region, host


def _validate_mode_filenames(host_outputs, regions):
    """Check the shared output directory before any grid writes mode fields."""
    from gprMax.user_objects.cmds_output import EigenmodeFieldOutput

    filenames = {}
    groups = [("main grid", host_outputs)]
    groups.extend((f"DGTD subgrid {region.id!r}", region.children) for region in regions)
    for owner, objects in groups:
        for obj in objects:
            if not isinstance(obj, EigenmodeFieldOutput):
                continue
            if obj.filename in filenames:
                raise ValueError(
                    f"Duplicate eigenmode field output filename {obj.filename!r} on "
                    f"{filenames[obj.filename]} and {owner}. Choose distinct basenames."
                )
            filenames[obj.filename] = owner


def attach_regions(grid, scene, backend, host_mode):
    """Keep the original single-region grid API for the first region."""
    grid.dgtd_extra = []
    # The current region changes as each runtime is bound. Keep all declarations visible.
    inputs = tuple(region_inputs(scene))
    grid.dgtd_regions = tuple(region for region, _ in inputs)
    _validate_mode_filenames(scene.output_objects, grid.dgtd_regions)
    for index, (region, objects) in enumerate(inputs):
        owner = grid if index == 0 else SimpleNamespace()
        region.attach(owner, backend, objects, host_mode=host_mode)
        if index:
            grid.dgtd_extra.append(owner)


def owners(grid):
    return (grid, *getattr(grid, "dgtd_extra", ()))


@contextmanager
def region_context(grid, owner):
    """Bind setup code to one region without copying any host field arrays.

    Runtimes retain the resolved operators and array handles. No context
    switching takes place in the time loop.
    """
    if grid is owner:
        yield
        return
    names = (
        "dgtd",
        "dgtd_region",
        "dgtd_geometry",
        "dgtd_scan",
        "dgtd_backend",
        "dgtd_case_children",
        "dgtd_pilot",
    )
    saved = {key: getattr(grid, key) for key in names if hasattr(grid, key)}
    for key in names:
        if hasattr(owner, key):
            setattr(grid, key, getattr(owner, key))
        elif key in saved:
            delattr(grid, key)
    try:
        yield
    finally:
        for key in names:
            if hasattr(grid, key):
                setattr(owner, key, getattr(grid, key))
            if key in saved:
                setattr(grid, key, saved[key])
            elif hasattr(grid, key):
                delattr(grid, key)


def contexts(grid):
    for owner in owners(grid):
        yield region_context(grid, owner)


def prepare_regions(grid):
    """Assemble all interfaces before launching a shared pilot or exporting modes."""
    from gprMax import config

    from .scan import MatchingScan

    if grid.dgtd.mode is None:
        from .runtime import DGGeometry
    else:
        from .subgrid2d import DGGeometry2D as DGGeometry

    targets = getattr(grid, "dgtd_pilot_targets", {})
    for context in contexts(grid):
        with context:
            grid.dgtd_scan = MatchingScan.prepare(
                grid, config.sim_config, config.get_model_config()
            )
            grid.dgtd_geometry = DGGeometry(grid, targets=targets.get(grid.dgtd_region.id))
    validate_clearance(grid)
    if hasattr(grid, "dgtd_pilot_targets"):
        return
    if hasattr(grid, "dgtd_pilot_template"):
        from .coupled_refinement import refine_regions

        refine_regions(grid, grid.dgtd_pilot_template)
        del grid.dgtd_pilot_template
        validate_clearance(grid)
    for context in contexts(grid):
        with context:
            grid.dgtd_geometry.export_modes(grid)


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
