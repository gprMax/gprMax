"""Render the documented patch-antenna geometry and CAD port overlay."""

from pathlib import Path

import pyvista as pv

here = Path(__file__).parent
output_dir = here / "output"
geometry_file = output_dir / "geometry.vti"
reference_file = output_dir / "reference_geometry_cad.vtp"

if not geometry_file.is_file() or not reference_file.is_file():
    raise FileNotFoundError(
        "Run patch_antenna_geometry.py first to create geometry.vti and "
        "reference_geometry_cad.vtp."
    )

components = {
    0: ("PATCH", "#D5A54B"),
    1: ("SUB", "#55A89B"),
    2: ("GROUND", "#5D3300"),
    3: ("INNER", "#D43F3A"),
    4: ("DIE", "#70C9C3"),
    5: ("OUTER", "#2468A2"),
}


# Use the same two viewing directions for the original and imported geometry.
geometry = pv.read(geometry_file)
reference = pv.read(reference_file)
grid = pv.read(output_dir / "probe_fed_70um_gprmax_geometry.vtkhdf")
lighting = dict(ambient=0.49, diffuse=0.51)

views = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1800, 850))
for side, title in enumerate(("Radiating side", "Coax-feed side")):
    views.subplot(0, side)
    for index, (name, colour) in components.items():
        cells = geometry.threshold((index - 0.25, index + 0.25), scalars="component_id")
        views.add_mesh(cells, color=colour, label=name, **lighting)
    views.view_vector((0.9, -0.9, 0.75 if side == 0 else -0.75), viewup=(0, 0, 1))
    views.enable_parallel_projection()
    views.add_text(title, position="upper_edge", font_size=16)
    views.add_axes()
views.add_legend(bcolor="white", face=None, loc="lower right", size=(0.17, 0.28))
views.set_background("white")
views.screenshot(here / "probe_fed_70um_views.png")
views.close()

# Hide the patch and substrate in the component view to expose the feed.
feed = {i: components[i][1] for i in (2, 3, 4, 5)}
materials = {0: "#5D3300", 3: "#55A89B", 4: "#70C9C3"}
for mesh, key, colours, title, filename in [
    (
        geometry,
        "component_id",
        feed,
        "CAD port reference in magenta",
        "probe_fed_port1_overlay.png",
    ),
    (
        grid,
        "Material",
        materials,
        "Yee grid and CAD port in world coordinates",
        "probe_fed_gprmax_reference_overlay.png",
    ),
]:
    plotter = pv.Plotter(off_screen=True, window_size=(1400, 900))
    for index, colour in colours.items():
        cells = mesh.threshold((index - 0.25, index + 0.25), scalars=key)
        plotter.add_mesh(cells, color=colour, **lighting)
    plotter.add_mesh(reference, color="#D0008F", opacity=0.80, lighting=False)
    plotter.view_vector((0.9, -0.9, -0.75), viewup=(0, 0, 1))
    plotter.enable_parallel_projection()
    plotter.add_text(title, position="upper_edge", font_size=16)
    plotter.add_axes()
    plotter.set_background("white")
    plotter.screenshot(here / filename)
    plotter.close()
