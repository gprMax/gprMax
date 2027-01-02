"""Matplotlib and optional PyVista previews in a common, equal-scale global frame."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .geometry import CADGeometry

_COLORS = ("#227f96", "#e5a546", "#6c7eaf", "#c96857", "#60a585", "#916398")


def _axes(ax):
    if ax is None:
        import matplotlib.pyplot as plt

        ax = plt.figure(figsize=(7, 5), layout="constrained").add_subplot(projection="3d")
    return ax


def _limits(ax, bounds):
    lo, hi = np.array(bounds)
    extents = hi - lo
    # A lone point marker has zero extent in all three directions.
    padding = max(extents) * 0.05 or 1e-3
    ax.set_box_aspect(extents + 2 * padding)
    for direction, a, b in zip("xyz", lo, hi):
        getattr(ax, f"set_{direction}lim")(a - padding, b + padding)
        getattr(ax, f"set_{direction}label")(direction + " (m)")
    return ax


def _parts(model, opacity):
    """Pair each part with its display opacity. Keep markers separate from surfaces."""
    parts = {None: model} if isinstance(model, CADGeometry) else model.parts
    opacity = {} if opacity is None else opacity
    if not isinstance(opacity, Mapping):
        raise TypeError("Preview opacity must map part names to values between 0 and 1")
    if opacity.keys() - parts.keys():
        raise ValueError("Preview opacity refers to an unknown assembly part")
    for name, body in parts.items():
        alpha = float(opacity.get(name, 1.0))
        if not 0 <= alpha <= 1:
            raise ValueError("Preview opacity must be between 0 and 1")
        yield body, alpha


def _marker_points(body):
    from .io.step_parser import topology_vertices

    return np.array(topology_vertices(body.shape())) / 1000


def _surface(ax, points, colors, *, lines=False, opacity=None):
    from matplotlib.colors import to_rgb
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    unit = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
    shade = 0.68 + 0.32 * abs(unit @ np.array([0.32, -0.48, 0.815]))
    palette = np.array([to_rgb(c) for c in _COLORS])
    rgba = palette[np.asarray(colors) % len(palette)] * shade[:, None]
    if opacity is not None:
        rgba = np.column_stack((rgba, np.full(len(points), opacity)))
    collection = Poly3DCollection(points, facecolors=rgba, edgecolors="#354e5b" if lines else rgba, linewidths=0.3)
    ax.add_collection3d(collection)


def show(geometry, *, ax=None, opacity=None):
    """Preview exact solids or a named assembly with a colour per component."""
    ax = _axes(ax)
    for index, (body, alpha) in enumerate(_parts(geometry, opacity)):
        if body.dimension < 2:
            ax.plot(*_marker_points(body).T, color="#be4440", marker="o", markersize=4, alpha=alpha, zorder=6)
            continue
        vertices, triangles = body.tessellate()
        # Draw each part as a collection so a large rear face never
        # interleaves its individual triangles with the front surface.
        color = 1 if body.material_id == "pec" and index else index
        _surface(ax, vertices[triangles], np.full(len(triangles), color), opacity=alpha)
    return _limits(ax, geometry.bounds)


def show_voxels(voxels, *, ax=None):
    """Draw exposed voxels and individual sheet faces without interior cells."""
    ax = _axes(ax)
    data = voxels.data
    faces = list(voxels.faces)
    colors = list(voxels.faces.values())
    occupied = data >= 0
    for axis in range(3):
        pad = [(0, 0)] * 3
        pad[axis] = (1, 1)
        change = np.diff(np.pad(occupied.astype(np.int8), pad), axis=axis)
        for cell in np.argwhere(change):
            faces.append((axis, *cell))
            if change[tuple(cell)] < 0:
                cell[axis] -= 1
            colors.append(data[tuple(cell)])
    if faces:
        values = np.array(faces)
        i = values[:, 0]
        e, f = np.eye(3)[(i + 1) % 3], np.eye(3)[(i + 2) % 3]
        points = values[:, None, 1:] + np.stack((np.zeros_like(e), e, e + f, f), axis=1)
        _surface(ax, voxels.origin + points * voxels.spacing, colors, lines=True)
    return _limits(ax, [voxels.origin, voxels.origin + np.array(data.shape) * voxels.spacing])


def _view(model, camera, opacity=None):
    """Render a parallel projection using OpenCASCADE's display triangles."""
    import pyvista as pv

    colors = ("#197F98", "#DC8436", "#4B6178", "#54A99F")
    plot = pv.Plotter(off_screen=True, window_size=(1600, 1000))
    try:
        plot.set_background("white")
        for index, (body, alpha) in enumerate(_parts(model, opacity)):
            if body.dimension < 2:
                points = 1e3 * _marker_points(body)
                plot.add_points(points, color="#bd2140", point_size=15, render_points_as_spheres=True, opacity=alpha)
                if len(points) > 1:
                    plot.add_mesh(pv.lines_from_points(points), color="#bd2140", line_width=8, opacity=alpha)
                continue
            points, triangles = body.tessellate(angle=0.09)
            faces = np.column_stack([np.full(len(triangles), 3), triangles])
            data = pv.PolyData(points * 1e3, faces).clean()
            data = data.compute_normals(split_vertices=True, feature_angle=36)
            color = colors[index % len(colors)]
            if body.material_id == "pec" and index:
                color = colors[1]
            plot.add_mesh(
                data,
                color=color,
                opacity=alpha,
                smooth_shading=True,
                ambient=0.35,
                diffuse=0.65,
                specular=0.13,
                specular_power=24,
            )
            edges = data.extract_feature_edges(feature_angle=40, manifold_edges=False)
            if edges.n_cells:
                plot.add_mesh(edges, color="#19394b", line_width=1.2, opacity=0.64 * alpha)
        # The usual up vector is parallel to a top or bottom view.
        up = (0, 0, 1) if np.hypot(*camera[:2]) else (-np.sign(camera[2]), 0, 0)
        plot.view_vector(camera, viewup=up)
        plot.enable_parallel_projection()
        plot.enable_anti_aliasing("fxaa")
        return plot.screenshot(return_img=True)
    finally:
        plot.close()


def save_preview(model, path, title="", detail="", *, camera=(1, -1.45, 1), opacity=None):
    """Save a CAD part or assembly as a labelled figure and return its path.

    The camera is the direction from the centre of the model to the viewer.
    Use a mapping of part names to opacity values from 0 to 1 to see inside an assembly.
    PyVista renders the lit surfaces when installed. Otherwise the figure
    uses the Matplotlib preview returned by ``model.show()``.
    """
    from matplotlib.figure import Figure

    camera = np.asarray(camera, dtype=float)
    if camera.shape != (3,) or not np.isfinite(camera).all() or not np.any(camera):
        raise ValueError("The camera direction must be a nonzero vector of three finite values")
    fig = Figure(figsize=(8.0, 5.5), facecolor="white")
    try:
        image = _view(model, camera, opacity)
    except ImportError:
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        surface = Figure(figsize=(8, 8), dpi=180)
        canvas = FigureCanvasAgg(surface)
        ax = surface.add_axes([0, 0, 1, 1], projection="3d")
        model.show(ax=ax, opacity=opacity)
        x, y, z = camera
        ax.view_init(np.degrees(np.arctan2(z, np.hypot(x, y))), np.degrees(np.arctan2(y, x)))
        ax.set_proj_type("ortho")
        ax.set_axis_off()
        canvas.draw()
        image = np.asarray(canvas.buffer_rgba())

    # Leave the same figure margins for either renderer.
    y, x = np.nonzero((image[:, :, :3] < 250).any(axis=2))
    if not len(x):
        raise ValueError("No visible geometry in this view")
    ax = fig.add_axes([0.06, 0.125, 0.88, 0.685])
    ax.imshow(image[y.min() : y.max() + 1, x.min() : x.max() + 1])
    ax.set_axis_off()
    fig.text(0.05, 0.904, title, fontsize=18, weight="bold", color="#132f43")
    fig.text(0.05, 0.85, detail, fontsize=10, color="#395C70")
    lo, hi = np.asarray(model.bounds) * 1e3
    span = "  ×  ".join(f"{value:.4g}" for value in hi - lo)
    fig.text(0.05, 0.042, f"Overall size    {span} mm", fontsize=10, color="#214864")
    fig.text(0.95, 0.042, "gprMax CAD", ha="right", fontsize=10, weight="bold", color="#197f98")
    output = Path(path)
    fig.savefig(output, dpi=165)
    return output
