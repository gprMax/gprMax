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

from paraview.servermanager import Proxy, SourceProxy
from paraview.simple import (
    AppendDatasets,
    Box,
    ColorBy,
    ExtractEdges,
    FetchData,
    GetActiveSource,
    GetActiveView,
    GetActiveViewOrCreate,
    GetDisplayProperties,
    GetParaViewVersion,
    Hide,
    Plane,
    ProgrammableFilter,
    RenameSource,
    RenderAllViews,
    SetActiveSource,
    Show,
    Threshold,
)
from paraview.vtk.numpy_interface import dataset_adapter as dsa
from vtkmodules.vtkCommonCore import vtkStringArray

MATERIAL_SCALARS = ("CELLS", "Material")
TAG_SCALARS = ("CELLS", "TagID")
YEE_FIELDS = ("yee_grid_size", "yee_grid_spacing", "yee_subgrid_lower", "yee_subgrid_upper")

# ParaView runs this fixed filter on the data server and saves it with the
# pipeline. Each lattice line is one segment unless it crosses the DGTD box.
YEE_WIREFRAME_SCRIPT = """
import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtkIdTypeArray
from vtkmodules.vtkCommonDataModel import vtkCellArray

fields = inputs[0].FieldData
size = np.asarray(fields["yee_grid_size"], dtype=np.int64)
spacing = np.asarray(fields["yee_grid_spacing"])
lo = np.asarray(fields["yee_subgrid_lower"])
hi = np.asarray(fields["yee_subgrid_upper"])
segments = []
axes = [0, 1, 2]
if "invariant_axis_index" in fields.keys():
    # A TM or TE storage layer has no physical extent in the 2D model.
    axes.remove(int(fields["invariant_axis_index"][0]))
for axis in axes:
    cross = [i for i in axes if i != axis]
    uv = np.indices(size[cross] + 1).reshape(len(cross), -1).T
    lines = np.zeros((len(uv), 2, 3), dtype=np.int64)
    lines[:, :, cross] = uv[:, None, :]
    lines[:, 1, axis] = size[axis]
    # Preserve edges on the interface and remove only its open interior.
    inside = ((uv > lo[cross]) & (uv < hi[cross])).all(axis=1)
    far = lines[inside].copy()
    far[:, 0, axis] = hi[axis]
    lines[inside, 1, axis] = lo[axis]
    segments.extend((lines, far))

points = np.concatenate(segments).reshape(-1, 3) * spacing
output.Points = points
cells = vtkCellArray()
cells.SetData(2, numpy_to_vtkIdTypeArray(np.arange(len(points), dtype=np.int64), deep=True))
output.SetLines(cells)
"""


def separate_dgtd_boundary(source: SourceProxy):
    """Leave the outer boundary available as a hidden sibling in the pipeline."""
    scalars = ("CELLS", "CellRole")
    boundary = Threshold(Input=source, Scalars=scalars, LowerThreshold=2, UpperThreshold=2)
    RenameSource("Outer boundary", boundary)
    boundary.UpdatePipeline()
    physical = Threshold(Input=source, Scalars=scalars, LowerThreshold=0, UpperThreshold=1)
    RenameSource("Physical mesh", physical)
    physical.UpdatePipeline()
    return physical


def show_wireframe(edges: SourceProxy, view: Proxy, name, colour, opacity):
    """Give a line mesh its own visibility toggle and solid colour."""
    RenameSource(name, edges)
    display = Show(edges, view)
    display.ColorArrayName = ["POINTS", ""]
    display.Representation = "Wireframe"
    display.AmbientColor = display.DiffuseColor = colour
    display.LineWidth = 1.0
    display.Opacity = opacity


def orient_dgtd_plane(view: Proxy, invariant_axis):
    """Face the mesh along +w, with cyclic u to the right and v upwards."""
    view.CameraFocalPoint = [0.0, 0.0, 0.0]
    view.CameraPosition = [float(i == invariant_axis) for i in range(3)]
    view.CameraViewUp = [float(i == (invariant_axis + 2) % 3) for i in range(3)]
    view.CameraParallelProjection = 1


def show_dgtd_wireframe(source: SourceProxy, view: Proxy, *, coupled=False, planar=False):
    """Overlay all triangle or tetrahedron edges, including those inside a volume."""
    # Wireframe on the unstructured grid alone only shows its exterior.
    edges = ExtractEdges(Input=source)
    # Keep the structure visible as more edges overlap in projection.
    count = source.GetDataInformation().GetNumberOfCells()
    weight = 14.0 if coupled else 7.5
    opacity = 0.5 if planar else max(0.02, min(0.30, weight / max(count, 1) ** 0.5))
    show_wireframe(edges, view, "DGTD wireframe", [0.32, 0.73, 1.0], opacity)


def show_yee_wireframe(source: SourceProxy, view: Proxy, size, *, planar=False):
    """Build a Cartesian wireframe from the coupled model's host metadata."""
    lines = ProgrammableFilter(Input=source, OutputDataSetType="vtkPolyData", Script=YEE_WIREFRAME_SCRIPT)
    opacity = 0.3 if planar else max(0.005, min(0.12, 0.9 / max(size)))
    show_wireframe(lines, view, "FDTD wireframe", [1.0, 0.78, 0.47], opacity)


def threshold_materials(source: SourceProxy, view: Proxy, material_ids: vtkStringArray, *, dgtd=False):
    """Create threshold filter according to Paraview version.

    Args:
        source: Input to the threshold filter.
        view: The view proxy to show the threshold in.
        material_ids: Array of material ids. A new threshold filter will
            be created for each material.
        dgtd: Hide the enclosing Yee coupling surface in a DGTD preview.
    """

    # Read Paraview version number to set threshold filter method
    pvv = GetParaViewVersion()

    for index in range(material_ids.GetNumberOfValues()):
        material_name = material_ids.GetValue(index)
        threshold = Threshold(Input=source, Scalars=MATERIAL_SCALARS)

        if pvv.major == 5 and pvv.minor < 10:
            threshold.ThresholdRange = [index, index]
        else:
            threshold.LowerThreshold = index
            threshold.UpperThreshold = index

        RenameSource(material_name, threshold)

        # Show data in view, except for free_space
        #
        # Material indices are not fixed: built-ins have changed as gprMax
        # has developed, and partial/imported geometry views may remap them.
        # The accompanying FieldData provides the authoritative name for
        # every index, so identify the background by that name.
        if material_name != "free_space" and not (dgtd and material_name == "yee"):
            Show(threshold, view)

        threshold.UpdatePipeline()


def threshold_geometry_tags(
    source: SourceProxy,
    tag_ids: dsa.VTKArray,
    tag_names: vtkStringArray,
):
    """Create a hidden threshold filter for every semantic geometry tag.

    Tag filters are hidden initially so that they do not obscure the material
    filters. They can be shown individually from ParaView's Pipeline Browser.

    Args:
        source: Input to the threshold filters.
        tag_ids: Integer IDs corresponding to the tag names.
        tag_names: Semantic tag names.
    """

    number_of_tags = tag_names.GetNumberOfValues()
    if len(tag_ids) != number_of_tags:
        raise HaltException("ERROR: Geometry tag ID and name catalogues have different lengths.")

    pvv = GetParaViewVersion()
    for index in range(number_of_tags):
        tag_id = int(tag_ids[index])
        tag_name = tag_names.GetValue(index)
        threshold = Threshold(Input=source, Scalars=TAG_SCALARS)

        if pvv.major == 5 and pvv.minor < 10:
            threshold.ThresholdRange = [tag_id, tag_id]
        else:
            threshold.LowerThreshold = tag_id
            threshold.UpperThreshold = tag_id

        RenameSource(f"Tag - {tag_name}", threshold)
        threshold.UpdatePipeline()


def create_box_sources(
    names: vtkStringArray,
    positions: dsa.VTKArray,
    dl: dsa.VTKArray,
    view: Proxy,
):
    """Create new single cell box sources.

    Args:
        names: Array of N names for the new sources.
        positions: x, y, z coordinates of the new sources. This should
            have shape (N, 3).
        dl: x, y, z spatial resolution.
    """
    for index in range(names.GetNumberOfValues()):
        name = names.GetValue(index)
        pos = positions[index]
        src = Box(
            Center=pos + dl / 2,
            XLength=dl[0],
            YLength=dl[1],
            ZLength=dl[2],
        )
        RenameSource(name, src)
        Show(src, view)


def create_source_geometries(
    names: vtkStringArray,
    source_types: vtkStringArray,
    kinds: vtkStringArray,
    bounds: dsa.VTKArray,
    view: Proxy,
    role: str = "Source",
):
    """Create typed source or receiver geometry representations."""

    count = names.GetNumberOfValues()
    if (
        source_types.GetNumberOfValues() != count
        or kinds.GetNumberOfValues() != count
        or len(bounds) != count
    ):
        raise HaltException("ERROR: Source geometry metadata arrays have different lengths.")

    for index in range(count):
        name = names.GetValue(index)
        source_type = source_types.GetValue(index)
        kind = kinds.GetValue(index)
        xmin, xmax, ymin, ymax, zmin, zmax = (float(value) for value in bounds[index])
        lower = [xmin, ymin, zmin]
        upper = [xmax, ymax, zmax]
        lengths = [upper[axis] - lower[axis] for axis in range(3)]

        if kind in ("point", "box"):
            source = Box(
                Center=[lower[axis] + lengths[axis] / 2 for axis in range(3)],
                XLength=lengths[0],
                YLength=lengths[1],
                ZLength=lengths[2],
            )
            display = Show(source, view)
            if kind == "box":
                display.Representation = "Wireframe"
        elif kind in ("plane", "rectangle"):
            varying_axes = [axis for axis, length in enumerate(lengths) if length != 0]
            if len(varying_axes) != 2:
                raise HaltException(
                    f"ERROR: Source {name!r} plane bounds must vary on exactly two axes."
                )
            point1 = lower.copy()
            point2 = lower.copy()
            point1[varying_axes[0]] = upper[varying_axes[0]]
            point2[varying_axes[1]] = upper[varying_axes[1]]
            source = Plane(Origin=lower, Point1=point1, Point2=point2)
            display = Show(source, view)
            if kind == "rectangle":
                display.Representation = "Wireframe"
        else:
            raise HaltException(
                f"ERROR: Source {name!r} has unknown geometry kind {kind!r}."
            )

        RenameSource(f"{role} - {source_type} - {name}", source)


def display_pmls(
    pmlthick: dsa.VTKArray,
    dx_dy_dz: dsa.VTKArray,
    bounds: tuple,
    view: Proxy,
):
    """Display PMLs as box sources using PML thickness values.

    Only suitable for gprMax >= v4.

    Args:
        pmlthick: PML thickness values for each slab (cells).
        dx_dy_dz: Spatial resolution (m).
        bounds: Bounds of the geometry-view dataset.
        view: View proxy in which to display the PMLs.
    """

    pml_names = ["x0", "y0", "z0", "xmax", "ymax", "zmax"]
    pmls = dict.fromkeys(pml_names, None)
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    xlength = xmax - xmin
    ylength = ymax - ymin
    zlength = zmax - zmin

    if pmlthick[0] != 0:
        x0 = Box(
            Center=[
                xmin + pmlthick[0] * dx_dy_dz[0] / 2,
                (ymin + ymax) / 2,
                (zmin + zmax) / 2,
            ],
            XLength=pmlthick[0] * dx_dy_dz[0],
            YLength=ylength,
            ZLength=zlength,
        )
        pmls["x0"] = x0

    if pmlthick[3] != 0:
        xmax = Box(
            Center=[
                bounds[1] - pmlthick[3] * dx_dy_dz[0] / 2,
                (ymin + ymax) / 2,
                (zmin + zmax) / 2,
            ],
            XLength=pmlthick[3] * dx_dy_dz[0],
            YLength=ylength,
            ZLength=zlength,
        )
        pmls["xmax"] = xmax

    if pmlthick[1] != 0:
        y0 = Box(
            Center=[
                (xmin + bounds[1]) / 2,
                ymin + pmlthick[1] * dx_dy_dz[1] / 2,
                (zmin + zmax) / 2,
            ],
            XLength=xlength,
            YLength=pmlthick[1] * dx_dy_dz[1],
            ZLength=zlength,
        )
        pmls["y0"] = y0

    if pmlthick[4] != 0:
        ymax = Box(
            Center=[
                (xmin + bounds[1]) / 2,
                bounds[3] - pmlthick[4] * dx_dy_dz[1] / 2,
                (zmin + zmax) / 2,
            ],
            XLength=xlength,
            YLength=pmlthick[4] * dx_dy_dz[1],
            ZLength=zlength,
        )
        pmls["ymax"] = ymax

    if pmlthick[2] != 0:
        z0 = Box(
            Center=[
                (xmin + bounds[1]) / 2,
                (ymin + bounds[3]) / 2,
                zmin + pmlthick[2] * dx_dy_dz[2] / 2,
            ],
            XLength=xlength,
            YLength=ylength,
            ZLength=pmlthick[2] * dx_dy_dz[2],
        )
        pmls["z0"] = z0

    if pmlthick[5] != 0:
        zmax = Box(
            Center=[
                (xmin + bounds[1]) / 2,
                (ymin + bounds[3]) / 2,
                bounds[5] - pmlthick[5] * dx_dy_dz[2] / 2,
            ],
            XLength=xlength,
            YLength=ylength,
            ZLength=pmlthick[5] * dx_dy_dz[2],
        )
        pmls["zmax"] = zmax

    # Name PML sources and set opacity
    tmp = []
    for pml in pmls:
        if pmls[pml]:
            RenameSource("PML - " + pml, pmls[pml])
            Hide(pmls[pml], view)
            tmp.append(pmls[pml])

    # Create a group of PMLs to switch on/off easily
    if tmp:
        pml_gp = AppendDatasets(Input=tmp)
        RenameSource("PML - All", pml_gp)
        pml_view = Show(pml_gp, view)
        pml_view.Opacity = 0.5


def is_valid_key(key: str, dictionary: dict) -> bool:
    """Check key exists and is not an empty array (i.e. VTKNoneArray).

    Args:
        key: Name of key to check.
        dictionary: Dictionary like object that should contain the key.

    Returns:
        is_valid_key: True if the key is in the dictionary and is not
            of type VTKNoneArray. False otherwise.
    """
    return key in dictionary.keys() and not isinstance(dictionary[key], dsa.VTKNoneArray)


class HaltException(Exception):
    pass


try:
    print("=============== Running gprMax macro ===============", end="\n\n")

    # Get active source - should be loaded file (.vtkhdf)
    pv_source = GetActiveSource()

    if pv_source is None:
        raise HaltException("ERROR: No active source.")

    pv_source.UpdatePipeline()

    raw_data = FetchData(pv_source)[0]
    data = dsa.WrapDataObject(raw_data)

    # Check the necessary metadata is attached to the file
    metadata_keys = data.FieldData.keys()
    dgtd = is_valid_key("CellDimension", data.CellData)
    compulsory_keys = ["gprMax_version", "material_ids"]
    if not dgtd:
        compulsory_keys.extend(["nx_ny_nz", "dx_dy_dz"])
    missing_keys = []
    for key in compulsory_keys:
        if key not in metadata_keys:
            missing_keys.append(key)

    if len(missing_keys) > 0:
        keys = "\n- ".join(missing_keys)
        print(f"Missing metadata fields: \n- {keys}\n")
        if len(metadata_keys) > 0:
            keys = "\n- ".join(metadata_keys)
            print(f"Found:  \n- {keys}\n")
        raise HaltException("ERROR: Missing gprMax metadata information. Do you have the correct source selected?")

    print("gprMax version:", data.FieldData["gprMax_version"].GetValue(0))
    dl = None
    if not dgtd:
        dl = data.FieldData["dx_dy_dz"]
        print("nx_ny_nz:", data.FieldData["nx_ny_nz"])
        print("dx_dy_dz:", dl, end="\n\n")

    ################
    # Display data #
    ################

    # Get active view
    pv_view = GetActiveView() or GetActiveViewOrCreate("RenderView")
    pv_view.AxesGrid.Visibility = 1  # Show Data Axes Grid

    # Get display properties
    pv_disp = GetDisplayProperties(pv_source, view=pv_view)
    if pv_disp is None:
        pv_disp = Show(pv_source, pv_view)

    # Set scalar colouring
    ColorBy(pv_disp, MATERIAL_SCALARS)

    # Both material and tag filters must exclude the enclosure, even when
    # the physical object and the enclosure have the same PEC group.
    mesh_source = pv_source
    if dgtd and is_valid_key("CellRole", data.CellData):
        mesh_source = separate_dgtd_boundary(pv_source)
    if dgtd:
        coupled = all(is_valid_key(key, data.FieldData) for key in YEE_FIELDS)
        planar = is_valid_key("invariant_axis_index", data.FieldData)
        if planar:
            orient_dgtd_plane(pv_view, int(data.FieldData["invariant_axis_index"][0]))
        show_dgtd_wireframe(mesh_source, pv_view, coupled=coupled, planar=planar)
        if coupled:
            show_yee_wireframe(pv_source, pv_view, data.FieldData["yee_grid_size"], planar=planar)

    # Materials
    print("Loading materials... ", end="\t")
    if is_valid_key("material_ids", data.FieldData):
        threshold_materials(mesh_source, pv_view, data.FieldData["material_ids"], dgtd=dgtd)
        print("Done.")
    else:
        print("No materials to load.")

    # Display semantic geometry tags as initially hidden threshold items
    print("Loading geometry tags... ", end="\t")
    if (
        is_valid_key("geometry_tag_ids", data.FieldData)
        and is_valid_key("geometry_tag_names", data.FieldData)
        and is_valid_key("TagID", data.CellData)
    ):
        threshold_geometry_tags(
            mesh_source,
            data.FieldData["geometry_tag_ids"],
            data.FieldData["geometry_tag_names"],
        )
        print("Done.")
    else:
        print("No geometry tags to load.")

    # Display any sources
    print("Loading sources... ", end="\t\t")
    source_geometry_keys = (
        "source_geometry_ids",
        "source_geometry_types",
        "source_geometry_kinds",
        "source_geometry_bounds",
    )
    if is_valid_key("source_geometry_schema_version", data.FieldData):
        if all(is_valid_key(key, data.FieldData) for key in source_geometry_keys):
            create_source_geometries(
                data.FieldData["source_geometry_ids"],
                data.FieldData["source_geometry_types"],
                data.FieldData["source_geometry_kinds"],
                data.FieldData["source_geometry_bounds"],
                pv_view,
            )
            print("Done.")
        else:
            print("No active sources to load.")
    elif is_valid_key("source_ids", data.FieldData) and is_valid_key("sources", data.FieldData):
        create_box_sources(data.FieldData["source_ids"], data.FieldData["sources"], dl, pv_view)
        print("Done.")
    else:
        print("No sources to load.")

    # Display any receivers and passive ports
    print("Loading receivers... ", end="\t")
    receiver_geometry_keys = (
        "receiver_geometry_ids",
        "receiver_geometry_types",
        "receiver_geometry_kinds",
        "receiver_geometry_bounds",
    )
    if is_valid_key("receiver_geometry_schema_version", data.FieldData):
        if all(is_valid_key(key, data.FieldData) for key in receiver_geometry_keys):
            create_source_geometries(
                data.FieldData["receiver_geometry_ids"],
                data.FieldData["receiver_geometry_types"],
                data.FieldData["receiver_geometry_kinds"],
                data.FieldData["receiver_geometry_bounds"],
                pv_view,
                role="Receiver",
            )
            print("Done.")
        else:
            print("No receivers to load.")
    elif is_valid_key("receiver_ids", data.FieldData) and is_valid_key("receivers", data.FieldData):
        create_box_sources(data.FieldData["receiver_ids"], data.FieldData["receivers"], dl, pv_view)
        print("Done.")
    else:
        print("No receivers to load.")

    # Display any PMLs
    print("Loading PMLs... ", end="\t\t")
    if is_valid_key("pml_thickness", data.FieldData):
        display_pmls(data.FieldData["pml_thickness"], dl, raw_data.GetBounds(), pv_view)
        print("Done.")
    else:
        print("No PMLs to load.")

    RenderAllViews()

    SetActiveSource(pv_source)
    Hide(pv_source)

    # Reset view to fit data
    pv_view.ResetCamera()

except HaltException as e:
    print(e)

print()
