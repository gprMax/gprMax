"""Convert the probe-fed patch STEP assembly and inspect it with gprMax."""

from importlib.util import find_spec
from pathlib import Path

import gprMax
from gprMax.cad.voxelization import ConversionConfig, convert_step, load_markers

here = Path(__file__).parent
output_dir = here / "output"
dl = 70e-6

# Sample the assembly at its STEP coordinates.
result = convert_step(
    here / "PROBE_FED.stp",
    here / "materials.csv",
    output_dir,
    ConversionConfig(voxel_size=(dl, dl, dl)),
    write_vtk=find_spec("pyvista") is not None,
)

padding = 10
lower = tuple(value - padding * dl for value in result.origin)
upper = tuple(
    value + (cells + padding) * dl for value, cells in zip(result.origin, result.shape)
)

# The domain surrounds the antenna at its original position. All three
# outputs (CAD, voxels and the Yee grid) share the same world coordinates.
port = load_markers(result.markers_file)["port1"]
port_centre = port.cad_position
# Snap the CAD reference face to the nearest Yee plane for inspection.
xmin, ymin, _, xmax, ymax, _ = [round(x / dl) * dl for x in port.cad_bounds]
port_z = round(port_centre[2] / dl) * dl
port_p1 = (xmin, ymin, port_z)
port_p2 = (xmax, ymax, port_z)
print(f"port1 CAD centre in model coordinates: {port_centre}")
print(f"port1 grid-aligned plane: p1={port_p1}, p2={port_p2}, axis={port.axis}")

scene = gprMax.Scene()
scene.add(gprMax.Title(name="STEP-to-voxel probe-fed patch geometry"))
scene.add(gprMax.Discretisation(p1=(dl, dl, dl)))
scene.add(gprMax.Domain(lower, upper))
scene.add(gprMax.TimeWindow(time=1e-12))
scene.add(gprMax.PMLThickness(thickness=0))
scene.add(
    gprMax.GeometryObjectsRead(
        geofile=result.geometry_file,
        material_database=result.materials_file.stem,
    )
)
scene.add(
    gprMax.GeometryView(
        p1=lower,
        p2=upper,
        dl=(dl, dl, dl),
        output_type="n",
        filename=str(output_dir / "probe_fed_70um_gprmax_geometry"),
    )
)

gprMax.run(
    scenes=[scene],
    n=1,
    geometry_only=True,
    outputfile=output_dir / "probe_fed_geometry",
)
