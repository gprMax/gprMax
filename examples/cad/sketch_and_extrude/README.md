# Extruding a planar sketch

Draw the contour in local coordinates. A second closed sketch cuts a slot from the first profile. Extruding this face preserves the slot along the full thickness.

Run from the repository root with the CAD extra installed.

```console
python examples/cad/sketch_and_extrude/sketch_and_extrude.py
```

The script writes [sketch_and_extrude.png](sketch_and_extrude.png) beside itself. All coordinates in the Python API are in metres.

![Extruding a planar sketch](sketch_and_extrude.png)
