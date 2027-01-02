# STEP round trip

Write an assembly to a temporary STEP file, read the two names back and assign materials. Apply the same rotation to both parts, then translate them in global coordinates. The script checks the placed geometry and voxelizes it directly. The temporary STEP file is removed when the example finishes.

Run from the repository root with the CAD extra installed.

```console
python examples/cad/step_import_export/step_import_export.py
```

The script writes [step_import_export.png](step_import_export.png) beside itself. All coordinates in the Python API are in metres.

![STEP round trip](step_import_export.png)
