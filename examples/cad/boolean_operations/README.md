# Combining and cutting solids

Fuse a cylindrical boss to a plate, then drill through both solids. The secondary slot is the intersection of a box with the plate. The volume check accounts for the overlap between the boss and the plate.

Run from the repository root with the CAD extra installed.

```console
python examples/cad/boolean_operations/boolean_operations.py
```

The script writes [boolean_operations.png](boolean_operations.png) beside itself. All coordinates in the Python API are in metres.

![Combining and cutting solids](boolean_operations.png)
