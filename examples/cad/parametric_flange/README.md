# Parametric flange

Rotate one drill around the global z axis to place a circular pattern of through holes. Change `count` near the top to vary the pattern. The analytical volume check assumes that the holes remain disjoint.

Run from the repository root with the CAD extra installed.

```console
python examples/cad/parametric_flange/parametric_flange.py
```

The script writes [parametric_flange.png](parametric_flange.png) beside itself. All coordinates in the Python API are in metres.

![Parametric flange](parametric_flange.png)
