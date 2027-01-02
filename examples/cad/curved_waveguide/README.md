# Waveguide elbow

Make a rectangular profile with an inner contour in the xz plane. Revolve it about the global z axis. The volume should equal the metal area of the profile times the length of the circular centreline.

Run from the repository root with the CAD extra installed.

```console
python examples/cad/curved_waveguide/curved_waveguide.py
```

The script writes [curved_waveguide.png](curved_waveguide.png) beside itself. All coordinates in the Python API are in metres.

![Waveguide elbow](curved_waveguide.png)
