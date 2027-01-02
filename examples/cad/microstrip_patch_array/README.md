# Four-element patch array

Translate one finite-thickness conducting patch to four centres at a 22 mm pitch. The origin lies at the centre of the upper substrate face. Each conductor and the substrate retain a separate name. Define the dielectric `board` in a scene before solving. The example only builds the layout.

Run from the repository root with the CAD extra installed.

```console
python examples/cad/microstrip_patch_array/microstrip_patch_array.py
```

The script writes [microstrip_patch_array.png](microstrip_patch_array.png) beside itself. All coordinates in the Python API are in metres.

![Four-element patch array](microstrip_patch_array.png)
