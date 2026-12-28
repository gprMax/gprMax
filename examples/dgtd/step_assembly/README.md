# Preview a STEP antenna assembly

Use gprMax with Gmsh and the STEP reader (`gprMax[step]` or
`pythonocc-core`). [The script](dgtd_step.py) locates `PROBE_FED.stp`
and `materials.csv` in the installed gprMax STEPtoVoxel toolbox.
Run from the directory containing `examples/`.

```bash
python -m examples.dgtd.step_assembly.dgtd_step --mode TM --output section
```

The first command cuts a 2D section at z = 23.746 mm. Open
`section.dgtd.msh` in Gmsh or `section.dgtd.vtkhdf` in ParaView.
Use `section.dgtd.step.json` to check part names, materials and the
location of the `port1` CAD marker. That marker supplies geometric
information only. No antenna excitation is applied.

To preview the 3D assembly with the patch and ground represented by
perfectly conducting faces, run

```bash
python -m examples.dgtd.step_assembly.dgtd_step --sheets --output sheet
```

Inspect `sheet.dgtd.step.json` for the element count and estimated
integration step. Omit `--sheets` to retain the finite-thickness parts.
The comparison shows how thin CAD features affect the finest mesh
spacing. Both commands stop after geometry preparation.
