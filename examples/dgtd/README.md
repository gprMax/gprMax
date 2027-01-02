# Standalone DGTD examples

Start with one trace above a buried metal pipe, then run a nine-position
survey. From the directory containing `examples/`, use Python with gprMax,
Gmsh, h5py, NumPy and Matplotlib installed.

```console
python -m examples.dgtd.buried_pipe.run --single --output runs/centre
python -m examples.dgtd.buried_pipe.run --output runs/pipe
```

Find the crest near 1.85 ns in `runs/centre/trace.png`. Follow that return
across the nine traces in `runs/pipe/scan.png`.

Each folder has its own instructions, expected output and suggested checks.
The models below cover the whole domain with triangles or tetrahedra.
See [DGTD subgrids](../dgtd_subgrid/) to keep a Yee grid outside the target.

| Case | What to look for |
|---|---|
| [Buried pipe](buried_pipe/) | Pick the first return in a radargram. |
| [hp refinement](hp_refinement/) | Compare P3–P6 searches for three buried targets and inspect the 3D cavity. Both compare receiver traces and total runtime at the mesh-only LTS clock. |
| [PEC sphere](pec_sphere/) | Compare two scattering cuts against the Mie solution. |
| [Radiating dipole](dipole/) | Compare two DGTD feeds with a two-point CST port and cylindrical feeds in Yee FDTD and COMSOL RF. |
| [Coax-fed monopole](coaxial_monopole/) | Read feed reflection and the radiation pattern. |
| [Bent-wire loop](loop_antenna/) | Compare the 50 Ω reflection and radiation patterns with COMSOL RF. |
| [Microstrip-fed SIW slot](siw_slot_antenna/) | Launch the microstrip mode on FR-4 and plot the reflection and directivity. |
| [WR-90 horn](horn/) | Launch a waveguide mode and compare directivity cuts. |
| [Microstrip patch](microstrip_patch/) | Locate the resonance of a fed patch. |
| [Inset-fed patch](mesh_refinement/) | Inspect pilot marks and compare reflection before and after refinement. |

The loop and SIW scripts run independently with `gprMax[cad,dgtd]`.
The SIW example compares DGTD with CST using six port modes. The [CST script](siw_slot_antenna/run_cst.py) builds the model
and runs the tetrahedral frequency-domain solver.

Draw the reflection sweeps and radiation patterns from the saved data.

```console
python -m examples.dgtd._shared.plot_antenna_comparison both --output comparison.png
python -m examples.dgtd.loop_antenna.plot
python -m examples.dgtd.siw_slot_antenna.plot
```

Keep `_shared/` and the neighbouring example folders together when
copying examples. Put large HDF5 outputs in a separate run directory.
The full validation studies are in
`testing/dgtd` in the source checkout.
