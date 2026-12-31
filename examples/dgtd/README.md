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
| [PEC sphere](pec_sphere/) | Compare two scattering cuts against the Mie solution. |
| [Radiating dipole](dipole/) | Compare two DGTD feeds with a two-point CST port and cylindrical feeds in Yee FDTD and COMSOL RF. |
| [Coax-fed monopole](coaxial_monopole/) | Read feed reflection and the radiation pattern. |
| [WR-90 horn](horn/) | Launch a waveguide mode and compare directivity cuts. |
| [Microstrip patch](microstrip_patch/) | Locate the resonance of a fed patch. |
| [Inset-fed patch](mesh_refinement/) | Inspect pilot marks and compare reflection before and after refinement. |

Keep `_shared/` and the neighbouring example folders together. They provide
the common run, plotting and analytical routines. Put large HDF5 outputs in
a separate run directory. The full validation studies are in
`testing/dgtd` in the source checkout.
