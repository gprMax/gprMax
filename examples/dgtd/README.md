# Standalone DGTD examples

Start with a centre shot over a buried pipe. From the workspace containing
`examples/`, use a Python environment with gprMax, Gmsh, h5py, NumPy and
Matplotlib installed.

```console
python -m examples.dgtd.buried_pipe.run --single --output runs/pipe_centre
```

Open `runs/pipe_centre/trace.png`, then run the [nine-position survey](buried_pipe/).
Each folder has its own instructions, expected output and suggested checks.
The models below cover the whole domain with triangles or tetrahedra.
See [DGTD subgrids](../dgtd_subgrid/) to keep a Yee grid outside the target.

| Case | What to look for |
|---|---|
| [Buried pipe](buried_pipe/) | Pick the first return in a radargram. |
| [Buried cylinder](buried_cylinder/) | Check how the target mesh affects the trace. |
| [Rough ground](ground/) | Inspect the fitted soil, grass and water interfaces. |
| [PEC sphere](pec_sphere/) | Compare two scattering cuts against the Mie solution. |
| [Impedance cylinder](impedance_cylinder/) | Measure scattering from a resistive surface. |
| [Coax-fed monopole](coaxial_monopole/) | Read feed reflection and the radiation pattern. |
| [WR-90 horn](horn/) | Launch a waveguide mode and compare directivity cuts. |
| [Microstrip patch](microstrip_patch/) | Locate the resonance of a fed patch. |
| [Inset-fed patch](mesh_refinement/) | Inspect pilot marks and compare reflection before and after refinement. |
| [STEP assembly](step_assembly/) | Preview a CAD antenna before solving. |
| [MPI](mpi/) | Split a lossy slab calculation across CPU ranks. |

Keep `_shared/` and the neighbouring example folders together. They provide
the common run, plotting and analytical routines. Put large HDF5 outputs in
a separate run directory. The full validation studies are in
`testing/dgtd` in the source checkout.
