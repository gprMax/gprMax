# Standalone DGTD examples

Start with an A-scan over a buried metal cylinder. From the workspace containing
`examples/`, use a Python environment with gprMax, Gmsh, h5py, NumPy and
Matplotlib installed.

```console
python -m examples.dgtd.buried_cylinder.run
python -m examples.dgtd._shared.plot_ascan cylinder.h5
```

Inspect the pilot marks in `cylinder_mesh.png` and the return near 1.85 ns
in `cylinder_ascan.png`. Then try the [nine-position survey](buried_pipe/).
Each folder has its own instructions, expected output and suggested checks.
The models below cover the whole domain with triangles or tetrahedra.
See [DGTD subgrids](../dgtd_subgrid/) to keep a Yee grid outside the target.

| Case | What to look for |
|---|---|
| [Buried cylinder](buried_cylinder/) | Fit a curved target, refine the mesh and inspect one A-scan. |
| [Buried pipe](buried_pipe/) | Pick the first return in a radargram. |
| [Rough ground](ground/) | Inspect the fitted soil, grass and water interfaces. |
| [PEC sphere](pec_sphere/) | Compare two scattering cuts against the Mie solution. |
| [Impedance cylinder](impedance_cylinder/) | Measure scattering from a resistive surface. |
| [Coax-fed monopole](coaxial_monopole/) | Read feed reflection and the radiation pattern. |
| [WR-90 horn](horn/) | Launch a waveguide mode and compare directivity cuts. |
| [Microstrip patch](microstrip_patch/) | Locate the resonance of a fed patch. |
| [2.45 GHz patch](patch_2450/) | Compare a PEC patch on a lossless board with copper on a lossy board. |
| [Inset-fed patch](mesh_refinement/) | Inspect pilot marks and compare reflection before and after refinement. |
| [STEP assembly](step_assembly/) | Preview a CAD antenna before solving. |
| [MPI](mpi/) | Split a lossy slab calculation across CPU ranks. |

Keep `_shared/` and the neighbouring example folders together. They provide
the common run, plotting and analytical routines. Put large HDF5 outputs in
a separate run directory. The full validation studies are in
`testing/dgtd` in the source checkout.

## Radiating dipole

Compare [a regularized line and a meshed cylinder](dipole/README.md) on
the same 50 mm PEC dipole. The example includes the complex impedance and
reflection spectra, a plotting script and a mesh study.

## Lumped ports

Run [lumped_ports.py](lumped_ports.py) with one geometry (`point`, `line`,
`sheet`, `cylinder` or `box`) and one circuit (`voltage`, `tl` or `network`).
These two runs drive the same contacts with equivalent 50 Ω sources.

```console
python -m examples.dgtd.lumped_ports line voltage
python -m examples.dgtd.lumped_ports line tl
```

The [lumped-port guide](https://docs.gprmax.com/en/latest/DGTD.html#dgtd-lumped-examples)
explains the geometry, voltage scaling and current directions.
