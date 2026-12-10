# PEC sphere in FDTD and DGTD subgrids

This case compares three ways to model a 16 mm radius PEC sphere inside a Yee
host. The local solver is either refined Yee FDTD with Huygens coupling, DGTD
with direct flux, or DGTD with Huygens coupling. All three use the same incident
plane wave and the same exterior Yee near-to-far-field surface. Mie theory gives
the reference bistatic radar cross section (RCS). The [angular data](comparison.csv)
contain both principal-plane cuts at all seven frequencies. The figure uses P2
for both DGTD runs.

![RCS error against Mie theory for the three subgrids and their 3.5 GHz H-plane cuts](comparison.png)

From the repository root, run:

```console
python testing/dgtd/subgrid/run_dgtd.py --coupling direct --gpu 0
python testing/dgtd/subgrid/run_dgtd.py --coupling huygens --gpu 0
python testing/dgtd/subgrid/run_fdtd.py --gpu 0
python testing/dgtd/subgrid/plot.py --runs runs/subgrid --output runs/subgrid
```

Omit `--gpu 0` for Cython/OpenMP. To compare P1, add `--order 1` to the two
DGTD commands and the plotting command and reuse the same FDTD output.
Both runners accept `--empty` to measure scattering with the sphere replaced by
air. The published curves use the exterior scattered field directly.
To redraw the published plot from its CSV, run the plotting script without arguments.
Pass `--geometry-only` to export the local Gmsh mesh (DGTD) or a VTKHDF
material map of the fine working volume (FDTD).

## Geometry and sampling

The host is a 120 mm cube with 2.5 mm cells and six exterior PML cells per side.
The working box is 40–80 mm on each axis. Direct flux couples at its six faces.
Both Huygens runs use the working box as their inner surface and place their
outer surface at 35 and 85 mm, two host cells farther out on each side.
The DGTD Huygens run imprints both boxes in the Gmsh model.
Setup checks that tetrahedron faces cover all six rectangles on each box,
including when the mesh is imported. The local PML is 15 mm thick in both
Huygens runs. The air gap from the outer surface to the PML is 5 mm for DGTD
and 2.5 mm (three fine cells) for the native Yee subgrid.
The main-grid illumination and observation boxes have half-widths of 35 and
40 mm respectively. The source propagates in +x with z-polarized E. It uses
a 3.5 GHz Ricker pulse and a 1.6 ns record.

The FDTD run uses `SubGridHSG` with 3:1 refinement, linear interpolation and
the default Huygens filter. It voxelizes the sphere on the 0.833 mm fine mesh.
The fine grid contains 48³ working cells and 102³ cells including its surrounding
layers. Gmsh 4.15.2 generates a separate conformal mesh for each DGTD coupling from the same
CAD sphere and sizing settings. P1 and P2 use the same mesh within each method.
The table gives the RMS across seven equally weighted frequencies from 2 to
5 GHz of the relative L2 error in linear RCS across both principal-plane cuts
(61 angles per cut). The solve timers exclude meshing and initialization.

| Local solver and coupling | Order or spacing | Local discretization | RCS error | Backend | Solve time |
|---|---:|---:|---:|---|---:|
| FDTD Huygens (3:1) | 0.833 mm | 102³ Yee cells | 9.12% | CUDA | 2.42 s |
| DGTD direct, alternating flux and held trace | P2 | 2,058 tetrahedra | 5.41% | CUDA | 2.98 s |
| DGTD Huygens | P2 | 23,361 tetrahedra | 3.64% | CUDA | 46.01 s |
| DGTD direct, alternating flux and held trace | P1 | 2,058 tetrahedra | 4.79% | OpenMP, 4 threads | 5.58 s |
| DGTD Huygens | P1 | 23,361 tetrahedra | 3.40% | CUDA | 11.49 s |

The CUDA device was an NVIDIA GeForce RTX 4070 Laptop GPU. With the sphere
removed, the refined FDTD subgrid produced an RCS norm of 0.011% of the Mie
sphere RCS norm, using the same band average. An independent
OpenMP run of the fitted P1 Huygens case agreed with CUDA to a relative
RCS difference below 1e-14. The error is for the complete coupled model,
including geometric discretization, the host grid, the interfaces and the
finite record.
