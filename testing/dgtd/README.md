# DGTD comparisons

Each case contains the plotting data, comparison figures and commands to rerun either gprMax solver. Run the scripts from the repository root in a gprMax environment. The plotting scripts use NumPy, SciPy, pandas, h5py and Matplotlib. Each run script declares the sources, geometry and monitors in model order. DGTD passes the solids and sheets to Gmsh and generates its own tetrahedral mesh. The patch scripts read the shared dimensions from `geometry.json`. The COMSOL references are stored as data for plotting.

Each standalone case has a `run_dgtd.py`, a `run_fdtd.py`, and a `plot.py`. For example, these commands run the same monopole with each solver and compare both outputs with COMSOL.

```console
python testing/dgtd/coaxial_monopole/run_dgtd.py --gpu 0
python testing/dgtd/coaxial_monopole/run_fdtd.py --gpu 0
python testing/dgtd/coaxial_monopole/plot.py --runs runs/coaxial_monopole
```

Omit `--gpu 0` for Cython/OpenMP. Each runner accepts `--output DIRECTORY` and `--geometry-only`. Running a case's plot module without `--runs` redraws the published comparison.

| Case | Independent reference | Outputs |
| --- | --- | --- |
| [PEC sphere](pec_sphere/README.md) | Analytic PEC Mie series and three Yee FDTD spacings | Absolute bistatic RCS and CUDA stepping time for P1 and P2 on three matched meshes |
| [Coax through-line and monopole](coaxial_monopole/README.md) | TEM theory for the line, COMSOL and gprMax FDTD for the antenna | Complex S11 and S21 for the line, input reflection and radiation cuts for the antenna |
| [Microstrip patch](microstrip_patch/README.md) | COMSOL frequency-domain FEM and voxelized Yee FDTD | Feed reflection and principal-plane radiation cuts |
| [WR-90 horn](horn/README.md) | COMSOL frequency-domain FEM and Yee FDTD | Complex S11, E- and H-plane directivity, and solve times |
| [PEC sphere in a subgrid](subgrid/README.md) | Analytic PEC Mie series and a 3:1 refined Yee Huygens subgrid | Exterior Yee RCS and solve times for FDTD Huygens, DGTD direct flux and DGTD Huygens |

Testing of the Yee–DGTD subgrid is ongoing. The Python regression suite is in [tests/dgtd](../../tests/dgtd).
