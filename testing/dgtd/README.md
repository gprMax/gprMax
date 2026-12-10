# Standalone DGTD comparisons

Each case contains the plotting data, comparison figures and commands to rerun the gprMax model. Run the Python modules from the repository root. Plotting the tables requires NumPy, pandas and Matplotlib. A new time-domain solve also needs a gprMax build with Gmsh and the selected backend.

| Case | Independent reference | Outputs |
| --- | --- | --- |
| [PEC sphere](pec_sphere/README.md) | Analytic PEC Mie series and three Yee FDTD spacings | Absolute bistatic RCS, mesh convergence and CUDA solve time |
| [Coax through-line and monopole](coaxial_monopole/README.md) | Vacuum TEM propagation for the line and COMSOL frequency-domain FEM for the antenna | Complex S11 and S21 for the line, input reflection and radiation cuts for the antenna |
| [Microstrip patch](microstrip_patch/README.md) | COMSOL frequency-domain FEM and voxelized Yee FDTD | Feed reflection and principal-plane radiation cuts |
| [WR-90 horn](horn/README.md) | COMSOL frequency-domain FEM and Yee FDTD | Complex S11, E- and H-plane directivity, and solve times |

Testing of the Yee–DGTD subgrid is ongoing. The Python regression suite is in [tests/dgtd](../../tests/dgtd).
