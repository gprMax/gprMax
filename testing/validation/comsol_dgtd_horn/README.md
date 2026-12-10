# COMSOL frequency-domain reference for the pyramidal horn

The full three-dimensional RF model uses quadratic, curl-conforming edge elements in air. The rectangular guide has a 22.86 × 10.16 mm bore, a feed at z = −20 mm, and a throat at z = −8 mm. The PEC flare terminates at the 42 × 32 mm aperture at z = +22 mm. A 1 W rectangular TE10 port excites the guide, with a PEC-backed interior slit on the feed plane. The guide-side and rear-side electric-field samples in the solver log verify the excitation direction at each frequency.

The physical air sphere has radius 50 mm. A spherical PML extends to 64 mm. The nominal tetrahedral mesh has a maximum target length of 5 mm. Run the following commands from the repository root with COMSOL Multiphysics 6.4 and its RF Module installed, and Python with NumPy and SciPy on PATH.

```powershell
./testing/validation/comsol_dgtd_horn/run.ps1 -RunDir .codex_tmp/dgtd_horn_fem/primary
./testing/validation/comsol_dgtd_horn/native_pattern.ps1 -RunDir .codex_tmp/dgtd_horn_fem/primary -DestDir testing/validation/dgtd_horn_results/comsol
./testing/validation/comsol_dgtd_horn/run.ps1 -RunDir .codex_tmp/dgtd_horn_fem/refined_10ghz -Refined
./testing/validation/comsol_dgtd_horn/run.ps1 -RunDir .codex_tmp/dgtd_horn_fem/notch_5mm -Notch
```

The first run solves 8, 9, 10, 11 and 12 GHz. The mesh sensitivity check sets the maximum target length to 4 mm and solves 10 GHz. The notch study solves 8.2 through 8.6 GHz at 0.1 GHz spacing on the original mesh and records S11. Each run writes its solved MPH project and COMSOL solver log to the run directory.

Two independent radiation extractions use the same FEM solution. The COMSOL Far-Field Calculation uses the spherical interface with the PML. Its complex Cartesian far-field components are sampled every 5° and converted to radiation intensity using the free-space impedance. Integrating intensity over the sphere gives radiated power for the directivity calculation. The independently exported six-face box spans x = ±25 mm, y = ±21 mm, and −24 mm ≤ z ≤ 26 mm. Each face uses nine panels per coordinate and a four-point Gauss rule per panel. The CSV stores positions in metres, outward unit normals, weights in square metres and phasors for E and H with the positive-time-exponential convention. The box reconstruction and COMSOL-native spherical result use +z boresight and azimuth measured from +x towards +y.
