# PEC sphere mesh refinement

A 16 mm radius PEC sphere in vacuum is illuminated along +x with the electric field along z. The benchmark compares staircase Yee FDTD and standalone P1 and P2 DGTD against analytical PEC Mie scattering. All nine runs use a 90 mm cube, 15 mm PML, a 42 mm near-to-far box and a 2.4 ns record, with double-precision CUDA on an RTX 4070 Laptop GPU.

[Comparison](comparison.csv) gives single-run solve and wall times, angular RCS errors, and backscatter errors. The angular metric is the relative L2 error in linear RCS over 61 angles in each of two principal planes, computed separately at seven frequencies and combined by an equal-frequency RMS. [Absolute RCS](absolute_rcs.csv) contains the Mie and simulated samples in square metres.

![RCS and solve time](accuracy_and_time.png)

[Principal-plane patterns](../../../images_shared/dgtd_pec_mie_rcs.png) · [Surface meshes](meshes.png)

The DGTD script defines the PEC sphere as a solid, illuminates it through a 40 mm TF/SF box and reads absolute RCS on the 42 mm NTFF box. A 50 mm vacuum box partitions the mesh between the injection surface and the PML.

The table and figures below record the original refinement sweep. The current standalone solver integrates the cubic absorber profile over each tetrahedron. For a comparison of the three time integrators, use separate directories at the same mesh cap, order and Gmsh version.

```console
python testing/dgtd/pec_sphere/run_dgtd.py --integrator rk4 --gpu 0 --output runs/mie_rk4
python testing/dgtd/pec_sphere/run_dgtd.py --integrator ab3 --gpu 0 --output runs/mie_ab3
python testing/dgtd/pec_sphere/run_dgtd.py --integrator lts-ab3 --lts-levels 2 --gpu 0 --output runs/mie_lts2
python testing/dgtd/pec_sphere/run_dgtd.py --integrator lts-ab3 --gpu 0 --output runs/mie_lts
python testing/dgtd/compare_integrators.py sphere runs/mie_rk4/dg_p2_6mm.h5 runs/mie_ab3/dg_p2_6mm.h5 runs/mie_lts2/dg_p2_6mm.h5 runs/mie_lts/dg_p2_6mm.h5
```

The comparison checks the mesh hashes, materials and recording intervals. The following double-precision CUDA runs on a TITAN RTX used the same 43,820 P2 tetrahedra (SHA-256 prefix `92c7b7f92baa`) and 2.4 ns record. In both LTS runs both sides of the incident wave sheet stay on the fine clock.

| Integrator | Elements above the fine step | Recorded samples | Band RMS error vs Mie | Relative complex field difference from RK4 |
| --- | ---: | ---: | ---: | ---: |
| RK4 | 0 | 16,264 | 1.45241% | Reference |
| AB3 | 0 | 51,605 | 1.45232% | 9.38 × 10⁻⁷ |
| LTS-AB3, two levels | 36,961 | 25,803 | 1.45232% | 9.35 × 10⁻⁷ |
| LTS-AB3, four levels allowed | 36,964 | 6,452 | 1.45232% | 9.30 × 10⁻⁷ |

With the four-level default, 6,856 elements used `h`, 25,624 used `2h` and 11,340 used `4h`. None admitted `8h`. The recording interval stayed at `8h`. The fine step differs slightly between runs because an integer number of output intervals must fit 2.4 ns.

In single CUDA runs on this mesh the solver loop took 228.53 s with RK4, 118.46 s with two-level LTS-AB3 and 67.33 s with four levels allowed. These times include sampling, which is less frequent at higher level counts.

### Original mesh refinement sweep

| DGTD bulk mesh cap | Tetrahedra | P1 angular RCS error | P1 stepping time | P2 angular RCS error | P2 stepping time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 mm | 22,552 | 4.74% | 13.72 s | 2.57% | 65.52 s |
| 6 mm | 45,550 | 2.46% | 48.75 s | 1.43% | 232.01 s |
| 4 mm | 115,854 | 1.14% | 158.39 s | 0.67% | 779.24 s |

The finest Yee reference used 0.75 mm cells and gave 10.37% error in 5.58 s of stepping. P1 and P2 share the same mesh at each cap. P2 gave the smaller band RMS error on every matched mesh. The 4 mm P1 run was faster and more accurate than the 6 mm P2 run. The [DGTD run records](dgtd_runs.json) give the mesh hashes, time steps, sample counts and wall times.

### Checking early stopping

For a separate check on the 8 mm mesh, the solver declaration was

```python
region.add(g.DGTDSolver(field_order=2, convergence=g.DGTDConvergence(interval=0.1e-9)))
```

The seven NTFF frequencies supplied the DFT monitor. With the default DFT tolerance of 0.001 and field-energy tolerance of one part per million, the solver stopped at 2.304 ns after three passing checks. It recorded 9,201 of 9,584 samples. Compared with the full record on the same mesh, the largest relative L2 change in the angular RCS cuts at any frequency was 0.00135%. The CUDA loop took 68.53 s with monitoring and 65.52 s for the fixed window in these single runs.

## Run the solvers

From the repository root, run either solver independently. Both commands write to `runs/pec_sphere` by default. Use `--output DIRECTORY` to change it, omit `--gpu 0` for Cython/OpenMP, or add `--geometry-only` to build the model without time stepping.

```console
python testing/dgtd/pec_sphere/run_dgtd.py --gpu 0
python testing/dgtd/pec_sphere/run_fdtd.py --gpu 0
```

The defaults are P2 with a 6 mm DGTD bulk mesh cap and 1 mm Yee spacing. Run the following sweep in PowerShell to reproduce all nine cases. DGTD filenames include both the polynomial order and the cap (for example, `dg_p1_8mm.h5`).

```powershell
foreach ($p in 1,2) {
    foreach ($h in 8,6,4) { python testing/dgtd/pec_sphere/run_dgtd.py --order $p --size-mm $h --gpu 0 --output runs/sphere_sweep }
}
foreach ($h in 1.5,1,0.75) { python testing/dgtd/pec_sphere/run_fdtd.py --size-mm $h --gpu 0 --output runs/sphere_sweep }
python testing/dgtd/pec_sphere/plot.py --runs runs/sphere_sweep
```

## Empty-domain scattering floor

The empty-domain control uses the same source, NTFF surface and angles with
vacuum in place of the PEC sphere. Run
`python testing/dgtd/pec_sphere/run_dgtd.py --empty --order 2 --size-mm 8 --gpu 0`.
All seven incident spectral bins passed the −40 dB power floor. The largest
residual RCS over both cuts and the 2–5 GHz band was 1.21e−10 m² co-polarized
and 1.77e−12 m² cross-polarized. The [frequency-resolved control](dg_p2_8mm_empty.json)
records the Gmsh mesh hash and the maxima at each frequency. These floors
depend on the incident waveform, record, observation angle and discretization.

## Plot the comparison

Redraw the published data, or use `--runs` to read your simulation outputs. Figures are written to `figures/pec_sphere` by default. Use `--output DIRECTORY` to select another destination.

```console
python testing/dgtd/pec_sphere/plot.py
python testing/dgtd/pec_sphere/plot.py --runs runs/pec_sphere
```
