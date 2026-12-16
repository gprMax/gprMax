# Long-time stability of the DGTD subgrid

The benchmark keeps `--interface-matching none` as its reference, including
the full-Courant tests. To measure the matched invariant use
`--host-courant 1 --interface-matching spatial-only` with uniform Verlet
and a fresh `--output` directory. The energy monitor uses the fitted masses
for the field energy and geometric volumes for the stagger correction.

A short electric dipole pulse excites a lossless 60 mm PEC cavity. After the source stops, the fields cross the DGTD–FDTD interface repeatedly. The DGTD subgrid contains either vacuum or a dielectric cube. A third run uses a uniform Yee grid in vacuum.

![Field energy over time in the three closed cavities](stability.png)

The plot shows the combined electric and magnetic field energy in nanojoules from 2 ns onward. The vacuum curves overlap at about 0.278 nJ. Circles mark the Yee reference. The dielectric case uses a different pulse and stores about 0.114 nJ. Each curve shows the sampled field energy directly, without smoothing or normalization.

[All 30,003 energy samples (compressed CSV)](stability.csv.gz) · [Run summary](stability_summary.csv)

The table compares the median energy in the final 4 ns with the median from 2 to 6 ns. A ratio of 1 means that the two windows have the same median. The last column gives the largest relative deviation of the discrete invariant from its own 2–6 ns median, measured from 2 ns onward.

| Case | Final 4 ns / early field energy | Maximum invariant deviation |
|---|---:|---:|
| Yee reference, vacuum | 1.0000000 | 8.88 × 10⁻¹⁶ |
| DGTD subgrid, vacuum | 1.0000759 | 1.33 × 10⁻¹⁵ |
| DGTD subgrid, dielectric | 0.9999847 | 1.33 × 10⁻¹⁵ |

## Model

All three runs use a 20 × 20 × 20 Yee grid, 3 mm spacing, a host Courant factor of 0.5 and 500,000 double-precision CUDA steps (1.444 µs). The off-centre Ricker dipole stops at 0.4 ns in the 8 GHz vacuum runs. In the loaded case a 3 mm cube of relative permittivity 4 occupies the centre of the DG box, and a 4 GHz pulse stops at 0.8 ns.

Both DG meshes span the central two host cells in each direction. The DGTD subgrid advances the DG fields, shared electric edges and adjacent Yee magnetic samples on a fine time step. It uses P2 tetrahedra, centered interior fluxes, a Whitney trace and Störmer–Verlet integration. The loaded mesh uses 14 fine steps per Yee step and the vacuum mesh uses 16.

## Reproduce the runs

Run the commands from the repository root. Omit `--gpu 0` to use Cython/OpenMP. Each simulation needs a fresh output path.

```console
python testing/dgtd/subgrid_stability/run_fdtd.py --gpu 0
python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0
python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0 --loaded
python testing/dgtd/subgrid_stability/plot.py --runs runs/subgrid_stability --output runs/subgrid_stability
```

The default directory contains `yee.csv` with its JSON record and the `vacuum/` and `loaded/` subdirectories with `dgtd_subgrid_p2.csv`, JSON and HDF5 output. For shorter comparisons, pass matching `--steps` and `--interval` values to all three runs and cover at least the 2–6 ns reference window. The separate `--pec` option replaces the dielectric cube with an ideal conductor for an additional diagnostic.

To redraw the archived results without a simulation, run either command below. By default the figures go to `figures/subgrid_stability/<integrator>/stability.png`. Set `--output DIRECTORY` to choose another destination. With `--runs`, the default output directory is the run directory.

```console
python testing/dgtd/subgrid_stability/plot.py
python testing/dgtd/subgrid_stability/plot.py --integrator lts-verlet
```

## Energy measurements

To test local stepping, add `--integrator lts-verlet` to each DGTD command and to the plotting command. The DGTD runner accepts `--lts-levels` from 1 to 4 (default 4). Use the same `yee`, `vacuum` and `loaded` layout in a fresh directory. Match `--steps` and `--interval` on all three runs. The JSON `stride_counts` gives the actual number of electric elements at each step multiplier.

The monitor evaluates the magnetic curl independently for each group of electric fields. It weights the squared norm of each contribution by that group's squared step. The shared Yee electric edges contribute only to the fast group. All groups contribute to the same physical magnetic energy.

In a 500,000-step double-precision CUDA repeat with `--integrator lts-verlet --lts-levels 2`, the loaded case assigned 24 of 168 tetrahedra to the slower group. Its final-to-early field-energy ratio was 1.0000319 and the maximum invariant deviation was 2.66 × 10⁻¹⁵. The vacuum mesh had no eligible slow elements and reproduced the uniform result above.

[LTS-Verlet field energy](stability_lts.png) · [Loaded cavity samples](stability_lts_loaded.csv.gz) · [Run summary](stability_lts_summary.csv). The archived plot reuses the identical Yee and vacuum samples from `stability.csv.gz`.

## Full host Courant factor

Setting the host Courant factor to 1 doubles the simulated time to 2.889 µs for the same 500,000 steps and activates the symmetric exchange filter. The vacuum mesh used 30 fine steps per Yee step. The loaded mesh used 28 with 24 of 168 tetrahedra at the longer step.

| Case | Final 4 ns / early field energy | Maximum invariant deviation |
|---|---:|---:|
| Yee reference, vacuum | 1.0000000 | 1.55 × 10⁻¹⁵ |
| LTS-Verlet, vacuum | 1.0000755 | 1.67 × 10⁻¹⁵ |
| LTS-Verlet, dielectric | 1.0007792 | 2.55 × 10⁻¹⁴ |
| Verlet, dielectric | 0.9999713 | 1.67 × 10⁻¹⁵ |

[LTS-Verlet field energy at full Courant](stability_lts_full.png) · [Run summary](stability_lts_full_summary.csv)

To regenerate the full-Courant plot and its underlying sample file, run

```console
python testing/dgtd/subgrid_stability/run_fdtd.py --gpu 0 --host-courant 1 --output runs/cavity_full
python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0 --host-courant 1 --integrator lts-verlet --lts-levels 2 --output runs/cavity_full/vacuum
python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0 --host-courant 1 --integrator lts-verlet --lts-levels 2 --loaded --output runs/cavity_full/loaded
python testing/dgtd/subgrid_stability/plot.py --runs runs/cavity_full --integrator lts-verlet
```

For the uniform-step control in the last row, use a separate output directory, replace `lts-verlet` with `verlet` throughout and omit `--lts-levels 2`.

## Four local steps in a graded vacuum mesh

The `--graded` case embeds short interior edges in the vacuum box. The following comparison uses the full host Courant factor, the same Yee reference pulse and the standard dielectric control.

```console
python testing/dgtd/subgrid_stability/run_fdtd.py --gpu 0 --host-courant 1 --steps 50000 --output runs/cavity_graded
python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0 --host-courant 1 --steps 50000 --integrator lts-verlet --graded --output runs/cavity_graded/vacuum
python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0 --host-courant 1 --steps 50000 --integrator lts-verlet --loaded --output runs/cavity_graded/loaded
python testing/dgtd/subgrid_stability/plot.py --runs runs/cavity_graded --integrator lts-verlet
```

With Gmsh 4.15.2 the graded mesh used 6, 9, 354 and 33 electric elements at `h`, `2h`, `4h` and `8h` respectively. Each Yee half step contained 14 complete blocks of eight fine steps. Other Gmsh versions may leave a level empty.

![Field energy with a graded vacuum DGTD subgrid](stability_graded.png)

In this double-precision CUDA run the graded vacuum case reached 288.875 ns. The final 4 ns median field energy was 1.0003326 times the 2–6 ns median. The maximum relative deviation of the corrected invariant was 6.44 × 10⁻¹⁵. The two vacuum traces overlap at this scale. The dielectric control used two of the four available levels.

[Energy samples](stability_graded.csv.gz) · [Run summary](stability_graded_summary.csv)

## Energy columns

The driver samples the two grids every 50 host steps. The raw columns `yee_field_energy_J` and `dg_field_energy_J` retain the full stored Yee field norm and the DG polynomial energy. The full Yee arrays contain interpolated samples inside the DG box, so their sum with the DG energy would double-count the interior.

The `exclusive_leapfrog_energy_J` column integrates the DG volume once, clips the Yee dual volumes at the box and uses the synchronized magnetic field at the subgrid boundary. The exterior magnetic energy accounts for half-step staggering. The `modified_energy_J` column also includes time-step corrections for the fast and slow magnetic updates. A separate CPU Maxwell curl evaluates the fast correction even on CUDA. For the uniform Yee reference the staggered leapfrog energy is itself the discrete invariant. The driver stops on nonfinite energy or if the summed stored norms exceed one million times the early peak.

The [sphere benchmark](../subgrid_pec_sphere/README.md) measures scattering accuracy against Mie theory. The [coupling theory](../../../docs/source/DGTD_subgrid_theory.rst) derives the discrete energy.
