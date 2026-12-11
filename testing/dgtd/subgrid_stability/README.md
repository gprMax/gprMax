# Long-time stability of the DGTD subgrid

A short electric dipole pulse excites a lossless 60 mm PEC cavity. After the source stops, the fields cross the DGTD–FDTD interface repeatedly. The DGTD subgrid contains either vacuum or a dielectric cube. A third run uses a uniform Yee grid in vacuum.

![Field energy over time in the three closed cavities](stability.png)

The plot shows the combined electric and magnetic field energy in nanojoules from 2 ns onward. The vacuum curves overlap at about 0.278 nJ. Circles mark the Yee reference. The dielectric case uses a different pulse and stores about 0.114 nJ. Each curve shows the sampled field energy directly, without smoothing or normalization.

[All 30,003 energy samples (compressed CSV)](stability.csv.gz) · [Run summary](stability_summary.csv)

The table compares the median energy in the final 4 ns with the median from 2 to 6 ns. A ratio of 1 means that the two windows have the same median. The last column gives the largest relative deviation of the discrete invariant from its own 2–6 ns median, measured from 2 ns onward.

| Case | Final 4 ns / early field energy | Maximum invariant deviation |
|---|---:|---:|
| Yee reference, vacuum | 1.0000000 | 1.11 × 10⁻¹⁵ |
| DGTD subgrid, vacuum | 1.0000045 | 1.33 × 10⁻¹⁵ |
| DGTD subgrid, dielectric | 1.0001312 | 1.78 × 10⁻¹⁵ |

## Model

All three runs use a 20 × 20 × 20 Yee grid, 3 mm spacing, a host Courant factor of 0.5 and 500,000 double-precision CUDA steps (1.444 µs). The off-centre Ricker dipole stops at 0.4 ns in the 8 GHz vacuum runs. In the loaded case a 3 mm cube of relative permittivity 4 occupies the centre of the DG box, and a 4 GHz pulse stops at 0.8 ns.

Both DG meshes span the central two host cells in each direction. The DGTD subgrid advances the DG fields, shared electric edges and adjacent Yee magnetic samples on a fine time step. It uses P2 tetrahedra, centered interior fluxes, a mass-corrected Whitney trace and Störmer–Verlet integration. The loaded mesh uses 14 fine steps per Yee step and the vacuum mesh uses 16.

## Reproduce the runs

Run the commands from the repository root. Omit `--gpu 0` to use Cython/OpenMP. Each simulation needs a fresh output path.

```console
python testing/dgtd/subgrid_stability/run_fdtd.py --gpu 0
python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0
python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0 --loaded
python testing/dgtd/subgrid_stability/plot.py --runs runs/subgrid_stability --output runs/subgrid_stability
```

The default directory contains `yee.csv` with its JSON record and the `vacuum/` and `loaded/` subdirectories with `dgtd_subgrid_p2.csv`, JSON and HDF5 output. Running `plot.py` without arguments redraws the figure from the checked-in tables. For shorter comparisons, pass matching `--steps` and `--interval` values to all three runs and cover at least the 2–6 ns reference window. The separate `--pec` option replaces the dielectric cube with an ideal conductor for an additional diagnostic.

## Energy measurements

The driver samples the two grids every 50 host steps. The raw columns `yee_field_energy_J` and `dg_field_energy_J` retain the full stored Yee field norm and the DG polynomial energy. The full Yee arrays contain interpolated samples inside the DG box, so their sum with the DG energy would double-count the interior.

The `exclusive_leapfrog_energy_J` column integrates the DG volume once, clips the Yee dual volumes at the box and uses the synchronized magnetic field at the subgrid boundary. The exterior magnetic energy accounts for half-step staggering. The `modified_energy_J` column also includes time-step corrections for the fast and slow magnetic updates. A separate CPU Maxwell curl evaluates the fast correction even on CUDA. For the uniform Yee reference the staggered leapfrog energy is itself the discrete invariant. The driver stops on nonfinite energy or if the summed stored norms exceed one million times the early peak.

The [sphere benchmark](../subgrid_pec_sphere/README.md) measures scattering accuracy against Mie theory. The [coupling theory](../../../docs/source/DGTD_subgrid_theory.rst) derives the discrete energy.
