# Long-time stability of a curved DGTD subgrid

**The maximum sampled relative deviation of the discrete energy invariant was 8.99 × 10⁻¹⁵ over 50,000 Yee steps (288.875 ns).** This double-precision CUDA run used P2 fields, quadratic geometry, LTS-Verlet and the automatically selected broadband interface.

![Field energy and the discrete invariant after excitation of a PEC sphere in a closed cavity](sphere_energy.png)

The 60 mm closed PEC cavity has 20 Yee cells per side, each 3 mm wide. The central eight cells along each axis form a 24 mm DGTD box containing a PEC sphere of radius 6 mm. A z-directed 4 GHz Ricker dipole at Yee index (1, 6, 7) switches off at 0.8 ns. With no absorber or dissipative material, the pulse crosses the subgrid boundary repeatedly.

The coarse preset at 8 GHz produced 1,674 tetrahedra. The default refinement pilot kept that mesh, including 367 curved elements. The full Courant step was 5.7775 ps, with 40 fine DGTD steps per Yee step. Of the four available levels, this mesh used three. Local stability limits and interface constraints assigned 411 elements to h, 1,257 to 2h and 6 to 4h.

The left panel shows the field energy with each volume counted once. The right panel includes the time-stepping corrections that define the discrete invariant. Each curve uses its own median from 2 to 6 ns as the reference. The final 4 ns median field energy was 0.9994679 times its early value. We sampled every 100 host steps and measured the largest relative deviation of the invariant from 2 ns onward. This is a finite-duration test of a closed, lossless problem.

[Energy samples](sphere_energy.csv) · [Run summary and mesh hash](sphere_summary.csv)

```console
python -m testing.dgtd.subgrid_stability.run_orders --gpu 0 --orders 2 --steps 50000 --interval 100 --output runs/cavity_sphere
python -m testing.dgtd.subgrid_stability.plot_orders --runs runs/cavity_sphere --output runs/cavity_sphere
```

Omit `--gpu 0` to use OpenMP. To redraw the checked-in plot from its CSV files, run `python -m testing.dgtd.subgrid_stability.plot_orders`.

## Long-time Whitney controls

The archived two-level LTS-Verlet study uses a two-cell subgrid with Whitney coupling. A 20³ Yee grid with 3 mm spacing advances at half Courant for 500,000 steps (1.444 µs). The vacuum case has 100 P2 tetrahedra, all on the fine clock. The loaded case includes a 3 mm dielectric cube of relative permittivity 4. Here 24 of 168 electric elements use twice the fine step. The vacuum run uses an 8 GHz pulse and the loaded run uses a 4 GHz pulse.

| Case | Final 4 ns / early field energy | Maximum invariant deviation |
|---|---:|---:|
| Yee reference, vacuum | 1.0000000 | 8.88 × 10⁻¹⁶ |
| LTS-Verlet, vacuum | 1.0000759 | 1.33 × 10⁻¹⁵ |
| LTS-Verlet, dielectric | 1.0000319 | 2.66 × 10⁻¹⁵ |

![LTS-Verlet field energy for the two-cell controls](stability_lts.png)

[Loaded cavity samples](stability_lts_loaded.csv.gz) · [Yee and vacuum samples](stability.csv.gz) · [Run summary](stability_lts_summary.csv)

```console
python testing/dgtd/subgrid_stability/run_fdtd.py --gpu 0
python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0 --lts-levels 2
python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0 --lts-levels 2 --loaded
python testing/dgtd/subgrid_stability/plot.py --runs runs/subgrid_stability --output runs/subgrid_stability
```

The [five-profile vacuum comparison](stability_matching_summary.csv) and [sampled energies](stability_matching.csv.gz) are separate fixed-clock controls. Reproduce those runs with `python -m testing.dgtd.subgrid_stability.run_matching --gpu 0 --output runs/cavity_matching` and `python -m testing.dgtd.subgrid_stability.plot --matching --runs runs/cavity_matching`.

## Full host Courant factor with Whitney coupling

Setting the host Courant factor to 1 doubles the simulated time to 2.889 µs for the same 500,000 steps and activates the symmetric exchange filter. The vacuum mesh used 30 fine steps per Yee step. The loaded mesh used 28 with 24 of 168 tetrahedra at the longer step.

| Case | Final 4 ns / early field energy | Maximum invariant deviation |
|---|---:|---:|
| Yee reference, vacuum | 1.0000000 | 1.55 × 10⁻¹⁵ |
| LTS-Verlet, vacuum | 1.0000755 | 1.67 × 10⁻¹⁵ |
| LTS-Verlet, dielectric | 1.0007792 | 2.55 × 10⁻¹⁴ |

[LTS-Verlet field energy at full Courant](stability_lts_full.png) · [Run summary](stability_lts_full_summary.csv)

To regenerate the full-Courant plot and its underlying sample file, run

```console
python testing/dgtd/subgrid_stability/run_fdtd.py --gpu 0 --host-courant 1 --output runs/cavity_full
python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0 --host-courant 1 --integrator lts-verlet --lts-levels 2 --output runs/cavity_full/vacuum
python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0 --host-courant 1 --integrator lts-verlet --lts-levels 2 --loaded --output runs/cavity_full/loaded
python testing/dgtd/subgrid_stability/plot.py --runs runs/cavity_full --integrator lts-verlet
```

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

The archived Whitney controls sample the two grids every 50 host steps. The raw columns `yee_field_energy_J` and `dg_field_energy_J` retain the full stored Yee field norm and the DG polynomial energy. The full Yee arrays contain interpolated samples inside the DG box, so their sum with the DG energy would double-count the interior.

The `exclusive_leapfrog_energy_J` column integrates the DG volume once, clips the Yee dual volumes at the box and uses the synchronized magnetic field at the subgrid boundary. The exterior magnetic energy accounts for half-step staggering. The `modified_energy_J` column also includes time-step corrections for the fast and slow magnetic updates. A separate CPU Maxwell curl evaluates the fast correction even on CUDA. For the uniform Yee reference the staggered leapfrog energy is itself the discrete invariant. The driver stops on nonfinite energy or if the summed stored norms exceed one million times the early peak.

The [sphere benchmark](../subgrid_pec_sphere/README.md) measures scattering accuracy against Mie theory. The [coupling theory](../../../docs/source/DGTD_subgrid_theory.rst) derives the discrete energy.
