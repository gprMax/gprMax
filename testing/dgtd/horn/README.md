# WR-90 pyramidal horn

A 22.86 × 10.16 mm vacuum guide feeds a 30 mm long PEC flare with a 42 × 32 mm aperture. The common TE10 reference plane lies 12 mm behind the throat. Standalone P2 DGTD used 25,063 tetrahedra, including 3,168 in the virtual feed. The Yee model used 0.635 × 0.635 × 1 mm cells and staircased walls. COMSOL used a frequency-domain quadratic Nédélec discretization and spherical PML. The E-plane is yz, the H-plane is xz and boresight is +z.

![Directivity in the principal planes from 8 to 12 GHz](patterns.png)

![Complex port reflection plotted in dB](reflection.png)

[Complex reflection](s11.csv) contains 41 gprMax bins and ten solved COMSOL frequencies, including five near the reflection minimum. [Angular samples](far_field_cuts.csv) give directivity every 5°. [Beam and power metrics](metrics.csv) include the main-beam error and the ratio of radiated to accepted power. [Timings](solve_times.csv) distinguish the broadband CUDA loops from the five-frequency COMSOL CPU sweep and its separate pattern export. The comparison uses the retained FEM samples in these tables.

The DGTD script defines the horn walls as PEC sheets, solves for the feed mode on the aperture mesh and terminates its virtual guide with PML. The figures above use the [original fixed-mesh DGTD run](dgtd_run.json). The archived Yee and COMSOL timings come from separate machines.

On the same mesh and recording window, LTS-AB3 advanced 20,745 tetrahedra at twice the fine step.

## Run the solvers

From the repository root, run either solver independently. Both commands write to `runs/horn` by default. Use `--output DIRECTORY` to change it, omit `--gpu 0` for Cython/OpenMP, or add `--geometry-only` to build the model without time stepping.

The local time stepping results here use `--lts-levels 2`. Omit this option to allow up to four levels.

```console
python testing/dgtd/horn/run_dgtd.py --gpu 0
python testing/dgtd/horn/run_fdtd.py --gpu 0
python testing/dgtd/horn/run_dgtd.py --gpu 0 --integrator lts-ab3 --lts-levels 2 --output runs/horn_lts
python testing/dgtd/compare_integrators.py horn runs/horn/dgtd.h5 runs/horn_lts/dgtd.h5
```

The standalone runner starts from coarse P2/Q2 sizing, runs the default refinement pilot and uses LTS-AB3 with up to four levels. Both runs use the same virtual waveguide. Use separate output directories and check that the two DG meshes have the same `mesh_sha256`.

### WR-90 example on a Yee grid

The public example uses a different mesh. Run it with two different limits on the number of local time steps and compare the 41 complex S11 samples and five radiation patterns.

```console
python -m examples.features.subgrids.dgtd_horn --hybrid --integrator verlet --gpu 0 --output runs/subgrid_horn/regular
python -m examples.features.subgrids.dgtd_horn --hybrid --integrator lts-verlet --lts-levels 2 --gpu 0 --output runs/subgrid_horn/lts
python testing/dgtd/compare_integrators.py horn runs/subgrid_horn/regular.h5 runs/subgrid_horn/lts.h5
```

In the archived comparison on the 7,951-element P2 mesh (SHA-256 prefix `7d962dd60eff`), 6,455 elements advanced at twice the fine step under LTS-Verlet. Relative to uniform Verlet, the maximum absolute difference in complex S11 was 0.00181 and the RMS difference in directivity was 0.02155 dB.

### Copper guide and horn walls

Add `--copper` to the public example to exercise a four-pole surface impedance on the guide, virtual extension and flare. The option works with all five integrators. Omit `--hybrid` for the standalone domain.

```console
python -m examples.features.subgrids.dgtd_horn --hybrid --copper --integrator verlet --gpu 0 --output runs/copper/regular
python -m examples.features.subgrids.dgtd_horn --hybrid --copper --integrator lts-verlet --lts-levels 2 --gpu 0 --output runs/copper/lts
```

The reference horn comparison above requires valid power waves throughout the band. In the lossy guide, appreciable reactive flux can invalidate a power interpretation while the complex mode coefficients remain usable. For this case compare the coefficient ratios directly.

```python
import h5py
import numpy as np

def coefficients(name):
    with h5py.File(f"runs/copper/{name}.h5") as h:
        port = h["dgtd/eigenmode_ports/port1"]
        assert port["coefficient_valid_S"][:].all()
        return port["frequency"][:], port["S"][0, :]

f, regular = coefficients("regular")
g, local = coefficients("lts")
np.testing.assert_array_equal(f, g)
print(np.max(abs(local - regular)))
```

Both archived CUDA runs passed the coefficient check in all 41 frequency bins. Only two bins passed `power_wave_valid_S`. With 5,581 of the 7,951 elements at twice the fine step, LTS-Verlet changed complex S11 by at most 0.00194 and directivity by 0.02233 dB RMS relative to uniform Verlet.

The standalone copper example used 11,157 P2 tetrahedra. For standalone files, read `eigenmode_ports/port1` at the file root.

## Plot the comparison

Redraw the published data, or use `--runs` to read your simulation outputs. Figures are written to `figures/horn` by default. Use `--output DIRECTORY` to select another destination.

```console
python testing/dgtd/horn/plot.py
python testing/dgtd/horn/plot.py --runs runs/horn
python testing/dgtd/horn/plot.py --dgtd runs/horn/dgtd.h5
```
