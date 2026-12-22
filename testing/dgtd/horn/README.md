# WR-90 pyramidal horn

A 22.86 × 10.16 mm vacuum guide feeds a 30 mm PEC flare with a 42 × 32 mm aperture. The common TE10 reference plane lies 12 mm behind the throat. The E-plane is yz, the H-plane is xz and boresight is +z. The Yee model uses 0.635 × 0.635 × 1 mm cells with staircased walls. COMSOL uses quadratic Nédélec fields, cubic geometry and a spherical PML.

The standalone DGTD run uses P2 fields, automatic Q2 geometry and LTS-AB3 over 3 ns. The coarse mesh has 21,896 physical tetrahedra and 3,168 in the virtual feed. The walls are planar, so all 25,064 elements are affine. The pilot found no nearby PEC edge to refine. The four-level limit allowed the solver to use 5,004 elements at h, 17,437 at 2h and 2,623 at 4h.

![Reflection of the WR-90 horn at the TE10 feed plane](figures/reflection.png)

| Solver | Lowest sampled S11 | Frequency | Largest absolute complex S11 difference from COMSOL | Largest main-beam RMS error |
| --- | ---: | ---: | ---: | ---: |
| COMSOL | −39.34 dB | 8.4 GHz | Reference | Reference |
| gprMax FDTD | −55.30 dB | 8.3 GHz | 0.02145 | 0.142 dB |
| gprMax DGTD | −39.68 dB | 8.4 GHz | 0.00594 | 0.103 dB |

COMSOL excites the rectangular TE10 mode with 1 W. Both gprMax solvers use the fundamental eigenmode. COMSOL refined the mesh at 8.4 GHz from 70,386 to 84,341 tetrahedra. The ten-frequency sweep used that mesh. A further check with 102,250 tetrahedra changed complex S11 by 0.00010 at 8.4 GHz.

The [reflection table](results/s11.csv) contains 41 frequencies per gprMax solver and ten COMSOL samples. The complex error uses only the ten shared frequencies. The circles show individual COMSOL solutions. The minima are taken from each solver's sampled sweep.

![Directivity in the principal planes from 8 to 12 GHz](figures/patterns.png)

The [angular samples](results/far_field_cuts.csv) give directivity every 5°. For each plane and frequency, the [beam and power table](results/metrics.csv) specifies the angular interval used for the RMS error in dB. The last column above gives the largest of these ten errors. Integrated radiation was 97.68–99.10% of the accepted power in DGTD and 101.39–103.41% in COMSOL across the five pattern frequencies. The excess above 100% in the lossless model is a numerical power balance error. The [run summary](results/summary.json) separates the COMSOL adaptation, frequency sweep and mesh check times. The Yee and DGTD timings cover different machines and solve scopes.

## Reproduce the comparison

Run from the repository root. The second command reuses the archived COMSOL and FDTD samples.

```console
python testing/dgtd/horn/run_dgtd.py --gpu 0
python testing/dgtd/horn/plot.py --dgtd runs/horn/dgtd.h5
```

To refresh FDTD as well, run `python testing/dgtd/horn/run_fdtd.py --gpu 0` and then `python testing/dgtd/horn/plot.py --runs runs/horn`. Extracted tables and plots go to `runs/horn/comparison`. Run `plot.py` without arguments to redraw the archived results in `figures/horn`. Use `--output` to choose another directory. Omit `--gpu 0` for OpenMP.

## Additional controls

### WR-90 example on a Yee grid

The public example uses a different mesh. Run it with two different limits on the number of local time steps and compare the 41 complex S11 samples and five radiation patterns.

```console
python -m examples.features.subgrids.dgtd_horn --hybrid --integrator verlet --gpu 0 --output runs/subgrid_horn/regular
python -m examples.features.subgrids.dgtd_horn --hybrid --integrator lts-verlet --lts-levels 2 --gpu 0 --output runs/subgrid_horn/lts
python testing/dgtd/compare_integrators.py horn runs/subgrid_horn/regular.h5 runs/subgrid_horn/lts.h5
```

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

For standalone files, read `eigenmode_ports/port1` at the file root. Report the coefficient ratios and the power-validity mask separately.
