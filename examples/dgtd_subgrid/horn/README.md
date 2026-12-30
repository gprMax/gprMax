# A pyramidal horn in a Yee grid

Build a tetrahedral mesh around the angled walls of a WR-90 horn, then use a Cartesian Yee grid to carry the radiation to the outer absorbing boundary. The feed launches the fundamental TE10 mode. You can measure the far field on either side of the DGTD–FDTD interface.

## Check the placement

Run from the directory containing `examples/` with gprMax, Gmsh and Matplotlib installed. Keep [dgtd_horn.geo](dgtd_horn.geo) and [dgtd_horn_hybrid.geo](dgtd_horn_hybrid.geo) beside [dgtd_horn.py](dgtd_horn.py). The hybrid file includes the horn geometry and translates it by 64 mm along each axis.

```console
python -m examples.dgtd_subgrid.horn.dgtd_horn --hybrid --geometry-only --output runs/subgrid_horn/preview
python -m examples.dgtd_subgrid.horn.plot_mesh runs/subgrid_horn/preview.dgtd.vtkhdf
```

Open `figures/subgrid_horn/mesh.png`. The [plotter](plot_mesh.py) reads the Yee grid dimensions, interface and horn triangles from the preview. In the left panel, check that the horn fits inside the green DGTD region and leaves room for the five-cell PML at the outside of the 128 mm cube. Each Yee cell is 2 mm wide. On the right, follow the guide from the feed at z = 44 mm to the aperture at z = 86 mm.

![Yee host and DGTD region alongside a detail of the triangulated horn wall](figures/mesh.png)

## Measure reflection and directivity

Run the 3 ns model on the CPU. Add `--gpu 0` for CUDA or `--metal` for Apple Metal. The full simulation takes longer than the preview.

```console
python -m examples.dgtd_subgrid.horn.dgtd_horn --hybrid --output runs/subgrid_horn/hybrid
```

The HDF5 file contains a reflection sweep and five far-field patterns. Read the valid reflected-to-incident wave ratios at the feed and find the frequency with the least reflection.

```python
import h5py
import numpy as np

with h5py.File("runs/subgrid_horn/hybrid.h5") as result:
    port = result["dgtd/eigenmode_ports/port1"]
    frequency = port["frequency"][:]
    s11 = port["S"][0]
    valid = port["coefficient_valid_S"][:].ravel() & port["power_wave_valid_S"][:].ravel()
    if not valid.any():
        raise ValueError("No valid power-wave samples at the feed")
    i = np.flatnonzero(valid)[np.argmin(abs(s11[valid]))]
    print(f"Minimum S11 at {frequency[i] / 1e9:.2f} GHz, {20 * np.log10(abs(s11[i])):.2f} dB")

    band = result["dgtd/ntff/surface/frequency/band"]
    directivity = band["far_field/pattern/fields/directivity_dbi"][:]
    for f, pattern in zip(band["frequencies"][:], directivity):
        print(f"Peak directivity at {f / 1e9:g} GHz, {pattern.max():.2f} dBi")
```

A deeper reflection minimum means less power returns to the source. Directivity measures how strongly the radiated power concentrates in one direction. The five patterns span 8–12 GHz at 1 GHz intervals. The reflection sweep uses finer spacing.

In a double-precision run with Gmsh 4.15.2, all 41 reflection samples were valid. The minimum was −41.27 dB at 8.4 GHz. Peak directivity was 11.77 dBi at 10 GHz. These values depend on the mesh and the recording window.

The monitor inside the subgrid averages both traces on each of 608 paired triangles at every Yee sample. The 3 ns run recorded 1,559 samples. Check `band.attrs["trace"]` for `"centered"` and `band.attrs["sample_count"]` for the actual count. The standalone DGTD run uses the upwind trace.

For a power check, compare the radiated power with the power accepted by this lossless antenna. The table gives the range of their ratio over all five frequencies. Ratios above one indicate numerical error. Treat the efficiency and the depth of the reflection minimum as sensitive to the recording window and the mesh.

| Settings | Tetrahedra | Paired faces | Radiated / accepted power | Minimum S₁₁ at 8.4 GHz |
|---|---:|---:|---:|---:|
| Default, 3 ns | 9,001 | 608 | 0.9858–1.0066 | −41.27 dB |
| `--ns 6` | 9,001 | 608 | 0.9717–1.0177 | −45.28 dB |
| `--preset coarse`, 3 ns | 20,128 | 956 | 0.9935–1.0029 | −39.93 dB |

## Change one part of the model

Give each run a different `--output` stem to keep the results separate.

- Add `--yee-ntff ramahi` or `--yee-ntff equivalent-current` to sample the exterior fields on the Yee host. Change the band path in the snippet to `ntff/surface/frequency/band`. The port stays in `dgtd/eigenmode_ports/port1`.
- Add `--copper` to fit a four-pole surface impedance from 8 to 12 GHz on the horn and guide walls. Check the two validity masks separately. A usable complex coefficient can fail the power-wave test in a lossy guide.
- Omit `--hybrid` and `--yee-ntff` to run a standalone DGTD domain with its own PML. Remove the `dgtd/` prefix from both paths in the snippet. For a standalone model built directly in Python with saved FDTD and COMSOL curves, see the [WR-90 horn](../../dgtd/horn/README.md).
