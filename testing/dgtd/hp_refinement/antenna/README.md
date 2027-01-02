# Inset antenna with a protected board

The most useful change for this antenna was the local **mesh** selected by the P2 pilot. On that mesh, keeping P2 throughout the board and a narrow layer around it gave nearly the same complex S11 as uniform P2. Letting the automatic selector put P1 on the board increased the error. The upper frequency limit alone did not protect the feed response.

## Matched 4 ns comparison

[run.py](run.py) uses the [inset-fed patch](../../../../examples/dgtd/mesh_refinement/inset.py), linear geometry, a 50 Ω fitted terminal and four-level LTS-AB3. Every case starts from the same fine 10 GHz mesh. Each voltage and current record spans 4 ns. We evaluate (V − 50 I)/(V + 50 I) on 120 common frequencies from 4.20 through 5.39 GHz. The drive and the ten-interval wavelength check cover the band in every run. The fine frequency sampling interpolates the same finite time window.

The two RMS columns measure complex differences to the [separate 0.4 mm and 0.6 mm slot-refinement calculations](../../../../examples/dgtd/mesh_refinement/results/reference_s11.csv). The references differ by 0.0379 RMS. The small differences between the best three cases lie within that reference uncertainty.

| Case | Tetrahedra | P1 cells | S11 minimum (GHz) | S11 minimum (dB) | RMS to 0.4 mm | RMS to 0.6 mm | Loop (s) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform` | 69,649 | 0 | 4.87 | −10.65 | 0.11132 | 0.07777 | 301 | 328 |
| `p` | 69,649 | 15,825 | 4.82 | −9.13 | 0.21880 | 0.18252 | 238 | 269 |
| `p_board` | 69,649 | 3,525 | 4.87 | −10.62 | 0.11225 | 0.07861 | 257 | 292 |
| `h` | 73,640 | 0 | 4.88 | −12.97 | 0.04149 | 0.05259 | 319 | 450 |
| `matched` | 72,529 | 0 | 4.89 | −13.59 | 0.03738 | 0.05635 | 257 | 317 |
| `hp` | 72,529 | 18,598 | 4.84 | −12.32 | 0.09444 | 0.06316 | 243 | 322 |
| `guarded` | 72,529 | 4,422 | 4.89 | −13.56 | 0.03699 | 0.05565 | 270 | 330 |

The [run data](results/antenna.json) include per-tier counts, mesh hashes and storage diagnostics. The [complex samples](results/antenna.csv) retain both real and imaginary parts. The first three cases share one mesh hash. The final three share a second hash. Each remaining cell is P2.

* `uniform`, `p` and `p_board` retain the starting mesh. The two local-order cases use the same P2 pilot rule as the combined hp runs.
* `h` uses the original P1 mesh pilot and solves with P2 everywhere.
* `matched`, `hp` and `guarded` use the same P2 pilot to select local sizes. The matched control sets the minimum and maximum to P2. The other two allow P1 and P2.
* The promotion fraction is 0.35 and the wavelength floor is 5.39 GHz for every local-order case. In `p_board` and `guarded` a callback also holds the field degree at P2 within a 46 × 50 × 8 mm box centred at the board midpoint.

For `hp`, the packed CUDA RK residual and two AB field histories occupied 88.37 MB compared with 104.44 MB for their full-size equivalents. The extra rule and transfer buffers occupied 1.16 MB. This comparison does not include the common-order state, material, PML, observation or mesh arrays. These figures refer to decimal MB.

The runs used NVIDIA TITAN RTX GPUs with concurrent workstation workloads. Total time includes mesh generation, pilots, setup and output. The measured loop time for `hp` was lower than the matched control, but its total time was slightly higher and its accuracy was worse. These runs do not establish an end-to-end speedup at matched accuracy.

## Reproduction

Run from the repository root in a fresh output directory. Pass a subset such as `--cases matched hp guarded` for one controlled comparison. Each case writes one HDF5 solution, one JSON summary and one CSV of complex samples.

```console
python -m testing.dgtd.hp_refinement.antenna.run --gpu 0 --output runs/hp/antenna
```
