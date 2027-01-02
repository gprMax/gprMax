# Loop antenna

We compare the reflection and radiation patterns of a loop antenna in
DGTD and COMSOL RF. The reflection sweep covers 2 to 4.25 GHz.
A round PEC wire follows a 16.56 mm centreline radius.
The wire diameter is 2.76 mm and the feed gap is 3.312 mm. Both solvers
use a 50 Ω reference.

## Redraw the saved figures

Run the [plotter](plot.py) from the directory containing `examples/`.
It writes the three figures to `figures/loop_antenna/` using the
[saved samples and mesh sections](results/comparison.npz).

```console
python -m examples.dgtd.loop_antenna.plot
```

## Input reflection

![Loop antenna reflection in DGTD and COMSOL RF](figures/reflection.png)

The lowest sampled reflection is **−6.51 dB at 3.130 GHz** in DGTD and
**−6.33 dB at 3.125 GHz** in COMSOL. The DGTD sweep uses 5 MHz spacing
and the COMSOL sweep uses 62.5 MHz.

## Radiation patterns

Both solvers report total directivity in dBi at 2.5, 3.0, 3.125 and 3.5 GHz.
The xz and yz cuts run from −180° to +180° in 3° steps. Zero points along
+z. Positive angles turn towards +x in the xz plane and +y in the yz plane.
Each solver uses its total radiated power, so differences in peak
directivity remain visible. The saved samples retain values below
the −24 dBi plot floor.

![DGTD and COMSOL directivity in the xz and yz planes](figures/patterns.png)

Across the eight cuts, the two solvers' peak directivities differ
by at most 0.019 dB. The largest difference at any sampled angle is
0.29 dB, in the yz plane at 2.5 GHz.

## Mesh at the feed

The upper row shows the wire surface. The lower row cuts through the
air in the gap at z = 0. Both passes target a local size of 0.45 mm.
The first pass adds 20 triangles to each contact face. The second
changes the air mesh while keeping the same number of contact triangles.

![Feed mesh before refinement and after each of two passes](figures/mesh.png)

## Run the model

The [DGTD model](run.py) uses P2 fields and Q2 geometry. A 3 GHz Ricker
pulse drives a regularized line across the gap. COMSOL drives a cylindrical
current volume. Both feeds have a nominal radius of 0.3312 mm.

To calculate both DGTD curves in one run, install the CAD and DGTD extras.
Append `--gpu 0` to the simulation command to use CUDA.

```console
python -m pip install -e ".[cad,dgtd]"
python -m examples.dgtd.loop_antenna.run
python -m examples.dgtd.loop_antenna.plot --dgtd runs/loop_antenna
```

The run writes `loop_antenna.h5`, `reflection.csv` and `cuts.csv` in
`runs/loop_antenna/`. Use `--geometry-only` to inspect the model first or
`--export-only` to extract both tables from a completed run.

## Repeat the COMSOL reference

To repeat the reference calculations, use MPh and a licensed COMSOL RF
installation. Pass each file to the [shared plotter](../_shared/plot_antenna_comparison.py)
with `--comsol`. Add `--far-field` for the angular cuts.
The far-field calculation integrates the square of `emw.normEfar` over
the sphere and checks the normalization on two angular grids.

```console
python -m examples.dgtd._shared.antenna_comsol loop_antenna runs/loop_antenna/comsol.csv
python -m examples.dgtd._shared.antenna_comsol loop_antenna runs/loop_antenna/comsol_cuts.csv --far-field
```
