# Coax-fed monopole and matched through-line

How much power returns to the feed of a 12 mm monopole, and in which directions does it radiate? Compare the reflected wave and radiation pattern against FDTD and COMSOL, then replace the radiator with a straight coaxial line whose response is known analytically.

## Start with the saved results

Run these commands from the directory containing `examples/`. Install gprMax and keep the [shared helpers](../_shared/) beside the example folders. Plotting the included tables uses Matplotlib and pandas. It requires no COMSOL installation or time stepping.

```console
python -m examples.dgtd.coaxial_monopole.plot
```

Open `figures/coaxial_monopole/monopole_s11.png`, `monopole.png` and `through.png`. S11 is the complex reflected-to-incident wave ratio. The through-line also has a second port, so its S21 measures transmission. The radiation plots show normalized field amplitude.

## Inspect the model and run it

[monopole.py](monopole.py) is a complete standalone model. The `point` helper takes millimetres relative to the ground disk. The reference plane is at −6 mm and the enclosing measurement surface is 18 mm from the centre. The 20 mm partition keeps the elements that touch this surface clear of the absorbing layer starting at 21 mm.

```console
python -m examples.dgtd.coaxial_monopole.monopole --geometry-only --output runs/monopole/preview
```

Open `runs/monopole/preview.dgtd.vtkhdf` in ParaView or `preview.dgtd.msh` in Gmsh. To run this model directly, omit `--geometry-only` and choose a fresh output stem. For the comparison below, [run_dgtd.py](run_dgtd.py) reuses the antenna and adds solver controls and a refinement pilot. The full solves can take many minutes. The default is OpenMP. Add `--gpu 0` to either solver command for CUDA.

```console
python -m examples.dgtd.coaxial_monopole.run_dgtd
python -m examples.dgtd.coaxial_monopole.plot --runs runs/coaxial_monopole --dgtd-only
```

The second command compares the new `dgtd.h5` against the supplied FDTD and COMSOL samples. It writes the tables, plots and summary to `runs/coaxial_monopole/comparison/`. Use `--output` on the plot command for a different destination. To repeat the Cartesian simulation too, run [run_fdtd.py](run_fdtd.py) and include its `fdtd.h5` and `monopole_feed.modes.h5` in the comparison.

```console
python -m examples.dgtd.coaxial_monopole.run_fdtd
python -m examples.dgtd.coaxial_monopole.plot --runs runs/coaxial_monopole
```

To inspect the Yee grid before time stepping, add `--geometry-only` to the FDTD command and open `runs/coaxial_monopole/fdtd_geometry.vtkhdf` in ParaView.

The Yee driver requests a 1–18 GHz band around the seven 3–6 GHz comparison frequencies. Automatic tracking can encounter a mode ambiguity below 1 GHz. Keeping it in the lower spectral guard allows the solver to trim that guard and retain broadband tracking. Check `eigenmode_ports/port1` in `fdtd.h5` for the `ResolvedAnchorPolicy` and `AnchorFrequencies` attributes. The plotter requires the active anchors to span all seven samples.

## Read the plots

The [reflection table](results/monopole_s11.csv) gives complex S11 at a 50 Ω reference impedance. A value near 0 dB means that most of the incident power returns to the source. At 6 GHz, the DGTD result is −8.16 dB, so 15.3% of the incident power returns to the feed.

![Monopole S11 magnitude and phase from 3 to 6 GHz](figures/monopole_s11.png)

Each [radiation cut](results/monopole_patterns.csv) is normalized to its own peak. Compare the angles of the peaks and nulls. The normalized curves show pattern shape and cannot tell you how much power the antenna radiates.

The DGTD near-to-far-field transform uses the upwind flux from both sides of 924 interior mesh faces. The [relative L² errors](results/summary.json) in normalized field amplitude against COMSOL are 0.173% at 3 GHz, 0.257% at 4.5 GHz and 0.176% at 6 GHz.

![Normalized monopole radiation patterns](figures/monopole.png)

## Replace the antenna with a matched line

Run a 12 mm vacuum coax with a matched eigenmode port at each end. Each port continues the coax into a 30-layer auxiliary guide with a 12-layer PML. The ideal line reflects no energy and transmits a wave delayed by the travel time between the two port planes.

```console
python -m examples.dgtd.coaxial_monopole.run_dgtd --through
```

Read `runs/coaxial_monopole/through_cpu.h5` or inspect the [saved transmission and reflection samples](results/through.csv). Over the seven frequencies from 3 to 6 GHz, the largest reflection is −116.48 dB. The largest transmission phase error relative to TEM theory is 0.000394°.

To rebuild the [reference plot](figures/through.png), keep the CPU through-line output and the standalone monopole output in `runs/coaxial_monopole`. Run the same line on CUDA and extract both results.

```console
python -m examples.dgtd.coaxial_monopole.run_dgtd --through --gpu 0
python -m examples.dgtd.coaxial_monopole.plot --runs runs/coaxial_monopole --dgtd-only --through
```

Add `--coupled` to either DGTD solver invocation with `run_dgtd` to put the tetrahedral region inside a Yee host. The host supplies the exterior PML and sets the output clock. On the CPU this writes `dgtd_subgrid.h5` for the monopole or `subgrid_through_cpu.h5` for the line.
