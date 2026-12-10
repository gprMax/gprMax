# Coax through-line and finite-ground monopole

The straight vacuum coax has a 2 mm inner radius and a 4.6 mm bore radius. Its numerical ports are 12 mm apart and terminate in 5 mm of axial PML. At the native line impedance the TEM prediction is S11 = 0 and S21 = exp(−j2πfL/c). The P2 Cython and CUDA traces overlap. The largest standalone reflection is −70.20 dB and the maximum transmission phase error is 0.0232°. [Complex line samples](through.csv) · [Mesh hashes and backend comparison](summary.json)

![Coax transmission and reflection relative to TEM](through.png)

The monopole extends the pin 12 mm above a 1 mm thick PEC ground disk of radius 14 mm. Both models use vacuum and the same feed plane 6 mm below the ground. COMSOL RF 6.4 used quadratic Nédélec elements, a coaxial lumped port and a spherical radiation PML. DGTD used a numerical TEM port, a backing PML and a Cartesian radiation PML. The reflection comparison uses 49.94 Ω. Each φ = 0° field cut is normalized to its peak amplitude. [Complex reflection](monopole_s11.csv) · [Angular samples](monopole_patterns.csv) · [COMSOL export](comsol_monopole_cut.csv)

![Monopole reflection and three normalized radiation cuts against COMSOL](monopole.png)

## Reproduce

Redraw both figures from the published tables.

~~~console
python -m testing.dgtd.coaxial_monopole.plot --output figures/coax
~~~

To recalculate the gprMax curves, create a fresh run directory and run these commands from the repository root. The final command validates the port power masks and writes new CSVs and figures against the exported COMSOL fields.

~~~console
python -c "from pathlib import Path; Path('runs/coax').mkdir(parents=True, exist_ok=True)"
python -m testing.dgtd.coaxial_monopole.run runs/coax/through_cpu
python -m testing.dgtd.coaxial_monopole.run runs/coax/through_cuda --cuda
python -m testing.dgtd.coaxial_monopole.run runs/coax/antenna_cuda --cuda --antenna
python -m testing.dgtd.coaxial_monopole.plot --runs runs/coax --output runs/coax/comparison
~~~
