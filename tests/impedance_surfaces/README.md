# Running the SIBC tests

For routine development and the standard CPU CI selection:

```sh
python -m pytest tests/impedance_surfaces tests/eigenmode/ports/test_virtual_waveguide_impedance.py -m "not slow and not gpu" --durations=20
```

On a CUDA host, compare the CPU and CUDA field traces and complex modal
outputs, then measure complete solve times and isolated boundary updates.

```sh
python -m pytest tests/impedance_surfaces/test_cuda*.py
python -m testing.validation.impedance_surface.benchmark_cuda --gpu 0 --cpu
```

On a Mac with PyObjC Metal bindings, run the same physical cases in single
precision. The tests compare all six field components, complex modal data,
and final surface and bulk histories against the CPU. The packing tests
also check frozen guide edges and overlapping PML and modal corrections.

```sh
python -m pytest tests/impedance_surfaces/test_cuda_impedance*.py -k metal
```

The broadband and passive Debye cases check the final histories after a
pulse has decayed. In the 900-step broadband runs, CPU history peaks were
about 20,000 to 390,000 times their final maxima. Comparing single-precision
CPU to double-precision CPU gave relative L2 errors of about 0.55% in the
remaining broadband histories and up to 0.053% in the passive Debye guide.
For these Metal checks, the pointwise absolute tolerance has a floor of
`1e-5` times the transient peak of each CPU history. The final relative L2
error must also stay below 0.2%, or 2% when less than 0.1% of the peak
remains. Receiver traces and complex port measurements use the same
tolerances throughout the run.

For the complete validation, including every parameter combination:

```sh
python -m pytest tests/impedance_surfaces tests/eigenmode/ports/test_virtual_waveguide_impedance.py --durations=20
```

The `slow` selection retains the full copper-waveguide validation, the
Lorentz-substrate microstrip pulse comparison, and the additional combinations
of three 2D test matrices. Routine runs retain 24 of 96 rotated virtual-field
cases, 16 of 36 boundary/modal-build cases, and 12 of 36 independent 3D
comparisons. These selections cover every axis mapping and polarization,
both propagation directions, both precisions, active/passive behavior, and
all three surface laws across the appropriate matrices. Unfiltered runs
still execute every case. No physical observation windows are shortened.

The lossy/dispersive virtual-guide comparisons in
`tests/eigenmode/ports/test_virtual_waveguide_impedance.py` also keep their extra rotated
MRIPML cases under `slow`; routine cases retain all four host laws in both
precisions, plus reduced TE/TM and active-source comparisons.

The 2D, virtual-guide, perfect-conductor-contact, and coupled bulk/PML physics tests use an
opt-in fixture to suppress unused fit PNG rendering. Material fitting and
all physical assertions remain active. Dedicated fit-plot lifecycle tests
continue to render and inspect real images.

Keep the inexpensive dense-equation, negative-control, and long-step-count
stability checks in routine runs. A large iteration count alone does not
make a small-grid test expensive.
