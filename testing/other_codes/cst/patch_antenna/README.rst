CST comparisons
===============

This directory compares gprMax FDTD and CST Studio Suite for a
microstrip-fed rectangular patch antenna reconstructed from the supplied ACIS
``patch.sab`` model.

Current coverage
----------------

The ``S-parameter`` directory contains the same-geometry S11
comparison between gprMax, the CST time-domain finite-integration-technique
(FIT) solver, and the CST frequency-domain finite-element-method (FEM) solver.
The lossless substrate has relative permittivity 4.4 and the conductors are
PEC. The retained comparison spans 1.6--3.2 GHz.

Run from the repository root with::

    conda run -n gprMax python -m gprMax testing/other_codes/cst/patch_antenna/S-parameter/patch_antenna.in -outputfile testing/other_codes/cst/patch_antenna/S-parameter/patch_antenna
    conda run -n gprMax python testing/other_codes/cst/patch_antenna/S-parameter/plot_patch_sparameters.py

The second command regenerates ``patch_s11.png`` and
``patch_sparameter_summary.json`` from the gprMax CSV and CST Touchstone
exports.

The `sampled minima <S-parameter/patch_sparameter_summary.json>`_ are
−12.05 dB at 2.430 GHz for gprMax FDTD, −12.04 dB at 2.366 GHz for CST
FIT and −15.56 dB at 2.441 GHz for CST FEM. The solver frequency grids
differ. Each minimum is the lowest sample on its own grid.

The FDTD reference used single precision on CUDA and automatic tracking
with midpoint refinement. All 321 bins passed the coefficient and
power-wave checks. The mode solver also reported field participation at
the artificial edges of the 34 × 18 mm aperture (``unbound_suspect``).
Check sensitivity to the port window before using the reflection depth
as a design target.

The ``farfield`` directory compares the 2.45 GHz directivity from the gprMax
closed near-to-far-field transform with CST FIT time-domain and CST FEM
frequency-domain results using adaptive mesh refinement. It includes
Cartesian front-to-back cuts for ``phi=0`` and ``phi=90`` and full polar-plane
cuts for ``phi=0/180`` and ``phi=90/270``. The JSON summary records the
main-beam angle and directivity of every trace. The example keeps all
eleven port frequencies from 2.2 to 2.7 GHz. It evaluates the full sphere
at 2.45 GHz, where both CST exports are available. To calculate all eleven
patterns, list the port frequencies at 50 MHz intervals on the
``#ntff_frequency`` line.

At 2.45 GHz the `FDTD results <farfield/patch_farfield_comparison_2p45ghz.json>`_
peak at 5.87 dBi at boresight in the x-z plane and 6.18 dBi at 18° in
the y-z plane. The corresponding CST FEM peaks are 5.74 and 5.90 dBi.
The FDTD radiated power exceeds the accepted port power by 2.46%.
This numerical imbalance limits the use of the model for efficiency
estimates. The comparison uses directivity, which normalises the angular
distribution by the integrated radiated power.

Run from the repository root with::

    conda run -n gprMax python -m gprMax testing/other_codes/cst/patch_antenna/farfield/patch_antenna_recentered_closed_ntff_backed_pml.in
    conda run -n gprMax python testing/other_codes/cst/patch_antenna/farfield/plot_patch_farfield_comparison.py

The plotter defaults to ``patch_antenna_recentered_closed_ntff_backed_pml.h5``,
matching the input model's output name. If the simulation uses a custom
``-outputfile`` name, pass its HDF5 path with ``--gprmax-output``. The plotter
prints the selected input path and records its filename in the JSON summary.

The plotter reads the four CST cuts per solver from the retained
``patch_farfield_comparison_2p45ghz.csv``. It always reads gprMax data from
the HDF5 output. To refresh the CST cuts as well, place both full exports
``patch_ff_fem_cst.txt`` and ``patch_ff_fit_cst.txt`` beside the script
before running it. The plotter rewrites the CSV, figures and JSON summary.
