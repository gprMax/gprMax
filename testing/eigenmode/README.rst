Eigenmode tests and validation helpers
======================================

Run the following from the repository root with the gprMax extensions built.
The first command checks the waveguide geometries and modal fields. The
second exercises the driven mode crossings and the circular guide. The
third checks the S-parameter and snapshot diagnostics with synthetic data.

.. code-block:: console

   python -m pytest tests/cmds_multiuse/test_eigenmode_source_2d.py -k regression_example_builds
   python -m pytest tests/eigenmode/tracking/test_eigenmode_tracking_examples.py -k "crossing or circular"
   python -m pytest tests/eigenmode/ports/test_eigenmode_sparameter_plot.py tests/eigenmode/ports/test_eigenmode_grid_spacing_plot.py

Waveguide cases
---------------

The inputs under ``ports/cases`` exercise the hash command parser. Each
input has a distinct stem within its directory. Keep the corresponding
``*_sparameters.csv`` and ``*_snaps`` beside the input when plotting.
The 8 ns straight slab cases allow time for the broadband pulse to reach
the receiving port and enter the PML. Modal field and excitation plots are
disabled in the fixtures. The plotting commands below use the solver outputs.

.. code-block:: console

   python -m gprMax testing/eigenmode/ports/cases/straight_waveguide/2d_tm_dielectric.in --hide-progress-bars
   python -m testing.eigenmode.ports.validate_sparameters
   python -m testing.eigenmode.ports.plot_sparameters
   python -m testing.eigenmode.ports.plot_snapshots testing/eigenmode/ports/cases/straight_waveguide/2d_tm_dielectric.in

The validator checks each broadband straight guide for S11 below −20 dB
and S21 within 0.75 dB of zero. It also checks complete comparison sets.

* ``bending_waveguide`` compares the 15, 30 and 100 mm bends for each
  polarisation. Mean S21 must increase monotonically by at least 2 dB
  overall. Run ``python -m testing.eigenmode.ports.plot_bend_comparison``
  after solving all six bends.
* ``loss_comparison`` checks for at least 3 dB of additional attenuation.
* The straight guide ``2d_tm_dielectric.in`` also supplies the reference
  for ``2d_tm_single_frequency.in``. Both use the same incident waveform.
  The control keeps the 3 GHz modal profile across the whole band.

``ports/auto_mode_crossing.py`` drives a rectangular anisotropic guide.
The square-guide example tests a different pair of branches. The
``plot_grid_spacing`` helper reads externally supplied S21 sweeps under
``rectangular_waveguide/dx_0p20mm``, ``dx_0p10mm`` and ``dx_0p05mm``.

Other numerical checks
----------------------

* ``conductors``, ``dielectric`` and ``profiles`` cover material and
  analytical field comparisons.
* ``identification``, ``subspaces`` and ``symmetry`` cover mode classification,
  repeated eigenvalues and symmetry constraints.
* The `validation galleries <../validation/eigenmode_tracking/README.rst>`_
  contain the analytical reference comparisons. The
  `tracking examples <../../examples/features/eigenmode_tracking/README.rst>`_
  and `port examples <../../examples/features/eigenmode_ports/README.rst>`_
  demonstrate the public API.
