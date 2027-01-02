Eigenmode tracking examples
===========================

The tracker follows the same field pattern across frequencies, even
when two modes exchange order. Choose a starting point based on the
quantity you want to inspect.

* For a pulse travelling between two matched ports, run
  `track_two_modes.py <track_two_modes.py>`_ and read the tracking
  diagnostics in ``tracked.h5``.
* For field profiles and effective indices without time stepping, start
  with the rectangular guide below.
* To measure reflection or transmission, use the
  `driven port examples <../eigenmode_ports/README.rst>`_.

First undriven run
------------------

Install gprMax and run the command from the directory
containing ``examples/``. You can use a copy of the full ``examples/``
tree. The cases share a plotting module. These undriven cross-sections
use prescribed frequencies for comparing field patterns. The driven
port examples use automatic anchors and matched terminations.

.. code-block:: console

   python -m examples.features.eigenmode_tracking.example_1_C2v_rectangular_PEC.tracked_modes --modes 4 --spacing-mm 0.5 --output first_modes

This solves four modes of a rectangular guide with perfectly conducting
walls on a 0.5 mm mesh. Open ``first_modes/`` in your working directory.
The geometry-only galleries omit the source and PML. A warning about
reflections beyond the port applies to time-domain S-parameters. These
runs stop after computing the modes.

#. Inspect ``pec_rectangular_E_modes.png`` and ``pec_rectangular_H_modes.png``.
   Look at the orientation and number of field lobes for each channel.
#. Follow the same channel in ``pec_rectangular_dispersion.png``. The
   curves show the real and imaginary parts of its effective index
   at five frequencies between 39 and 41 GHz.
#. For the native fields, open ``pec_rectangular.modes.h5`` at ``ports/1``.
   The run settings and diagnostics are in ``manifest.json``.

Use Python in the same working directory to read the first channel.
Rows correspond to frequencies and columns to tracked modes.

.. code-block:: python

   import h5py

   with h5py.File("first_modes/pec_rectangular.modes.h5") as results:
       port = results["ports/1"]
       print(port["mode_indices"][:])
       print(port["frequencies"][:] / 1e9)
       print(port["neff"][:, 0])

For this coarse run, the first mode's effective index increases from
about 0.986 to 0.988 over the band. The tracker keeps mode 5 internally
as a partner of mode 4. The ``mode_tracking/candidate_indices`` array
therefore has five columns while ``neff`` has the four requested channels.

Choose a fresh ``--output`` directory for each run. Cases 1–9 default to
16 modes and 0.25 mm spacing. Use ``--profiles`` for plots at every anchor
or ``--verification full`` for additional checks. Full verification leaves
room around the original aperture for wider copper and dielectric
windows. Check ``confinement_counts`` and ``reason_counts`` in each new
manifest. The copper solver can compare windows but cannot automatically
refine surface-impedance rows. Repeat with a finer ``--spacing-mm`` to
test mesh sensitivity.

Compare guides
--------------

Each link includes a runnable command and recorded plots. Compare a row
to change geometry or a column to change material.

.. list-table::
   :header-rows: 1

   * - Material
     - Rectangular
     - Square
     - Cylindrical
   * - PEC
     - `1. PEC rectangle <example_1_C2v_rectangular_PEC/README.rst>`_
     - `2. PEC square <example_2_C4v_square_PEC/README.rst>`_
     - `3. PEC cylinder <example_3_C4v_cylindrical_PEC/README.rst>`_
   * - Copper
     - `4. Copper rectangle <example_4_C2v_rectangular_copper/README.rst>`_
     - `5. Copper square <example_5_C4v_square_copper/README.rst>`_
     - `6. Copper cylinder <example_6_C4v_cylindrical_copper/README.rst>`_
   * - Dielectric
     - `7. Dielectric rectangle <example_7_C2v_rectangular_dielectric/README.rst>`_
     - `8. Dielectric square <example_8_C4v_square_dielectric/README.rst>`_
     - `9. Dielectric cylinder <example_9_C4v_cylindrical_dielectric/README.rst>`_

The copper cases report confinement warnings at the artificial aperture
edge. Compare larger windows before using the fields quantitatively. The
dielectric cores also have a finite window with a distant artificial PEC
rim. For cylinders the symmetry labels describe the sampled Cartesian mesh.

Follow a crossing
-----------------

* `10. Frequency crossing <example_10_anisotropic_frequency_crossing/README.rst>`_
  follows two orthogonal polarizations in a rectangular anisotropic guide.
  Compare field orientation on either side of the crossing.
* `11. Permittivity crossing <example_11_C4v_square_persistent_pair_crossing/README.rst>`_
  uses eight channels before and after a crossing of two persistent pairs.
  A separate sweep varies the axial permittivity at 20 GHz and compares
  the tracked modes with analytical solutions.

Recorded results and checks
---------------------------

Recorded galleries stay in each case's ``gallery/`` directory. Their
manifests record validation results and source hashes from the original
run, before Git normalizes line endings. The twelve recorded modal banks
passed their numerical and reference checks with no unresolved intervals.
These checks do not establish convergence of the mesh or aperture.
Additional validation scripts live in ``testing/validation/eigenmode_tracking``
in a source checkout. You can run the examples without that directory.
