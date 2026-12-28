Example 10: Two polarized branches crossing in frequency
========================================================

A 16 × 8 mm PEC bore filled with diag(2.25, 1, 1) has two orthogonally
polarized fundamental branches. Their raw eigenvalue ranks exchange over
12.8–16.1 GHz. The geometry-only run exports both branches and their E/H
profiles, with no excitation or time stepping.

With gprMax installed, run from the directory containing ``examples/``.

.. code-block:: console

   python -m examples.features.eigenmode_tracking.example_10_anisotropic_frequency_crossing.tracked_modes --output crossing_modes

Use ``--spacing-mm`` for the native geometry mesh and ``--output`` for a
fresh directory. Recorded plots are separate from fresh outputs.

The field panels show the 14.45 GHz reference anchor. To compare the
polarization on either side of the crossing, read both ends of the band
from the exported fields. Each column is one tracked mode.

.. code-block:: python

   import h5py

   with h5py.File("crossing_modes/frequency_crossing.modes.h5") as results:
       port = results["ports/1"]
       print(port["frequencies"][[0, -1]] / 1e9)
       print(port["mode_tracking/candidate_indices"][[0, -1]])
       for component in ("Ex", "Ey"):
           values = port[f"fields/{component}/values"][[0, -1]]
           print(component, abs(values).max(axis=(-2, -1)))

With the default mesh, the zero-based solver slots change from
``[0, 1]`` at 12.8 GHz to ``[1, 0]`` at 16.1 GHz. At both frequencies
Ey dominates mode 1 and Ex dominates mode 2. The dispersion curves
follow the polarizations through the exchange of rank.

.. image:: gallery/frequency_crossing_dispersion.png
   :width: 100%
   :alt: The two branches exchange rank in the real part of the effective index.

.. image:: gallery/frequency_crossing_E_modes.png
   :width: 100%
   :alt: The electric field points along y in mode 1 and x in mode 2.

.. image:: gallery/frequency_crossing_H_modes.png
   :width: 100%
   :alt: Magnetic field patterns of the two branches at the reference anchor.

See ``gallery/manifest.json`` for source hashes, run settings, numerical
validity and confinement diagnostics.
