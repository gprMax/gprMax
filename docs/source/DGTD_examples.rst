****************************
DGTD examples and validation
****************************

.. _dgtd-examples:

Running the examples
====================

Run the ``examples.*`` commands from the directory containing ``examples/``.
Use a source checkout or create a writable copy once.

.. code-block:: console

   python -m gprMax.examples copy dgtd-work
   cd dgtd-work

Commands using ``testing/`` reproduce validation or performance studies
and require the root of a source checkout.

Each row links to the instructions for a simulation with a saved result
plot. Start with a single trace, then use a survey to follow the return
as the antennas move.

.. list-table::
   :header-rows: 1
   :widths: 26 41 33

   * - Example
     - What to check
     - Files

   * - :ref:`Pipe survey <dgtd-pipe>`
     - Read the :ref:`centre trace <dgtd-ascan>` and find the apex of a B-scan.
     - :download:`README <../../examples/dgtd/buried_pipe/README.md>` · :download:`Script <../../examples/dgtd/buried_pipe/run.py>` · :download:`Plot <../../examples/dgtd/buried_pipe/results/scan.png>`
   * - :ref:`PEC sphere <dgtd-sphere>`
     - Compare angular scattering cuts with Mie theory.
     - :download:`README <../../examples/dgtd/pec_sphere/README.md>` · :download:`Script <../../examples/dgtd/pec_sphere/run_dgtd.py>` · :download:`Plot <../../examples/dgtd/pec_sphere/figures/rcs.png>`
   * - :ref:`Dipole <dgtd-line-validation>`
     - Compare two DGTD feeds with a two-point CST port and cylindrical feeds in Yee FDTD and COMSOL RF.
     - :download:`README <../../examples/dgtd/dipole/README.md>` · :download:`Script <../../examples/dgtd/dipole/run.py>` · :download:`Plot <../../examples/dgtd/dipole/dipole.png>`
   * - :ref:`Coaxial monopole <dgtd-antenna>`
     - Relate the feed reflection to radiation.
     - :download:`README <../../examples/dgtd/coaxial_monopole/README.md>` · :download:`Script <../../examples/dgtd/coaxial_monopole/run_dgtd.py>` · :download:`Plot <../../examples/dgtd/coaxial_monopole/figures/monopole.png>`
   * - :ref:`WR-90 horn <dgtd-horn>`
     - Inspect principal-plane directivity.
     - :download:`README <../../examples/dgtd/horn/README.md>` · :download:`Script <../../examples/dgtd/horn/run_dgtd.py>` · :download:`Plot <../../examples/dgtd/horn/figures/patterns.png>`
   * - :ref:`Microstrip patch <dgtd-microstrip>`
     - Find the resonance of a finite patch.
     - :download:`README <../../examples/dgtd/microstrip_patch/README.md>` · :download:`Script <../../examples/dgtd/microstrip_patch/run_dgtd.py>` · :download:`Plot <../../examples/dgtd/microstrip_patch/figures/reflection.png>`
   * - :ref:`Inset feed <dgtd-inset-refinement>`
     - Check the effect of local refinement on reflection.
     - :download:`README <../../examples/dgtd/mesh_refinement/README.md>` · :download:`Script <../../examples/dgtd/mesh_refinement/run_dgtd.py>` · :download:`Plot <../../examples/dgtd/mesh_refinement/figures/reflection.png>`
   * - :ref:`Two targets on a subgrid <dgtd-targets>`
     - Compare echo error and runtime.
     - :download:`README <../../examples/dgtd_subgrid/buried_targets/README.md>` · :download:`Script <../../examples/dgtd_subgrid/buried_targets/run.py>` · :download:`Plot <../../examples/dgtd_subgrid/buried_targets/figures/targets_ascan.png>`
   * - :ref:`Pipe on a subgrid <dgtd-subgrid-pipe>`
     - Follow a return through the coupling surface.
     - :download:`README <../../examples/dgtd_subgrid/buried_pipe/README.md>` · :download:`Script <../../examples/dgtd_subgrid/buried_pipe/run.py>` · :download:`Plot <../../examples/dgtd_subgrid/buried_pipe/results/scan.png>`
   * - :ref:`Sphere on a subgrid <dgtd-sphere-coupled>`
     - Measure scattering on the surrounding Yee grid.
     - :download:`README <../../examples/dgtd_subgrid/pec_sphere/README.md>` · :download:`Script <../../examples/dgtd_subgrid/pec_sphere/run_dgtd.py>` · :download:`Plot <../../examples/dgtd_subgrid/pec_sphere/figures/rcs.png>`

Run the scripts from the example tree so they can find the shared
helpers and input files. The individual downloads show the source for each case.

.. toctree::
   :maxdepth: 1
   :caption: Worked examples

   DGTD_surveys
   DGTD_antennas
   DGTD_scattering
