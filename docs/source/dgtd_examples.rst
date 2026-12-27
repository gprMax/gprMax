**************************
DGTD models and results
**************************

Choose the calculation
======================

* For a complete first program, run the cavity in :doc:`DGTD`, the
  planar model in :doc:`DGTD_2D` or the dielectric sphere in
  :doc:`DGTD_subgrid`. Each program fits on its own page.
* For a survey with a fixed target and moving antennas, start with the
  pipe below. Compare the arrival time at the same antenna midpoint.
* For reflection at a feed, start with the monopole. For scattering
  under plane-wave illumination, use the conducting sphere.

The commands on this page run from the directory containing ``examples/``.
A wheel installation can create this workspace with
``python -m gprMax.examples copy``. Change into the printed workspace
before running the models. Keep the folders together so the examples
can share readers, plotting routines and the analytical sphere solution.
Use a fresh output directory when repeating a calculation.

Locate a buried pipe
====================

The two surveys use the same 1.5 GHz pulse, conductive soil and perfectly
conducting pipe. The top of the pipe lies 60 mm below the surface.
First run one A-scan over its centre. Inspect ``trace.png`` to distinguish
the early antenna and ground signal from the positive crest in the
1.65–2.40 ns gate.

.. code-block:: console

   python -m examples.dgtd.buried_pipe.run --single --output runs/centre
   python -m examples.dgtd_subgrid.buried_pipe.run --single --output runs/coupled_centre

Then move the antenna pair across the target. Each run produces nine
traces, the centre trace in ``center_trace.csv``, a table of measured
crests in ``picks.csv`` and a B-scan in ``scan.png``.

.. code-block:: console

   python -m examples.dgtd.buried_pipe.run --output runs/pipe
   python -m examples.dgtd_subgrid.buried_pipe.run --output runs/coupled_pipe

.. figure:: ../../examples/dgtd/buried_pipe/results/scan.png
   :alt: Standalone triangular mesh survey with centre trace and nine-position radargram

   Standalone DGTD. The earliest gated return occurs at a midpoint of
   180 mm, directly above the pipe. Its crest arrives at 1.850 ns.

.. figure:: ../../examples/dgtd_subgrid/buried_pipe/results/scan.png
   :alt: Antennas on the Yee grid above a triangular region containing the pipe

   FDTD with a DGTD subgrid. Only the neighbourhood of the pipe uses
   triangles. The crest at the same midpoint arrives at 1.852 ns.

Subtract the delay to the peak of the source pulse before interpreting
the time as travel time. The two models use different spatial sampling
and time integration. Compare the arrival and position first. Refine
the meshes before comparing absolute amplitudes.

Scatter a plane wave from a PEC sphere
======================================

The two models use the same radius, incident pulse and observation
angles. Preview the mesh with ``--geometry-only`` or run the complete
calculations below. These 3D solves can take several minutes on a CPU.

.. code-block:: console

   python -m examples.dgtd.pec_sphere.run_dgtd --output runs/sphere
   python -m examples.dgtd.pec_sphere.plot_rcs runs/sphere/dg_p2_coarse.h5
   python -m examples.dgtd_subgrid.pec_sphere.run_dgtd --output runs/coupled_sphere
   python -m examples.dgtd.pec_sphere.plot_rcs runs/coupled_sphere/dgtd_subgrid_p2.h5

Each plotter call writes ``rcs.png`` beside the HDF5 file. Zero degrees
points along the incident wave. The last sample is backscatter. Check
both polarisation cuts against the analytical Mie solution.

.. figure:: ../../examples/dgtd/pec_sphere/figures/rcs.png
   :alt: Two cuts through the standalone sphere scattering pattern

   Standalone DGTD measures the scattered field immediately outside the
   plane-wave injection surface.

.. figure:: ../../examples/dgtd_subgrid/pec_sphere/figures/rcs.png
   :alt: Two cuts measured in the surrounding Cartesian mesh

   The subgrid calculation measures on the Yee grid. Its error includes
   propagation through the coupling surface and the host grid.

Inspect an antenna
==================

Redraw the supplied reflection and radiation data with Matplotlib and
pandas, then inspect the geometry of a driven monopole or a coupled horn.

.. code-block:: console

   python -m examples.dgtd.coaxial_monopole.plot
   python -m examples.dgtd.coaxial_monopole.monopole --geometry-only --output runs/monopole/preview
   python -m examples.dgtd_subgrid.horn.dgtd_horn --hybrid --geometry-only --output runs/horn/preview

.. figure:: ../../examples/dgtd/coaxial_monopole/figures/monopole_s11.png
   :alt: Comparison of the monopole feed reflection against FDTD and COMSOL

   Compare the position and depth of the reflection minimum at the same
   reference plane. See :doc:`dgtd_results` for the radiation pattern.

.. figure:: ../../examples/dgtd_subgrid/horn/figures/mesh.png
   :alt: Coupled horn mesh preview showing host, subgrid interface and horn walls

   In the horn preview, check that the aperture and walls are inside the
   DGTD box and that the exterior grid has room for its absorber.

Explore other models
====================

.. toctree::
   :maxdepth: 1

   dgtd_terrain
   dgtd_scan
   dgtd_layers
   dgtd_impedance2d
   dgtd_dipoles
   dgtd_step
