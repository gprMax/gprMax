*******************************
Buried targets and pipe surveys
*******************************

Standalone surveys
==================

.. _dgtd-pipe:

Locate a buried pipe
--------------------

Start with the :ref:`centre shot <dgtd-ascan>`. Omit ``--single`` to
move the transmitter and receiver together in 20 mm steps. Their
midpoint moves from 100 to 260 mm, crossing the pipe at shot five.
Run from the directory containing ``examples/``.

.. code-block:: console

   python -m examples.dgtd.buried_pipe.run --output runs/pipe

Inspect ``scan.png``. Each column shows a signed trace with time
increasing downwards. The script saves the centre trace in
``center_trace.csv`` and the positive crests in ``picks.csv``.

.. figure:: ../../examples/dgtd/buried_pipe/results/scan.png
   :alt: Standalone triangular mesh survey with centre trace and nine-position radargram

   Standalone DGTD. The earliest gated return occurs at a midpoint of
   180 mm, directly above the pipe. Its crest arrives at 1.850 ns.

Subtract the delay to the peak of the source pulse before interpreting
the time as travel time. Compare with the :ref:`same pipe in a DGTD
subgrid <dgtd-subgrid-pipe>`. The two models use different spatial sampling
and time integration. Compare the arrival and position first. Refine
the meshes before comparing absolute amplitudes.

.. _dgtd-subgrid-examples:

Surveys on a Yee grid with a fitted insert
==========================================

.. _dgtd-target-plots:

Plotting the two-target shot
----------------------------

The :ref:`two-target model <dgtd-targets>` writes ``targets.h5``.
Run this block beside that file to inspect the fitted mesh and A-scan. The mesh coordinates are global. The triangles surround
the metal cylinder and fill the air void. The receiver uses the host
clock, even when the subgrid takes several steps per host update.

.. code-block:: python

   import h5py
   import matplotlib.pyplot as plt
   import numpy as np
   from matplotlib.collections import PolyCollection

   fig, (mesh, trace) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
   with h5py.File("targets.h5") as out:
       dg = out["dgtd"]
       points = 1000 * dg["vertices"][:, :2]
       cells = dg["tri6"][:][:, [0, 3, 1, 4, 2, 5]]
       materials = dg["tri_names"].asstr()[:][dg["tri_group"][:]]
       colours = np.where(materials == "soil", "wheat", "lightblue")
       mesh.add_collection(PolyCollection(points[cells], facecolors=colours,
                                          edgecolors="teal", linewidths=0.5))
       mesh.autoscale_view()
       mesh.set(aspect="equal", xlabel="x (mm)", ylabel="y (mm)")
       print("Matching profile", dg.attrs["interface_matching"])
       print("Substeps per half step", dg.attrs["substeps_per_half_step"])

       ez = out["rxs/rx1/Ez"]
       t = ez.attrs["TimeSampleOffset"] + np.arange(ez.size) * ez.attrs["SampleInterval"]
       trace.plot(1e9 * t, ez[:])
       trace.set(xlabel="Time (ns)", ylabel="Ez (V/m)")
   plt.show()

To reproduce the annotated figures in the subgrid guide, save the
:download:`plotter <../../examples/dgtd/_shared/plot_ascan.py>`
beside the output and run ``python plot_ascan.py targets.h5``.

.. _dgtd-targets-comparison:

How do accuracy and runtime compare?
------------------------------------

Repeat **the same two-target shot** with three discretisations.
The plain Yee model represents the circular boundaries on 5 mm cells.
The coupled and full DGTD models both start with the coarse preset at
2.4 GHz, P2 fields, Q2 geometry and automatic mesh refinement. Only
the full DGTD model meshes the air, soil and absorbing layers with
triangles.

.. figure:: ../../examples/dgtd_subgrid/buried_targets/figures/comparison.png
   :alt: Compared with full P4 DGTD, the subgrid reduces the relative echo error from 18.32 to 2.74 percent. Full P2 DGTD gives 1.02 percent at higher cost.

   The upper traces nearly coincide. The lower panel shows the
   difference from the refined reference. The bars compare the error
   over the full record and elapsed time for one shot.

.. list-table:: Two-thread CPU results for this scene
   :header-rows: 1

   * - Model
     - DGTD triangles
     - Relative echo error
     - Median time
   * - 5 mm FDTD
     - 0
     - 18.32%
     - 0.19 s
   * - 5 mm FDTD with a DGTD subgrid
     - 275
     - 2.74%
     - 4.46 s
   * - Standalone DGTD
     - 1,216
     - 1.02%
     - 19.70 s

For this shot, FDTD had the shortest run time. Adding the subgrid reduced the
relative error by more than a factor of six and took 23% of the full
DGTD time. Full P2 DGTD gave the closest agreement of the three.
Subgrid size, mesh resolution and host spacing all affect that balance.

**Reference check.** The CPU comparison uses two archived CUDA echoes
from full-domain DGTD with fourth-order fields (P4), cubic geometry
(Q3) and automatic refinement. The ``extra_fine`` preset at 3 GHz
produced 11,554 triangles. Repeating with the
``finer`` preset and 7,239 triangles changed the echo by 0.00033% in
relative :math:`L^2` norm. This checks sensitivity to mesh refinement.
Both references share the same solver, domain and absorbing layers.

**Error and timing.** Each model has a soil-only control, including the
empty subgrid for the coupled model. Linearly interpolate all traces onto
a common 2 ps grid over their shared duration. Subtract the control to
reduce the direct and ground returns. For echo :math:`e` and reference
:math:`r`, report :math:`100 \lVert e-r \rVert_2 / \lVert r \rVert_2`
without fitting a delay or amplitude. This measures agreement over the
whole record. The target and control can have different meshes and time
steps, so the difference includes residuals from remeshing and interpolation.

The times are medians of three double-precision ``g.run`` calls with
two OpenMP threads on a shared Intel Xeon Silver 4210.
They include meshing, pilot work, time stepping and output. Soil-only
controls and both P4 references are excluded from the three CPU times.

The :download:`timings and errors <../../examples/dgtd_subgrid/buried_targets/results/summary.csv>`
and :download:`echoes <../../examples/dgtd_subgrid/buried_targets/results/echoes.csv>`
contain the data behind the plot. See :ref:`dgtd-repeat-comparison`
to run all five models and their controls.
To refine the starting mesh while keeping the physical pulse fixed,
change ``preset="coarse"`` to ``preset="normal"`` in the ``DGTDMesh``
call in the :ref:`starter script <dgtd-targets>`.

.. _dgtd-repeat-comparison:

Repeat the two-target accuracy and timing comparison
----------------------------------------------------

Use the same pulse, antenna positions and soil as in the
:ref:`first A-scan <dgtd-targets>`. The comparison script constructs a
soil-only control for each model and records the cost of the target runs.

To reproduce the comparison, allow time for the two P4 calculations
and their controls. The default uses the CPU throughout. Append
``--reference-gpu 0`` to use CUDA for the P4 runs only, as in the
published comparison on a TITAN RTX.

.. code-block:: console

   python -m examples.dgtd_subgrid.buried_targets.compare --output comparison

Compare ``comparison/summary.csv``, ``comparison/echoes.csv`` and
``comparison/comparison.png`` with the :ref:`published results
<dgtd-targets-comparison>`. To rerun just the coupled shot and generate
the two annotated figures, use the following commands.

.. code-block:: console

   python -m examples.dgtd_subgrid.buried_targets.run
   python -m examples.dgtd._shared.plot_ascan targets.h5

Scanning over a subgrid
-----------------------

.. _dgtd-subgrid-pipe:

Locate a buried pipe
^^^^^^^^^^^^^^^^^^^^

Keep the antennas on a 5 mm Yee grid and fit the conducting pipe
inside a triangular mesh. The boundary between the grids is entirely
in soil. The first command records a single A-scan over the pipe.
The second moves both antennas through nine positions.

.. code-block:: console

   python -m examples.dgtd_subgrid.buried_pipe.run --single --output runs/coupled_centre
   python -m examples.dgtd_subgrid.buried_pipe.run --output runs/coupled_pipe

Inspect ``trace.png`` in the first directory. Look for the positive
return in the 1.65–2.40 ns gate. In the second directory, compare
``picks.csv`` with the apex of the reflection in ``scan.png``.

.. figure:: ../../examples/dgtd_subgrid/buried_pipe/results/scan.png
   :alt: Antennas on the Yee grid above a triangular region containing the pipe

   FDTD with a DGTD subgrid. Only the neighbourhood of the pipe uses
   triangles. At the midpoint of 180 mm, the crest arrives at 1.852 ns.

The :ref:`standalone pipe survey <dgtd-pipe>` gives 1.850 ns. The
difference is small for these particular models. Refine the meshes
before interpreting the amplitudes. To isolate a reflection from
the interface, repeat the survey without the pipe and keep the
subgrid in place.
