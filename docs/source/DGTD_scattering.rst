*********************************
Scattering by a conducting sphere
*********************************

Standalone and coupled measurements
===================================

.. _dgtd-sphere:

Measure the scattering from a conducting sphere
-----------------------------------------------

The PEC sphere driver uses an axial wave travelling along +x with electric
polarisation along +z. Its 40 mm TF/SF box encloses the 32 mm diameter
sphere. A concentric 42 mm NTFF box records the scattered field for
comparison with :ref:`Mie theory <dgtd-mie-reference>`.

Run these commands from the workspace containing ``examples/``. The
solver saves the complex fields and the shared plotter compares both
principal cuts with the Mie series at 3.5 GHz.

.. code-block:: console

   python -m examples.dgtd.pec_sphere.run_dgtd --output runs/sphere
   python -m examples.dgtd.pec_sphere.plot_rcs runs/sphere/dg_p2_coarse.h5

Open ``runs/sphere/rcs.png``. Zero degrees points along the incident wave.
The last sample is backscatter. The first command uses P2 fields,
quadratic geometry and the coarse mesh preset at 6 GHz. A P1 pilot
guides one automatic refinement pass before the 2.4 ns LTS-AB3 solve.
Adding ``--geometry-only`` shows the initial mesh and skips the pilot.
After a full run, check ``runs/sphere/dg_p2_coarse.json`` for the final
mesh size and hash. For the same sphere surrounded by a Yee grid, see
:ref:`dgtd-subgrid-plane-wave`.

.. figure:: ../../examples/dgtd/pec_sphere/figures/rcs.png
   :alt: Two cuts through the standalone sphere scattering pattern

   Standalone DGTD samples the upwind flux just outside the plane-wave
   injection surface. In the recorded CUDA run with Gmsh 4.15.2, the
   pilot refined 6,460 tetrahedra to 8,083. The :download:`saved cuts
   <../../examples/dgtd/pec_sphere/results/rcs.csv>` give relative
   :math:`L^2` errors against Mie theory at 3.5 GHz of 0.182% in the
   H plane and 0.186% in the E plane.

.. _dgtd-sphere-orders:

Comparing field and geometry orders
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../../testing/dgtd/pec_sphere/figures/meshes.png
   :alt: The same conducting sphere represented by three Yee grids and by three fitted DG surface meshes.

   The same geometry decision is visible on a sphere. The top row shows
   sections through occupied Yee cells. The bottom row shows the triangular
   surface of the excluded metal volume. The panels show the effect of
   changing the surface resolution. The :ref:`fixed-spacing study
   <dgtd-mie-reference>` uses these straight-sided meshes for both P1 and
   P2 fields. For scattering errors with curved elements, see
   :ref:`solver-sphere-comparison`.

From the directory containing ``examples/``, run the command below for
P2 fields on quadratic geometry with an 8 mm bulk mesh cap. It writes
``runs/pec_sphere/dg_p2_8mm.h5``. Pass ``--geometry-order 1`` with a new
``--output`` directory for a straight-sided control. To vary only the field
order, keep ``--geometry-order`` fixed for both runs.
The :download:`DGTD sphere driver <../../examples/dgtd/pec_sphere/run_dgtd.py>` sets
up the source and geometry. The :download:`sampling code <../../examples/dgtd/pec_sphere/sampling.py>`
defines both observation planes and reads the RCS in square metres.
For a DGTD subgrid inside a Yee host, see :ref:`dgtd-subgrid-plane-wave`.

.. code-block:: console

   python -m examples.dgtd.pec_sphere.run_dgtd --size-mm 8 --gpu 0

The order study in ``testing/dgtd/pec_sphere`` starts from the coarse mesh
preset and runs P1 through P4. Each run uses the default refinement pilot
and LTS-AB3 with up to four levels. Add ``--linear-controls`` for Q1 controls
and ``--no-refinement`` to hold the corner mesh fixed. Use a fresh output
directory for each study and omit ``--gpu 0`` for OpenMP.

.. code-block:: console

   python -m testing.dgtd.pec_sphere.run_orders --modes standalone --gpu 0 --output runs/pec_sphere/orders
   python -m testing.dgtd.pec_sphere.plot_orders --mode standalone --runs runs/pec_sphere/orders --output runs/pec_sphere/figures

Check ``manifest.json`` for completed cases, field and geometry orders,
the number of curved cells, local step counts, solve time and RCS error
against Mie theory. The companion study in ``testing/dgtd/subgrid_pec_sphere``
compares the same geometry choices in a Yee host.

.. figure:: ../../testing/dgtd/pec_sphere/figures/orders.png
   :alt: Angular RCS errors and local step populations for field orders one through four

   Over seven frequencies from 2 to 5 GHz, the RMS angular RCS error
   fell from 5.323% at P1/Q1 to 0.264% at P2/Q2. On the same 8,096-element
   cubic mesh, P3/Q3 gave 0.143% and P4/Q3 gave 0.056%. The right panel
   counts tetrahedra at each occupied step size.

Download the :download:`mesh counts, errors and timings <../../testing/dgtd/pec_sphere/results/orders.csv>`
and the :download:`angular RCS samples and Mie reference <../../testing/dgtd/pec_sphere/results/orders_rcs.csv>`.

.. _dgtd-sphere-coupled:

Measure a PEC sphere from the Yee grid
--------------------------------------

The sphere example places the monitor outside the DGTD box.
Run the coupled model and plot both principal planes using the same
Mie reference as the :ref:`standalone calculation <dgtd-sphere>`.

.. code-block:: console

   python -m examples.dgtd_subgrid.pec_sphere.run_dgtd --output runs/coupled_sphere
   python -m examples.dgtd.pec_sphere.plot_rcs runs/coupled_sphere/dgtd_subgrid_p2.h5

.. figure:: ../../examples/dgtd_subgrid/pec_sphere/figures/rcs.png
   :alt: Two cuts measured in the surrounding Cartesian mesh

   The subgrid calculation measures on the Yee grid. Its error includes
   propagation through the coupling surface and the host grid. On the
   1,379-element P2/Q2 mesh, the :download:`angular cuts <../../examples/dgtd_subgrid/pec_sphere/results/rcs.csv>`
   at 3.5 GHz gave relative :math:`L^2` errors against Mie theory of
   0.346% in the H plane and 0.610% in the E plane.

This example uses the default Yee check for nonzero incident power.
To apply the same −40 dB cutoff as a native DGTD monitor, set
``rcs_incident_floor_db=-40`` on the host ``KSIRFrequencyTransform``.
The Yee transform then writes ``ntff/box/frequency/band/rcs_valid``.

To check the error introduced by the exterior grid, see the
:ref:`high-accuracy sphere comparison <solver-sphere-comparison>`. It
halves the host spacing while keeping the subgrid mesh settings fixed.

Vary the order and matching profile
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following studies require a source checkout. Keep the host and
measurement surface fixed when changing the subgrid.

The order study compares P1 through P4 against Mie theory. LTS-Verlet
keeps the shared electric edges on the fine clock. Each run starts from
the coarse preset and requests one automatic refinement pass. The
selected meshes can differ between runs. The driver records the pilot
decision, curved element count, time tiers, RCS errors and timing in
``manifest.json``. Use a new output directory for each comparison.

.. code-block:: console

   python -m testing.dgtd.pec_sphere.run_orders --modes subgrid --gpu 0 --output runs/subgrid_pec_sphere/orders
   python -m testing.dgtd.pec_sphere.run_orders --modes subgrid --linear-controls --output runs/subgrid_pec_sphere/cpu
   python -m testing.dgtd.pec_sphere.plot_orders --mode subgrid --runs runs/subgrid_pec_sphere/orders runs/subgrid_pec_sphere/cpu --output runs/subgrid_pec_sphere/figures

.. figure:: ../../testing/dgtd/subgrid_pec_sphere/figures/orders.png
   :alt: Error against Mie theory and the distribution of local steps for the DGTD subgrid

   In this separate order sweep the pilot selected 1,372 tetrahedra
   for P2/Q2. This case gave the lowest RMS error across the seven
   frequencies (0.879%). Each run allowed four levels, and the meshes
   used two.

.. figure:: ../../testing/dgtd/subgrid_pec_sphere/figures/geometry.png
   :alt: Error and production solve times for linear and automatic geometry

   With P2 fields, switching from Q1 to automatic geometry reduced the
   error from 5.216% to 0.879%. The refinement pilot chose different
   meshes for the two geometries. CPU and CUDA timings come from single
   runs on a shared machine.

For the :ref:`standalone order study <dgtd-sphere-orders>` in
``testing/dgtd/pec_sphere``, use ``--modes standalone subgrid`` to
exercise both domains with automatic local time stepping. Omit
``--gpu 0`` in either study to use OpenMP.

The separate PEC sphere matching benchmark compares all five settings and a
3:1 refined Yee subgrid against Mie theory. All six runs use a 2.5 mm
Yee host at full Courant, the same plane wave and the same observation
cuts. Run the sweep in a fresh directory. Omit ``--gpu 0`` to use the CPU.

.. code-block:: console

   python -m testing.dgtd.subgrid_pec_sphere.run_matching --gpu 0 --output runs/subgrid_pec_sphere/matching
   python -m testing.dgtd.subgrid_pec_sphere.plot --runs runs/subgrid_pec_sphere/matching --output runs/subgrid_pec_sphere/matching

.. figure:: ../../testing/dgtd/subgrid_pec_sphere/figures/comparison.png
   :alt: Angular and band RMS errors for each matching setting, with H-plane RCS and its difference from Mie theory.

   LTS-Verlet comparison for a 16 mm radius PEC sphere.
   Each frequency uses 61
   angles in each of two planes. The relative error uses linear RCS.
   The lower panels show the H-plane cut and its error in dB.

All five pilots selected the same P2/Q2 mesh. Of its 1,372 tetrahedra,
489 were curved. LTS-Verlet advanced 404 electric elements at the fine
step and 968 at twice that step. The RMS of the seven angular
errors from 2 to 5 GHz fell from 2.162% with ``"none"`` to 1.170% with
``"compact"``, 0.879% with ``"broadband"`` and 0.843% with
``"broadband-phase"``. The separate ``"auto"`` run selected
``"broadband"`` and reproduced its RCS at every sampled angle and
frequency. The 3:1 refined Yee subgrid gave 9.121% RMS error.

For a dielectric Mie comparison, run the DGTD driver with
``--dielectric 4 --conductivity 0.1`` for a conductive sphere, or
``--dielectric 2 --debye 2 40`` for a sphere with a Debye increment of
2 and relaxation time of 40 ps. The plotter reads the constitutive law
from the HDF5 file. Use a separate directory for each material.

.. code-block:: console

   python -m examples.dgtd_subgrid.pec_sphere.run_dgtd --gpu 0 --dielectric 2 --debye 2 40 --output runs/subgrid_pec_sphere/debye
   python -m testing.dgtd.subgrid_pec_sphere.plot --runs runs/subgrid_pec_sphere/debye --output runs/subgrid_pec_sphere/debye

Open ``comparison.png`` to see the error at each frequency and the
3.5 GHz H-plane cut. ``comparison.csv`` contains the simulated and
analytical cross sections in square metres for both planes. The plotter
prints the band RMS error as a percentage and saves it as a fraction
in ``run_summary.csv`` under ``band_rms_relative_rcs_error``.

To compare time integrators on a fixed mesh, repeat the same material
case in two fresh directories with ``--no-mesh-refinement`` on both
solver commands. Use ``--integrator verlet`` for one run and
``--integrator lts-verlet --lts-levels 2`` for the other. Pass the
corresponding ``--integrator`` to each plotter command. Check that
``mesh_hash`` and ``host_dt_s`` agree in the two summaries before comparing
the errors against Mie theory.

.. _solver-sphere-comparison:

Check sphere scattering against Mie theory
------------------------------------------

How much accuracy can you gain by fitting only the region around the
target? To measure this, we replace the 2D cylinder with a 3D perfectly
conducting sphere of radius 16 mm in air. Mie theory gives an analytical
reference for its radar cross section (RCS) from 2 to 5 GHz.

For this sphere, adding a **DGTD subgrid** reduced the root mean square
(RMS) error across the band from **8.3090% to 0.0899%** while keeping
the surrounding Yee grid. **Standalone DGTD** gave the lowest RMS error
at **0.0298%**. Both fitted models met the accuracy targets.

.. list-table:: Relative error in linear RCS over both principal planes
   :class: api-parameters
   :header-rows: 1
   :widths: 25 33 14 16 12

   * - Model
     - Mesh
     - Band RMS
     - Worst frequency error
     - Result
   * - FDTD
     - 0.625 mm Yee cells
     - 8.3090%
     - 10.4353%
     - Fail
   * - DGTD
     - 22,700 curved and straight tetrahedra
     - 0.0298%
     - 0.0377%
     - Pass
   * - FDTD with a DGTD subgrid
     - 0.625 mm Yee cells and 1,260 tetrahedra in a 40 mm cube
     - 0.0899%
     - 0.1384%
     - Pass

.. figure:: ../../images_shared/solver_sphere_comparison.png
   :alt: The fitted models follow the Mie pattern at 5 GHz and stay below the 0.2 percent error limit at all seven frequencies.

   At 5 GHz the two fitted solutions nearly coincide with the Mie
   curve in the x-y plane. The logarithmic plot on the right separates
   their errors. The dashed line marks the limit at each frequency.

The test requires an RMS error of **at most 0.1%**
across seven frequencies and an error of **at most 0.2% at each
frequency**. The second limit catches a large error at a single
frequency that the average could hide. Standalone DGTD had its largest
error at 2 GHz. The coupled model had its largest error at 5 GHz,
where the exterior grid has the fewest cells per wavelength.

The standalone model also needs a resolution check. At a 7 GHz mesh
design frequency, 18,404 tetrahedra gave a band RMS error of 0.0845%.
The 2 GHz error of 0.2113% exceeded the per-frequency limit. Raising
the design frequency to 8 GHz reduced the worst error to 0.0377%.
Both runs use the same pulse, observation surface and time window.

Why refine the surrounding grid?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In FDTD the curved wall follows the steps of the Yee cells. In the
coupled model the tetrahedra follow the wall, but the scattered wave
still crosses the coupling interface and travels through Yee cells
to the measurement surface. Refining only the sphere mesh can leave
a substantial error in the recorded pattern.

To test this, keep the DGTD mesh settings fixed and halve the Yee
spacing from 1.25 to 0.625 mm. The coupled RMS error falls from
**0.2826% to 0.0899%**. The largest error falls from 0.4350% to
0.1384%. Over the same refinement, the FDTD RMS error falls from
16.9640% to 8.3090%. The smaller cells also shorten the Yee time
step. This test measures the combined effect of refining the host
and the interface.

The fine host contains eight times as many cells as the coarse host
before adding the DGTD subgrid. For this single sphere, standalone DGTD
gives the smallest error. A subgrid is useful when the rest of an
existing Yee model needs to stay on its Cartesian grid. Check both
resolutions against the accuracy your measurement requires.

Reproduce the comparison
^^^^^^^^^^^^^^^^^^^^^^^^

Run from a source checkout or a workspace created with
``python -m gprMax.examples copy``. Choose a new output directory.
The fine Yee grid has 192 cells along each axis. Omit ``--gpu 0``
for CPU execution. Omit ``--check-resolution`` to skip the three
coarser controls.

.. code-block:: console

   python examples/rcs/pec_sphere/compare_solvers.py --gpu 0 --check-resolution --output sphere-comparison

Alternatively, save :download:`compare_solvers.py <../../examples/rcs/pec_sphere/compare_solvers.py>`
and :download:`plot_pec_sphere_rcs.py <../../examples/rcs/pec_sphere/plot_pec_sphere_rcs.py>`
in the same directory and run the first script there. The script reports
a pass or fail for each configuration. A failed accuracy check still
produces output so you can examine where the error arises.

* ``timings.csv`` contains the solve time, elapsed time and errors for
  each run. Use ``--repeat 3`` to measure median times on your hardware.
* ``angular_rcs.csv`` contains the first run of each configuration and
  the Mie reference in square metres. Compare it with the
  :download:`recorded angular data <_includes/solver_sphere_rcs.csv>`.
* ``solver_sphere_comparison.png`` compares the three main models.

The recorded calculations used double precision on NVIDIA TITAN RTX
GPUs with Gmsh 4.15.2. Changing the mesh generator or its version can
change the elements and the measured errors.

What stays fixed across the three models?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The sphere is centred in a 120 mm cube with a 15 mm absorbing layer.
A 3.5 GHz Ricker pulse travels along +x with electric field along z.
A 70 mm total-field/scattered-field box encloses the target. An 80 mm
near-to-far-field surface records the scattered wave. Each run requests
2.4 ns of physical time. The solver determines the time step.

Both fitted models use cubic fields and cubic geometry (P3/Q3).
Standalone DGTD uses an 8 GHz mesh design frequency. An 88 mm vacuum
partition keeps the tetrahedra on both sides of the fitted observation
surface clear of the absorber. In the coupled model the sphere belongs
to a subgrid with a 7 GHz mesh design frequency. The host supplies the plane wave and
the monitor. The subgrid uses :ref:`broadband phase matching
<dgtd-interface-matching>`. These placements are visible in the scene
builder below.

.. literalinclude:: ../../examples/rcs/pec_sphere/compare_solvers.py
   :language: python
   :start-at: CASES =
   :end-at: return scene

How the errors are calculated
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Compare linear cross sections in the x-y and x-z planes. Each frequency
contributes equally to the RMS error. See :ref:`dgtd-cut-error` for the norm.

.. _dgtd-mie-reference:

PEC sphere and the Mie reference
================================

For the scattering and incident-field normalisation see :ref:`dgtd-rcs-theory`.

The PEC Mie series supplies the reference for a sphere of radius 16 mm in
vacuum. A pulsed plane wave illuminates the sphere through a 40 mm
total-field/scattered-field box in DGTD and a 36 mm box in FDTD. A 42 mm
NTFF box samples the scattered field in both cases.

To isolate the effect of mesh spacing, this study uses straight-sided
tetrahedra (Q1), RK4 time stepping and no refinement pilot. At each size
cap P1 and P2 use the same mesh. For curved geometry, adaptive refinement
and local time stepping, see the :ref:`order study <dgtd-sphere-orders>`.

Keeping P2 fixed and reducing the bulk mesh cap from 8 to 6 to
4 mm reduces the band RMS angular RCS error from 2.71% to 1.44% to 0.66%.
P1 on the same three meshes gives 4.89%, 2.62% and 1.27%, respectively.
At each frequency this metric is the relative :math:`L^2` error in linear
RCS over 61 directions in each principal plane. All seven frequencies
from 2 to 5 GHz carry equal weight. The 0.75 mm Yee control gave 10.37%
with the same observation surface, physical domain and record length.

.. figure:: ../../images_shared/dgtd_pec_mie_rcs.png
   :alt: Absolute bistatic RCS in two principal planes for a PEC sphere, comparing Mie theory with P1 and P2 on three tetrahedral meshes and FDTD on three Yee grids.

   The forward direction is zero degrees and backscatter is 180 degrees.
   The panels use absolute RCS in dB relative to one square metre. This
   retains amplitude errors that normalisation to a pattern peak would hide.

Download the :download:`absolute RCS samples <../../testing/dgtd/pec_sphere/results/absolute_rcs.csv>`
and :download:`mesh and timing comparison <../../testing/dgtd/pec_sphere/results/comparison.csv>`.
