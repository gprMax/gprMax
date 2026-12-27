==========================
Surface-impedance examples
==========================

A copper screen and an oblique cylinder
----------------------------------------

Run from the repository root with the CPU default or append ``--gpu 0``
for CUDA or ``--metal`` for Apple Metal.

.. code-block:: console

   python examples/features/impedance_surface/screen_3d.py

A 10 GHz Ricker pulse illuminates a finite copper plate on the plane
``x = 32 mm``. The first receiver sits at ``x = 48 mm`` on the source axis.
Compare ``rxs/rx1/Ez`` in the three files under ``results/screen_3d``.
The last case replaces the plate with a cylinder inclined to all three
axes. Both use the same fitted copper impedance.

.. list-table:: Single-precision reference on a 64 by 52 by 48 grid
   :header-rows: 1

   * - Target
     - Peak relative to air
     - Peak time (ps)
     - Extra E / H samples
   * - Air
     - 1.000000
     - 232.6
     - 0 / 0
   * - Screen
     - 0.296347
     - 276.5
     - 1732 / 896
   * - Oblique cylinder
     - 0.702888
     - 242.1
     - 6 / 0

The screen blocks direct transmission. The delayed peak includes
diffraction around its rim. The peak ratio depends on the probe, source
and geometry and should not be interpreted as a material transmission
coefficient. The second receiver sits on the screen. In ``screen.h5``,
``rxs/rx2/Ez`` records the source side (mask 9, peak 0.08946 V/m).
Follow its ``ExtraTraces`` attribute to the far side (mask 6, peak
0.007391 V/m). The script prints both peaks using the stored masks.

Across 474 samples the maximum CPU to CUDA difference was below 0.0006%
of each first-receiver peak and 0.0024% of each screen-side peak.
The screen solve took 1.36 s on a two-thread CPU and 0.204 s on a
TITAN RTX. The cylinder took 1.29 s and 0.200 s, respectively. These
individual solver timings exclude model construction and depend on
hardware and load.

Other examples
--------------

``copper_cylinder_2d.py`` runs a single A-scan with a transmitter and
receiver in air, 40 mm above conductive soil. A 20 mm radius copper
cylinder lies 75 mm below the surface, measured to its axis. The copper
fit spans 0.1 to 3 GHz for a 1 GHz Ricker pulse. The cylinder follows
the staircased Yee mesh. Refine the grid to check the echo amplitude.

Run these examples from the repository root. Both use the CPU by default.
Choose ``--metal`` for single-precision Apple Silicon runs or ``--gpu 0`` for
CUDA. Use separate ``--output-dir`` paths when comparing devices.

.. code-block:: console

   python examples/features/impedance_surface/copper_cylinder_2d.py --mode TM --metal
   python examples/features/impedance_surface/copper_cylinder_2d.py --mode TE --gpu 0
   python examples/features/impedance_surface/matched_port_2d.py --mode TE --wall foster --metal

Read ``rxs/rx1/Ez`` from ``results/copper_cylinder_2d/copper_TM.h5``
for an axial electric source. For an axial magnetic source, read
``rxs/rx1/Hz`` from ``results/copper_cylinder_2d/copper_TE.h5``.

``rectangular_waveguide_comparison`` compares the dominant TE10 mode of the
same rectangular guide with ideal PEC walls and with thick copper walls
represented by a dispersive surface impedance.  It demonstrates the direct
geometry-material syntax, the impedance-aware FDFD mode solve, conductor loss
in the complex effective index, and the non-zero tangential electric field at
a finite-conductivity wall.

Run the commands in the example's local ``README.rst`` from the repository
root.

``matched_port_2d.py`` drives TE and TM guides through
``EigenmodePort(..., matched=True)``. The solver extends the cross-section
into an auxiliary guide and applies its default termination. The PMC,
resistive or fitted dispersive walls must be uniform across the internal
port plane. The HDF5 file under ``results/matched_port_2d`` contains the
field traces at ``rxs/rx1`` and reflection at ``eigenmode_ports/port1/S``.

``pec_pmc_contacts.py`` places a copper block in contact with PEC and PMC
volumes and optionally cuts the model at a symmetry plane.

The user guide starts with the copper example and explains API choices,
geometry, timestep controls, and supported PML configurations. Its separate
surface-impedance theory page contains the discrete updates and validation
evidence.
