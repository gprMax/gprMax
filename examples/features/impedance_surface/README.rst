==========================
Surface-impedance examples
==========================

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
   python examples/features/impedance_surface/virtual_waveguide_2d.py --mode TE --wall foster --metal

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

``virtual_waveguide_2d.py`` demonstrates actively driven TE and TM guides
with infinite-resistance PMC or fitted dispersive impedance walls, including
their uniformly extruded auxiliary PML. ``pec_pmc_contacts.py`` demonstrates
contacts with PEC/legacy PMC volumes and domain symmetry planes.

The user guide starts with the copper example and explains API choices,
geometry, timestep controls, and supported PML configurations. Its separate
surface-impedance theory page contains the discrete updates and validation
evidence.
