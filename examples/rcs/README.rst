============================
Radar cross-section examples
============================

Both examples illuminate a perfectly conducting sphere of radius 16 mm
with a plane wave and compare the radar cross section (RCS) with the
analytical Mie series. Run the commands from the repository root.

Monostatic backscatter
----------------------

The FDTD models ``pec_sphere_rcs.in`` and ``pec_sphere_rcs.py`` use
0.5 mm cells and record the backscattered field at 34 frequencies
from 0.75 to 9 GHz.

.. code-block:: console

    python -m gprMax examples/rcs/pec_sphere/pec_sphere_rcs.in
    python examples/rcs/pec_sphere/plot_pec_sphere_rcs.py

Angular scattering across solvers
---------------------------------

The three-solver comparison uses a 2.4 ns record and samples the x-y
and x-z planes every 3° from forward to backward scattering. It runs
FDTD, standalone DGTD and a DGTD subgrid in FDTD at seven frequencies
from 2 to 5 GHz.

.. code-block:: console

    python examples/rcs/pec_sphere/compare_solvers.py

In ``sphere-comparison/``, ``angular_rcs.csv`` contains the RCS in square
metres for each angle and frequency. ``timings.csv`` gives run times
and the relative L2 error over both planes at each frequency. A pass
requires an RMS error of at most 0.1% across the band and at most
0.2% at any frequency. Add ``--check-resolution`` to include coarser
meshes and use ``--output`` to choose a fresh output directory.
