1. Launch a broadband pulse between matched ports
=================================================

A 20 mm slab with relative permittivity 9 guides a 2D TM pulse along x.
Port 1 launches mode 1 with ``waveform="auto"``. Both ports measure
modes 1 and 2 at 21 frequencies between 4 and 6 GHz.

The 300 × 100 mm main grid has five cells of PML on all four sides.
The dielectric extends from x = 30 to 270 mm and y = 40 to 60 mm.
Air separates each abrupt end from the nearest PML by 25 mm.

Place a port at each end of the dielectric, pointing into the slab.
Set ``matched=True`` on both ports. gprMax builds and couples the two
auxiliary grids, continues the slab in each guide and terminates each
guide with its own PML. It sets up the mode-1 launch inside the guide
at port 1 automatically.

With gprMax installed, run these commands from the directory containing
``examples/``. The files are written beside the scripts in this folder.

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_1_straight_waveguide.straight_waveguide --geometry-only
   python -m examples.features.eigenmode_ports.example_1_straight_waveguide.straight_waveguide
   python -m examples.features.eigenmode_ports.example_1_straight_waveguide.plot_results

Before time stepping, open ``straight_waveguide_Port1_Mode1.png`` and
``straight_waveguide_Port1_Mode2.png``. Compare the symmetry of the fields
about the slab centre. Each side has 35 mm of air for the fields to decay.
If a profile is strong at an artificial aperture edge, widen the aperture
and check convergence before treating that mode as guided.
In the reference run the confinement warning for mode 2 applied only
to guard frequencies below 3.8 GHz.

With ``anchors="auto"``, each port started with 10 anchors. Midpoint
refinement added 30 more. Compare ``requested_frequencies`` and
``adaptive_frequencies`` under ``eigenmode_ports/port1/mode_tracking``
in ``straight_waveguide.h5`` with the lower panel of
``straight_waveguide_sparameters.png``. Both modes passed the power-wave
checks at all 21 measurement frequencies.

Compare the main grid in ``straight_waveguide_geometry.png`` with the
extensions in ``straight_waveguide_auxiliary.png``. Follow the pulse
past the receivers at x = 110, 170 and 230 mm in
``straight_waveguide_field_propagation.png``. The twelve snapshots
show the entire main grid.

In ``straight_waveguide_sparameters.csv``, select ``destination_mode=1``,
``coefficient_valid=1`` and ``power_wave_valid=1``. Compare
``S_magnitude_db`` for both destination ports. In the single-precision
CPU run S11 peaked at −94.72 dB and S21 stayed within 0.000061 dB of zero.
