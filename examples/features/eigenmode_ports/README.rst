Eigenmode port examples
=======================

Launch a broadband pulse between matched ports
----------------------------------------------

For a first run, save `two_port_waveguide.py <two_port_waveguide.py>`_
in a writable directory with gprMax installed. Run
``python two_port_waveguide.py`` there. Read mode-1 reflection and
transmission from ``straight_waveguide_sparameters.csv``.

For a geometry preview and plots, use the numbered example below.
Run these commands from the directory containing ``examples/``.

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_1_straight_waveguide.straight_waveguide --geometry-only
   python -m examples.features.eigenmode_ports.example_1_straight_waveguide.straight_waveguide
   python -m examples.features.eigenmode_ports.example_1_straight_waveguide.plot_results

Open ``example_1_straight_waveguide/`` beside this file. The first command
plots the port fields and automatic pulse. The second launches mode 1
at port 1 and measures two modes at each end of a straight guide.
The ports coincide with the two dielectric discontinuities. Air separates
the slab from the absorbing layers on all four sides of the main grid.
Set ``matched=True`` on both ports and gprMax builds and couples the
auxiliary grids, adds a PML to each and sets up the launch at port 1.
Use ``anchors="auto"`` for automatic selection of modal solve frequencies.

The last command plots the main grid, auxiliary guides, pulse and
S-parameters. In ``straight_waveguide_sparameters.png``, transmission
into mode 1 should stay close to 0 dB from 4 to 6 GHz. The lower panel
compares the automatic anchors with the 21 measurement frequencies.

Choose a driven experiment
---------------------------

* `1. Straight guide <example_1_straight_waveguide/README.rst>`_ — inspect profiles and read a multimode S-parameter file.
* `2. Curved guide <example_2_curved_waveguide/README.rst>`_ — see how a tight bend converts one mode into another.
* `3. Horn antenna <example_3_antenna_and_farfield/README.rst>`_ — compare input reflection with a far-field pattern.
* `4. Complete S matrix <example_4_complete_s_matrix/README.rst>`_ — run two drives and test microstrip reciprocity.
* `5. Phased array <example_5_phased_array/README.rst>`_ — measure active reflection and beam squint.
* `6. Near cutoff <example_6_near_cutoff/README.rst>`_ — distinguish modal coefficients from power waves.
* `7. Circular TE11 pair <example_7_auto_degenerate_te11/README.rst>`_ — compare two polarizations with recorded plots.
* `8. Square anisotropic guide <example_8_C2v_square_anisotropic_crossing/README.rst>`_ — follow a crossing and compare the recorded probe traces.

For undriven mode profiles and dispersion, start with the
`mode tracking galleries <../eigenmode_tracking/README.rst>`_.

Run settings and files
----------------------

All eight numbered examples end the physical feeds at matched port
planes, clear of the main-grid PML. Set ``matched=True`` on driven and
passive ports. The solver builds and terminates each auxiliary guide.
With ``anchors="auto"``, the default tracker follows the modes and adds
midpoint solves where needed. The measurement bins stay fixed.

Each numbered model defines ``build_scene()`` and calls ``gprMax.run``.
The numbered scripts accept ``--geometry-only`` for a preview and
``--output PATH`` to change the output stem. Examples 1–6 accept ``--gpu N``
for CUDA. Their plotters read the default files beside the scripts, so keep
the default stem when following the guides. Examples 7 and 8 use double
precision on the CPU and accept a matching ``--input PATH`` on the plotter.

Check validity before interpreting the data. ``reference_basis_valid``
and ``power_basis_valid`` describe the modal basis. ``coefficient_valid``
flags usable modal coefficients. For power, check ``power_wave_valid`` or
the corresponding mask on S, active S or the assembled study.

Compare matched FDTD and DGTD ports
-----------------------------------

The `dielectric contact <matched_contact/README.rst>`_ runs both solvers
with a port on the exterior face and again with air behind the port.
Compare the reflection at the physical step with the analytical value.

In a source checkout, additional checks live under ``testing/eigenmode/ports``
and ``testing/validation/eigenmode_multiport_deembedding``. These directories
are separate from the examples.
