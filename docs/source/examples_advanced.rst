*****************
Advanced features
*****************

This section provides example models of some of the more advanced features of gprMax. Each example comes with an input file which you can download and run.

Eigenmode ports
===============

The nine numbered examples under ``examples/features/eigenmode_ports`` progress
from straight and curved guides to a closed-surface horn, a complete modal
matrix study, a phase-steered array, a guide crossing cutoff, and physically
aligned degenerate circular TE11 modes. Examples 8 and 9 demonstrate the
experimental automatic tracker on an automatically detected TE11 pair and
a true crossing of two polarized branches in an anisotropic waveguide.
Automatic tracking requires further testing and should be used at the user's
discretion; legacy tracking remains the default.
:doc:`eigenmode_port` provides a step-by-step tutorial for users who primarily
want S-parameters and far fields.

Always inspect the solved mode before committing to a long FDTD run:

.. code-block:: console

    python examples/features/eigenmode_ports/example_1_straight_waveguide/straight_waveguide.py --geometry-only

Geometry-only mode builds the material grid and solves the mode without time
stepping. It automatically writes the modal-field plot. Check its requested
polarisation, symmetry, mode order, confinement, and field behaviour at
material, PEC, or PMC boundaries.

.. figure:: ../../images_shared/eigenmode_dielectric_slab_2d_tm_fields.png
    :width: 700 px

    Yee-staggered active field components of the fundamental 2D TM dielectric-slab mode.

The complete regression and directionality matrix is kept separately under
``testing/regression/eigenmode_sources``; it is not intended as introductory
user material.

Surface-impedance walls
=======================

Start with the copper-versus-PEC rectangular-guide workflow in
:doc:`impedance_surfaces`. It introduces material fitting and wall geometry,
then explains how to inspect modal and receiver results. The same guide
links executable 2D TE/TM virtual continuations and PEC/PMC contact examples.
The boundary equations and benchmark evidence are in
:doc:`impedance_surfaces_theory`.


Plane-wave TFSF source
======================

:download:`dielectric_sphere_tfsf.in <../../examples/features/plane_waves/dielectric_sphere_tfsf.in>`
and its equivalent
:download:`Python API model <../../examples/features/plane_waves/dielectric_sphere_tfsf.py>`
demonstrate a discrete plane wave incident on a dielectric sphere. The sphere
and one receiver lie inside the total-field/scattered-field box, while a
second receiver beyond its x-maximum face records scattered field only.

.. literalinclude:: ../../examples/features/plane_waves/dielectric_sphere_tfsf.in
    :language: none
    :linenos:

The example above is deliberately small and focuses on the TFSF field
separation. For a quantitative far-field scattering calculation, use the PEC
sphere example below.


PEC-sphere radar cross section
==============================

:download:`pec_sphere_rcs.in <../../examples/rcs/pec_sphere/pec_sphere_rcs.in>`
and the equivalent
:download:`Python API model <../../examples/rcs/pec_sphere/pec_sphere_rcs.py>`
together with their
:download:`plotting script <../../examples/rcs/pec_sphere/plot_pec_sphere_rcs.py>`
form a complete monostatic radar cross-section workflow. A 16 mm-radius PEC
sphere is represented on a 0.5 mm grid and illuminated by a broadband,
z-polarised plane wave propagating in the positive x direction. The 12 ns time
window allows the transient to decay before the frequency-domain results are
formed. The model uses the default 10-cell PML, so no ``#pml_cells`` command is
needed.

.. literalinclude:: ../../examples/rcs/pec_sphere/pec_sphere_rcs.in
    :language: none
    :linenos:

The TFSF box encloses the sphere. The larger ``NTFFSurface`` encloses the
complete TFSF box and remains in homogeneous free space, clear of both the
TFSF correction stencil and the PML. ``NTFFFrequencyTransform`` streams the
tangential fields needed by the conventional equivalent-current formulation
at 34 frequencies from 0.75 to 9 GHz. The hash-command model automatically
associates the enclosed plane wave with the transform. The Python API makes
the same choice explicit with ``plane_wave_index=0``.

``NTFFFarField`` requests the monostatic direction
:math:`\theta=90^\circ`, :math:`\phi=180^\circ`, opposite to the incident
wave. The stored ``rcs`` array is linear and has units of square metres. The
plotting script normalises it by the geometrical cross section
:math:`\pi a^2` and independently evaluates a dense analytical PEC Mie series.
The electrical-size axis, :math:`ka=2\pi f a/c`, exposes the familiar
resonances and nulls of PEC-sphere backscatter; a secondary axis gives the
corresponding frequency.

From the repository root, run with:

.. code-block:: console

    python -m gprMax examples/rcs/pec_sphere/pec_sphere_rcs.in -gpu 0
    python examples/rcs/pec_sphere/plot_pec_sphere_rcs.py

Omit ``-gpu 0`` to run on the CPU. A GPU is recommended for this
:math:`320^3`-cell model. The model also writes a fine VTK HDF geometry view
for inspection in ParaView.

.. _pec-sphere-backscatter-rcs:

.. figure:: ../../images_shared/pec_sphere_backscatter_rcs.png
    :width: 720px

    Monostatic backscatter RCS from the equivalent-current NTFF output
    compared with the PEC-sphere Mie series over :math:`0.25<ka<3.02`.

For this 0.5 mm discretisation, which represents the sphere radius with 32
cells, the RMS difference over the sweep is approximately 0.44 dB. At
:math:`ka\simeq1`, gprMax gives -25.16 dBsm and the Mie series gives
-25.33 dBsm. The error grows around sharp RCS minima because a small shift in
a null produces a relatively large dB difference. The principal limitation is
the staircased representation of the curved PEC surface; a formal convergence
study should repeat the model at several spatial resolutions and compare the
complex far fields as well as RCS.

Building a heterogeneous soil
=============================

:download:`heterogeneous_soil.in <../../examples/gpr/materials/heterogeneous_soil.in>`

This example demonstrates how to build a more realistic soil model using a stochastic distribution of dielectric properties. A mixing model for soils proposed by Peplinski (http://dx.doi.org/10.1109/36.387598) is used to define a series of dispersive material properties for the soil.

.. literalinclude:: ../../examples/gpr/materials/heterogeneous_soil.in
    :language: none
    :linenos:

.. figure:: ../../images_shared/heterogeneous_soil.png
    :width: 600 px

    FDTD geometry mesh showing a heterogeneous soil model with a rough surface.

Line 10 defines a series of dispersive materials to represent a soil with sand fraction 0.5, clay fraction 0.5, bulk density :math:`2~g/cm^3`, sand particle density of :math:`2.66~g/cm^3`, and a volumetric water fraction range of 0.001 - 0.25. The volumetric water fraction is given as a range which is what defines a series of dispersive materials.

These materials can then be distributed stochastically over a volume using the ``#fractal_box`` command. Line 11 defines a volume, a fractal dimension, a number of materials, and a mixing model to use. The fractal dimension, 1.5, controls how the materials are stochastically distributed. The fractal weightings, 1, 1, 1, weight the fractal in the x, y, and z directions. The number of materials, 50, specifies how many dispersive materials to create using the mixing model (``my_soil``).

Adding rough surfaces
---------------------

A rough surface can be added to any side of ``#fractal_box`` using,

.. code-block:: none

    #add_surface_roughness: 0 0 0.070 0.15 0.15 0.070 1.5 1 1 0.065 0.080 my_soil_box

which defines one of the surfaces of the ``#fractal_box``, a fractal dimension, and minimum and maximum values for the height of the roughness (relative to the original ``#fractal_box`` volume). In this example the roughness will be stochastically distributed with troughs up to 5mm deep, and peaks up to 10mm high.

More information, including adding surface water and vegetation, can be found in the :ref:`section on using the fractal box command <fractals>`.


Using subgrid(s)
================

Use the :ref:`Python API <input-api>` to define a region that needs finer
spatial resolution than the surrounding model. The cylinder and antenna
examples use :ref:`SubGridHSG <subgrid-hsg>` with a filter and a subgrid
PML. The sphere below demonstrates the :ref:`switched method <subgrid-shsg>`.
See :ref:`hsg-formulation` for the differences.

.. _examples-subgrid-comparison:

Comparing HSG and SHSG
-----------------------

:download:`switched.py <../../examples/features/subgrids/switched.py>`

Run ``python switched.py`` to model a dielectric sphere with a 3 mm main
grid and a 1 mm subgrid. Run a second copy with ``SubGridSHSG`` changed
to ``SubGridHSG`` and ``outputfile="switched"`` changed to
``outputfile="hsg"``. Nothing else needs changing **in this example**:
the sphere is inside the inner box, the transmitter and external receiver
are beyond the outer box, and all positions use global coordinates.

Compare the transmitted pulse in ``/rxs/rx1/Ez`` and the field at the
sphere centre in ``/subgrids/target/rxs/rx1/Ez`` between the two files.
The centre trace has three samples per main-grid step. Use the
:ref:`time step for each group <subgrid-output>`. Compare arrival time,
amplitude and the late-time field; a smaller tail alone does not imply
better accuracy. For an independent reference, repeat on a uniform 1 mm
grid with the same physical source and receiver positions, source moment,
time window and PML thickness in metres.

.. _examples-subgrid:

High dielectric example
-----------------------

:download:`cylinder_fs.py <../../examples/features/subgrids/cylinder_fs.py>`

A Hertzian dipole excited by the first derivative of a Gaussian illuminates
a water cylinder in free space. The main grid uses 5 mm cells and the
subgrid uses 1 mm cells. For each main-grid time step the subgrid takes
five time steps.

.. figure:: ../../images_shared/cylinder_subgrid.png
    :width: 600px

    The geometry of a 3D model of a water cylinder (meshed using a subgrid) in free space.

.. literalinclude:: ../../examples/features/subgrids/cylinder_fs.py
    :language: python
    :linenos:

``sg1`` and ``sg2`` define the inner surface of the subgrid around the
cylinder. The script adds the ``SubGridHSG`` object to the main scene, then
adds the water material, its single Debye pole, the cylinder and a local
geometry view to the subgrid. The main scene has its own geometry view.

The call to ``gprMax.run`` enables subgridding with ``subgrid=True``.
Setting ``autotranslate=True`` lets the script use main-grid coordinates
for the subgrid objects. Otherwise, specify their positions in local
subgrid coordinates.


.. _examples-subgrid-antenna:

Antenna modelling example
-------------------------

:download:`gssi_400_over_fractal_subsurface.py <../../examples/gpr/subgrids/gssi_400_over_fractal_subsurface.py>`

This example combines an imported GPR antenna model (like a GSSI 400 MHz
antenna) with a rough subsurface interface. The three-dimensional model has
two soil layers: sandy soil above a higher-permittivity soil, both with
conductive loss. The antenna sits on the flat ground surface at a height of
1.53 m above the model origin; the rough interface is below it.

The antenna uses its supported **2 mm spatial discretisation**, preserving
the contributor's geometry and feed design. The main grid uses a **10 mm
spatial discretisation**, giving an odd subgrid ratio of **5**. Do not remove
the antenna model's resolution check to run it on a different mesh.

The time window is chosen for the time-domain GPR response. If the automatic
transmitter-port output warns about a significant late-time tail, extend the
time window before using its impedance or S11 spectra; the fields need more
time to decay for reliable frequency-domain processing.

.. figure:: ../../images_shared/antenna_like_GSSI_400_subgrids.png
    :width: 600px

    Illustration of the antenna and two-layered subsurface from an earlier
    configuration. The downloadable example now uses a 2 mm / 10 mm mesh.

.. figure:: ../../images_shared/antenna_like_GSSI_400_subgrids_detail.png
    :width: 600px

    Detail from the earlier 1 mm / 9 mm configuration, illustrating the
    subgrid placement. The current antenna example uses 2 mm / 10 mm.

.. literalinclude:: ../../examples/gpr/subgrids/gssi_400_over_fractal_subsurface.py
    :language: python
    :linenos:

Much of the functionality demonstrated in this example is standard use of our :ref:`Python API <input-api>`, or covered in the introductory subgrid example earlier in this section.

The sandy-soil box inside the subgrid uses local coordinates because it
crosses the interface with the main grid. Its ``autotranslate`` property is
set to ``False``. Its extent includes the coupling and PML padding, calculated
from the subgrid settings rather than a fixed number of cells. The soil
surface is at the same physical height in both grids. The subgrid bounds
are aligned with the main grid, with the upper bound rounded upwards to
contain the complete antenna.

To compare with :ref:`switched Huygens subgridding <subgrid-shsg>`, replace
``gprMax.SubGridHSG`` by ``gprMax.SubGridSHSG`` in this example. Keep the
2 mm antenna, the inner box and the soil coordinates unchanged. The code
above recalculates the padding for the switched formulation. Use a separate
output directory for each run. Compare the global positions, receiver
waveforms and late-time decay; local grid indices differ between methods.


Customising the PMLs
====================

Through our :ref:`Python API <input-api>` there is the ability to :ref:`customise and adjust the formulation and properties used for the Perfectly Matched Layer (PML) absorbing boundaries <pml-tuning>`.

.. note::

    * If you just want to adjust the thickness of the PMLs and not use our Python API, that can be achieved using the ``#pml_cells`` command.

This example demonstrates how different formulations of PML and PML parameters can be adjusted and used.

The model is of an elongated-thin PEC plate (25 x 100 mm). The y-directed electric field  (Ey) is monitored one cell away from the plate, and a z-directed Hertzian dipole source is placed diagonally opposite the field monitoring point and at 1 mm above one of the PEC sheet corner. Only three cells of free space separate the plate target from the inner surface of the PMLs.

The performance of each PML can be compared with a reference solution using the same model with a substantially larger domain.

.. literalinclude:: ../../testing/models_pmls/pml_3D_pec_plate/pml_3D_pec_plate.py
    :language: python
    :linenos:

In lines 43-122 a dictionary with different PML formulations and parameters is created.
