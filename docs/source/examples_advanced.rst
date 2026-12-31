*****************
Advanced features
*****************

Start with a runnable model and use the linked guides to interpret its
output. For a fitted mesh, try the :ref:`buried cylinder <dgtd-ascan>`
or the :ref:`two-target DGTD subgrid <dgtd-targets>`. The
:ref:`sphere comparison <solver-sphere-comparison>` measures the scattering
error of all three solvers against Mie theory.

Eigenmode ports
===============

The eight numbered examples under ``examples/features/eigenmode_ports`` progress
from straight and curved guides to a closed-surface horn, a complete modal
matrix study, a phase-steered array and a guide crossing cutoff. Examples 7
and 8 show how the default tracker detects a circular TE11 pair and follows
two polarized branches through a crossing in an anisotropic guide.
:doc:`eigenmode_port` provides a step-by-step tutorial for users who primarily
want S-parameters and far fields.

In the :ref:`first example <eigenmode-port-straight>`, a 4–6 GHz pulse
travels through a dielectric slab. Set ``matched=True`` on each port.
gprMax builds and couples the auxiliary grids, terminates each with a
PML and sets up the launch inside the guide at port 1. Both ports use
``anchors="auto"`` and the default tracking and refinement settings.

.. figure:: ../../images_shared/straight_waveguide_geometry.png
    :width: 700 px
    :alt: A dielectric slab in air. Matched ports sit at the discontinuities at x = 30 and 270 mm.

    Air separates the slab from all four main-grid PMLs. The pulse
    travels from port 1 to port 2.
    See the :ref:`first two-port model <eigenmode-first-model>` for
    the auxiliary guides attached to these planes.

Inspect the solved modes before committing to a long FDTD run.

.. code-block:: console

    python examples/features/eigenmode_ports/example_1_straight_waveguide/straight_waveguide.py --geometry-only

Geometry-only mode builds the material grid, solves the modes and plots
the fields and pulse without time stepping. Compare the symmetry and
confinement of modes 1 and 2 in the air around the slab. See
:ref:`eigenmode-open-guide` for details.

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

.. _sar-phantom:

Cubical SAR in a tissue phantom
===============================

The :download:`phantom example <../../testing/dgtd/sar_phantom/run.py>`
compares the specific absorption rate (SAR) at 500 MHz in a 24 mm cube
of tissue weighing 13.824 g. A z-directed Hertzian dipole excites the
phantom from 12 mm outside its nearest face. Each solver records 12 ns
of the response and normalises the spectrum to a peak current moment
of 1 µA·m.

Run the three cases from the repository root. The reference runs used
double precision on CUDA. Omit ``--gpu 0`` to run on the CPU.

.. code-block:: console

    python -m testing.dgtd.sar_phantom.run yee --output runs/sar_phantom --gpu 0
    python -m testing.dgtd.sar_phantom.run dg --output runs/sar_phantom --gpu 0
    python -m testing.dgtd.sar_phantom.run coupled --output runs/sar_phantom --gpu 0

The FDTD grid has 0.6 mm cells. Standalone DGTD uses a 4 mm maximum
target edge length and RK4. The DGTD subgrid uses a 1 mm Yee host,
automatic interior sizing and Verlet time stepping. Both DGTD meshes
use P2 fields on straight-sided tetrahedra.

.. csv-table:: Absorbed power in nW and SAR in µW/kg at 12 ns
    :header: "Solver", "Power", "1 g peak", "1 g centre", "10 g peak", "10 g centre"

    FDTD, 23.14156, 7.54489, 0.69030, 2.28382, 1.39595
    Standalone DGTD, 23.16409, 7.66570, 0.69643, 2.28479, 1.39875
    DGTD subgrid, 23.25878, 7.76237, 0.69018, 2.29551, 1.40202

**Why can the peaks differ?** Each solver divides the absorbed power
inside a cube by the tissue mass it encloses. The peak is the largest
average among the :ref:`cube positions searched <sar-cube-output>`.
The centre columns use identical cubes centred at (45, 45, 45) mm, with
sides of 10 mm and 21.54435 mm for 1 g and 10 g respectively.

Both DGTD solvers found the 1 g peak at the upper edge of the tissue.
The cube extends downwards from a face centred at (33, 45, 57) mm.
Half of the cube lies in air, so it takes a side of 12.59921 mm to
enclose 1 g. The FDTD search skips this exact position. Integrating the
Yee losses over the same cube gives **7.68843 µW/kg**. This reduces
the difference between the subgrid and FDTD from 2.88% for their
separate peaks to 0.96% for the same cube. At 10 g all three peak
cubes enclose the same tissue, spanning x = 33 to 50.36111 mm across
the full width and height of the phantom.

**Convergence.** Each of the four SAR columns changed by less than 2%
when refining the mesh at 12 ns and when extending the recording from
10 to 11 ns and from 11 to 12 ns on the final mesh. The largest changes
were 1.863% on refinement and 1.042% on the final extension, both for
the standalone 1 g centre value. This criterion measures the sensitivity
of each solver to those changes. The
:download:`convergence data <../../testing/dgtd/sar_phantom/convergence.csv>`
give the mesh sizes, durations and measurements for each comparison.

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

Including finely detailed objects or regions of high dielectric strength in FDTD modeling can dramatically increase the computational burden of the method. This is because the conditionally stable nature of the algorithm requires a minimum time step for a given spatial discretization. Thus, when the spatial discretization is lowered, either to reduce numerical dispersion or include small-sized features, the time step must be reduced. Also, the number of spatial cells is increased. One approach to reducing the overall computational cost is to introduce local finely discretized regions into a coarser finite-difference grid. This approach is known as subgridding. The computing time is reduced since there are fewer cells to solve. Also, there are fewer iterations since the coarse time step is maintained in the coarse region. gprMax uses a new Huygens subgridding (HSG) algorithm with a novel artificial loss mechanism called the switched Huygens subgridding (SHSG). For a detailed description of subgridding and the SHSG method please read [HAR2021]_.

Subgridding functionality requires using our :ref:`Python API <input-api>`.

.. _examples-subgrid:

High dielectric example
-----------------------

:download:`cylinder_fs.py <../../examples/features/subgrids/cylinder_fs.py>`

This example is a basic demonstration of how to use subgrids. The geometry is 3D (required for any use of subgrids) and is of a water-filled (high dielectric constant) cylindrical object in freespace. The subgrid encloses the cylindrical object using a fine spatial discretisation (1mm), and a courser spatial discretisation (5mm) is used in the rest of the model (main grid). A simple Hertzian dipole source is used with a waveform shaped as the first derivative of a gaussian.

.. figure:: ../../images_shared/cylinder_subgrid.png
    :width: 600px

    The geometry of a 3D model of a water cylinder (meshed using a subgrid) in free space.

.. literalinclude:: ../../examples/features/subgrids/cylinder_fs.py
    :language: python
    :linenos:

Much of the functionality demonstrated in this example is standard use of our :ref:`Python API <input-api>`, so mainly the parts that relate to the subgrid will be described here. Lines 20-25 specify the spatial discretisation of the course main grid (5mm) and fine subgrid (1mm). Lines 56-60 specify the centres and radius of the cylinder and coordinates of a bounding box which will be used to set the domain of the subgrid.

The subgrid object is created on line 63 (providing its extent, the ratio of the spatial resolution, and a string identifier) and then added to the main scene on line 64. Any objects that are to be placed within the subgrid can be added to the subgrid scene (through the variable ``subgrid``) in the same way as the main grid/scene.

In lines 67-71 the material used to represent water is created and added to the subgrid. The function ``calculate_water_properties()`` is used to help define the properties of water which is represented as a dispersive material using a single pole Debye model.

Lines 74-75 define a cylinder object with the material ``water`` that we just created, and then add it to the subgrid.

On lines 78-81 a view of the subgrid geometry is added to the subgrid object.

Finally, on line 95 when the model is run the keyword arguments ``subgrid`` and ``autotranslate`` are given and set to ``True``. The ``subgrid`` argument tells gprMax that subgrids are being used, and the ``autotranslate`` argument allows the user to specify subgrid objects using main grid coordinates which will then be internally translated to local subgrid coordinates. Without using this option the user would have to specify subgrid objects in local subgrid coordinates.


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
