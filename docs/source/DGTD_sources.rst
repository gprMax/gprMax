*******************************
Waveforms and impressed sources
*******************************

Choose the excitation from the physical quantity you know. A waveform
sets the time dependence. Its amplitude has different units for a current
moment, a terminal voltage and an incident electric field.

.. _dgtd-excitation:

Choosing an excitation
======================

.. list-table::
   :header-rows: 1
   :widths: 33 34 33

   * - Known quantity
     - Excitation
     - Worked example
   * - Electric or magnetic current moment
     - :ref:`Impressed dipole <dgtd-point-dipoles>`
     - :ref:`Buried pipe <dgtd-ascan>`
   * - Mode on a waveguide or coaxial cross section
     - :doc:`DGTD_eigenmode`
     - :ref:`Coax-fed monopole <dgtd-antenna>`
   * - Voltage, incident line wave or circuit admittance at a gap
     - :doc:`DGTD_lumped`
     - :ref:`Dipole with a volume feed <dgtd-line-validation>`
   * - Incident electric field and direction of propagation
     - :doc:`DGTD_plane_wave`
     - :ref:`Scattering by a PEC sphere <dgtd-sphere>`

.. _dgtd-waveform:

Defining the waveform
=====================

The snippets in this guide use ``import gprMax as g``. Here ``region``
is a ``DGTDDomain`` or a ``SubGridDGTD``. The example places a
z-directed electric dipole in a homogeneous part of a 3D mesh.
All coordinates are in metres.

.. code-block:: python

   region.add(g.Waveform(wave_type="ricker", amp=0.005, freq=6e9, id="pulse"))
   region.add(g.HertzianDipole((0.055, 0.057, 0.058), "z", "pulse"))

Declare the waveform on the region or scene and refer to it by ID.
For measured data, use ``ExcitationFile`` with times in seconds.
Set the :ref:`mesh design frequency <dgtd-mesh-presets>` high enough
to resolve the part of the pulse spectrum you intend to measure.

.. _dgtd-point-dipoles:

Electric and magnetic dipoles
=============================

In 3D, the waveform gives the current moment integrated over space. For a
``HertzianDipole`` this is the electric current times length in A m.
For example, 1 A along 5 mm corresponds to a waveform amplitude of
``0.005``. To match the moment of a Yee Hertzian dipole, multiply its
current amplitude by the Yee cell length along the polarisation axis.
A ``MagneticDipole`` uses a magnetic current moment in V m.
These values apply at every mesh size and field order.

Set ``polarisation`` to ``"x"``, ``"y"`` or ``"z"``. In
:ref:`two dimensions <dgtd-2d>` a dipole represents an infinite line.
The integrated electric current is in A and the magnetic current in V.
Select a component active in the chosen TM or TE plane.

.. _dgtd-source-placement:

Placement and timing
====================

In a coupled model, add the dipole to the subgrid to excite its elements
or to the scene to excite a Yee cell. The source must stay on the same
grid throughout a scan. Keep it clear of material jumps, walls, PML
elements and exterior faces. At a shared face, edge or vertex, all
adjacent elements must have the same constitutive law.

The waveform starts at local time zero at ``start`` and switches off
after ``stop``. Both times are in seconds. A pulse can fall between
saved samples. See :ref:`dgtd-source-integration` for how the solver
integrates the active part of a step.

.. _dgtd-source-output:

Checking the source and receiver
================================

For a 3D standalone run, check ``Position``, ``units`` and ``waveform``
under ``/dgtd/point_sources/src1``. A 2D line source also records
``input_scale``. Place the receiver away from the singular source when
checking convergence. See :ref:`dgtd-shot-data` for the output clock and
:ref:`dgtd-coupled-scan` for a moving source inside a subgrid.

The :ref:`buried pipe <dgtd-ascan>` uses a Ricker pulse to record one
trace. The :ref:`pipe survey <dgtd-pipe>` repeats the measurement at
nine positions.
