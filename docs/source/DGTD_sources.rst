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
z-directed electric dipole of moment 0.005 A m in a homogeneous
3D region. It uses native DGTD units. For a standalone domain,
omit ``Discretisation`` in this example. All coordinates are in metres.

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

The waveform amplitude depends on where you place the dipole and
whether you supply a :ref:`reference spacing <solver-units>`.
Set ``polarisation`` to ``"x"``, ``"y"`` or ``"z"``.

* In a DGTD subgrid or a standalone domain **without** ``Discretisation``,
  specify the 3D current moment directly. A ``HertzianDipole`` uses
  electric current times length in A m. A ``MagneticDipole`` uses
  a magnetic current moment in V m.
* On a Yee grid or a standalone DGTD domain **with** ``Discretisation``,
  supply the electric current in A. The moment equals this current
  multiplied by the spacing along the polarisation axis. The magnetic
  input is already a moment in V m.

For example, a 1 A source on a 5 mm Yee edge has the same moment as
the example above. Keep ``amp=1`` when switching to standalone DGTD
with that reference spacing. Use ``amp=0.005`` when moving the source
into a DGTD subgrid. The host spacing does not rescale a source added
to the subgrid.

In :ref:`two dimensions <dgtd-2d>` the source represents an infinite
line. In native DGTD units supply the integrated electric current in A
or magnetic current in V. With a reference spacing the solver divides
each 3D moment by the thickness along the invariant axis. Select a
component active in the chosen TM or TE plane.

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

For a standalone run, check ``Position``, ``units``, ``waveform`` and
``input_scale`` under ``/dgtd/point_sources/src1`` in 3D or
``/dgtd/line_sources/src1`` in 2D. The scale converts the input
waveform to the source strength in the recorded units.
Place the receiver away from the singular source when
checking convergence. See :ref:`dgtd-shot-data` for the output clock and
:ref:`dgtd-coupled-scan` for a moving source inside a subgrid.

The :ref:`buried pipe <dgtd-ascan>` uses a Ricker pulse to record one
trace. The :ref:`pipe survey <dgtd-pipe>` repeats the measurement at
nine positions.
